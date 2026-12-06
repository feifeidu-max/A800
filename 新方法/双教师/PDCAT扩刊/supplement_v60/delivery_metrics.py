"""Read-only replay and source accounting for the original PDCAT v60 seg CE.

Only the original unweighted, mean-reduced CrossEntropyLoss with ignore_index=-1
is supported.  No trainer code is imported.  ``replay_original_weighting``
returns (loss, effective_weights, flags); ignored points have zero effective
weight.  ``summarize_delivery`` returns (JSON-serializable summary, loss).
Source attribution follows the supplied pre-calibration labels and raw flags;
it is not an independent verification of point identity.
"""

import math
import numbers

import torch
import torch.nn.functional as F


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _vector(name, value, n, device, dtypes=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError("{} must be a tensor".format(name))
    if value.ndim != 1 or value.numel() != n:
        raise ValueError("{} must have shape [N]".format(name))
    if value.device != device:
        raise ValueError("{} must be on the logits device".format(name))
    if dtypes is not None and value.dtype not in dtypes:
        raise TypeError("{} has an invalid dtype".format(name))
    return value


def _optional_flat(name, value, device):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("{} must be a tensor or None".format(name))
    if value.device != device:
        raise ValueError("{} must be on the logits device".format(name))
    return value.reshape(-1)


def _scalar(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError("{} must be a real scalar".format(name))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("{} must be finite".format(name))
    return value


def _noise_ids(value, k, device):
    if isinstance(value, torch.Tensor):
        if value.ndim != 1 or value.dtype not in _INTEGER_DTYPES:
            raise ValueError("noise_class_ids must be a 1-D integer sequence")
        ids = value.detach().cpu().tolist()
    else:
        try:
            ids = list(value)
        except TypeError:
            raise TypeError("noise_class_ids must be an integer sequence")
    for x in ids:
        if isinstance(x, bool) or not isinstance(x, numbers.Integral):
            raise TypeError("noise_class_ids must contain integers")
        if x < 0 or x >= k:
            raise ValueError("noise class ID outside [0, K)")
    return torch.tensor(ids, dtype=torch.long, device=device)


def _validate(logits, target, pseudo_mask, anchor_conf, anchor_mask,
              class_weights, noise_class_ids, noise_weight, alpha, tau):
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a tensor")
    if logits.ndim != 2 or logits.shape[1] < 1:
        raise ValueError("logits must have shape [N, K] with K > 0")
    if not logits.is_floating_point():
        raise TypeError("logits must have a floating-point dtype")
    n, k = logits.shape
    device = logits.device
    _vector("target", target, n, device, (torch.int64,))
    _vector("pseudo_mask", pseudo_mask, n, device, (torch.bool,))
    if bool(((target < -1) | (target >= k)).any().item()):
        raise ValueError("target IDs must be -1 or in [0, K)")
    ac = _optional_flat("anchor_conf", anchor_conf, device)
    am = _optional_flat("anchor_mask", anchor_mask, device)
    if class_weights is not None:
        if not isinstance(class_weights, torch.Tensor):
            raise TypeError("class_weights must be a tensor or None")
        if class_weights.ndim != 1:
            raise ValueError("class_weights must have shape [C]")
        if class_weights.device != device:
            raise ValueError("class_weights must be on the logits device")
    ids = _noise_ids(noise_class_ids, k, device)
    return (ac, am, ids, _scalar("noise_weight", noise_weight),
            _scalar("alpha", alpha), _scalar("tau", tau))


def replay_original_weighting(logits, target, pseudo_mask, anchor_conf=None,
                              anchor_mask=None, class_weights=None,
                              noise_class_ids=(), noise_weight=0.4,
                              alpha=3, tau=0.6):
    """Replay v60 segmentation CE and return loss, per-point weights, flags.

    The confidence and anchor mask follow the original reshape(-1) convention.
    A missing input or a mismatched confidence causes the original full fallback;
    a mismatched anchor mask on the active weighted path is an explicit error.
    Class weights are indexed with the original hard-coded cap of 56. Invalid
    targets are rejected instead of reproducing the original CE clamp bug.
    """
    ac, am, ids, noise_weight, alpha, tau = _validate(
        logits, target, pseudo_mask, anchor_conf, anchor_mask, class_weights,
        noise_class_ids, noise_weight, alpha, tau)
    n = target.numel()
    valid = target != -1
    valid_count = int(valid.sum().item())
    flags = {
        "weight_path": None,
        "anchor_conf_available": ac is not None,
        "anchor_conf_length": None if ac is None else ac.numel(),
        "anchor_conf_length_matches": None if ac is None else ac.numel() == n,
        "anchor_mask_available": am is not None,
        "anchor_mask_length": None if am is None else am.numel(),
        "anchor_mask_length_matches": None if am is None else am.numel() == n,
        "anchor_weight_status": "not_evaluated",
        "valid_anchor_count": None,
        "class_weight_applied": False,
        "noise_override_count": 0,
        "mean_raw_valid": None,
        "mean_normalization_applied": False,
        "valid_count": valid_count,
        "criterion": "unweighted_cross_entropy_mean_ignore_minus_1",
    }
    if ac is None and am is None:
        flags["weight_path"] = "fallback_missing_anchor_conf_and_mask"
    elif ac is None:
        flags["weight_path"] = "fallback_missing_anchor_conf"
    elif am is None:
        flags["weight_path"] = "fallback_missing_anchor_mask"
    elif ac.numel() != n:
        flags["weight_path"] = "fallback_anchor_conf_length_mismatch"
    else:
        flags["weight_path"] = "weighted"

    if flags["weight_path"] != "weighted":
        weights = valid.to(dtype=torch.float32)
        if valid_count:
            loss = F.cross_entropy(logits, target, ignore_index=-1)
        else:
            loss = torch.tensor(0.0, device=logits.device)
        return loss, weights, flags

    if am.numel() != n:
        raise ValueError("anchor_mask length differs from N on the weighted path")
    ac = ac.float()
    am = am.bool()
    valid_anchor = am & valid
    anchor_count = int(valid_anchor.sum().item())
    flags["valid_anchor_count"] = anchor_count
    aw = torch.ones_like(target, dtype=torch.float32)
    if not anchor_count:
        flags["anchor_weight_status"] = "no_valid_anchors"
    elif bool((ac[valid_anchor].max() > 1e-6).item()):
        # The original computes the formula only on valid anchors.
        anchor_weight = torch.clamp(1.0 + alpha * (ac - tau), 0.3, 3.0)
        aw = torch.where(valid_anchor, anchor_weight, aw)
        flags["anchor_weight_status"] = "applied"
    else:
        flags["anchor_weight_status"] = "all_zero_or_below_threshold"

    if class_weights is not None:
        # No gather is needed when there are no valid targets.  In particular,
        # an empty class-weight tensor is acceptable in that original branch.
        if valid_count:
            # The frozen code indexes target.clamp(0, 56), not a generic K cap.
            max_index = int(target[valid].clamp(0, 56).max().item())
            if max_index >= class_weights.numel():
                raise ValueError("class_weights is too short for the target IDs")
            safe_target = torch.where(valid, target, torch.zeros_like(target))
            indices = torch.clamp(safe_target, 0, 56)
            cw = torch.where(valid, class_weights[indices].to(aw.dtype),
                             torch.ones_like(aw))
            per_point_weight = aw * cw
        else:
            per_point_weight = aw * torch.ones_like(aw)
        flags["class_weight_applied"] = True
    else:
        per_point_weight = aw

    if ids.numel() and bool(pseudo_mask.any().item()):
        noisy_point = pseudo_mask & torch.isin(target, ids)
        flags["noise_override_count"] = int(noisy_point.sum().item())
        per_point_weight = torch.where(
            noisy_point, torch.full_like(per_point_weight, noise_weight),
            per_point_weight)

    if valid_count:
        mean_w = per_point_weight[valid].mean()
        flags["mean_raw_valid"] = float(mean_w.detach().item())
        if bool((mean_w > 1e-6).item()):
            per_point_weight = per_point_weight / mean_w
            flags["mean_normalization_applied"] = True
        log_probs = F.log_softmax(logits, dim=1)
        masked_target = torch.where(valid, target, torch.zeros_like(target))
        nll = -log_probs.gather(1, masked_target.unsqueeze(1)).squeeze(1)
        nll = nll * valid.float()
        nll = nll * per_point_weight
        loss = nll[valid].mean()
    else:
        loss = torch.tensor(0.0, device=logits.device)
    effective_weights = torch.where(valid, per_point_weight,
                                    torch.zeros_like(per_point_weight))
    return loss, effective_weights, flags


def summarize_delivery(logits, input_segment, final_target, pseudo_mask,
                       native_mask, anchor_conf=None, anchor_mask=None,
                       class_weights=None, noise_class_ids=(), noise_weight=0.4,
                       alpha=3, tau=0.6):
    """Return (JSON-safe source summary, differentiable original seg loss).

    Contributions use the number of *all* supervised batch points as the
    denominator, so available sources plus unknown_origin add up to batch CE.
    If the original anchor mask is missing or misaligned, support and anchor
    attribution are unavailable and all input>=12 points are unknown_origin.
    """
    loss, weights, flags = replay_original_weighting(
        logits, final_target, pseudo_mask, anchor_conf, anchor_mask,
        class_weights, noise_class_ids, noise_weight, alpha, tau)
    n, k = logits.shape
    _vector("input_segment", input_segment, n, logits.device, _INTEGER_DTYPES)
    _vector("native_mask", native_mask, n, logits.device,
            _INTEGER_DTYPES + (torch.bool,))
    # Comparisons against -1 or K must not wrap for an unsigned input tensor.
    input_segment = input_segment.to(dtype=torch.int64)
    if bool(((input_segment < -1) | (input_segment >= k)).any().item()):
        raise ValueError("input_segment IDs must be -1 or in [0, K)")
    if bool(((native_mask != 0) & (native_mask != 1)).any().item()):
        raise ValueError("native_mask must contain only 0 or 1")
    native = native_mask.bool()
    valid = final_target != -1
    base = (input_segment >= 0) & (input_segment <= 11)
    novel = input_segment >= 12
    original_anchor = _optional_flat("anchor_mask", anchor_mask, logits.device)
    anchor_available = original_anchor is not None and original_anchor.numel() == n
    masks = {
        "base_native": valid & base,
        "pseudo": valid & (input_segment == -1) & pseudo_mask,
    }
    if anchor_available:
        original_anchor = original_anchor.bool()
        masks["anchor"] = valid & novel & original_anchor
        masks["support"] = valid & novel & ~native & ~original_anchor
        masks["unknown_origin"] = torch.zeros_like(valid)
    else:
        masks["anchor"] = None
        masks["support"] = None
        masks["unknown_origin"] = valid & novel
    assigned = torch.zeros_like(valid)
    for mask in masks.values():
        if mask is not None:
            assigned = assigned | mask
    masks["other_supervised"] = valid & ~assigned

    def count(mask):
        return int(mask.sum().item())

    native_valid = native & (input_segment >= 0)
    changed = native_valid & (input_segment != final_target)
    diagnostics = {
        "native_valid_labels_changed": count(changed),
        "native_valid_labels_reassigned": count(changed & valid),
        "native_valid_labels_removed": count(changed & ~valid),
        "base_input_with_non_native_flag": count(base & ~native),
        "pseudo_flag_on_non_unknown_input": count(pseudo_mask & (input_segment != -1)),
        "pseudo_flag_still_ignored": count(pseudo_mask & ~valid),
        "anchor_flag_on_base_input": None,
        "anchor_flag_on_base_input_supervised": None,
        "anchor_flag_on_unknown_input": None,
        "anchor_flag_on_native_novel_input": None,
    }
    if anchor_available:
        diagnostics.update({
            "anchor_flag_on_base_input": count(original_anchor & base),
            "anchor_flag_on_base_input_supervised": count(original_anchor & base & valid),
            "anchor_flag_on_unknown_input": count(original_anchor & (input_segment == -1)),
            "anchor_flag_on_native_novel_input": count(original_anchor & native & novel),
        })

    valid_count = count(valid)
    with torch.no_grad():
        if valid_count:
            safe_target = torch.where(valid, final_target, torch.zeros_like(final_target))
            nll = -F.log_softmax(logits, dim=1).gather(
                1, safe_target.unsqueeze(1)).squeeze(1)
            nll = nll * valid.float()
            weighted_nll = nll * weights
        else:
            nll = logits.new_zeros((n,))
            weighted_nll = nll
        sources = {}
        counts = {"total_points": n, "valid_points": valid_count,
                  "ignored_unknown": n - valid_count}
        for name in ("base_native", "support", "anchor", "pseudo",
                     "other_supervised", "unknown_origin"):
            mask = masks[name]
            if mask is None:
                counts[name] = None
                sources[name] = {"available": False, "count": None,
                                 "weight_sum": None,
                                 "unweighted_CE_contribution": None,
                                 "weighted_CE_contribution": None}
                continue
            c = count(mask)
            counts[name] = c
            denominator = valid_count if valid_count else 1
            sources[name] = {
                "available": True, "count": c,
                "weight_sum": float(weights[mask].sum().item()),
                "unweighted_CE_contribution": float((nll[mask].sum() / denominator).item()),
                "weighted_CE_contribution": float((weighted_nll[mask].sum() / denominator).item()),
            }
    summary = {
        "counts": counts,
        "sources": sources,
        "diagnostics": diagnostics,
        "weight_flags": flags,
        "attribution_basis": "input_segment_and_supplied_raw_flags_not_identity_verified",
        "anchor_attribution": "available" if anchor_available else "unavailable",
    }
    return summary, loss
