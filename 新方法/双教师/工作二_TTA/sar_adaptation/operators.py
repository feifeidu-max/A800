"""Reliable visit-entropy and one SAM perturbation for episodic adaptation.

The caller owns scene masks, their global masses, RNG replay, both backward
passes, optimizer lifetime and finally restoration. The fixed mask and mass
are not differentiable; do not use an individual fragment's selected mass.
"""
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import torch


_NORM_CORE_SHA256 = "6a8261a193566118764a84a1bfa2c17ba909595051c234157c0e6c7a0cb4f404"
_NORM_CORE_REMOTE = Path(
    "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
    "work2_norm_entropy_20261107/code_v1/operators.py"
)


def _load_norm_core():
    override = os.environ.get("NORM_ENTROPY_CORE_PATH")
    adjacent = Path(__file__).resolve().parent.parent / "norm_entropy" / "operators.py"
    path = Path(override) if override else (adjacent if adjacent.is_file() else _NORM_CORE_REMOTE)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _NORM_CORE_SHA256:
        raise RuntimeError("sealed normalization core SHA-256 mismatch: %s" % path)
    spec = importlib.util.spec_from_file_location("_sealed_norm_entropy_operators", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load sealed normalization core: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _NORM_CORE_SHA256:
        raise RuntimeError("sealed normalization core changed while loading: %s" % path)
    return module


_norm_core = _load_norm_core()
snapshot_model = _norm_core.snapshot_model
restore_model = _norm_core.restore_model
configure = _norm_core.configure
norm_module_counts = _norm_core.norm_module_counts
entropy_weighted = _norm_core.entropy_weighted
state_fingerprint = _norm_core.state_fingerprint


def make_optimizer(params, lr):
    """Create the fixed Adam baseline with lr 0, 0.0005, or 0.001."""
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise ValueError("lr must be 0, 0.0005, or 0.001")
    if not math.isfinite(lr) or lr not in (0.0, 0.0005, 0.001):
        raise ValueError("lr must be 0, 0.0005, or 0.001")
    if lr != 0.0005:
        return _norm_core.make_optimizer(params, lr)
    optimizer = _norm_core.make_optimizer(params, 0.001)
    optimizer.defaults["lr"] = lr
    for group in optimizer.param_groups:
        group["lr"] = lr
    return optimizer


def _parameters(params):
    params = list(params)
    if (not params or any(not isinstance(p, torch.nn.Parameter) or not p.requires_grad for p in params)
            or len({id(p) for p in params}) != len(params)):
        raise ValueError("expected distinct trainable parameters")
    return params


def make_sgd(params):
    """Create a fresh fixed-configuration SGD for one scene and branch."""
    return torch.optim.SGD(_parameters(params), lr=0.001, momentum=0.9,
                           dampening=0.0, weight_decay=0.0, nesterov=False)


def entropy_values(logits):
    """Return stable FP32 per-visit entropies, without epsilon or masking."""
    if (not torch.is_tensor(logits) or logits.dtype != torch.float32 or logits.ndim != 2
            or logits.shape[0] == 0 or logits.shape[1] == 0):
        raise ValueError("logits must be a nonempty torch.float32 [n,c] tensor")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must be finite")
    logp = torch.log_softmax(logits, dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    if not bool(torch.isfinite(entropy).all()):
        raise ValueError("entropy must be finite")
    return entropy


def _numpy_fragment(value, dtype, label):
    if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype != dtype:
        raise ValueError("%s must be a one-dimensional %s array" % (label, np.dtype(dtype)))
    return value


def selected_mass(weights, masks):
    """Sum masked visit weights across all fragments using CPU float64.

    weights is a list of nonnegative float64 arrays; masks is a same-length
    list of corresponding boolean arrays. Empty selection returns 0.0 and the
    caller must skip the branch instead of requesting a zero-mass loss.
    """
    if (not isinstance(weights, list) or not isinstance(masks, list)
            or not weights or len(weights) != len(masks)):
        raise ValueError("weights and masks must be equally sized nonempty lists")
    totals = []
    for weight, mask in zip(weights, masks):
        _numpy_fragment(weight, np.dtype(np.float64), "weight")
        _numpy_fragment(mask, np.dtype(np.bool_), "mask")
        if (weight.shape != mask.shape or weight.size == 0
                or not np.isfinite(weight).all() or np.any(weight < 0.0)):
            raise ValueError("fragment weights and masks must align and weights be finite nonnegative")
        totals.append(float(weight[mask].sum(dtype=np.float64)))
    total = math.fsum(totals)
    if not math.isfinite(total):
        raise ValueError("selected weight mass must be finite")
    return total


def masked_entropy(logits, weights, mask, mass):
    """Return this fragment's globally normalized reliable entropy contribution.

    weights is NumPy float64 or torch float32/float64 [n]; mask is boolean [n].
    Both are detached and moved to the logits device. The fixed mass is the
    positive selected weight summed over the complete scene, not this fragment.
    """
    if (isinstance(mass, (bool, np.bool_)) or not isinstance(mass, (int, float, np.floating))
            or not math.isfinite(mass) or mass <= 0.0):
        raise ValueError("scene selected mass must be finite and positive")
    entropy = entropy_values(logits)
    if isinstance(weights, np.ndarray):
        _numpy_fragment(weights, np.dtype(np.float64), "weights")
        weight = torch.as_tensor(weights, dtype=torch.float64, device=logits.device)
    elif torch.is_tensor(weights) and weights.dtype in (torch.float32, torch.float64) and weights.ndim == 1:
        weight = weights.detach().to(device=logits.device)
    else:
        raise ValueError("weights must be NumPy float64 or torch float32/64 [n]")
    if isinstance(mask, np.ndarray):
        _numpy_fragment(mask, np.dtype(np.bool_), "mask")
        selected = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    elif torch.is_tensor(mask) and mask.dtype == torch.bool and mask.ndim == 1:
        selected = mask.detach().to(device=logits.device)
    else:
        raise ValueError("mask must be NumPy or torch bool [n]")
    if weight.shape != entropy.shape or selected.shape != entropy.shape:
        raise ValueError("logits, weights, and mask must have the same visit axis")
    weight = weight.detach()
    if not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()):
        raise ValueError("weights must be finite and nonnegative")
    loss = (entropy * weight * selected).sum() / float(mass)
    if not bool(torch.isfinite(loss)):
        raise ValueError("masked entropy must be finite")
    return loss


def _restore(params, saved):
    if not isinstance(saved, list) or len(saved) != len(params):
        raise ValueError("saved parameter count does not match")
    for parameter, value in zip(params, saved):
        if (not torch.is_tensor(value) or value.device.type != "cpu"
                or value.shape != parameter.shape or value.dtype != parameter.dtype
                or value.layout != parameter.layout):
            raise ValueError("saved parameter metadata does not match")
    with torch.no_grad():
        for parameter, value in zip(params, saved):
            parameter.copy_(value)


def restore_perturb(params, saved):
    """Copy saved CPU parameter values back in place without changing .grad."""
    _restore(_parameters(params), saved)


def perturb(params, grads=None, rho=0.05):
    """Apply fixed SAM perturbation after a complete first gradient pass.

    Return {'saved': list of CPU parameter clones, 'diagnostics': {'grad_norm',
    'actual_perturb', 'skipped'}}. None gradients contribute zero. Nonfinite
    values raise; an exactly zero finite norm is a no-write skip. The caller
    must restore_perturb in finally, before stepping using the second gradient.
    """
    params = _parameters(params)
    if isinstance(rho, bool) or not isinstance(rho, (int, float)) or rho != 0.05:
        raise ValueError("SAM rho must be 0.05")
    grads = [p.grad for p in params] if grads is None else list(grads)
    if len(grads) != len(params):
        raise ValueError("gradient count does not match parameters")
    sums = []
    for parameter, grad in zip(params, grads):
        if not bool(torch.isfinite(parameter).all()):
            raise ValueError("parameters must be finite")
        if grad is None:
            continue
        if (not torch.is_tensor(grad) or grad.shape != parameter.shape or grad.device != parameter.device
                or grad.layout != torch.strided or not grad.is_floating_point()):
            raise ValueError("gradient metadata does not match parameter")
        if not bool(torch.isfinite(grad).all()):
            raise ValueError("gradients must be finite")
        sums.append(float(grad.detach().to(dtype=torch.float64).square().sum().item()))
    norm = math.sqrt(math.fsum(sums))
    if not math.isfinite(norm):
        raise ValueError("gradient norm must be finite")
    saved = [p.detach().to(device="cpu").clone() for p in params]
    if norm == 0.0:
        return {"saved": saved, "diagnostics": {"grad_norm": 0.0, "actual_perturb": 0.0, "skipped": True}}
    try:
        with torch.no_grad():
            for parameter, grad in zip(params, grads):
                if grad is not None:
                    parameter.add_(grad.detach(), alpha=rho / (norm + 1e-12))
            changes = [(p.detach().to(device="cpu", dtype=torch.float64) - value.to(dtype=torch.float64))
                       for p, value in zip(params, saved)]
            if any(not bool(torch.isfinite(p).all()) for p in params):
                raise ValueError("SAM perturbation produced nonfinite parameters")
            actual = math.sqrt(math.fsum(float(change.square().sum().item()) for change in changes))
            if not math.isfinite(actual):
                raise ValueError("SAM perturbation must be finite")
    except BaseException:
        _restore(params, saved)
        raise
    return {"saved": saved, "diagnostics": {"grad_norm": norm, "actual_perturb": actual, "skipped": False}}
