"""Training-domain base-class holdout metrics, independent of dataset construction.

The caller is responsible for supplying an exclusively training-domain holdout
loader. Its ``segment`` values must be base class IDs or -1, and its model must
return point-aligned ``seg_logits``. No paths or labels are loaded by this module.
"""

import copy
import math
import random
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack
from numbers import Integral

import numpy as np
import torch
import torch.nn.functional as F


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("%s must be an integer" % name)
    return int(value)


def _move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        items = [_move_to_device(item, device) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def _model_device(model):
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    return buffer.device if buffer is not None else torch.device("cpu")


def _snapshot_state(model):
    state = model.state_dict()
    snapshot = OrderedDict()
    for name, value in state.items():
        snapshot[name] = (value.detach().to(device="cpu", copy=True)
                          if isinstance(value, torch.Tensor) else copy.deepcopy(value))
    if hasattr(state, "_metadata"):
        snapshot._metadata = copy.deepcopy(state._metadata)
    return snapshot


def _same_tensor_state(current, previous):
    if (not isinstance(current, torch.Tensor) or current.dtype != previous.dtype or
            current.shape != previous.shape or current.layout != previous.layout):
        return False
    if current.layout != torch.strided or current.is_quantized:
        return False
    try:
        current_bytes = current.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
        previous_bytes = previous.reshape(-1).contiguous().view(torch.uint8)
        return torch.equal(current_bytes, previous_bytes)
    except (RuntimeError, TypeError):
        return False


def _restore_state_if_changed(model, snapshot):
    state = model.state_dict()
    changed = state.keys() != snapshot.keys()
    if not changed:
        for name, previous in snapshot.items():
            if not isinstance(previous, torch.Tensor) or not _same_tensor_state(state[name], previous):
                changed = True
                break
    if changed:
        model.load_state_dict(snapshot, strict=True)


def _restore_training_flags(flags):
    for module, training in flags:
        module.training = training


def evaluate_training_holdout(model, loader, num_classes, num_base_classes, seed):
    """Evaluate a caller-supplied training holdout without changing training state.

    ``confusion`` has ``num_base_classes`` ground-truth rows and ``num_classes``
    prediction columns, including novel predictions. ``per_class_iou`` follows
    base ID order; a zero-union class is None and excluded from ``base_miou``.
    Loss is unweighted cross entropy over all logits and valid base points.

    All module training flags, persistent model state, global Python/NumPy/CPU
    RNGs, initialized CUDA RNGs, and the loader's explicit generator are restored
    even on failure. Model state is temporarily copied to CPU, so this requires
    host memory proportional to the model state. The loader's provenance and its
    batch size, ordering, and worker configuration are the caller's responsibility.
    """
    num_classes = _integer(num_classes, "num_classes")
    num_base_classes = _integer(num_base_classes, "num_base_classes")
    seed = _integer(seed, "seed")
    if num_classes < 1 or not 1 <= num_base_classes <= num_classes:
        raise ValueError("expected 1 <= num_base_classes <= num_classes")

    with ExitStack() as restore:
        restore.callback(random.setstate, random.getstate())
        restore.callback(np.random.set_state, np.random.get_state())
        restore.callback(torch.set_rng_state, torch.get_rng_state())
        cuda_initialized = torch.cuda.is_initialized()
        if cuda_initialized:
            restore.callback(torch.cuda.set_rng_state_all, torch.cuda.get_rng_state_all())

        generator = getattr(loader, "generator", None)
        if isinstance(generator, torch.Generator):
            restore.callback(generator.set_state, generator.get_state())

        flags = [(module, module.training) for module in model.modules()]
        restore.callback(_restore_training_flags, flags)
        state = _snapshot_state(model)
        restore.callback(_restore_state_if_changed, model, state)

        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch_seed = seed % (2 ** 64)
        torch.random.default_generator.manual_seed(torch_seed)
        if cuda_initialized:
            torch.cuda.manual_seed_all(torch_seed)
        if isinstance(generator, torch.Generator):
            generator.manual_seed(torch_seed)

        device = _model_device(model)
        confusion = torch.zeros((num_base_classes, num_classes), dtype=torch.int64)
        valid_points = 0
        batches = 0
        ce_sum = 0.0
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batches += 1
                if not isinstance(batch, Mapping) or "segment" not in batch:
                    raise ValueError("each batch must contain a segment tensor")
                batch = _move_to_device(batch, device)
                segment = batch["segment"]
                if not isinstance(segment, torch.Tensor) or segment.dtype not in _INTEGER_DTYPES:
                    raise ValueError("segment must be an integer tensor")
                target = segment.reshape(-1).long().clone()
                if bool(((target < -1) | (target >= num_base_classes)).any().item()):
                    raise ValueError("segment contains a novel or invalid ground-truth ID")
                valid = target >= 0
                count = int(valid.sum().item())
                if count == 0:
                    continue

                output = model(batch)
                if not isinstance(output, dict) or "seg_logits" not in output:
                    raise ValueError("model must return a dict containing seg_logits")
                logits = output["seg_logits"]
                if (not isinstance(logits, torch.Tensor) or logits.ndim != 2 or
                        logits.shape != (target.numel(), num_classes) or
                        not logits.is_floating_point() or logits.device != target.device):
                    raise ValueError("seg_logits must be floating point [N, num_classes] on the model device")
                selected = logits[valid]
                if not bool(torch.isfinite(selected).all().item()):
                    raise ValueError("valid-point logits must be finite")
                loss_logits = (selected.float() if selected.dtype in (torch.float16, torch.bfloat16)
                               else selected)
                ce_sum += float(F.cross_entropy(loss_logits, target[valid], reduction="sum").item())
                if not math.isfinite(ce_sum):
                    raise ValueError("cross entropy is not finite")
                prediction = selected.argmax(dim=1)
                indices = target[valid] * num_classes + prediction
                counts = torch.bincount(indices, minlength=num_base_classes * num_classes)
                confusion += counts.reshape(num_base_classes, num_classes).cpu()
                valid_points += count

        if valid_points == 0:
            raise ValueError("training holdout contains no valid base-class points")
        correct = confusion[:, :num_base_classes].diagonal()
        union = confusion.sum(dim=1) + confusion[:, :num_base_classes].sum(dim=0) - correct
        ious = [float(correct[i].item() / union[i].item()) if union[i].item() else None
                for i in range(num_base_classes)]
        present_ious = [iou for iou in ious if iou is not None]
        return {
            "base_miou": sum(present_ious) / len(present_ious),
            "base_accuracy": int(correct.sum().item()) / valid_points,
            "base_ce": ce_sum / valid_points,
            "valid_points": valid_points,
            "batches": batches,
            "confusion": confusion.tolist(),
            "confusion_layout": "rows=base_ground_truth, columns=all_predictions",
            "per_class_iou": ious,
            "metric_scope": "training_domain_base_classes_only",
        }
