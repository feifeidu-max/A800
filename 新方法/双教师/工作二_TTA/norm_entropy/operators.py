"""Episodic, source-stat normalization affine entropy operators.

The weighted loss is the expectation of per-visit fragment entropies, not the
entropy of final aggregated probabilities. The caller owns fragment weights,
the full-scene sum-to-one check, forward/backward, RNG, and optimizer lifetime.
Call snapshot_model before configure and restore_model in a finally block.
"""
import copy
import hashlib
import math
import struct
from collections import OrderedDict

import torch
from torch import nn


def _modules(model):
    return list(model.named_modules(remove_duplicate=False))


def _members(modules, attribute):
    result = OrderedDict()
    for prefix, module in modules:
        for name, value in getattr(module, attribute).items():
            if value is not None:
                result[(prefix + "." if prefix else "") + name] = value
    return result


def _clone_cpu(value):
    if not torch.is_tensor(value):
        raise TypeError("model state must contain tensors")
    return value.detach().to(device="cpu").clone()


def _signature(tensor):
    return (tuple(tensor.shape), tensor.dtype, tensor.layout, tensor.device)


def _clones(values):
    return OrderedDict((name, _clone_cpu(value)) for name, value in values.items())


def _signatures(values):
    return {name: _signature(value) for name, value in values.items()}


def _check_members(label, current, saved, signatures):
    if list(current) != list(saved):
        raise RuntimeError("%s keys changed since snapshot" % label)
    for name, value in current.items():
        if not torch.is_tensor(value) or _signature(value) != signatures[name]:
            raise RuntimeError("%s tensor metadata changed: %s" % (label, name))


def snapshot_model(model):
    """Capture all state tensors on CPU and the original module/grad flags.

    Includes non-persistent buffers and pre-existing gradients. The snapshot is
    tied to this model; the caller separately manages RNG and any optimizers.
    """
    modules = _modules(model)
    parameters = _members(modules, "_parameters")
    buffers = _members(modules, "_buffers")
    state = model.state_dict()
    state_cpu = _clones(state)
    if hasattr(state, "_metadata"):
        state_cpu._metadata = copy.deepcopy(state._metadata)
    return {
        "model_id": id(model),
        "state": state_cpu,
        "state_signatures": _signatures(state),
        "parameters": _clones(parameters),
        "parameter_signatures": _signatures(parameters),
        "buffers": _clones(buffers),
        "buffer_signatures": _signatures(buffers),
        "train_flags": OrderedDict((name, module.training) for name, module in modules),
        "requires_grad": OrderedDict((name, p.requires_grad) for name, p in parameters.items()),
        "grads": OrderedDict((name, None if p.grad is None else _clone_cpu(p.grad))
                             for name, p in parameters.items()),
    }


def restore_model(model, snapshot):
    """Strictly restore the captured model state, flags and original gradients."""
    if id(model) != snapshot["model_id"]:
        raise RuntimeError("snapshot belongs to a different model")
    modules = _modules(model)
    if [name for name, _ in modules] != list(snapshot["train_flags"]):
        raise RuntimeError("module keys changed since snapshot")
    parameters = _members(modules, "_parameters")
    buffers = _members(modules, "_buffers")
    state = model.state_dict()
    _check_members("state_dict", state, snapshot["state"], snapshot["state_signatures"])
    _check_members("parameters", parameters, snapshot["parameters"], snapshot["parameter_signatures"])
    _check_members("buffers", buffers, snapshot["buffers"], snapshot["buffer_signatures"])
    with torch.no_grad():
        model.load_state_dict(snapshot["state"], strict=True)
        for name, parameter in parameters.items():
            parameter.copy_(snapshot["parameters"][name])
        for name, buffer in buffers.items():
            buffer.copy_(snapshot["buffers"][name])
        for name, parameter in parameters.items():
            parameter.requires_grad_(snapshot["requires_grad"][name])
            grad = snapshot["grads"][name]
            parameter.grad = None if grad is None else grad.to(device=parameter.device).clone()
        for name, module in modules:
            module.training = snapshot["train_flags"][name]


def norm_module_counts(model):
    """Report actual BN1d/LN module counts without imposing a model-size gate."""
    modules = list(model.modules())
    return {"BatchNorm1d": sum(isinstance(m, nn.BatchNorm1d) for m in modules),
            "LayerNorm": sum(isinstance(m, nn.LayerNorm) for m in modules)}


def _norm_ids(modules):
    return {id(value) for _, module in modules
            if isinstance(module, (nn.BatchNorm1d, nn.LayerNorm))
            for name, value in module._parameters.items()
            if name in ("weight", "bias") and value is not None}


def configure(model):
    """Set eval and return (names, params) for BN1d/LN affine parameters only.

    Existing grads are cleared for the new scene and restored by restore_model.
    Shared parameters aliased by a non-normalization owner are rejected.
    """
    modules = _modules(model)
    candidates = _norm_ids(modules)
    for prefix, module in modules:
        if isinstance(module, nn.BatchNorm1d):
            if (not module.track_running_stats or
                    module.running_mean is None or module.running_var is None):
                raise ValueError("BatchNorm1d must have source running statistics: %s" % prefix)
        for local_name, parameter in module._parameters.items():
            if parameter is None or id(parameter) not in candidates:
                continue
            name = (prefix + "." if prefix else "") + local_name
            allowed = (isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)) and
                       local_name in ("weight", "bias"))
            if not allowed:
                raise ValueError("normalization parameter has forbidden owner: %s" % name)
    if not candidates:
        raise ValueError("no BN1d/LayerNorm affine parameters")
    names, params = [], []
    for name, parameter in model.named_parameters():
        if id(parameter) in candidates:
            names.append(name)
            params.append(parameter)
    if {id(p) for p in params} != candidates:
        raise RuntimeError("normalization parameters are not registered on the model")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in candidates)
        parameter.grad = None
    return names, params


def entropy_weighted(logits, weights):
    """Sum per-visit entropies times weights for one fragment, without epsilon.

    logits is [N,C]; weights is finite nonnegative float32/64 [N] on the
    same device, summing to at most one up to floating-point rounding. The
    caller must ensure weights sum to one over the entire scene. This objective
    is not the entropy of the final aggregated per-point probabilities.
    """
    if (not torch.is_tensor(logits) or logits.ndim != 2 or logits.shape[0] == 0
            or logits.shape[1] == 0 or not logits.is_floating_point()):
        raise ValueError("logits must be a nonempty floating [N,C] tensor")
    if (not torch.is_tensor(weights) or weights.ndim != 1
            or weights.shape[0] != logits.shape[0]
            or weights.dtype not in (torch.float32, torch.float64)
            or weights.device != logits.device):
        raise ValueError("weights must be float32/64 [N] on the logits device")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must be finite")
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("weights must be finite and nonnegative")
    total = float(weights.sum(dtype=torch.float64).item())
    if total > 1.0 + 4.0 * torch.finfo(weights.dtype).eps:
        raise ValueError("fragment weight sum exceeds one")
    logp = torch.log_softmax(logits, dim=-1)
    result = (weights * -(logp.exp() * logp).sum(dim=-1)).sum()
    if not bool(torch.isfinite(result)):
        raise ValueError("weighted entropy is not finite")
    return result


def make_optimizer(params, lr):
    """Create a fresh fixed-configuration Adam for one scene and one branch."""
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise ValueError("lr must be 0 or 0.001")
    if not math.isfinite(lr) or lr not in (0.0, 0.001):
        raise ValueError("lr must be 0 or 0.001")
    params = list(params)
    if (not params or any(not isinstance(p, nn.Parameter) or not p.requires_grad for p in params)
            or len({id(p) for p in params}) != len(params)):
        raise ValueError("optimizer requires distinct trainable parameters")
    return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)


def _fingerprint(values):
    digest = hashlib.sha256()

    def feed(data):
        digest.update(struct.pack("!Q", len(data)))
        digest.update(data)

    for name, value in values.items():
        feed(name.encode("utf-8"))
        if torch.is_tensor(value):
            if value.layout != torch.strided:
                raise TypeError("fingerprint requires strided tensors: %s" % name)
            feed(repr((_signature(value), tuple(value.stride()))).encode("utf-8"))
            raw = value.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
            feed(raw.numpy().tobytes())
        else:
            feed(repr(value).encode("utf-8"))
    return digest.hexdigest()


def state_fingerprint(model):
    """Return SHA-256 digests of state, flags, grads and non-norm parameters.

    Tensor digests include dtype, shape, layout, device, stride and value bytes.
    Comparing non_norm_parameters before/after a step detects forbidden updates;
    comparing parameters checks all parameter bytes for the lr=0 branch.
    """
    modules = _modules(model)
    parameters = _members(modules, "_parameters")
    buffers = _members(modules, "_buffers")
    norm_ids = _norm_ids(modules)
    return {
        "state_dict": _fingerprint(model.state_dict()),
        "parameters": _fingerprint(parameters),
        "non_norm_parameters": _fingerprint(OrderedDict(
            (name, p) for name, p in parameters.items() if id(p) not in norm_ids)),
        "buffers": _fingerprint(buffers),
        "train_flags": _fingerprint(OrderedDict((name, m.training) for name, m in modules)),
        "requires_grad": _fingerprint(OrderedDict((name, p.requires_grad) for name, p in parameters.items())),
        "grads": _fingerprint(OrderedDict((name, p.grad) for name, p in parameters.items())),
    }
