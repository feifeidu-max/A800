"""FP64 scene probability statistics and FP32-softmax VJP replay.

The two objectives apply the fixed smoothed entropy to per-point probabilities
formed independently for each view. The VJP surrogate value is not the scene
objective; at the statistics-pass parameters its gradient matches that objective
when all visits are replayed with the same model state and random inputs.
"""
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import torch


_EPSILON = 1e-12
_CLASSES = 57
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
    """Create fresh Adam for one branch with a fixed allowed learning rate."""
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


def view_statistics(probability_sum):
    """Normalize nonnegative FP64 U[N,57] along classes to obtain P and S.

    The caller accumulates every visit's FP32 softmax, converted to FP64, into U
    by raw point index. Each point requires finite U and positive total mass.
    Neither input nor output is attached to the autograd graph.
    """
    u = probability_sum
    if (not isinstance(u, np.ndarray) or u.dtype != np.float64 or u.ndim != 2
            or u.shape[0] == 0 or u.shape[1] != _CLASSES):
        raise ValueError("probability_sum must be nonempty float64 [N,57]")
    if not np.isfinite(u).all() or np.any(u < 0.0):
        raise ValueError("probability_sum must be finite and nonnegative")
    mass = u.sum(axis=1, dtype=np.float64)
    if not np.isfinite(mass).all() or np.any(mass <= 0.0):
        raise ValueError("each point must have finite positive probability mass")
    return {"prob": u / mass[:, None], "mass": mass}


def _validate_stats(stats):
    if not isinstance(stats, dict) or "prob" not in stats or "mass" not in stats:
        raise ValueError("view stats must have prob and mass")
    prob, mass = stats["prob"], stats["mass"]
    if (not isinstance(prob, np.ndarray) or prob.dtype != np.float64 or prob.ndim != 2
            or prob.shape[0] == 0 or prob.shape[1] != _CLASSES
            or not np.isfinite(prob).all() or np.any(prob < 0.0) or np.any(prob > 1.0)):
        raise ValueError("view prob must be finite nonnegative float64 [N,57]")
    if (not isinstance(mass, np.ndarray) or mass.dtype != np.float64
            or mass.shape != (prob.shape[0],) or not np.isfinite(mass).all()
            or np.any(mass <= 0.0)):
        raise ValueError("view mass must be finite positive float64 [N]")
    if np.any(np.abs(prob.sum(axis=1, dtype=np.float64) - 1.0) > 1e-12):
        raise ValueError("view probability rows must sum to one")
    return prob, mass


def _h(x):
    return -x * np.log(x + _EPSILON)


def _dh(x):
    return -np.log(x + _EPSILON) - x / (x + _EPSILON)


def objective_coefficients(stats0, stats1, kind="mean"):
    """Return smoothed full-scene loss and fixed FP64 b for each of two views.

    kind is 'mean' or 'marginal'. b=(dL/dP-<dL/dP,P>)/S; indexing b for
    every raw point visit gives the coefficients for exact first-order replay.
    """
    if kind not in ("mean", "marginal"):
        raise ValueError("kind must be 'mean' or 'marginal'")
    p0, s0 = _validate_stats(stats0)
    p1, s1 = _validate_stats(stats1)
    if p0.shape != p1.shape:
        raise ValueError("view probability shapes must match")
    n = p0.shape[0]
    if kind == "mean":
        loss = float((_h(p0).sum(dtype=np.float64) + _h(p1).sum(dtype=np.float64)) / (2.0 * n))
        g0, g1 = _dh(p0) / (2.0 * n), _dh(p1) / (2.0 * n)
    else:
        marginal = (p0 + p1) / 2.0
        loss = float(_h(marginal).sum(dtype=np.float64) / n)
        g0 = g1 = _dh(marginal) / (2.0 * n)
    coefficients = [(g - (g * p).sum(axis=1, dtype=np.float64)[:, None]) / mass[:, None]
                    for g, p, mass in ((g0, p0, s0), (g1, p1, s1))]
    if not math.isfinite(loss) or any(not np.isfinite(b).all() for b in coefficients):
        raise ValueError("objective or replay coefficients are nonfinite")
    return {
        "loss": loss,
        "coefficients": coefficients,
        "diagnostics": {
            "kind": kind,
            "epsilon": _EPSILON,
            "point_count": n,
            "probability_mass_min": [float(s0.min()), float(s1.min())],
            "probability_mass_max": [float(s0.max()), float(s1.max())],
            "zero_probability_entries": [int(np.count_nonzero(p0 == 0.0)),
                                         int(np.count_nonzero(p1 == 0.0))],
            "coefficient_min": [float(b.min()) for b in coefficients],
            "coefficient_max": [float(b.max()) for b in coefficients],
        },
    }


def vjp_loss(logits, raw_index, coeff):
    """Return a fragment surrogate using FP32 softmax and detached FP64 b.

    coeff is the full-scene NumPy float64 [N,57] array from the statistics pass.
    raw_index is an int64 NumPy array or torch.long vector on any device.
    Only this fragment's coefficients are transferred to the logits device.
    """
    if (not torch.is_tensor(logits) or logits.dtype != torch.float32 or logits.ndim != 2
            or logits.shape[0] == 0 or logits.shape[1] != _CLASSES):
        raise ValueError("logits must be nonempty torch.float32 [n,57]")
    if (not isinstance(coeff, np.ndarray) or coeff.dtype != np.float64 or coeff.ndim != 2
            or coeff.shape[0] == 0 or coeff.shape[1] != _CLASSES):
        raise ValueError("coeff must be NumPy float64 [N,57]")
    if torch.is_tensor(raw_index):
        if raw_index.dtype != torch.int64 or raw_index.ndim != 1:
            raise ValueError("raw_index must be a 1D int64 vector")
        index = raw_index.detach().to(device="cpu").numpy()
    elif isinstance(raw_index, np.ndarray) and raw_index.dtype == np.int64 and raw_index.ndim == 1:
        index = raw_index
    else:
        raise ValueError("raw_index must be a 1D int64 vector")
    if index.shape != (logits.shape[0],) or np.any(index < 0) or np.any(index >= coeff.shape[0]):
        raise ValueError("raw_index does not match fragment or scene")
    selected = coeff[index]
    if not np.isfinite(selected).all() or not bool(torch.isfinite(logits).all()):
        raise ValueError("fragment logits and coefficients must be finite")
    fixed = torch.as_tensor(selected, dtype=torch.float64, device=logits.device).detach()
    return (torch.softmax(logits, dim=-1).to(torch.float64) * fixed).sum()
