"""Fixed source-scene soft-frequency weights and sealed norm-core proxy.

All source probabilities, class weights and point weights are detached CPU
float64 values. Per-visit fragment weights describe an expectation of fragment
entropies, not entropy of the final aggregated probabilities. The caller owns
source inference, forward/backward, scene RNG and optimizer lifetime.
"""
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import numpy as np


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
    """Create fresh Adam using the fixed norm core and allowed scene rates."""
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


def _summary(values):
    quantiles = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "min": float(quantiles[0]),
        "max": float(quantiles[-1]),
        "mean": float(np.mean(values, dtype=np.float64)),
        "quantiles": {name: float(value) for name, value in zip(
            ("0", "0.25", "0.5", "0.75", "1"), quantiles)},
    }


def build_weights(q):
    """Return fixed CPU float64 pi, class_weight and point_weight arrays.

    q is a complete nonempty [N,57] NumPy floating probability array. Rows
    must sum to one within the source aggregator's 1e-5 tolerance. No input
    renormalization or mutation is performed, and q is never part of a gradient.
    """
    if not isinstance(q, np.ndarray) or q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != 57:
        raise ValueError("q must be a nonempty NumPy array of shape [N,57]")
    if not np.issubdtype(q.dtype, np.floating):
        raise ValueError("q must have a floating dtype")
    source = np.asarray(q, dtype=np.float64)
    if not np.isfinite(source).all() or np.any(source < 0.0) or np.any(source > 1.0):
        raise ValueError("q probabilities must be finite and within [0,1]")
    if np.any(np.abs(source.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5):
        raise ValueError("q probability rows must sum to one within 1e-5")
    pi = source.mean(axis=0, dtype=np.float64)
    class_weight = np.minimum(2.0, np.sqrt((pi.max() + 1e-6) / (pi + 1e-6)))
    raw = source @ class_weight
    raw_mean = float(raw.mean(dtype=np.float64))
    if not np.isfinite(raw).all() or not math.isfinite(raw_mean) or raw_mean <= 0.0:
        raise ValueError("invalid source point weights")
    point_weight = raw / raw_mean
    if not np.isfinite(point_weight).all() or np.any(point_weight <= 0.0):
        raise ValueError("normalized point weights must be finite and positive")
    return {
        "pi": pi,
        "class_weight": class_weight,
        "point_weight": point_weight,
        "diagnostics": {
            "pi": _summary(pi),
            "class_weight": _summary(class_weight),
            "point_weight": _summary(point_weight),
            "raw_point_weight_mean": raw_mean,
        },
    }


def fragment_weights(indices, counts, point_weight):
    """Return float64 s[index]/(N*counts[index]) for each scene fragment.

    indices is a list of nonempty int64 vectors. Every raw point must be
    visited and counts must exactly equal the actual number of visits, including
    duplicates. The complete list is checked to sum to one.
    """
    if (not isinstance(point_weight, np.ndarray) or point_weight.ndim != 1
            or point_weight.dtype != np.float64 or point_weight.size == 0
            or not np.isfinite(point_weight).all() or np.any(point_weight <= 0.0)):
        raise ValueError("point_weight must be a finite positive float64 [N] array")
    n = point_weight.size
    if (not isinstance(counts, np.ndarray) or counts.dtype != np.int64
            or counts.shape != (n,) or np.any(counts <= 0)):
        raise ValueError("counts must be a positive int64 [N] array")
    if not isinstance(indices, list) or not indices:
        raise ValueError("indices must be a nonempty list of int64 arrays")
    actual = np.zeros(n, dtype=np.int64)
    result = []
    for index in indices:
        if (not isinstance(index, np.ndarray) or index.ndim != 1 or index.dtype != np.int64
                or index.size == 0 or np.any(index < 0) or np.any(index >= n)):
            raise ValueError("each fragment must contain valid int64 point indices")
        actual += np.bincount(index, minlength=n)
        result.append(point_weight[index] / (float(n) * counts[index]))
    if not np.array_equal(actual, counts):
        raise ValueError("counts do not match the actual fragment visits")
    total = math.fsum(float(w.sum(dtype=np.float64)) for w in result)
    if not math.isfinite(total) or abs(total - 1.0) > 1e-12:
        raise ValueError("scene visit weights must sum to one")
    return result
