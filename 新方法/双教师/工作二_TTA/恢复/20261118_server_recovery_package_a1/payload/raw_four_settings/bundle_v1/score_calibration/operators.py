"""Continuous positive-temperature calibration of sealed ridge OOF scores.

The caller owns data access, OOF identity, query isolation and persistence.
Only authorized support scores and labels are calibrated here. The sealed
random-discriminant module is reused without modifying or refitting it.
"""
import hashlib
import importlib.util
import math
import os
import time
from pathlib import Path

import numpy as np


_CORE_SHA256 = "6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336"
_CORE_REMOTE = Path(
    "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
    "work2_random_discriminant_20261108/code_v1/operators.py"
)
_LAMBDAS = (0.01, 0.1, 1.0)
_ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)
_CLASSES = 57
_LOWER = 1e-4
_UPPER = 1e4
_ITERATIONS = 80


def _load_core():
    override = os.environ.get("RANDOM_DISCRIMINANT_CORE_PATH")
    adjacent = Path(__file__).resolve().parent.parent / "random_discriminant" / "operators.py"
    path = Path(override) if override else (adjacent if adjacent.is_file() else _CORE_REMOTE)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _CORE_SHA256:
        raise RuntimeError("sealed random-discriminant core SHA-256 mismatch: %s" % path)
    spec = importlib.util.spec_from_file_location("_sealed_random_discriminant_operators", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load sealed random-discriminant core: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _CORE_SHA256:
        raise RuntimeError("sealed random-discriminant core changed while loading: %s" % path)
    return module


_core = _load_core()
make_projection = _core.make_projection
projection_sha256 = _core.projection_sha256
prepare_support = _core.prepare_support
fit = _core.fit
predict_scores = _core.predict_scores
training_weights = _core.training_weights
nll = _core.nll


def _scores(scores):
    value = np.asarray(scores)
    if (value.ndim != 2 or value.shape[0] == 0 or value.shape[1] != _CLASSES
            or value.dtype.kind != "f" or not np.isfinite(value).all()):
        raise ValueError("scores must be finite nonempty floating [N,57]")
    return value.astype(np.float64, copy=False)


def _labels_weights(labels, weights, n):
    labels, weights = np.asarray(labels), np.asarray(weights)
    if (labels.shape != (n,) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= _CLASSES)):
        raise ValueError("labels must be integer [N] in [0,57)")
    if (weights.shape != (n,) or weights.dtype.kind != "f" or not np.isfinite(weights).all()
            or np.any(weights < 0) or abs(float(weights.sum(dtype=np.float64)) - 1.0) > 1e-12):
        raise ValueError("weights must be finite nonnegative [N] and sum to one")
    return labels.astype(np.int64, copy=False), weights.astype(np.float64, copy=False)


def _objective_derivative(centered, labels, weights, inverse_temperature):
    scaled = centered * inverse_temperature
    if not np.isfinite(scaled).all():
        raise ValueError("temperature-scaled scores must be finite")
    exponent = np.exp(scaled)
    normalizer = exponent.sum(axis=1, dtype=np.float64)
    true_scores = centered[np.arange(len(centered)), labels]
    loss = np.sum(weights * (np.log(normalizer) - inverse_temperature * true_scores), dtype=np.float64)
    expected = (exponent * centered).sum(axis=1, dtype=np.float64) / normalizer
    derivative = np.sum(weights * (expected - true_scores), dtype=np.float64)
    if not math.isfinite(loss) or not math.isfinite(derivative):
        raise ValueError("temperature objective and derivative must be finite")
    return float(loss), float(derivative)


def fit_temperature(scores, labels, weights):
    """Fit convex inverse temperature on [1e-4,1e4] with 80 bisections.

    Returns objective values before T=1 and after fitting, endpoint/final
    derivatives, the initial and final inverse-temperature brackets and whether
    the solution is an endpoint. No model or feature is fitted here.
    """
    s = _scores(scores)
    labels, weights = _labels_weights(labels, weights, len(s))
    centered = s - s.max(axis=1, keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("centered scores must be finite")
    before, _ = _objective_derivative(centered, labels, weights, 1.0)
    _, derivative_lower = _objective_derivative(centered, labels, weights, _LOWER)
    _, derivative_upper = _objective_derivative(centered, labels, weights, _UPPER)
    lo, hi = _LOWER, _UPPER
    if derivative_lower >= 0.0:
        inverse, boundary, iterations = lo, "lower", 0
    elif derivative_upper <= 0.0:
        inverse, boundary, iterations = hi, "upper", 0
    else:
        for _ in range(_ITERATIONS):
            midpoint = lo + (hi - lo) / 2.0
            _, derivative = _objective_derivative(centered, labels, weights, midpoint)
            if derivative > 0.0:
                hi = midpoint
            else:
                lo = midpoint
        inverse, boundary, iterations = lo + (hi - lo) / 2.0, "interior", _ITERATIONS
    after, derivative_final = _objective_derivative(centered, labels, weights, inverse)
    return {
        "temperature": 1.0 / inverse,
        "inverse_temperature": inverse,
        "nll_before_T1": before,
        "nll_after": after,
        "derivative_lower": derivative_lower,
        "derivative_upper": derivative_upper,
        "derivative_final": derivative_final,
        "bracket": {"initial": [_LOWER, _UPPER], "final": [lo, hi]},
        "boundary": boundary,
        "iterations": iterations,
    }


def newmix(p0, scores, temperature, alpha):
    """Mix p0 with positive-temperature softmax; alpha zero copies p0 exactly."""
    p = np.asarray(p0)
    s = _scores(scores)
    if (p.shape != s.shape or p.dtype.kind != "f" or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or np.any(np.abs(p.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("p0 must be finite normalized floating [N,57]")
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0):
        raise ValueError("alpha must be finite and within [0,1]")
    if alpha == 0.0:
        return p.copy()
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0.0):
        raise ValueError("temperature must be finite and positive")
    centered = s - s.max(axis=1, keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("centered scores must be finite")
    scaled = centered / float(temperature)
    exponent = np.exp(scaled)
    distribution = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
    mixed = (1.0 - alpha) * p.astype(np.float64, copy=False) + alpha * distribution
    mass = mixed.sum(axis=1, keepdims=True, dtype=np.float64)
    if not np.isfinite(mixed).all() or not np.isfinite(mass).all() or np.any(mass <= 0.0):
        raise ValueError("mixed probability must be finite and positive")
    return mixed / mass


def calibrate_select(p0, scores_by_lambda, labels, rooms, on_temperature=None):
    """Fit three OOF temperatures and select 13 unique NLL candidates.

    The full OOF support labels are authorized selection targets. Each score
    array must already be computed by whole-physical-room-out ridge training.
    No ridge fit, scene labels, or model forward occurs here.
    """
    if on_temperature is not None and not callable(on_temperature):
        raise ValueError("on_temperature must be callable or None")
    if not isinstance(scores_by_lambda, dict) or set(scores_by_lambda) != set(_LAMBDAS):
        raise ValueError("scores_by_lambda must contain 0.01, 0.1 and 1.0")
    arrays = {value: _scores(scores_by_lambda[value]) for value in _LAMBDAS}
    if any(array.shape != arrays[_LAMBDAS[0]].shape for array in arrays.values()):
        raise ValueError("OOF score shapes must agree")
    labels, weights = _labels_weights(labels, training_weights(labels, rooms), len(arrays[_LAMBDAS[0]]))
    baseline = nll(p0, labels, weights)
    grid = [{"lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": baseline}]
    temp_by_lambda = {}
    timings = []
    temperature_fit_count = 0
    for lambda_rel in _LAMBDAS:
        started = time.perf_counter()
        summary = fit_temperature(arrays[lambda_rel], labels, weights)
        event = {"lambda_rel": lambda_rel, "temperature": summary["temperature"],
                 "inverse_temperature": summary["inverse_temperature"],
                 "seconds": time.perf_counter() - started, "boundary": summary["boundary"],
                 "iterations": summary["iterations"]}
        temperature_fit_count += 1
        timings.append(event)
        if on_temperature is not None:
            on_temperature(dict(event))
        temp_by_lambda[lambda_rel] = summary
        for alpha in _ALPHAS[1:]:
            mixed = newmix(p0, arrays[lambda_rel], summary["temperature"], alpha)
            grid.append({"lambda_rel": lambda_rel, "temperature": summary["temperature"],
                         "alpha": alpha, "nll": nll(mixed, labels, weights)})
    minimum = min(row["nll"] for row in grid)
    tied = [row for row in grid if row["nll"] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (row["alpha"], -(row["lambda_rel"] or 0.0)))
    if baseline - winner["nll"] <= 1e-12:
        winner = grid[0]
    chosen = (np.asarray(p0).copy() if winner["lambda_rel"] is None else
              newmix(p0, arrays[winner["lambda_rel"]], winner["temperature"], winner["alpha"]))
    return {"lambda_rel": winner["lambda_rel"], "temperature": winner["temperature"],
            "alpha": winner["alpha"], "baseline_nll": baseline, "selected_nll": winner["nll"],
            "improvement": baseline - winner["nll"], "grid": grid,
            "grid_declared": {"lambda_rel": list(_LAMBDAS), "alpha": list(_ALPHAS)},
            "temp_by_lambda": temp_by_lambda, "oof_prob": chosen,
            "temperature_fit_count": temperature_fit_count, "timings": timings}
