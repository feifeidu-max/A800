"""Fixed dual-representation probability mixing and support-only selection.

Scores must already be produced out of physical room by fixed models. The
caller owns data provenance and query isolation, and casts to FP32 for argmax.
"""
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import numpy as np


_CORE_SHA256 = "c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44"
_CORE_REMOTE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
                    "work2_score_calibration_20261108/code_v1/operators.py")
_ALPHAS = (0.05, 0.1, 0.2, 0.4)
_BETAS = (0.0, 1.0, 0.5)
_TIE = 1e-12


def _load_core():
    override = os.environ.get("SCORE_CALIBRATION_CORE_PATH")
    adjacent = Path(__file__).resolve().parent.parent / "score_calibration" / "operators.py"
    path = Path(override) if override else (adjacent if adjacent.is_file() else _CORE_REMOTE)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _CORE_SHA256:
        raise RuntimeError("sealed score-calibration core SHA-256 mismatch: %s" % path)
    spec = importlib.util.spec_from_file_location("_sealed_score_calibration_operators", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load sealed score-calibration core: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _CORE_SHA256:
        raise RuntimeError("sealed score-calibration core changed while loading: %s" % path)
    return module


_core = _load_core()
training_weights = _core.training_weights
nll = _core.nll


def _inputs(p0, raw_scores, relu_scores, raw_temperature, relu_temperature):
    p = np.asarray(p0)
    if (p.ndim != 2 or p.shape[0] == 0 or p.shape[1] != 57
            or p.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or np.any(np.abs(p.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("p0 must be finite normalized FP32 or FP64 [N,57]")
    scores = []
    for name, value in (("raw", raw_scores), ("relu", relu_scores)):
        s = np.asarray(value)
        if s.shape != p.shape or s.dtype != np.dtype("float64") or not np.isfinite(s).all():
            raise ValueError("%s scores must be finite FP64 [N,57]" % name)
        scores.append(s)
    for name, value in (("raw", raw_temperature), ("relu", relu_temperature)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value) or value <= 0):
            raise ValueError("%s temperature must be finite and positive" % name)
    return p, scores[0], scores[1]


def _softmax(scores, temperature):
    with np.errstate(over="ignore", invalid="ignore"):
        centered = scores - scores.max(axis=1, keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("centered scores must be finite")
    with np.errstate(over="ignore"):
        exponent = np.exp(centered / float(temperature))
    return exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)


def mix_probability(p0, raw_scores, relu_scores, raw_temperature, relu_temperature, alpha, beta):
    """Mix fixed scores; (0, None) copies source bytes, endpoints use sealed newmix.

    Nonzero-alpha output is FP64. The caller must cast to FP32 before argmax.
    Both temperatures and both score arrays are validated even for source.
    """
    p, raw, relu = _inputs(p0, raw_scores, relu_scores, raw_temperature, relu_temperature)
    if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating))
            or not math.isfinite(alpha) or alpha < 0 or alpha > 1):
        raise ValueError("alpha must be finite and within [0,1]")
    if alpha == 0:
        if beta is not None:
            raise ValueError("beta must be None for alpha zero")
        return p.copy()
    if (isinstance(beta, (bool, np.bool_)) or not isinstance(beta, (int, float, np.integer, np.floating))
            or not math.isfinite(beta) or beta < 0 or beta > 1):
        raise ValueError("beta must be finite and within [0,1] for positive alpha")
    alpha, beta = float(alpha), float(beta)
    if beta == 0.0:
        return _core.newmix(p, raw, float(raw_temperature), alpha)
    if beta == 1.0:
        return _core.newmix(p, relu, float(relu_temperature), alpha)
    qraw = _softmax(raw, raw_temperature)
    qrelu = _softmax(relu, relu_temperature)
    mixed = (1.0 - alpha) * p.astype(np.float64, copy=False) + alpha * (
        (1.0 - beta) * qraw + beta * qrelu)
    mass = mixed.sum(axis=1, keepdims=True, dtype=np.float64)
    if not np.isfinite(mixed).all() or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("mixed probability must be finite and positive")
    return mixed / mass


def _winner(grid, baseline):
    minimum = min(row["nll"] for row in grid)
    if baseline - minimum <= _TIE:
        return grid[0]
    rank = {0.0: 0, 1.0: 1, 0.5: 2}
    return min((row for row in grid if row["nll"] <= minimum + _TIE),
               key=lambda row: (row["alpha"], rank.get(row["beta"], -1)))


def select_mixture(p0, raw_scores, relu_scores, labels, rooms, raw_temperature, relu_temperature):
    """Select 13 OOF mixtures and the nested 9 single-head controls by support NLL.

    Labels must be authorized support labels, with all 57 classes represented.
    No model, score, temperature, or query selection is fitted here.
    """
    p, raw, relu = _inputs(p0, raw_scores, relu_scores, raw_temperature, relu_temperature)
    weights = training_weights(labels, rooms)
    baseline = nll(p, labels, weights)
    grid = [{"alpha": 0.0, "beta": None, "nll": baseline}]
    for alpha in _ALPHAS:
        for beta in _BETAS:
            prob = mix_probability(p, raw, relu, raw_temperature, relu_temperature, alpha, beta)
            grid.append({"alpha": alpha, "beta": beta, "nll": nll(prob, labels, weights)})
    single_grid = [row.copy() for row in grid if row["beta"] != 0.5]
    mix_winner = _winner(grid, baseline)
    single_winner = _winner(single_grid, baseline)
    mix_tuple = (mix_winner["alpha"], mix_winner["beta"])
    single_tuple = (single_winner["alpha"], single_winner["beta"])
    return {
        "mix_tuple": mix_tuple, "single_tuple": single_tuple,
        "baseline_nll": baseline,
        "mix_nll": mix_winner["nll"], "single_nll": single_winner["nll"],
        "mix_improvement": baseline - mix_winner["nll"],
        "single_improvement": baseline - single_winner["nll"],
        "grid": grid, "single_grid": single_grid,
        "mix_oof_prob": mix_probability(p, raw, relu, raw_temperature, relu_temperature, *mix_tuple),
        "single_oof_prob": mix_probability(p, raw, relu, raw_temperature, relu_temperature, *single_tuple),
        "fit_count": 0, "temperature_fit_count": 0,
    }
