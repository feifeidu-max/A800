"""Support-only fixed feature preprocessing and weighted ridge operators."""
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import torch

VARIANTS = ("raw", "l2", "cl2")
LAMBDAS = (0.01, 0.1, 1.0)
_ALPHAS = (0.05, 0.1, 0.2, 0.4)
_TIE = 1e-12
_SHA256 = "c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44"
_REMOTE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
               "work2_score_calibration_20261108/code_v1/operators.py")


def _load_calibration():
    adjacent = Path(__file__).resolve().parent.parent / "score_calibration" / "operators.py"
    override = os.environ.get("SCORE_CALIBRATION_CORE_PATH")
    path = Path(override) if override else (adjacent if adjacent.is_file() else _REMOTE)
    path = path.resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise RuntimeError("sealed score-calibration core SHA-256 mismatch: %s" % path)
    spec = importlib.util.spec_from_file_location("_sealed_score_calibration_operators", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load sealed score-calibration core: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise RuntimeError("sealed score-calibration core changed while loading: %s" % path)
    return module


calibration = _load_calibration()
_ridge = calibration._core


def _variant(variant, raw=False):
    if variant not in (VARIANTS if raw else VARIANTS[1:]):
        raise ValueError("invalid feature variant")


def _mean(mean, variant):
    value = np.asarray(mean)
    shape = (256,) if variant == "cl2" else (0,)
    if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
        raise ValueError("mean must be finite FP64 with the variant's expected shape")
    return value


def _array(features):
    value = np.asarray(features)
    if value.ndim != 2 or value.shape[1] != 256 or value.dtype.kind != "f":
        raise ValueError("features must be floating [N,256]")
    return value.astype(np.float64, copy=False)


def query_valid(features, variant, mean):
    """Return validity per row; the caller implements source fallback."""
    _variant(variant, raw=True)
    x = _array(features)
    mu = _mean(mean, variant)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        norms = np.linalg.norm(x, axis=1)
        valid = np.isfinite(x).all(axis=1) & np.isfinite(norms) & (norms > 0)
        if variant == "l2":
            valid &= norms > 1e-12
        elif variant == "cl2":
            centered = x - mu
            norms = np.linalg.norm(centered, axis=1)
            valid &= np.isfinite(centered).all(axis=1) & np.isfinite(norms) & (norms > 1e-12)
    return valid


def _support(features, labels, rooms, variant):
    _variant(variant)
    x = _array(features)
    if len(x) == 0 or not query_valid(x, "raw", np.empty(0, dtype=np.float64)).all():
        raise ValueError("support features must be nonempty, finite and nonzero")
    y = _ridge._labels(labels, len(x))
    r = _ridge._rooms(rooms, len(x))
    return x, y, r


def _transform(x, variant, mean):
    if not query_valid(x, variant, mean).all():
        raise ValueError("feature transformation has invalid or near-zero norm")
    z = x - mean if variant == "cl2" else x
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def _system(x, y, rooms, variant, target):
    weights = calibration.training_weights(y, rooms)
    mean = np.sum(x * weights[:, None], axis=0, dtype=np.float64) if variant == "cl2" else np.empty(0, dtype=np.float64)
    z = _transform(x, variant, mean)
    tensor = torch.as_tensor(z, dtype=torch.float64, device=target)
    # The sealed implementation recalculates the same weights from these kept rows.
    gram, rhs, trace, _ = _ridge._systems(tensor, y, rooms, np.ones(len(y), dtype=bool))
    return gram, rhs, trace, mean


def fit_oof(features, labels, rooms, variant, device="cpu", on_solve=None, check=None):
    """Fit three ridge systems per physical-room fold, keeping held rows isolated."""
    x, y, r = _support(features, labels, rooms, variant)
    if on_solve is not None and not callable(on_solve):
        raise ValueError("on_solve must be callable or None")
    if check is not None and not callable(check):
        raise ValueError("check must be callable or None")
    for cls in range(57):
        if len(np.unique(r[y == cls])) < 2:
            raise ValueError("every class must span at least two physical rooms")
    target = _ridge._device(device)
    folds = np.unique(r)
    fold_rooms = folds.astype(str)
    if len(np.unique(fold_rooms)) != len(folds):
        raise ValueError("room IDs must remain distinct as Unicode")
    scores = {value: np.empty((len(x), 57), dtype=np.float64) for value in LAMBDAS}
    means = np.empty((len(folds), 256 if variant == "cl2" else 0), dtype=np.float64)
    counts = np.empty(len(folds), dtype=np.int64)
    penalties = np.empty((len(folds), 3), dtype=np.float64)
    residuals = np.empty((len(folds), 3), dtype=np.float64)
    fit_count = 0
    with torch.no_grad():
        for i, room in enumerate(folds):
            if check is not None:
                check()
            keep = r != room
            gram, rhs, trace, mean = _system(x[keep], y[keep], r[keep], variant, target)
            held = _transform(x[~keep], variant, mean)
            held_tensor = torch.as_tensor(held, dtype=torch.float64, device=target)
            means[i] = mean
            counts[i] = int(keep.sum())
            for j, value in enumerate(LAMBDAS):
                if check is not None:
                    check()
                b, penalty, residual = _ridge._solve(gram, rhs, trace, value)
                fit_count += 1
                penalties[i, j], residuals[i, j] = penalty, residual
                if on_solve is not None:
                    on_solve({"variant": variant, "room": str(fold_rooms[i]), "lambda_rel": value,
                              "actual_lambda": penalty, "relative_residual": residual,
                              "train_count": int(counts[i])})
                scores[value][~keep] = (held_tensor @ b).cpu().numpy()
    if any(not np.isfinite(s).all() for s in scores.values()):
        raise ValueError("OOF scores must be finite")
    return {"scores_by_lambda": scores, "fold_rooms": fold_rooms, "fold_mean": means,
            "fold_train_count": counts, "fold_actual_lambda": penalties,
            "fold_residual": residuals, "fit_count": fit_count}


def fit_final(features, labels, rooms, variant, lambda_rel, device="cpu"):
    """Fit one full-support model; the caller counts this solve."""
    x, y, r = _support(features, labels, rooms, variant)
    target = _ridge._device(device)
    with torch.no_grad():
        gram, rhs, trace, mean = _system(x, y, r, variant, target)
        b, penalty, residual = _ridge._solve(gram, rhs, trace, lambda_rel)
    return {"B": b.cpu().numpy(), "mean": mean, "actual_lambda": penalty,
            "relative_residual": residual}


def predict_scores(features, state, device="cpu", batch_size=1024):
    """Score only valid rows with fixed FP64 parameters and chunked GEMM."""
    x = _array(features)
    if not isinstance(state, dict):
        raise ValueError("state must be a dict")
    variant = state.get("variant")
    _variant(variant)
    mean = _mean(state.get("mean"), variant)
    b = np.asarray(state.get("B"))
    if b.shape != (256, 57) or b.dtype != np.float64 or not np.isfinite(b).all():
        raise ValueError("B must be finite FP64 [256,57]")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    target = _ridge._device(device)
    result = np.empty((len(x), 57), dtype=np.float64)
    with torch.no_grad():
        coefficients = torch.as_tensor(b, dtype=torch.float64, device=target)
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            z = _transform(x[start:stop], variant, mean)
            result[start:stop] = (torch.as_tensor(z, dtype=torch.float64, device=target) @ coefficients).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("scores must be finite")
    return result


def select_global(per_variant):
    """Combine three sealed 13-candidate calibration grids without fitting."""
    if not isinstance(per_variant, dict) or set(per_variant) != set(VARIANTS):
        raise ValueError("per_variant must contain raw, l2 and cl2")
    grid = []
    baseline = None
    expected = {(lam, alpha) for lam in LAMBDAS for alpha in _ALPHAS}
    for variant in VARIANTS:
        item = per_variant[variant]
        if not isinstance(item, dict) or not isinstance(item.get("grid"), list) or len(item["grid"]) != 13:
            raise ValueError("each variant must contain 13 grid candidates")
        seen = set()
        source = []
        for row in item["grid"]:
            if not isinstance(row, dict):
                raise ValueError("invalid candidate")
            lam, temp, alpha, loss = (row.get(k) for k in ("lambda_rel", "temperature", "alpha", "nll"))
            if isinstance(loss, (bool, np.bool_)) or not isinstance(loss, (int, float, np.integer, np.floating)) or not math.isfinite(loss):
                raise ValueError("candidate NLL must be finite")
            if alpha == 0 and lam is None and temp is None:
                source.append(float(loss))
            else:
                if (lam not in LAMBDAS or alpha not in _ALPHAS or isinstance(temp, (bool, np.bool_))
                        or not isinstance(temp, (int, float, np.integer, np.floating))
                        or not math.isfinite(temp) or temp <= 0 or (lam, alpha) in seen):
                    raise ValueError("invalid or repeated positive candidate")
                seen.add((lam, alpha))
                grid.append({"variant": variant, "lambda_rel": float(lam), "temperature": float(temp),
                             "alpha": float(alpha), "nll": float(loss)})
        if len(source) != 1 or seen != expected:
            raise ValueError("grid must contain one source and every fixed positive candidate")
        if baseline is None:
            baseline = source[0]
        item_baseline = item.get("baseline_nll")
        if (isinstance(item_baseline, (bool, np.bool_))
                or not isinstance(item_baseline, (int, float, np.integer, np.floating))
                or not math.isfinite(item_baseline)
                or abs(source[0] - baseline) > 1e-12 or abs(float(item_baseline) - baseline) > 1e-12):
            raise ValueError("variant source NLLs must agree")
    source_row = {"variant": None, "lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": baseline}
    grid.insert(0, source_row)
    minimum = min(row["nll"] for row in grid)
    if baseline - minimum <= _TIE:
        winner = source_row
    else:
        order = {variant: i for i, variant in enumerate(VARIANTS)}
        winner = min((row for row in grid[1:] if row["nll"] <= minimum + _TIE),
                     key=lambda row: (row["alpha"], -row["lambda_rel"], order[row["variant"]]))
    return {"winner": winner.copy(), "grid": grid, "baseline_nll": baseline,
            "selected_nll": winner["nll"], "improvement": baseline - winner["nll"]}
