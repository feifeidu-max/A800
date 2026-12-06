"""Raw-256 ridge and support-only calibration for a caller-supplied class axis.

Groups identify true physical scenes and are used for class-group-point
weights. Optional explicit point folds are not physically independent. The
caller owns data access and masks invalid query points before scoring.
"""
import math
from contextlib import contextmanager

import numpy as np
import torch

_DIM = 256
_LAMBDAS = (0.01, 0.1, 1.0)
_ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)


def _classes(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("num_classes must be a positive integer")
    return int(value)


def _labels(labels, n, classes):
    y = np.asarray(labels)
    if y.shape != (n,) or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= classes):
        raise ValueError("labels must be integer [N] within the class axis")
    return y.astype(np.int64, copy=False)


def _groups(groups, n):
    g = np.asarray(groups)
    if g.shape != (n,) or g.dtype.kind not in "USiu" or (g.dtype.kind in "US" and np.any(g == "")):
        raise ValueError("groups must be nonempty string or integer [N]")
    return g


def _features(features):
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != _DIM or x.dtype.kind != "f":
        raise ValueError("features must be nonempty floating [N,256]")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) <= 0):
        raise ValueError("features must be finite and nonzero")
    return x


def _scores(scores, classes=None):
    s = np.asarray(scores)
    if (s.ndim != 2 or not s.shape[0] or not s.shape[1] or s.dtype.kind != "f"
            or (classes is not None and s.shape[1] != classes) or not np.isfinite(s).all()):
        raise ValueError("scores must be finite nonempty floating [N,C]")
    return s.astype(np.float64, copy=False)


def _probabilities(p0, shape):
    p = np.asarray(p0)
    if (p.shape != shape or p.dtype.kind != "f" or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or np.any(np.abs(p.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("source probabilities must be finite, normalized and in [0,1]")
    return p


def training_weights(labels, groups, num_classes):
    """Give every class, then physical scene, then point equal weight."""
    classes = _classes(num_classes)
    y0 = np.asarray(labels)
    if y0.ndim != 1 or not len(y0):
        raise ValueError("labels must be nonempty [N]")
    y, g = _labels(y0, len(y0), classes), _groups(groups, len(y0))
    w = np.zeros(len(y), dtype=np.float64)
    for cls in range(classes):
        rows = np.flatnonzero(y == cls)
        if not len(rows):
            raise ValueError("every class must have training support")
        _, inverse, counts = np.unique(g[rows], return_inverse=True, return_counts=True)
        w[rows] = 1.0 / (classes * len(counts) * counts[inverse])
    if abs(float(w.sum(dtype=np.float64)) - 1.0) > 1e-12:
        raise ValueError("training weights must sum to one")
    return w


@contextmanager
def _cpu_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with torch.no_grad():
            yield
    finally:
        torch.set_num_threads(previous)


def _system(x, labels, groups, classes):
    w = torch.as_tensor(training_weights(labels, groups, classes), dtype=torch.float64)
    targets = torch.nn.functional.one_hot(torch.as_tensor(labels, dtype=torch.long), num_classes=classes).to(torch.float64)
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (targets * w[:, None])
    trace = float(torch.trace(gram).item())
    if not math.isfinite(trace) or trace <= 0 or not bool(torch.isfinite(rhs).all()):
        raise ValueError("weighted ridge system must have finite positive trace")
    return gram, rhs, trace


def _solve(gram, rhs, trace, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or value not in _LAMBDAS:
        raise ValueError("lambda_rel must be 0.01, 0.1 or 1.0")
    penalty = float(value) * trace / _DIM
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("ridge penalty must be finite and positive")
    system = gram + penalty * torch.eye(_DIM, dtype=torch.float64)
    solution = torch.linalg.solve(system, rhs)
    residual = float((torch.linalg.vector_norm(system @ solution - rhs) /
                      torch.clamp(torch.linalg.vector_norm(rhs), min=1e-30)).item())
    if not bool(torch.isfinite(solution).all()) or not math.isfinite(residual) or residual > 1e-8:
        raise ValueError("ridge solution or relative residual is invalid")
    return solution, penalty, residual


def fit_oof(features, labels, groups, num_classes, check=None, on_solve=None, fold_ids=None):
    """Fit by physical-group LOO or explicit authorized support-point folds.

    Explicit folds are point splits and do not imply physical independence.
    Class weights always use the real physical groups in each training fold.
    """
    classes = _classes(num_classes)
    x = _features(features)
    y, g = _labels(labels, len(x), classes), _groups(groups, len(x))
    if fold_ids is None:
        for cls in range(classes):
            if len(np.unique(g[y == cls])) < 2:
                raise ValueError("every class must span at least two groups")
        split = g
        strategy = "physical_group_loo"
    else:
        split = np.asarray(fold_ids)
        if split.shape != (len(x),) or split.dtype.kind not in "iu" or not np.array_equal(np.unique(split), [0, 1]):
            raise ValueError("fold_ids must be integer [N] containing both 0 and 1")
        strategy = "authorized_support_point_split"
        for fold in (0, 1):
            training_weights(y[split != fold], g[split != fold], classes)
    if (check is not None and not callable(check)) or (on_solve is not None and not callable(on_solve)):
        raise ValueError("check and on_solve must be callable or None")
    scores = {v: np.empty((len(x), classes), dtype=np.float64) for v in _LAMBDAS}
    folds, count = [], 0
    with _cpu_threads():
        tensor = torch.as_tensor(x, dtype=torch.float64)
        for group in np.unique(split):
            if check is not None:
                check()
            keep = split != group
            held = np.flatnonzero(~keep)
            indices = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long)
            gram, rhs, trace = _system(tensor.index_select(0, indices), y[keep], g[keep], classes)
            fold = {"fold_id": group.item(), "traincount": int(keep.sum()), "heldcount": len(held),
                    "actual_lambda": {}, "residual": {}}
            for value in _LAMBDAS:
                if check is not None:
                    check()
                b, penalty, residual = _solve(gram, rhs, trace, value)
                for start in range(0, len(held), 1024):
                    idx = held[start:start + 1024]
                    scores[value][idx] = (tensor.index_select(0, torch.as_tensor(idx, dtype=torch.long)) @ b).numpy()
                fold["actual_lambda"][value], fold["residual"][value] = penalty, residual
                count += 1
                if on_solve is not None:
                    on_solve({"fold_id": group.item(), "fold_strategy": strategy, "lambda_rel": value, "actual_lambda": penalty,
                              "residual": residual, "traincount": int(keep.sum()), "heldcount": len(held)})
            folds.append(fold)
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("OOF scores must be finite")
    return {"scores_by_lambda": scores, "fold_groups": [f["fold_id"] for f in folds],
            "fold_strategy": strategy, "fold_count": len(folds), "folds": folds, "fit_count": count}


def fit_final(features, labels, groups, num_classes, lambda_rel):
    """Fit raw support once on CPU and return NumPy coefficients."""
    classes = _classes(num_classes)
    x = _features(features)
    y, g = _labels(labels, len(x), classes), _groups(groups, len(x))
    with _cpu_threads():
        gram, rhs, trace = _system(torch.as_tensor(x, dtype=torch.float64), y, g, classes)
        b, penalty, residual = _solve(gram, rhs, trace, lambda_rel)
    return {"B": b.numpy(), "lambda_abs": penalty, "residual": residual}


def predict_scores(validfeat, B, device="cpu", batch_size=1024):
    """Score valid raw query rows in FP64 on CPU or CUDA, returning NumPy."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("device must be CPU or CUDA")
    x = torch.as_tensor(validfeat)
    if x.ndim != 2 or x.shape[1] != _DIM or not x.is_floating_point():
        raise ValueError("validfeat must be floating [N,256]")
    b = torch.as_tensor(B, dtype=torch.float64, device=target)
    if b.ndim != 2 or b.shape[0] != _DIM or b.shape[1] == 0 or not bool(torch.isfinite(b).all()):
        raise ValueError("B must be finite [256,C]")
    result = np.empty((len(x), b.shape[1]), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            part = x[start:start + batch_size].to(device=target, dtype=torch.float64)
            if not bool(torch.isfinite(part).all()) or bool((torch.linalg.vector_norm(part, dim=1) <= 0).any()):
                raise ValueError("validfeat must be finite and nonzero; mask invalid queries separately")
            result[start:start + batch_size] = (part @ b).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("predicted scores must be finite")
    return result


def _labels_weights(labels, weights, n, classes):
    y = _labels(labels, n, classes)
    w = np.asarray(weights)
    if (w.shape != (n,) or w.dtype.kind != "f" or not np.isfinite(w).all()
            or np.any(w < 0) or abs(float(w.sum(dtype=np.float64)) - 1.0) > 1e-12):
        raise ValueError("weights must be finite nonnegative [N] and sum to one")
    return y, w.astype(np.float64, copy=False)


def _objective_derivative(centered, labels, weights, inverse):
    scaled = centered * inverse
    if not np.isfinite(scaled).all():
        raise ValueError("temperature-scaled scores must be finite")
    exponent = np.exp(scaled)
    normalizer = exponent.sum(axis=1, dtype=np.float64)
    true = centered[np.arange(len(centered)), labels]
    loss = np.sum(weights * (np.log(normalizer) - inverse * true), dtype=np.float64)
    expected = (exponent * centered).sum(axis=1, dtype=np.float64) / normalizer
    derivative = np.sum(weights * (expected - true), dtype=np.float64)
    if not math.isfinite(loss) or not math.isfinite(derivative):
        raise ValueError("temperature objective and derivative must be finite")
    return float(loss), float(derivative)


def fit_temperature(scores, labels, weights):
    """Fit inverse temperature on [1e-4,1e4], using 80 bisections."""
    s = _scores(scores)
    y, w = _labels_weights(labels, weights, len(s), s.shape[1])
    centered = s - s.max(axis=1, keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("centered scores must be finite")
    before, _ = _objective_derivative(centered, y, w, 1.0)
    _, lower = _objective_derivative(centered, y, w, 1e-4)
    _, upper = _objective_derivative(centered, y, w, 1e4)
    lo, hi = 1e-4, 1e4
    if lower >= 0:
        inverse, boundary, iterations = lo, "lower", 0
    elif upper <= 0:
        inverse, boundary, iterations = hi, "upper", 0
    else:
        for _ in range(80):
            midpoint = lo + (hi - lo) / 2.0
            _, derivative = _objective_derivative(centered, y, w, midpoint)
            if derivative > 0:
                hi = midpoint
            else:
                lo = midpoint
        inverse, boundary, iterations = lo + (hi - lo) / 2.0, "interior", 80
    after, final = _objective_derivative(centered, y, w, inverse)
    return {"temperature": 1.0 / inverse, "inverse_temperature": inverse,
            "nll_before_T1": before, "nll_after": after, "derivative_lower": lower,
            "derivative_upper": upper, "derivative_final": final,
            "bracket": {"initial": [1e-4, 1e4], "final": [lo, hi]},
            "boundary": boundary, "iterations": iterations}


def mix(p0, scores, T, alpha):
    """Mix source probabilities with positive-temperature softmax scores."""
    s = _scores(scores)
    p = _probabilities(p0, s.shape)
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and within [0,1]")
    if alpha == 0:
        return p.copy()
    if isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, float, np.integer, np.floating)) or not math.isfinite(T) or T <= 0:
        raise ValueError("temperature must be finite and positive")
    centered = s - s.max(axis=1, keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("centered scores must be finite")
    exponent = np.exp(centered / float(T))
    distribution = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
    mixed = (1.0 - alpha) * p.astype(np.float64, copy=False) + alpha * distribution
    mass = mixed.sum(axis=1, keepdims=True, dtype=np.float64)
    if not np.isfinite(mixed).all() or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("mixed probability must be finite and have positive mass")
    return mixed / mass


def _nll(prob, labels, weights):
    p = _probabilities(prob, (len(labels), prob.shape[1])).astype(np.float64, copy=False)
    selected = p[np.arange(len(p)), labels]
    if np.any(selected <= 0):
        raise ValueError("support target probability must be positive")
    return float(np.sum(-np.log(selected) * weights, dtype=np.float64))


def select_support(p0, scores_by_lambda, labels, groups, num_classes):
    """Fit three temperatures and select the 13 fixed support-only candidates."""
    classes = _classes(num_classes)
    if not isinstance(scores_by_lambda, dict) or set(scores_by_lambda) != set(_LAMBDAS):
        raise ValueError("scores_by_lambda must contain 0.01, 0.1 and 1.0")
    arrays = {v: _scores(scores_by_lambda[v], classes) for v in _LAMBDAS}
    shape = arrays[_LAMBDAS[0]].shape
    if any(s.shape != shape for s in arrays.values()):
        raise ValueError("OOF score shapes must agree")
    p = _probabilities(p0, shape)
    y, w = _labels_weights(labels, training_weights(labels, groups, classes), shape[0], classes)
    baseline = _nll(p, y, w)
    grid = [{"lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": baseline}]
    temperatures = {}
    for value in _LAMBDAS:
        summary = fit_temperature(arrays[value], y, w)
        temperatures[value] = summary
        for alpha in _ALPHAS[1:]:
            prob = mix(p, arrays[value], summary["temperature"], alpha)
            grid.append({"lambda_rel": value, "temperature": summary["temperature"],
                         "alpha": alpha, "nll": _nll(prob, y, w)})
    minimum = min(row["nll"] for row in grid)
    tied = [row for row in grid if row["nll"] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (row["alpha"], -(row["lambda_rel"] or 0.0)))
    if baseline - winner["nll"] <= 1e-12:
        winner = grid[0]
    chosen = p.copy() if winner["lambda_rel"] is None else mix(p, arrays[winner["lambda_rel"]], winner["temperature"], winner["alpha"])
    return {"lambda_rel": winner["lambda_rel"], "temperature": winner["temperature"],
            "alpha": winner["alpha"], "baseline_nll": baseline, "selected_nll": winner["nll"],
            "improvement": baseline - winner["nll"], "grid": grid, "temp_by_lambda": temperatures,
            "temperature_fit_count": 3, "oof_prob": chosen}
