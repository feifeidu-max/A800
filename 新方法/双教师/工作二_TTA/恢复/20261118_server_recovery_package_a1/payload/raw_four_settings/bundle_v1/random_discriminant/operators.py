"""Frozen-source random-feature weighted ridge and physical-room OOF selection.

Support labels are authorized training labels. The caller controls label/data
access, physical-room IDs, model inference and deployment; these operators use
no model or query labels when fitting or producing scores. Features are raw:
no normalization, centering, or intercept is applied.
"""
import hashlib
import math
import time

import numpy as np
import torch


_CLASSES = 57
_DIM = 256
_WIDTH = 512
_VARIANTS = ("linear", "random_linear", "random_relu")
_LAMBDAS = (0.01, 0.1, 1.0)
_TEMPERATURES = (0.25, 1.0, 4.0)
_ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)


def _features(features, label):
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != _DIM or x.dtype.kind != "f":
        raise ValueError("%s must be nonempty floating [N,256]" % label)
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) <= 0.0):
        raise ValueError("%s features must be finite and nonzero" % label)
    return x


def _labels(labels, length):
    y = np.asarray(labels)
    if (y.ndim != 1 or y.shape != (length,) or y.dtype.kind not in "iu"
            or np.any(y < 0) or np.any(y >= _CLASSES)):
        raise ValueError("labels must be integer [N] in [0,57)")
    return y.astype(np.int64, copy=False)


def _rooms(rooms, length):
    r = np.asarray(rooms)
    if r.ndim != 1 or r.shape != (length,) or r.dtype.kind not in "USiu":
        raise ValueError("physical rooms must be a 1D string or integer array")
    if r.dtype.kind in "US" and np.any(r == ""):
        raise ValueError("physical room ID must be nonempty")
    return r


def _projection(matrix):
    if (not isinstance(matrix, np.ndarray) or matrix.dtype != np.float64
            or matrix.shape != (_DIM, _WIDTH) or not np.isfinite(matrix).all()):
        raise ValueError("projection must be finite float64 [256,512]")
    return matrix


def make_projection(seed=42):
    """Return the fixed seed-42 NumPy default_rng standard-normal matrix."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != 42:
        raise ValueError("projection seed must be 42")
    return np.random.default_rng(seed).standard_normal((_DIM, _WIDTH), dtype=np.float64)


def projection_sha256(matrix):
    """Hash the projection's exact C-contiguous float64 value bytes."""
    return hashlib.sha256(np.ascontiguousarray(_projection(matrix)).tobytes()).hexdigest()


def prepare_support(features, labels, rooms, W):
    """Prepare raw support and one shared random-projection matrix.

    Labels are authorized support training labels. At least two physical rooms
    per class are required so each observed room can be held out safely.
    """
    raw = _features(features, "support")
    labels = _labels(labels, len(raw))
    rooms = _rooms(rooms, len(raw))
    W = _projection(W)
    if projection_sha256(W) != projection_sha256(make_projection()):
        raise ValueError("projection must be the fixed seed-42 matrix")
    for cls in range(_CLASSES):
        if len(np.unique(rooms[labels == cls])) < 2:
            raise ValueError("every support class must span at least two physical rooms")
    return {"raw": raw.copy(), "labels": labels.copy(), "rooms": rooms.copy(),
            "W": W.copy(), "W_sha256": projection_sha256(W)}


def training_weights(labels, rooms):
    """Return float64 weights 1/(57*R_c*n_cr), recomputed on input rows."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must be nonempty [N]")
    labels = _labels(labels, len(labels))
    rooms = _rooms(rooms, len(labels))
    result = np.zeros(len(labels), dtype=np.float64)
    for cls in range(_CLASSES):
        rows = np.flatnonzero(labels == cls)
        if not len(rows):
            raise ValueError("every class must have training support")
        _, inverse, counts = np.unique(rooms[rows], return_inverse=True, return_counts=True)
        result[rows] = 1.0 / (_CLASSES * len(counts) * counts[inverse])
    if abs(float(result.sum(dtype=np.float64)) - 1.0) > 1e-12:
        raise ValueError("training weights must sum to one")
    return result


def _device(device):
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("device must be CPU or CUDA")
    return target


def _h_numpy(raw, variant, W):
    if variant not in _VARIANTS:
        raise ValueError("unknown feature variant")
    if variant == "linear":
        return raw
    projected = raw @ W
    return projected if variant == "random_linear" else np.maximum(projected, 0.0)


def _h_tensor(raw, variant, W):
    if variant not in _VARIANTS:
        raise ValueError("unknown feature variant")
    if variant == "linear":
        return raw
    projected = raw @ W
    return projected if variant == "random_linear" else torch.relu(projected)


def _prepare_tensors(support, variant, target):
    if not isinstance(support, dict) or set(support) != {"raw", "labels", "rooms", "W", "W_sha256"}:
        raise ValueError("support must come from prepare_support")
    if variant not in _VARIANTS:
        raise ValueError("unknown feature variant")
    raw = torch.as_tensor(support["raw"], dtype=torch.float64, device=target)
    projection = torch.as_tensor(support["W"], dtype=torch.float64, device=target)
    h = _h_tensor(raw, variant, projection)
    if not bool(torch.isfinite(h).all()):
        raise ValueError("transformed support features must be finite")
    return h, projection


def _systems(h, labels, rooms, keep):
    labels, rooms = labels[keep], rooms[keep]
    weights = training_weights(labels, rooms)
    kept = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long, device=h.device)
    x = h.index_select(0, kept)
    w = torch.as_tensor(weights, dtype=torch.float64, device=h.device)
    targets = torch.nn.functional.one_hot(
        torch.as_tensor(labels, dtype=torch.long, device=h.device), num_classes=_CLASSES).to(torch.float64)
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (targets * w[:, None])
    trace = float(torch.trace(gram).item())
    if not math.isfinite(trace) or trace <= 0 or not bool(torch.isfinite(rhs).all()):
        raise ValueError("weighted ridge system must have finite positive trace")
    return gram, rhs, trace, weights


def _solve(gram, rhs, trace, lambda_rel):
    if (isinstance(lambda_rel, bool) or not isinstance(lambda_rel, (int, float))
            or lambda_rel not in _LAMBDAS):
        raise ValueError("lambda_rel must be 0.01, 0.1, or 1")
    width = gram.shape[0]
    ridge = float(lambda_rel) * trace / width
    if not math.isfinite(ridge) or ridge <= 0.0:
        raise ValueError("ridge penalty must be finite and positive")
    system = gram + ridge * torch.eye(width, dtype=torch.float64, device=gram.device)
    solution = torch.linalg.solve(system, rhs)
    if not bool(torch.isfinite(solution).all()):
        raise ValueError("ridge solution must be finite")
    relative_residual = float((torch.linalg.vector_norm(system @ solution - rhs) /
                               torch.clamp(torch.linalg.vector_norm(rhs), min=1e-30)).item())
    if not math.isfinite(relative_residual) or relative_residual > 1e-8:
        raise ValueError("ridge solve relative residual exceeds 1e-8")
    return solution, ridge, relative_residual


def fit(support, variant, lambda_rel, exclude_room=None, device="cpu"):
    """Fit one ridge model after excluding all support in a physical room."""
    target = _device(device)
    with torch.no_grad():
        h, projection = _prepare_tensors(support, variant, target)
        keep = np.ones(len(support["labels"]), dtype=bool) if exclude_room is None else support["rooms"] != exclude_room
        gram, rhs, trace, weights = _systems(h, support["labels"], support["rooms"], keep)
        coefficients, penalty, residual = _solve(gram, rhs, trace, lambda_rel)
        return {"B": coefficients, "coefficients": coefficients, "W": projection, "W_sha256": support["W_sha256"],
                "variant": variant, "lambda_rel": float(lambda_rel), "actual_lambda": penalty, "lambda": penalty,
                "trace": trace, "dim": int(gram.shape[0]), "traincount": int(keep.sum()),
                "relative_residual": residual, "residual": residual, "train_weights": weights, "exclude_room": exclude_room}


def predict_scores(query, state, device="cpu", batch_size=1024):
    """Apply a fixed ridge state to raw query features, returning NumPy FP64."""
    raw = _features(query, "query")
    target = _device(device)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not isinstance(state, dict) or state.get("variant") not in _VARIANTS:
        raise ValueError("state must come from fit")
    with torch.no_grad():
        coefficients = state["coefficients"].to(device=target, dtype=torch.float64)
        projection = state["W"].to(device=target, dtype=torch.float64)
        result = np.empty((len(raw), _CLASSES), dtype=np.float64)
        for start in range(0, len(raw), batch_size):
            end = min(start + batch_size, len(raw))
            x = torch.as_tensor(raw[start:end], dtype=torch.float64, device=target)
            result[start:end] = (_h_tensor(x, state["variant"], projection) @ coefficients).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("ridge scores must be finite")
    return result


def _probabilities(p0):
    p = np.asarray(p0)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] != _CLASSES or p.dtype.kind != "f":
        raise ValueError("probabilities must be floating [N,57]")
    if (not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or np.any(np.abs(p.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("probabilities must be finite, nonnegative and normalized")
    return p


def mix(p0, scores, temperature, alpha):
    """Mix source p0 with softmax(scores/T), preserving alpha-zero bytes."""
    p = _probabilities(p0)
    s = np.asarray(scores)
    if s.shape != p.shape or s.dtype.kind != "f" or not np.isfinite(s).all():
        raise ValueError("scores must be finite floating [N,57]")
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or alpha < 0 or alpha > 1):
        raise ValueError("alpha must be finite and within [0,1]")
    if alpha == 0.0:
        return p.copy()
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or temperature not in _TEMPERATURES):
        raise ValueError("temperature must be 0.25, 1, or 4")
    s = s.astype(np.float64, copy=False) / float(temperature)
    exponent = np.exp(s - s.max(axis=1, keepdims=True))
    distribution = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
    mixed = (1.0 - alpha) * p.astype(np.float64, copy=False) + alpha * distribution
    return mixed / mixed.sum(axis=1, keepdims=True, dtype=np.float64)


def nll(prob, labels, weights):
    """Compute weighted FP64 NLL without smoothing zero target probabilities."""
    p = _probabilities(prob).astype(np.float64, copy=False)
    labels = _labels(labels, len(p))
    weights = np.asarray(weights)
    if (weights.shape != (len(p),) or weights.dtype.kind != "f" or not np.isfinite(weights).all()
            or np.any(weights < 0) or abs(float(weights.sum(dtype=np.float64)) - 1.0) > 1e-12):
        raise ValueError("weights must be nonnegative finite [N] and sum to one")
    selected = p[np.arange(len(p)), labels]
    if np.any(selected <= 0):
        raise ValueError("support target probability must be positive")
    return float(np.sum(-np.log(selected) * weights, dtype=np.float64))


def select_hyperparams(features, p0, labels, rooms, support, variant, device="cpu", batch_size=1024, on_solve=None):
    """Select fixed grid by whole-physical-room-out weighted support NLL.

    A single Gram/RHS is built per held-out room and reused for three solves.
    Returned OOF scores allow the caller to reproduce every candidate NLL.
    """
    raw = _features(features, "selection features")
    labels = _labels(labels, len(raw))
    rooms = _rooms(rooms, len(raw))
    if (not np.array_equal(raw, support["raw"]) or not np.array_equal(labels, support["labels"])
            or not np.array_equal(rooms, support["rooms"])):
        raise ValueError("selection rows must exactly match prepared support")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if on_solve is not None and not callable(on_solve):
        raise ValueError("on_solve must be callable or None")
    weights = training_weights(labels, rooms)
    baseline = nll(p0, labels, weights)
    target = _device(device)
    oof_scores = {value: np.empty((len(raw), _CLASSES), dtype=np.float64) for value in _LAMBDAS}
    timings = []
    fit_count = 0
    with torch.no_grad():
        h, _ = _prepare_tensors(support, variant, target)
        for room in np.unique(rooms):
            start = time.perf_counter()
            held = np.flatnonzero(rooms == room)
            keep = rooms != room
            gram, rhs, trace, _ = _systems(h, labels, rooms, keep)
            if target.type == "cuda":
                torch.cuda.synchronize(target)
            system_seconds = time.perf_counter() - start
            solutions = {}
            for value in _LAMBDAS:
                solve_start = time.perf_counter()
                solutions[value], penalty, residual = _solve(gram, rhs, trace, value)
                if target.type == "cuda":
                    torch.cuda.synchronize(target)
                fit_count += 1
                event = {"room": room.item(), "variant": variant, "lambda_rel": value,
                         "actual_lambda": penalty, "relative_residual": residual,
                         "points": int(len(held)), "traincount": int(keep.sum()),
                         "system_seconds": system_seconds, "seconds": time.perf_counter() - solve_start}
                timings.append(event)
                if on_solve is not None:
                    on_solve(dict(event))
            for offset in range(0, len(held), batch_size):
                indices = held[offset:offset + batch_size]
                x = h.index_select(0, torch.as_tensor(indices, dtype=torch.long, device=target))
                for value in _LAMBDAS:
                    oof_scores[value][indices] = (x @ solutions[value]).cpu().numpy()
    if any(not np.isfinite(value).all() for value in oof_scores.values()):
        raise ValueError("OOF scores must be finite")
    grid = [{"lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": baseline}]
    for lambda_rel in _LAMBDAS:
        for temperature in _TEMPERATURES:
            for alpha in _ALPHAS[1:]:
                value = nll(mix(p0, oof_scores[lambda_rel], temperature, alpha), labels, weights)
                grid.append({"lambda_rel": lambda_rel, "temperature": temperature, "alpha": alpha, "nll": value})
    minimum = min(row["nll"] for row in grid)
    tied = [row for row in grid if row["nll"] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (row["alpha"], -(row["lambda_rel"] or 0.0), -(row["temperature"] or 0.0)))
    if baseline - winner["nll"] <= 1e-12:
        winner = grid[0]
    chosen_prob = (np.asarray(p0).copy() if winner["lambda_rel"] is None else
                   mix(p0, oof_scores[winner["lambda_rel"]], winner["temperature"], winner["alpha"]))
    return {"lambda_rel": winner["lambda_rel"], "temperature": winner["temperature"],
            "alpha": winner["alpha"], "baseline_nll": baseline, "selected_nll": winner["nll"],
            "improvement": baseline - winner["nll"], "grid": grid,
            "grid_declared": {"lambda_rel": list(_LAMBDAS), "temperature": list(_TEMPERATURES),
                              "alpha": list(_ALPHAS)},
            "oof_scores": oof_scores, "oof_prob": chosen_prob, "timings": timings, "fit_count": fit_count}
