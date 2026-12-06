"""Frozen support cache, class-room-balanced kernels, and NLL selection.

The caller controls support-label authorization, physical-room identifiers,
invalid queries, prediction casting and data/RNG lifecycle. No model is trained
or evaluated here. Query batches are scored by GEMM grouped by held-out room.
"""
import math
import time

import numpy as np
import torch


_CLASSES = 57
_DIM = 256
_BETAS = (1.0, 5.5, 10.0)
_ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
_VARIANTS = ("room_kernel", "point_kernel", "prototype")


def _labels(labels, length):
    labels = np.asarray(labels)
    if (labels.ndim != 1 or labels.shape != (length,) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= _CLASSES)):
        raise ValueError("labels must be integer [N] in [0,57)")
    return labels.astype(np.int64, copy=False)


def _rooms(rooms, length):
    rooms = np.asarray(rooms)
    if rooms.ndim != 1 or rooms.shape != (length,) or rooms.dtype.kind not in "USiu":
        raise ValueError("physical rooms must be a 1D string or integer array")
    if rooms.dtype.kind in "US" and np.any(rooms == ""):
        raise ValueError("physical room ID must be nonempty")
    return rooms


def _features(features, label):
    if not isinstance(features, np.ndarray) or features.ndim != 2 or features.shape[1] != _DIM:
        raise ValueError("%s must be a NumPy array [N,256]" % label)
    if features.shape[0] == 0 or features.dtype.kind != "f":
        raise ValueError("%s must be nonempty floating features" % label)
    values = np.asarray(features, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("%s features must be finite" % label)
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("%s feature norms must be finite and positive" % label)
    return values, values / norms[:, None]


def prepare_support(features, labels, rooms):
    """Create frozen support features, normalized keys and physical-room IDs.

    All 57 classes must exist. The caller controls which support labels may be
    interpreted and must provide complete physical-room IDs, not scan IDs.
    """
    raw, keys = _features(features, "support")
    labels = _labels(labels, len(raw))
    rooms = _rooms(rooms, len(raw))
    if not np.array_equal(np.unique(labels), np.arange(_CLASSES)):
        raise ValueError("every class must have support")
    return {"raw": raw.copy(), "keys": keys.copy(),
            "labels": labels.copy(), "rooms": rooms.copy()}


def _class_tables(support, excluded_room, variant):
    raw, keys, labels, rooms = (support[k] for k in ("raw", "keys", "labels", "rooms"))
    keep = np.ones(len(labels), dtype=bool) if excluded_room is None else (rooms != excluded_room)
    kept_raw = raw[keep]
    kept_keys = keys[keep]
    kept_labels = labels[keep]
    kept_rooms = rooms[keep]
    if variant == "prototype":
        prototypes = np.empty((_CLASSES, _DIM), dtype=np.float64)
        for cls in range(_CLASSES):
            rows = kept_labels == cls
            if not rows.any():
                raise ValueError("class %d has no support after room exclusion" % cls)
            _, inverse, counts = np.unique(kept_rooms[rows], return_inverse=True, return_counts=True)
            room_sums = np.zeros((len(counts), _DIM), dtype=np.float64)
            np.add.at(room_sums, inverse, kept_raw[rows])
            prototype = (room_sums / counts[:, None]).mean(axis=0)
            norm = np.linalg.norm(prototype)
            if not np.isfinite(norm) or norm <= 0.0:
                raise ValueError("class %d prototype must have finite nonzero norm" % cls)
            prototypes[cls] = prototype / norm
        return prototypes, None
    weights = np.zeros((len(kept_labels), _CLASSES), dtype=np.float64)
    for cls in range(_CLASSES):
        rows = np.flatnonzero(kept_labels == cls)
        if len(rows) == 0:
            raise ValueError("class %d has no support after room exclusion" % cls)
        if variant == "point_kernel":
            weights[rows, cls] = 1.0 / len(rows)
        else:
            _, inverse, counts = np.unique(kept_rooms[rows], return_inverse=True, return_counts=True)
            weights[rows, cls] = 1.0 / (len(counts) * counts[inverse])
    return kept_keys, weights


def score(query, support, beta, variant, exclude_rooms=None, device="cpu", batch_size=1024, timings=None):
    """Score query points as NumPy [N,57] with room-wise exclusion and GEMM.

    CPU scores use float64; CUDA scores use torch float32 and return NumPy
    float32. Optional timings records actual per-room table, GEMM and transfer
    time. The caller filters invalid query features before invoking this.
    """
    if not isinstance(support, dict) or set(support) != {"raw", "keys", "labels", "rooms"}:
        raise ValueError("support must come from prepare_support")
    if variant not in _VARIANTS:
        raise ValueError("unknown cache score variant")
    if isinstance(beta, bool) or not isinstance(beta, (float, int)) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if timings is not None and not isinstance(timings, list):
        raise ValueError("timings must be a list or None")
    _, normalized = _features(query, "query")
    n = len(normalized)
    if exclude_rooms is None:
        groups = [(None, np.arange(n))]
    else:
        exclude = _rooms(exclude_rooms, n)
        groups = [(room, np.flatnonzero(exclude == room)) for room in np.unique(exclude)]
    if device == "cpu":
        result = np.empty((n, _CLASSES), dtype=np.float64)
        for room, rows in groups:
            started = time.perf_counter()
            keys, weights = _class_tables(support, room, variant)
            for start in range(0, len(rows), batch_size):
                idx = rows[start:start + batch_size]
                kernel = np.exp(float(beta) * (np.clip(normalized[idx] @ keys.T, -1.0, 1.0) - 1.0))
                result[idx] = kernel if weights is None else kernel @ weights
            if timings is not None:
                timings.append({"room": None if room is None else room.item(), "beta": float(beta),
                                "variant": variant, "points": int(len(rows)),
                                "seconds": time.perf_counter() - started})
    else:
        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("device must be 'cpu' or a CUDA device")
        result = np.empty((n, _CLASSES), dtype=np.float32)
        with torch.no_grad():
            for room, rows in groups:
                started = time.perf_counter()
                keys, weights = _class_tables(support, room, variant)
                keys_t = torch.as_tensor(keys, dtype=torch.float32, device=target)
                weights_t = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=target)
                for start in range(0, len(rows), batch_size):
                    idx = rows[start:start + batch_size]
                    q = torch.as_tensor(normalized[idx], dtype=torch.float32, device=target)
                    kernel = torch.exp(float(beta) * (torch.clamp(q @ keys_t.T, -1.0, 1.0) - 1.0))
                    value = kernel if weights_t is None else kernel @ weights_t
                    result[idx] = value.cpu().numpy()
                if timings is not None:
                    timings.append({"room": None if room is None else room.item(), "beta": float(beta),
                                    "variant": variant, "points": int(len(rows)),
                                    "seconds": time.perf_counter() - started})
    if not np.isfinite(result).all():
        raise ValueError("cache scores must be finite")
    return result


def reweight(p0, scores, alpha):
    """Multiply source probabilities by exp(alpha*(S-rowmax)); preserve zeros.

    alpha=0 returns an independent, byte-identical copy in the original dtype.
    For alpha>0 the normalized result is NumPy float64, with no epsilon.
    """
    p0 = np.asarray(p0)
    scores = np.asarray(scores)
    if (p0.ndim != 2 or p0.shape[0] == 0 or p0.shape[1] != _CLASSES
            or p0.dtype.kind != "f" or scores.shape != p0.shape or scores.dtype.kind != "f"):
        raise ValueError("p0 and scores must be floating [N,57] arrays")
    if (not np.isfinite(p0).all() or np.any(p0 < 0) or np.any(p0 > 1)
            or np.any(np.abs(p0.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("p0 must contain finite normalized probabilities")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if alpha == 0.0:
        return p0.copy()
    s = scores.astype(np.float64, copy=False)
    unnormalized = p0.astype(np.float64, copy=False) * np.exp(alpha * (s - s.max(axis=1, keepdims=True)))
    normalizer = unnormalized.sum(axis=1, keepdims=True, dtype=np.float64)
    if not np.isfinite(normalizer).all() or np.any(normalizer <= 0):
        raise ValueError("reweighted probability mass must be finite and positive")
    return unnormalized / normalizer


def training_weights(labels, rooms):
    """Return the fixed class/physical-room/point-balanced support weights."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must be a nonempty 1D array")
    labels = _labels(labels, len(labels))
    rooms = _rooms(rooms, len(labels))
    weights = np.zeros(len(labels), dtype=np.float64)
    for cls in range(_CLASSES):
        rows = np.flatnonzero(labels == cls)
        if len(rows) == 0:
            raise ValueError("every class must be represented in labels")
        _, inverse, counts = np.unique(rooms[rows], return_inverse=True, return_counts=True)
        weights[rows] = 1.0 / (_CLASSES * len(counts) * counts[inverse])
    if abs(float(weights.sum(dtype=np.float64)) - 1.0) > 1e-12:
        raise ValueError("training weights must sum to one")
    return weights


def nll(prob, labels, weights):
    """Calculate float64 class-room-point weighted support NLL; no epsilon."""
    p = np.asarray(prob)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] != _CLASSES or p.dtype.kind != "f":
        raise ValueError("prob must be floating [N,57]")
    p = p.astype(np.float64, copy=False)
    labels = _labels(labels, len(p))
    weights = np.asarray(weights)
    if (weights.shape != (len(p),) or weights.dtype.kind != "f"
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or abs(float(weights.sum(dtype=np.float64)) - 1.0) > 1e-12):
        raise ValueError("weights must be finite nonnegative [N] and sum to one")
    if (not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or np.any(np.abs(p.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("prob must be finite normalized probabilities")
    selected = p[np.arange(len(p)), labels]
    if np.any(selected <= 0):
        raise ValueError("support target probability must be positive")
    return float(np.sum(-np.log(selected) * weights, dtype=np.float64))


def select_hyperparams(query, p0, labels, rooms, support, variant, device="cpu", batch_size=1024):
    """Select the fixed leave-physical-room-out support NLL grid.

    The caller is responsible for authorization of the labels passed here;
    score excludes every support point in each query's physical room.
    """
    labels = _labels(labels, len(query))
    rooms = _rooms(rooms, len(query))
    weights = training_weights(labels, rooms)
    baseline = nll(p0, labels, weights)
    grid = [{"beta": None, "alpha": 0.0, "nll": baseline}]
    oof_scores = {}
    timings = []
    for beta in _BETAS:
        scores = score(query, support, beta, variant, exclude_rooms=rooms,
                       device=device, batch_size=batch_size, timings=timings)
        oof_scores[beta] = scores
        for alpha in _ALPHAS[1:]:
            value = nll(reweight(p0, scores, alpha), labels, weights)
            grid.append({"beta": beta, "alpha": alpha, "nll": value})
    minimum = min(item["nll"] for item in grid)
    candidates = [item for item in grid if item["nll"] <= minimum + 1e-12]
    winner = min(candidates, key=lambda item: (item["alpha"], -1.0 if item["beta"] is None else item["beta"]))
    if baseline - winner["nll"] <= 1e-12:
        winner = grid[0]
    chosen_scores = next(iter(oof_scores.values())) if winner["beta"] is None else oof_scores[winner["beta"]]
    chosen_prob = reweight(p0, chosen_scores, winner["alpha"])
    return {"beta": winner["beta"], "alpha": winner["alpha"],
            "baseline_nll": baseline, "selected_nll": winner["nll"],
            "improvement": baseline - winner["nll"], "grid": grid,
            "grid_declared": {"beta": list(_BETAS), "alpha": list(_ALPHAS)},
            "oof_scores": oof_scores, "oof_prob": chosen_prob, "timings": timings}
