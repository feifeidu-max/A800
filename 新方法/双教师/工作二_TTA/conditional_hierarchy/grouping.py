"""Deterministic 57-class hierarchy; callers must supply training-only rows."""
import hashlib

import numpy as np

N_CLASSES = 57
CAPACITIES = (10, 10, 10, 9, 9, 9)


def _labels(trainlabels):
    y = np.asarray(trainlabels)
    if y.ndim != 1 or y.dtype.kind not in "iu":
        raise ValueError("trainlabels must be a 1D integer array")
    if not np.array_equal(np.unique(y), np.arange(N_CLASSES)):
        raise ValueError("training context must cover every class ID 0..56")
    return y.astype(np.int64, copy=False)


def build_confusion_graph(sourceprob, trainlabels, trainrooms):
    """Average points within class/room, then rooms equally; no held rows."""
    y = _labels(trainlabels)
    p = np.asarray(sourceprob, dtype=np.float64)
    rooms = np.asarray(trainrooms)
    if p.shape != (len(y), N_CLASSES):
        raise ValueError("sourceprob must have shape (training rows, 57)")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("sourceprob must contain finite probabilities in [0, 1]")
    if rooms.shape != y.shape or rooms.dtype.kind not in "iuUS":
        raise ValueError("trainrooms must be aligned integer or string room IDs")
    directed = np.zeros((N_CLASSES, N_CLASSES), dtype=np.float64)
    for c in range(N_CLASSES):
        mask = y == c
        class_prob, class_rooms = p[mask], rooms[mask]
        means = [class_prob[class_rooms == r].mean(axis=0, dtype=np.float64)
                 for r in np.unique(class_rooms)]
        directed[c] = np.asarray(means).mean(axis=0, dtype=np.float64)
        directed[c, c] = 0.0
        mass = sum(directed[c, d] for d in range(N_CLASSES))
        if mass > 0.0:
            directed[c] /= mass
    return (directed + directed.T) * np.float64(0.5)


def _canon(groups):
    """Preserve capacity buckets, including empty groups during insertion."""
    return [g for cap in (10, 9)
            for g in sorted((sorted(g) for c, g in zip(CAPACITIES, groups) if c == cap),
                            key=lambda g: (not bool(g), tuple(g)))]


def _graph(W):
    w = np.asarray(W, dtype=np.float64)
    if w.shape != (N_CLASSES, N_CLASSES) or not np.isfinite(w).all():
        raise ValueError("W must be a finite 57 x 57 matrix")
    if (w < 0).any() or (w > 1).any() or np.diag(w).any():
        raise ValueError("W must be in [0, 1] with a zero diagonal")
    if not np.array_equal(w, w.T):
        raise ValueError("W must be exactly symmetric")
    return w


def _objective(w, groups):
    total = np.float64(0.0)
    for group in _canon(groups):
        for i, u in enumerate(group):
            for v in group[i + 1:]:
                total = np.float64(total + w[u, v])
    return float(total)


def _result(groups, counts, objective=None, swaps=0, hashidx=None):
    groups = _canon(groups)
    inverse = [c for group in groups for c in group]
    if tuple(map(len, groups)) != CAPACITIES or sorted(inverse) != list(range(N_CLASSES)):
        raise ValueError("groups must partition 0..56 with the fixed capacities")
    pi = [0] * N_CLASSES
    for new_label, original in enumerate(inverse):
        pi[original] = new_label
    leaf_rows = [sum(int(counts[c]) for c in group) for group in groups]
    return {"groups": groups, "pi": pi, "inverse": inverse,
            "Kcounts": {"leaf_rows": leaf_rows, "K": sum(n * n for n in leaf_rows)},
            "objective": objective, "swaps": swaps, "hashidx": hashidx}


def source_confusion_groups(W, trainlabels):
    """Greedy insertion followed by best strictly improving pair swaps."""
    counts = np.bincount(_labels(trainlabels), minlength=N_CLASSES)
    w = _graph(W)
    strength = [sum(w[c, d] for d in range(N_CLASSES) if d != c)
                for c in range(N_CLASSES)]
    order = sorted(range(N_CLASSES), key=lambda c: (-strength[c], c))
    groups = [[] for _ in CAPACITIES]
    for c in order:
        available = [i for i, cap in enumerate(CAPACITIES) if len(groups[i]) < cap]
        dest = min(available, key=lambda i: (-sum(w[c, u] for u in groups[i]), i))
        groups[dest].append(c)
        groups = _canon(groups)
    current, swaps = _objective(w, groups), 0
    while True:
        where = {c: i for i, group in enumerate(groups) for c in group}
        best, chosen = current, None
        for u in range(N_CLASSES):
            for v in range(u + 1, N_CLASSES):
                if where[u] == where[v]:
                    continue
                trial = [group.copy() for group in groups]
                trial[where[u]].remove(u)
                trial[where[u]].append(v)
                trial[where[v]].remove(v)
                trial[where[v]].append(u)
                trial = _canon(trial)
                score = _objective(w, trial)
                if score > best:  # Enumeration makes exact ties choose smallest (u, v).
                    best, chosen = score, trial
        if chosen is None:
            return _result(groups, counts, current, swaps)
        groups, current, swaps = chosen, best, swaps + 1


def hash_groups(trainlabels, hashidx=0):
    """One of the fixed 128 trees; j=0 is the fixed hash control."""
    counts = np.bincount(_labels(trainlabels), minlength=N_CLASSES)
    if not isinstance(hashidx, (int, np.integer)) or not 0 <= hashidx < 128:
        raise ValueError("hashidx must be an integer in 0..127")
    j = int(hashidx)
    order = sorted(range(N_CLASSES), key=lambda c: (
        hashlib.sha256(f"N12-hash-v1|j={j:03d}|c={c:02d}".encode("utf-8")).digest(), c))
    groups, start = [], 0
    for cap in CAPACITIES:
        groups.append(order[start:start + cap])
        start += cap
    return _result(groups, counts, hashidx=j)


def matched_hash_control(trainlabels, main):
    """Select solely by integer |K_j - K_main|, then smallest hash index."""
    counts = np.bincount(_labels(trainlabels), minlength=N_CLASSES)
    target = _result(main["groups"], counts)["Kcounts"]["K"]
    candidates = (hash_groups(trainlabels, j) for j in range(128))
    return min(candidates, key=lambda item: (
        abs(item["Kcounts"]["K"] - target), item["hashidx"]))
