"""Stage-2 operators: positive-weight perturbation of the support evidence.

Every perturbed head keeps the per-class total fitting weight of the base readout;
only the relative influence of the perturbation units inside a class changes.
Units are real physical parents (5-shot), fixed 0.5 m spatial blocks (1-shot) or
declared negative controls (independent points, pseudo groups).

No query label is used anywhere here.
"""
import math

import numpy as np

import branches2 as base


def unit_ids(mode, labels, groups, coords, scene_ids, point_ids, classes):
    """Return one unit id per support row for the declared perturbation unit."""
    y = np.asarray(labels)
    if mode == "parent":
        return np.asarray(groups).astype(str)
    if mode in ("block", "point", "pseudo"):
        n = len(y)
        out = np.empty(n, dtype=object)
        for cls in range(classes):
            rows = np.flatnonzero(y == cls)
            if not len(rows):
                continue
            if mode == "block":
                q = np.floor(np.asarray(coords)[rows] / 0.5).astype(np.int64)
                keys = ["%s|%d|%d|%d" % (scene_ids[i], q[j, 0], q[j, 1], q[j, 2])
                        for j, i in enumerate(rows)]
            elif mode == "point":
                keys = ["p|%s|%d" % (scene_ids[i], int(point_ids[i])) for i in rows]
            else:
                keys = _pseudo_slots(cls, rows, groups, scene_ids, point_ids)
            for key, row in zip(keys, rows):
                out[row] = key
        if any(out[i] is None for i in range(n)):
            raise ValueError("unassigned perturbation unit")
        return out
    raise ValueError("unknown perturbation mode: " + str(mode))


def _pseudo_slots(cls, rows, groups, scene_ids, point_ids):
    """Keep the real per-class slot sizes but replace membership by a fixed hash order."""
    g = np.asarray(groups)
    _, counts = np.unique(g[rows], return_counts=True)
    order = np.lexsort((np.asarray(point_ids)[rows],
                        np.asarray(scene_ids)[rows],
                        np.asarray(g)[rows]))
    keys = [None] * len(rows)
    start, slot = 0, 0
    for size in sorted(counts, reverse=True):
        for k in range(int(size)):
            keys[order[start + k]] = "pseudo|%d|%d" % (cls, slot)
        start += int(size)
        slot += 1
    if any(key is None for key in keys):
        raise ValueError("pseudo slot assignment incomplete")
    return keys


def draw_multipliers(units, salt, draw, rng_seed):
    """Deterministic positive multiplier per distinct unit, from a fixed seed."""
    uniq = sorted({str(u) for u in units})
    seed = int.from_bytes(
        __import__("hashlib").sha256(("%s|%d|%d" % (salt, rng_seed, draw)).encode("utf-8")).digest()[:8],
        "big") % (2 ** 63)
    rng = np.random.default_rng(seed)
    values = rng.exponential(1.0, size=len(uniq))
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("invalid perturbation multipliers")
    table = {unit: float(value) for unit, value in zip(uniq, values)}
    return np.asarray([table[str(u)] for u in units], dtype=np.float64), dict(
        units=len(uniq), seed=seed, draw=int(draw), salt=salt)


def perturbed_weights(labels, units, w, mult):
    """Rescale inside each class so that every class keeps its base total weight."""
    y = np.asarray(labels)
    w = np.asarray(w, dtype=np.float64)
    m = np.asarray(mult, dtype=np.float64)
    out = np.empty_like(w)
    for cls in np.unique(y):
        rows = np.flatnonzero(y == cls)
        total = float(w[rows].sum())
        weighted = w[rows] * m[rows]
        mass = float(weighted.sum())
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("degenerate perturbed class mass")
        out[rows] = total * weighted / mass
    return out


def head(x, labels, targets, w, lam_rel, classes):
    """Solve one weighted ridge head with an explicit weight vector."""
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (np.asarray(targets) * w[:, None])
    trace = float(np.trace(gram))
    if not math.isfinite(trace) or trace <= 0:
        raise ValueError("invalid perturbed gram trace")
    lam_abs = float(lam_rel) * trace / x.shape[1]
    fitted = gram + lam_abs * np.eye(x.shape[1], dtype=np.float64)
    b = np.linalg.solve(fitted, rhs)
    residual = float(np.linalg.norm(fitted @ b - rhs) / max(np.linalg.norm(rhs), 1e-30))
    if not np.isfinite(b).all() or residual > 1e-8:
        raise ValueError("invalid perturbed ridge solution")
    return b, lam_abs, residual


def head_stack(x, labels, w, lam_rel, classes, units, salt, draws, rng_seed):
    """Build the declared number of perturbed heads and their weight diagnostics."""
    y = np.asarray(labels, dtype=np.int64)
    targets = np.eye(classes, dtype=np.float64)[y]
    heads, rows = [], []
    for draw in range(1, int(draws) + 1):
        mult, info = draw_multipliers(units, salt, draw, rng_seed)
        wm = perturbed_weights(y, units, w, mult)
        b, lam_abs, residual = head(x, y, targets, wm, lam_rel, classes)
        heads.append(b)
        rows.append(dict(draw=draw, lambda_abs=lam_abs, residual=residual,
                         weight_cv=_cv(wm, y), kish=_kish(wm, y),
                         units=info["units"], seed=info["seed"]))
    return np.stack(heads, axis=0), rows


def _cv(w, y):
    ratios = []
    for cls in np.unique(y):
        rows = np.flatnonzero(y == cls)
        mass = float(w[rows].sum())
        if mass <= 0:
            continue
        ratios.append(float(w[rows].std(ddof=0) / (mass / len(rows))))
    return float(np.mean(ratios)) if ratios else 0.0


def _kish(w, y):
    values = []
    for cls in np.unique(y):
        rows = np.flatnonzero(y == cls)
        total = float(w[rows].sum())
        square = float((w[rows] ** 2).sum())
        if square > 0:
            values.append(total * total / square)
    return float(np.mean(values)) if values else 0.0
