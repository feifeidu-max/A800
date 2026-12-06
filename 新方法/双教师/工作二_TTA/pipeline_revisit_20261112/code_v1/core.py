"""Ridge readout core, copied verbatim from the parity-checked implementation."""
import math

import numpy as np

DIM = 256
LAMBDAS = (0.01, 0.1, 1.0)
A22 = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def weights(labels, groups, classes, kind):
    y, g = np.asarray(labels), np.asarray(groups)
    need(y.ndim == 1 and g.shape == y.shape, 'label/group shape')
    if kind == 'uniform':
        w = np.ones(len(y), dtype=np.float64)
    else:
        need(kind in ('class', 'class_room'), 'weight rule')
        w = np.zeros(len(y), dtype=np.float64)
        for c in range(classes):
            rows = np.flatnonzero(y == c)
            need(len(rows) > 0, 'every class must have support')
            if kind == 'class':
                w[rows] = 1.0 / (classes * len(rows))
            else:
                _, inverse, counts = np.unique(g[rows], return_inverse=True, return_counts=True)
                w[rows] = 1.0 / (classes * len(counts) * counts[inverse])
    return w / w.sum(dtype=np.float64)


def system(x, labels, groups, classes, kind):
    w = weights(labels, groups, classes, kind)
    target = np.eye(classes, dtype=np.float64)[np.asarray(labels, dtype=np.int64)]
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (target * w[:, None])
    trace = float(np.trace(gram))
    need(math.isfinite(trace) and trace > 0, 'invalid gram trace')
    return gram, rhs, trace


def solve(gram, rhs, trace, lam_rel):
    d = gram.shape[0]
    lam_abs = float(lam_rel) * trace / d
    fitted = gram + lam_abs * np.eye(d, dtype=np.float64)
    b = np.linalg.solve(fitted, rhs)
    residual = float(np.linalg.norm(fitted @ b - rhs) / max(np.linalg.norm(rhs), 1e-30))
    need(np.isfinite(b).all() and residual <= 1e-8, 'invalid ridge solution')
    return b, lam_abs, residual


def oof(x, labels, groups, classes, kind, folds, lambdas=LAMBDAS):
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    split = np.asarray(folds)
    scores = {lam: np.empty((len(x), classes), dtype=np.float64) for lam in lambdas}
    for fold in np.unique(split):
        keep = split != fold
        need(keep.any(), 'empty training fold')
        gram, rhs, trace = system(x[keep], y[keep], g[keep], classes, kind)
        held = np.flatnonzero(~keep)
        for lam in lambdas:
            b, _, _ = solve(gram, rhs, trace, lam)
            scores[lam][held] = x[held] @ b
    return scores


def centering_max(scores):
    return scores - scores.max(axis=1, keepdims=True)


def objective(centered, labels, weights_eval, inverse):
    scaled = centered * inverse
    exponent = np.exp(scaled)
    normalizer = exponent.sum(axis=1, dtype=np.float64)
    true = centered[np.arange(len(centered)), labels]
    loss = float(np.sum(weights_eval * (np.log(normalizer) - inverse * true), dtype=np.float64))
    expected = (exponent * centered).sum(axis=1, dtype=np.float64) / normalizer
    derivative = float(np.sum(weights_eval * (expected - true), dtype=np.float64))
    need(math.isfinite(loss) and math.isfinite(derivative), 'invalid temperature objective')
    return loss, derivative


def fit_temperature(scores, labels, weights_eval):
    y = np.asarray(labels, dtype=np.int64)
    w = weights_eval / weights_eval.sum(dtype=np.float64)
    centered = centering_max(np.asarray(scores, dtype=np.float64))
    _, lower = objective(centered, y, w, 1e-4)
    _, upper = objective(centered, y, w, 1e4)
    lo, hi = 1e-4, 1e4
    if lower >= 0:
        inverse, boundary, count = lo, 'lower', 0
    elif upper <= 0:
        inverse, boundary, count = hi, 'upper', 0
    else:
        for _ in range(80):
            middle = lo + (hi - lo) / 2.0
            if objective(centered, y, w, middle)[1] > 0:
                hi = middle
            else:
                lo = middle
        inverse, boundary, count = (lo + hi) / 2.0, 'interior', 80
    value, _ = objective(centered, y, w, inverse)
    return {'temperature': 1.0 / inverse, 'inverse': inverse, 'boundary': boundary,
            'iterations': count, 'nll': value}


def distribution(scores, temperature):
    centered = centering_max(np.asarray(scores, dtype=np.float64))
    exponent = np.exp(centered / float(temperature))
    return exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)


def mix(p0, scores, temperature, alpha):
    p = np.asarray(p0, dtype=np.float64)
    if alpha == 0:
        return p.copy()
    q = distribution(scores, temperature)
    mixed = (1.0 - float(alpha)) * p + float(alpha) * q
    return mixed / mixed.sum(axis=1, keepdims=True, dtype=np.float64)


def nll(prob, labels, weights_eval):
    p = np.asarray(prob, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    selected = p[np.arange(len(p)), y]
    need(np.all(selected > 0), 'support target probability must be positive')
    return float(np.sum(-np.log(selected) * (weights_eval / weights_eval.sum()), dtype=np.float64))
