"""Strongly convex CE readouts with a fixed source-probability offset."""
import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

LAMBDAS = (0.001, 0.01, 0.1)
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
FLOOR = 1e-12


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def weights(y, groups, classes, rule):
    y, groups = np.asarray(y), np.asarray(groups)
    need(y.ndim == 1 and groups.shape == y.shape, 'weight field shape')
    if rule == 'uniform':
        out = np.ones(len(y), dtype=np.float64)
    else:
        need(rule in ('class', 'class_room'), 'weight rule')
        out = np.zeros(len(y), dtype=np.float64)
        for c in range(classes):
            rows = np.flatnonzero(y == c)
            need(len(rows) > 0, 'every training fold must cover every class')
            if rule == 'class':
                out[rows] = 1.0 / (classes * len(rows))
            else:
                _, inverse, counts = np.unique(groups[rows], return_inverse=True, return_counts=True)
                out[rows] = 1.0 / (classes * len(counts) * counts[inverse])
    return out / out.sum(dtype=np.float64)


def source_offset(prob):
    p = np.asarray(prob, dtype=np.float64)
    need(p.ndim == 2 and np.isfinite(p).all() and np.all(p >= 0), 'source probabilities')
    mass = p.sum(1, keepdims=True, dtype=np.float64)
    need(np.all(mass > 0), 'source mass')
    return np.log(np.maximum(p / mass, FLOOR))


def design(x, w, bias_only=False, scale=None):
    x = np.asarray(x, dtype=np.float64)
    need(x.ndim == 2 and np.isfinite(x).all(), 'feature matrix')
    if scale is None:
        scale = math.sqrt(float(np.sum(w * np.sum(x * x, axis=1))) / x.shape[1])
    need(math.isfinite(scale) and scale > 0, 'feature scale')
    z = np.ones((len(x), 1 if bias_only else x.shape[1] + 1), dtype=np.float64)
    if not bias_only:
        z[:, :-1] = x / scale
    return z, float(scale)


def objective_numpy(flat, z, offset, y, w, lam):
    theta = np.asarray(flat, dtype=np.float64).reshape(z.shape[1], offset.shape[1])
    scores = offset + z @ theta
    lse = logsumexp(scores, axis=1)
    loss = float(np.sum(w * (lse - scores[np.arange(len(y)), y])))
    loss += 0.5 * lam * float(np.sum(theta * theta))
    prob = np.exp(scores - lse[:, None])
    prob[np.arange(len(y)), y] -= 1.0
    gradient = z.T @ (w[:, None] * prob) + lam * theta
    return loss, gradient.ravel()


def fit(z, offset, y, w, lam, initial=None, device='cpu', progress=None):
    """Analytic FP64 gradient; deterministic L-BFGS-B with declared retry."""
    shape = (z.shape[1], offset.shape[1])
    if initial is None:
        initial = np.zeros(shape, dtype=np.float64)
    calls = [0]
    if device == 'cpu':
        def fun(flat):
            calls[0] += 1
            return objective_numpy(flat, z, offset, y, w, lam)
    else:
        import torch
        need(device == 'cuda:0' and torch.cuda.is_available(), 'GPU7 unavailable')
        tz = torch.tensor(z, dtype=torch.float64, device=device)
        to = torch.tensor(offset, dtype=torch.float64, device=device)
        ty = torch.tensor(y, dtype=torch.int64, device=device)
        tw = torch.tensor(w, dtype=torch.float64, device=device)
        row = torch.arange(len(y), device=device)

        def fun(flat):
            calls[0] += 1
            theta = torch.as_tensor(np.asarray(flat).reshape(shape), dtype=torch.float64, device=device)
            scores = to + tz @ theta
            lse = torch.logsumexp(scores, dim=1)
            loss = torch.sum(tw * (lse - scores[row, ty])) + 0.5 * lam * torch.sum(theta * theta)
            error = torch.exp(scores - lse[:, None])
            error[row, ty] -= 1.0
            grad = tz.T @ (tw[:, None] * error) + lam * theta
            return float(loss.item()), grad.cpu().numpy().ravel().copy()

    attempts = []
    start = time.monotonic()
    result = None
    for maximum, maxls, gtol in ((800, 50, 1e-7), (2400, 80, 1e-8)):
        result = minimize(fun, np.asarray(initial, dtype=np.float64).ravel(), jac=True,
                          method='L-BFGS-B', options={'maxiter': maximum, 'maxls': maxls,
                                                     'gtol': gtol, 'ftol': 1e-14,
                                                     'maxcor': 20})
        value, gradient = fun(result.x)
        norm = float(np.max(np.abs(gradient)))
        attempts.append({'success': bool(result.success), 'message': str(result.message),
                         'iterations': int(result.nit), 'function_calls': int(result.nfev),
                         'objective': float(value), 'gradient_inf': norm, 'maxiter': maximum})
        if np.isfinite(value) and np.isfinite(gradient).all() and norm <= 2e-6:
            break
        initial = result.x
    need(np.isfinite(result.x).all() and attempts[-1]['gradient_inf'] <= 2e-6,
         'CE optimization did not reach declared stationary tolerance: ' + str(attempts[-1]))
    theta = result.x.reshape(shape).copy()
    diagnostics = {'lambda': float(lam), 'elapsed_seconds': time.monotonic() - start,
                   'attempts': attempts, 'gradient_inf': attempts[-1]['gradient_inf'],
                   'calls': calls[0], 'parameter_count': int(theta.size)}
    if progress:
        progress(diagnostics)
    return theta, diagnostics


def inverse_objective(offset, scores, y, w, inverse):
    logits = offset + inverse * scores
    normalizer = logsumexp(logits, axis=1)
    probability = np.exp(logits - normalizer[:, None])
    loss = float(np.sum(w * (normalizer - logits[np.arange(len(y)), y])))
    derivative = float(np.sum(w * (np.sum(probability * scores, axis=1) - scores[np.arange(len(y)), y])))
    return loss, derivative


def calibrate(offset, scores, y, w):
    lo, hi = 0.0, 1e4
    left = inverse_objective(offset, scores, y, w, lo)
    right = inverse_objective(offset, scores, y, w, hi)
    if left[1] >= 0:
        inverse, boundary, count = lo, 'lower', 0
    elif right[1] <= 0:
        inverse, boundary, count = hi, 'upper', 0
    else:
        for _ in range(80):
            middle = (lo + hi) / 2.0
            if inverse_objective(offset, scores, y, w, middle)[1] > 0:
                hi = middle
            else:
                lo = middle
        inverse, boundary, count = (lo + hi) / 2.0, 'interior', 80
    value, derivative = inverse_objective(offset, scores, y, w, inverse)
    return {'inverse': float(inverse), 'boundary': boundary, 'iterations': count,
            'nll': value, 'derivative_lower': left[1], 'derivative_upper': right[1],
            'derivative_final': derivative}


def probability(offset, scores, inverse):
    logits = np.asarray(offset, dtype=np.float64) + float(inverse) * np.asarray(scores, dtype=np.float64)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def mixture(p0, q, alpha):
    if alpha == 0:
        return np.asarray(p0).copy()
    p = (1.0 - float(alpha)) * np.asarray(p0, dtype=np.float64) + float(alpha) * q
    return p / p.sum(1, keepdims=True)


def nll(p, y, w):
    q = np.asarray(p)[np.arange(len(y)), y]
    if np.any(q <= 0):
        return float('inf')
    return float(np.sum(-np.log(q) * w))


def select(p0, offset, scores, y, w):
    baseline = nll(p0, y, w)
    need(math.isfinite(baseline), 'source support target probability must be positive')
    grid = [{'lambda': None, 'inverse': None, 'alpha': 0.0, 'nll': baseline}]
    temperatures = {}
    for lam in LAMBDAS:
        info = calibrate(offset, scores[lam], y, w)
        temperatures[str(lam)] = info
        q = probability(offset, scores[lam], info['inverse'])
        for alpha in ALPHAS[1:]:
            value = nll(mixture(p0, q, alpha), y, w)
            grid.append({'lambda': lam, 'inverse': info['inverse'], 'alpha': alpha,
                         'nll': value if math.isfinite(value) else None})
    finite = [row for row in grid if row['nll'] is not None]
    minimum = min(row['nll'] for row in finite)
    ties = [row for row in finite if row['nll'] <= minimum + 1e-12]
    winner = min(ties, key=lambda row: (row['alpha'], -(row['lambda'] or 0.0)))
    if baseline - winner['nll'] <= 1e-12:
        winner = grid[0]
    return {'winner': winner, 'grid': grid, 'calibration': temperatures,
            'baseline_nll': baseline, 'selection_weight': 'class_room',
            'calibration_and_selection_share_oof_rows': True}
