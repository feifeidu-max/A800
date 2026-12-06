#!/usr/bin/env python3
"""Restricted original-head MAP/Laplace operators; synthetic/caller data only.

eta uses a caller-frozen orthonormal basis: base columns 0:2, novel 2:92.
Point weights and positive prior precision are explicit; their scale is never
normalized or tuned. Each point's weight is divided among its actual visits.
"""
import time
import numpy as np
import scipy
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc

DIM, CHUNK, SAMPLES, SEED = 92, 256, 128, 20261107
OPTIONS = dict(maxiter=100, gtol=1e-6, ftol=1e-12)


class FitFailure(RuntimeError):
    pass


def noop():
    pass


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def _data(base, novel, z0, visit_row, check):
    b, n, z, row = (np.asarray(v) for v in (base, novel, z0, visit_row))
    v = len(z)
    require(v > 0 and z.shape == (v, 57) and b.shape == (v, 12, 2)
            and n.shape == (v, 45, 90), 'expected base[V,12,2], novel[V,45,90], z0[V,57]')
    require(all(a.dtype.kind == 'f' for a in (b, n, z)), 'real floating features/logits required')
    require(row.shape == (v,) and row.dtype.kind in 'iu' and np.all(row >= 0)
            and int(row.max()) < v, 'visit_row must index dense visited point rows')
    row = row.astype(np.int64, copy=False)
    counts = np.bincount(row)
    require(np.all(counts > 0), 'missing point visits; caller must remap selected point rows')
    for start in range(0, v, CHUNK):
        check()
        require(all(np.isfinite(a[start:start + CHUNK]).all() for a in (b, n, z)), 'nonfinite inputs')
    return b, n, z, row, counts


def _eta(eta):
    value = np.asarray(eta, dtype=np.float64)
    require(value.shape == (DIM,) and np.isfinite(value).all(), 'eta must be finite [92]')
    return value


def _training(data, labels, weights, prior_precision):
    row, counts = data[3:]
    y, w = np.asarray(labels), np.asarray(weights)
    require(y.shape == counts.shape and y.dtype.kind in 'iu' and np.all((y >= 0) & (y < 57)),
            'point_labels must be caller-authorized integer labels [P] in 0..56')
    require(w.shape == counts.shape and w.dtype.kind in 'fiu' and np.isfinite(w).all()
            and np.all(w >= 0) and np.any(w > 0), 'point_weights must be finite nonnegative with positive mass')
    require(not isinstance(prior_precision, (bool, np.bool_)) and np.ndim(prior_precision) == 0
            and np.isfinite(prior_precision) and prior_precision > 0, 'positive explicit prior precision required')
    visit_weights = w.astype(np.float64)[row] / counts[row]
    require(np.isfinite(visit_weights).all() and np.isfinite(w.sum(dtype=np.float64)), 'nonfinite weight mass')
    return y[row].astype(np.int64), visit_weights, float(prior_precision)


def _chunks(data, eta, check):
    base, novel, z0 = data[:3]
    for start in range(0, len(z0), CHUNK):
        check()
        stop = min(start + CHUNK, len(z0))
        b, n = base[start:stop].astype(np.float64), novel[start:stop].astype(np.float64)
        logits = z0[start:stop].astype(np.float64).copy()
        logits[:, :12] += np.einsum('vck,k->vc', b, eta[:2], optimize=True)
        logits[:, 12:] += np.einsum('vck,k->vc', n, eta[2:], optimize=True)
        require(np.isfinite(logits).all(), 'nonfinite restricted logits')
        yield start, stop, b, n, logits


def _objective(eta, data, train, check):
    eta = _eta(eta)
    labels, weights, precision = train
    value, grad = .5 * precision * float(eta @ eta), precision * eta.copy()
    for start, stop, b, n, logits in _chunks(data, eta, check):
        normalizer = logsumexp(logits, axis=1)
        w, y = weights[start:stop], labels[start:stop]
        value += float(w @ (normalizer - logits[np.arange(stop - start), y]))
        residual = np.exp(logits - normalizer[:, None])
        residual[np.arange(stop - start), y] -= 1
        residual *= w[:, None]
        grad[:2] += np.einsum('vc,vck->k', residual[:, :12], b, optimize=True)
        grad[2:] += np.einsum('vc,vck->k', residual[:, 12:], n, optimize=True)
    check()
    require(np.isfinite(value) and np.isfinite(grad).all(), 'nonfinite objective/gradient')
    return value, grad


def objective_gradient(eta, base, novel, z0, visit_row, point_labels, point_weights,
                       prior_precision, *, deadline_check=noop):
    data = _data(base, novel, z0, visit_row, deadline_check)
    return _objective(eta, data, _training(data, point_labels, point_weights, prior_precision), deadline_check)


def _hessian(eta, data, train, check):
    weights, precision = train[1:]
    hessian = precision * np.eye(DIM)
    for start, stop, b, n, logits in _chunks(data, _eta(eta), check):
        p = np.exp(logits - logsumexp(logits, axis=1)[:, None])
        w = weights[start:stop]
        xb = (b * np.sqrt(w[:, None] * p[:, :12])[:, :, None]).reshape(-1, 2)
        xn = (n * np.sqrt(w[:, None] * p[:, 12:])[:, :, None]).reshape(-1, 90)
        hessian[:2, :2] += xb.T @ xb
        hessian[2:, 2:] += xn.T @ xn
        mean_j = np.concatenate((np.einsum('vc,vck->vk', p[:, :12], b, optimize=True),
                                 np.einsum('vc,vck->vk', p[:, 12:], n, optimize=True)), axis=1)
        mean_j *= np.sqrt(w)[:, None]
        hessian -= mean_j.T @ mean_j  # Includes base/novel cross curvature.
    check()
    hessian = .5 * (hessian + hessian.T)
    require(np.isfinite(hessian).all(), 'nonfinite Hessian')
    try:
        np.linalg.cholesky(hessian)
    except np.linalg.LinAlgError as error:
        raise FitFailure('exact CE Hessian is not positive definite; no jitter/retry') from error
    return hessian


def exact_hessian(eta, base, novel, z0, visit_row, point_labels, point_weights,
                  prior_precision, *, deadline_check=noop):
    data = _data(base, novel, z0, visit_row, deadline_check)
    return _hessian(eta, data, _training(data, point_labels, point_weights, prior_precision), deadline_check)


def fit_map(base, novel, z0, visit_row, point_labels, point_weights,
            prior_precision, *, deadline_check=noop):
    """Strictly convex visit CE + Gaussian prior; failed convergence raises.

    z0 is the actual source anchor, not recomputed from mean point features.
    This function performs supervised fitting, not zero-training adaptation.
    """
    started = time.perf_counter()
    data = _data(base, novel, z0, visit_row, deadline_check)
    train = _training(data, point_labels, point_weights, prior_precision)
    result = minimize(lambda eta: _objective(eta, data, train, deadline_check),
                      np.zeros(DIM), method='L-BFGS-B', jac=True,
                      callback=lambda eta: deadline_check(), options=dict(OPTIONS))
    deadline_check()
    value, gradient = _objective(result.x, data, train, deadline_check)
    maximum = float(np.max(np.abs(gradient)))
    if not result.success or result.status != 0 or result.nit > 100 or maximum > 1e-5:
        raise FitFailure('MAP not converged: status=%s nit=%s maxabsgrad=%g message=%s' %
                         (result.status, result.nit, maximum, result.message))
    fitted = time.perf_counter()
    hessian = _hessian(result.x, data, train, deadline_check)
    curved = time.perf_counter()
    try:
        covariance = cho_solve((np.linalg.cholesky(hessian), True), np.eye(DIM), check_finite=True)
    except np.linalg.LinAlgError as error:
        raise FitFailure('posterior Cholesky failed; no diagonal fallback') from error
    covariance = .5 * (covariance + covariance.T)
    require(np.isfinite(covariance).all(), 'nonfinite posterior covariance')
    deadline_check()
    return dict(eta=_eta(result.x).copy(), hessian=hessian, covariance=covariance,
                converged=True, objective=value, maxabs_gradient=maximum,
                iterations=int(result.nit), evaluations=int(result.nfev), status=int(result.status),
                optimizer_message=str(result.message), options=dict(OPTIONS), prior_precision=train[2],
                total_effective_weight=float(np.asarray(point_weights).sum(dtype=np.float64)),
                points=len(data[4]), visits=len(data[3]),
                timing=dict(map_seconds=fitted - started, hessian_seconds=curved - fitted,
                            covariance_seconds=time.perf_counter() - curved,
                            total_seconds=time.perf_counter() - started))


def sobol_normals():
    """64 scrambled Sobol normals followed by their negatives, in fixed eta basis."""
    uniform = qmc.Sobol(d=DIM, scramble=True, seed=SEED).random_base2(m=6)
    require(np.all((uniform > 0) & (uniform < 1)), 'Sobol endpoint; no clipping/reseed fallback')
    normal = ndtri(uniform)
    return np.concatenate((normal, -normal), axis=0)


def parameter_samples(eta, covariance, *, diagonal=False):
    eta, covariance = _eta(eta), np.asarray(covariance, dtype=np.float64)
    require(type(diagonal) is bool and covariance.shape == (DIM, DIM) and np.isfinite(covariance).all()
            and np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-12), 'finite symmetric covariance required')
    try:
        factor = np.linalg.cholesky(.5 * (covariance + covariance.T))
    except np.linalg.LinAlgError as error:
        raise FitFailure('sampling covariance not positive definite; no jitter') from error
    if diagonal:
        factor = np.diag(np.sqrt(np.diag(covariance)))  # Same MAP and marginal eta variances.
    return eta[None, :] + sobol_normals() @ factor.T


def posterior_predict(base, novel, z0, visit_row, eta, covariance=None, *,
                      diagonal=False, deadline_check=noop):
    """Same parameter samples for every class/visit; softmax before point aggregation.

    covariance=None is the deterministic same-MAP control. Diagonalization is in
    the caller-frozen eta basis, never in class logits or inverse Hessian diagonal.
    """
    started = time.perf_counter()
    data = _data(base, novel, z0, visit_row, deadline_check)
    eta = _eta(eta)
    require(type(diagonal) is bool and (covariance is not None or not diagonal), 'diagonal needs full covariance')
    samples = eta[None, :] if covariance is None else parameter_samples(eta, covariance, diagonal=diagonal)
    visit_prob = np.empty((len(data[2]), 57), dtype=np.float64)
    for start in range(0, len(visit_prob), CHUNK):
        deadline_check()
        stop = min(start + CHUNK, len(visit_prob))
        b, n = data[0][start:stop].astype(np.float64), data[1][start:stop].astype(np.float64)
        logits = np.empty((len(samples), stop - start, 57), dtype=np.float64)
        logits[:, :, :12] = data[2][None, start:stop, :12] + np.einsum('vck,sk->svc', b, samples[:, :2], optimize=True)
        logits[:, :, 12:] = data[2][None, start:stop, 12:] + np.einsum('vck,sk->svc', n, samples[:, 2:], optimize=True)
        require(np.isfinite(logits).all(), 'nonfinite predictive logits')
        logits -= logits.max(axis=2, keepdims=True)
        probability = np.exp(logits)
        probability /= probability.sum(axis=2, keepdims=True)
        visit_prob[start:stop] = probability.mean(axis=0)
    prob = np.zeros((len(data[4]), 57), dtype=np.float64)
    np.add.at(prob, data[3], visit_prob)
    prob /= prob.sum(axis=1, keepdims=True)
    require(np.isfinite(prob).all(), 'nonfinite point prediction')
    deadline_check()
    return dict(prob=prob, visit_prob=visit_prob, visits=data[4].copy(), sample_count=len(samples),
                diagonal_eta_covariance=diagonal, sobol_seed=SEED if covariance is not None else None,
                numpy_version=np.__version__, scipy_version=scipy.__version__,
                elapsed_seconds=time.perf_counter() - started)
