"""CPU readout core for the decision-repair stage.

The weighting, closed-form ridge, out-of-fold, temperature and fusion operators are
copied verbatim from the parity-checked 2026-11-11 implementation so that every new
variant differs from the sealed raw pipeline only by its declared factor:

  * which evidence rule builds the system (uniform / class / class_room)
  * whether the support-side selection weight is class_room or uniform
  * the declared alpha grid
  * a derived no-temperature control
  * a source-only calibration control

Nothing here reads query labels.
"""
import math

import numpy as np

DIM = 256
LAMBDAS = (0.01, 0.1, 1.0)
A1 = (1.0,)
A13 = (0.0, 0.05, 0.1, 0.2, 0.4)
A22 = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
GRIDS = {"A1": A1, "A13": A13, "A22": A22}


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def normalize(w):
    w = np.asarray(w, dtype=np.float64)
    need(np.isfinite(w).all() and np.all(w >= 0) and w.sum() > 0, "invalid weights")
    return w / w.sum(dtype=np.float64)


def weights(labels, groups, classes, kind):
    """Return normalized point weights for a declared evidence rule."""
    y = np.asarray(labels)
    g = np.asarray(groups)
    need(y.ndim == 1 and g.shape == y.shape, "label/group shape")
    w = np.zeros(len(y), dtype=np.float64)
    if kind == "uniform":
        w[:] = 1.0 / len(y)
        return normalize(w)
    if kind in ("class", "class_room"):
        for cls in range(classes):
            rows = np.flatnonzero(y == cls)
            need(len(rows) > 0, "every class must have support")
            if kind == "class":
                w[rows] = 1.0 / (classes * len(rows))
            else:
                _, inverse, counts = np.unique(g[rows], return_inverse=True, return_counts=True)
                w[rows] = 1.0 / (classes * len(counts) * counts[inverse])
        return normalize(w)
    raise ValueError("unknown weight rule: " + str(kind))


def system(x, labels, groups, classes, kind):
    w = weights(labels, groups, classes, kind)
    y = np.asarray(labels, dtype=np.int64)
    target = np.eye(classes, dtype=np.float64)[y]
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (target * w[:, None])
    trace = float(np.trace(gram))
    need(math.isfinite(trace) and trace > 0, "invalid gram trace")
    return gram, rhs, trace


def solve(gram, rhs, trace, lam_rel):
    d = gram.shape[0]
    lam_abs = float(lam_rel) * trace / d
    fitted = gram + lam_abs * np.eye(d, dtype=np.float64)
    b = np.linalg.solve(fitted, rhs)
    residual = float(np.linalg.norm(fitted @ b - rhs) / max(np.linalg.norm(rhs), 1e-30))
    need(np.isfinite(b).all() and residual <= 1e-8, "invalid ridge solution")
    return b, lam_abs, residual


def oof(x, labels, groups, classes, kind, fold_ids, lambdas=LAMBDAS):
    """Out-of-fold scores; every training fold recomputes weights from its own rows."""
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    split = np.asarray(fold_ids)
    scores = {lam: np.empty((len(x), classes), dtype=np.float64) for lam in lambdas}
    rows = []
    for fold in np.unique(split):
        keep = split != fold
        need(keep.any(), "empty training fold")
        gram, rhs, trace = system(x[keep], y[keep], g[keep], classes, kind)
        held = np.flatnonzero(~keep)
        for lam in lambdas:
            b, lam_abs, residual = solve(gram, rhs, trace, lam)
            scores[lam][held] = x[held] @ b
            rows.append(dict(fold=str(fold), lambda_rel=float(lam), lambda_abs=lam_abs,
                             residual=residual, train=int(keep.sum()), held=int(len(held))))
    return dict(scores=scores, folds=rows,
                fold_strategy="physical_group_loo" if fold_ids is groups
                else "authorized_support_point_split")


def centering_max(scores):
    return scores - scores.max(axis=1, keepdims=True)


def objective(centered, labels, weights_eval, inverse):
    scaled = centered * inverse
    need(np.isfinite(scaled).all(), "non-finite scaled scores")
    exponent = np.exp(scaled)
    normalizer = exponent.sum(axis=1, dtype=np.float64)
    true = centered[np.arange(len(centered)), labels]
    loss = float(np.sum(weights_eval * (np.log(normalizer) - inverse * true), dtype=np.float64))
    expected = (exponent * centered).sum(axis=1, dtype=np.float64) / normalizer
    derivative = float(np.sum(weights_eval * (expected - true), dtype=np.float64))
    need(math.isfinite(loss) and math.isfinite(derivative), "invalid temperature objective")
    return loss, derivative


def fit_temperature(scores, labels, weights_eval):
    y = np.asarray(labels, dtype=np.int64)
    w = normalize(weights_eval)
    centered = centering_max(np.asarray(scores, dtype=np.float64))
    before, _ = objective(centered, y, w, 1.0)
    _, lower = objective(centered, y, w, 1e-4)
    _, upper = objective(centered, y, w, 1e4)
    lo, hi = 1e-4, 1e4
    if lower >= 0:
        inverse, boundary, iterations = lo, "lower", 0
    elif upper <= 0:
        inverse, boundary, iterations = hi, "upper", 0
    else:
        for _ in range(80):
            mid = lo + (hi - lo) / 2.0
            _, derivative = objective(centered, y, w, mid)
            if derivative > 0:
                hi = mid
            else:
                lo = mid
        inverse, boundary, iterations = lo + (hi - lo) / 2.0, "interior", 80
    after, final = objective(centered, y, w, inverse)
    return dict(temperature=1.0 / inverse, inverse_temperature=inverse, nll_before_T1=before,
                nll_after=after, derivative_lower=lower, derivative_upper=upper,
                derivative_final=final, boundary=boundary, iterations=iterations)


def mix(p0, scores, temperature, alpha):
    p = np.asarray(p0, dtype=np.float64)
    if alpha == 0:
        return p.copy()
    need(temperature is not None and math.isfinite(float(temperature)) and float(temperature) > 0,
         "invalid temperature")
    centered = centering_max(np.asarray(scores, dtype=np.float64))
    exponent = np.exp(centered / float(temperature))
    distribution = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
    mixed = (1.0 - float(alpha)) * p + float(alpha) * distribution
    mass = mixed.sum(axis=1, keepdims=True, dtype=np.float64)
    need(mixed.shape == p.shape and np.isfinite(mixed).all() and np.all(mass > 0), "invalid mixture")
    return mixed / mass


def nll(prob, labels, weights_eval):
    p = np.asarray(prob, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    selected = p[np.arange(len(p)), y]
    need(np.all(selected > 0), "support target probability must be positive")
    return float(np.sum(-np.log(selected) * normalize(weights_eval), dtype=np.float64))


def select_multi(p0, scores_by_system, labels, groups, classes, alphas=A22,
                 eval_kind="class_room"):
    """Support-only selection across (system, lambda) x alpha candidates."""
    p = np.asarray(p0, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    we = weights(labels, groups, classes, eval_kind)
    baseline = nll(p, y, we)
    grid = [dict(system=None, lambda_rel=None, temperature=None, alpha=0.0, nll=baseline)]
    temperatures = {}
    for key in sorted(scores_by_system, key=lambda k: (str(k[0]), float(k[1]))):
        summary = fit_temperature(scores_by_system[key], y, we)
        temperatures["%s|%.3f" % (key[0], key[1])] = summary
        for alpha in alphas:
            if alpha == 0:
                continue
            prob = mix(p, scores_by_system[key], summary["temperature"], alpha)
            grid.append(dict(system=str(key[0]), lambda_rel=float(key[1]),
                             temperature=summary["temperature"], alpha=float(alpha),
                             nll=nll(prob, y, we)))
    minimum = min(row["nll"] for row in grid)
    tied = [row for row in grid if row["nll"] <= minimum + 1e-12]
    order = {tag: i for i, tag in enumerate(sorted({str(k[0]) for k in scores_by_system}))}
    winner = min(tied, key=lambda row: (row["alpha"], order.get(row["system"] or "", 0),
                                        -(row["lambda_rel"] or 0.0)))
    if baseline - winner["nll"] <= 1e-12:
        winner = grid[0]
    return dict(system=winner["system"], lambda_rel=winner["lambda_rel"],
                temperature=winner["temperature"], alpha=winner["alpha"],
                baseline_nll=baseline, selected_nll=winner["nll"],
                improvement=baseline - winner["nll"], grid=grid,
                temp_by_system=temperatures, eval_weight_rule=eval_kind,
                alpha_grid=list(alphas))


def prototype_bank(x, labels, groups, classes, kind):
    """Class means under the declared evidence rule (room-balanced inside a class)."""
    y = np.asarray(labels, dtype=np.int64)
    w = weights(labels, groups, classes, kind)
    means = np.zeros((classes, x.shape[1]), dtype=np.float64)
    for cls in range(classes):
        rows = y == cls
        need(rows.any(), "class without support")
        mass = w[rows]
        means[cls] = (x[rows] * mass[:, None]).sum(axis=0) / mass.sum()
    return means


def prototype_scores(x, means):
    x = np.asarray(x, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    sq = (x * x).sum(axis=1)[:, None] - 2.0 * x @ means.T + (means * means).sum(axis=1)[None, :]
    need(np.isfinite(sq).all(), "prototype scores must be finite")
    return -sq


def calibrated_prob(p0, tau, delta, num_base):
    """Source-only temperature plus a Base/Novel log-bias; identity at tau=1, delta=0."""
    p = np.asarray(p0, dtype=np.float64)
    need(float(tau) > 0 and len(p.shape) == 2 and p.shape[1] > num_base, "invalid calibration input")
    powered = np.power(p, 1.0 / float(tau))
    gain = np.ones_like(powered)
    gain[:, num_base:] = math.exp(float(delta))
    out = powered * gain
    mass = out.sum(axis=1, keepdims=True, dtype=np.float64)
    need(np.isfinite(out).all() and np.all(mass > 0), "invalid calibrated probability")
    return out / mass


def select_calibrated(p0, labels, groups, classes, num_base, taus, deltas,
                      eval_kind="class_room"):
    """Support-only selection over a fixed source-calibration grid."""
    p = np.asarray(p0, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    we = weights(labels, groups, classes, eval_kind)
    baseline = nll(p, y, we)
    grid = []
    for tau in taus:
        for delta in deltas:
            prob = calibrated_prob(p, tau, delta, num_base)
            grid.append(dict(tau=float(tau), delta=float(delta), nll=nll(prob, y, we)))
    minimum = min(row["nll"] for row in grid)
    tied = [row for row in grid if row["nll"] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (abs(row["delta"]), abs(row["tau"] - 1.0), row["tau"]))
    if baseline - winner["nll"] <= 1e-12:
        winner = dict(tau=1.0, delta=0.0, nll=baseline)
    return dict(tau=winner["tau"], delta=winner["delta"], baseline_nll=baseline,
                selected_nll=winner["nll"], improvement=baseline - winner["nll"],
                grid=grid, eval_weight_rule=eval_kind)
