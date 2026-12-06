"""CPU readout core: weighting rules, closed-form ridge, OOF, calibration.

Mirrors the sealed 2026-11-09 operators (class -> physical room -> point weights,
lambda_abs = lambda_rel * trace(G) / 256, FP64, support-only selection) but makes
the weight rule and the penalty matrix explicit so that attribution controls and
anchor-derived structure can be compared under identical rules.
"""
import math

import numpy as np

DIM = 256
LAMBDAS = (0.01, 0.1, 1.0)
A13 = (0.0, 0.05, 0.1, 0.2, 0.4)
A22 = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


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


def system(x, labels, groups, classes, kind, penalty=None):
    w = weights(labels, groups, classes, kind)
    y = np.asarray(labels, dtype=np.int64)
    target = np.eye(classes, dtype=np.float64)[y]
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (target * w[:, None])
    trace = float(np.trace(gram))
    need(math.isfinite(trace) and trace > 0, "invalid gram trace")
    return gram, rhs, trace


def solve(gram, rhs, trace, lam_rel, penalty=None):
    d = gram.shape[0]
    lam_abs = float(lam_rel) * trace / d
    matrix = penalty if penalty is not None else np.eye(d, dtype=np.float64)
    need(matrix.shape == (d, d) and np.isfinite(matrix).all(), "invalid penalty matrix")
    need(float(np.linalg.eigvalsh(matrix).min()) > 0, "penalty must be positive definite")
    fitted = gram + lam_abs * matrix
    b = np.linalg.solve(fitted, rhs)
    residual = float(np.linalg.norm(fitted @ b - rhs) / max(np.linalg.norm(rhs), 1e-30))
    need(np.isfinite(b).all() and residual <= 1e-8, "invalid ridge solution")
    return b, lam_abs, residual


def fold_ids_from_rooms(groups):
    return np.asarray(groups)


def oof(x, labels, groups, classes, kind, fold_ids, penalty=None, lambdas=LAMBDAS):
    """Out-of-fold scores; every training fold recomputes weights from its own rows."""
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    split = np.asarray(fold_ids)
    scores = {lam: np.empty((len(x), classes), dtype=np.float64) for lam in lambdas}
    rows = []
    for fold in np.unique(split):
        keep = split != fold
        need(keep.any(), "empty training fold")
        gram, rhs, trace = system(x[keep], y[keep], g[keep], classes, kind, penalty)
        held = np.flatnonzero(~keep)
        for lam in lambdas:
            b, lam_abs, residual = solve(gram, rhs, trace, lam, penalty)
            scores[lam][held] = x[held] @ b
            rows.append(dict(fold=str(fold), lambda_rel=float(lam), lambda_abs=lam_abs,
                             residual=residual, train=int(keep.sum()), held=int(len(held))))
    return dict(scores=scores, folds=rows, fold_strategy="physical_group_loo"
                if fold_ids is groups else "authorized_support_point_split")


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


def select(p0, scores_by_lambda, labels, groups, classes, alphas=A13, eval_kind="class_room"):
    """Support-only selection over the declared candidate grid."""
    need(set(scores_by_lambda) == set(LAMBDAS), "scores must cover the three lambdas")
    p = np.asarray(p0, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    we = weights(labels, groups, classes, eval_kind)
    baseline = nll(p, y, we)
    grid = [dict(lambda_rel=None, temperature=None, alpha=0.0, nll=baseline)]
    temperatures = {}
    for lam in LAMBDAS:
        summary = fit_temperature(scores_by_lambda[lam], y, we)
        temperatures[float(lam)] = summary
        for alpha in alphas:
            if alpha == 0:
                continue
            prob = mix(p, scores_by_lambda[lam], summary["temperature"], alpha)
            grid.append(dict(lambda_rel=float(lam), temperature=summary["temperature"],
                             alpha=float(alpha), nll=nll(prob, y, we)))
    minimum = min(row["nll"] for row in grid)
    tied = [row for row in grid if row["nll"] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (row["alpha"], -(row["lambda_rel"] or 0.0)))
    if baseline - winner["nll"] <= 1e-12:
        winner = grid[0]
    return dict(lambda_rel=winner["lambda_rel"], temperature=winner["temperature"],
                alpha=winner["alpha"], baseline_nll=baseline, selected_nll=winner["nll"],
                improvement=baseline - winner["nll"], grid=grid, temp_by_lambda=temperatures,
                eval_weight_rule=eval_kind, alpha_grid=list(alphas))


def prototype_bank(x, labels, groups, classes, kind):
    """Class means under the declared evidence rule (room-balanced inside a class)."""
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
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


# ---------------------------------------------------------------------------
# Consensus-anchor mechanisms (stage 2). Two deliberately different uses:
#   anchor_mix   -- anchors vote directly as extra supervised rows (control)
#   anchor_struct-- anchors only shape the ridge penalty, support keeps the target
# ---------------------------------------------------------------------------

def anchor_weights(labels, parents, conf, classes):
    """Equal weight per class, then per physical parent, then confidence within."""
    y = np.asarray(labels)
    p = np.asarray(parents)
    c = np.asarray(conf, dtype=np.float64)
    need(y.shape == p.shape == c.shape, "anchor field shapes")
    w = np.zeros(len(y), dtype=np.float64)
    for cls in range(classes):
        rows = np.flatnonzero(y == cls)
        if not len(rows):
            continue
        _, inverse, counts = np.unique(p[rows], return_inverse=True, return_counts=True)
        base = 1.0 / (classes * len(counts) * counts[inverse])
        inner = np.maximum(c[rows], 0.0)
        if inner.sum() <= 0:
            # Stored confidence of zero means "no confidence information", not
            # "unreliable": fall back to equal weights inside the class instead
            # of erasing the class from the prior.
            inner = np.ones(len(rows), dtype=np.float64)
        w[rows] = base * inner / inner.sum()
    return w


def anchor_system(feat, labels, parents, conf, classes):
    w = anchor_weights(labels, parents, conf, classes)
    y = np.asarray(labels, dtype=np.int64)
    target = np.eye(classes, dtype=np.float64)[y]
    gram = feat.T @ (feat * w[:, None])
    rhs = feat.T @ (target * w[:, None])
    return gram, rhs


def oof_anchor_mix(x, y, g, classes, kind, folds, afeat, alabel, aparent, aconf,
                   betas=(0.0, 0.25, 0.5), lambdas=LAMBDAS):
    """Out-of-fold scores when anchors are fused as extra weighted supervision.

    Anchors are fixed prior data and are never held out; support rows are.
    """
    a_gram, a_rhs = anchor_system(afeat, alabel, aparent, aconf, classes)
    out = {}
    rows = []
    for beta in betas:
        scores = {lam: np.empty((len(x), classes), dtype=np.float64) for lam in lambdas}
        for fold in np.unique(folds):
            keep = folds != fold
            s_gram, s_rhs, _ = system(x[keep], y[keep], g[keep], classes, kind)
            gram = (1.0 - beta) * s_gram + beta * a_gram
            rhs = (1.0 - beta) * s_rhs + beta * a_rhs
            trace = float(np.trace(gram))
            need(trace > 0 and np.isfinite(trace), "invalid mixed gram")
            held = np.flatnonzero(~keep)
            for lam in lambdas:
                b, lam_abs, residual = solve(gram, rhs, trace, lam)
                scores[lam][held] = x[held] @ b
                rows.append(dict(beta=float(beta), fold=str(fold), lambda_rel=float(lam),
                                 lambda_abs=lam_abs, residual=residual))
        for lam in lambdas:
            out[("b%.3f" % beta, lam)] = scores[lam]
    return dict(scores=out, folds=rows)


def structure_matrix(feat, labels, parents, conf, classes, min_parents=2):
    """Class-balanced, parent-balanced between-parent scatter of anchor features."""
    y = np.asarray(labels)
    p = np.asarray(parents)
    c = np.maximum(np.asarray(conf, dtype=np.float64), 0.0)
    d = feat.shape[1]
    total = np.zeros((d, d), dtype=np.float64)
    used = []
    for cls in range(classes):
        rows = np.flatnonzero(y == cls)
        if not len(rows):
            continue
        uniq = np.unique(p[rows])
        if len(uniq) < min_parents:
            continue
        means = []
        for group in uniq:
            sel = rows[p[rows] == group]
            mass = c[sel]
            if mass.sum() <= 0:
                mass = np.ones(len(sel), dtype=np.float64)
            means.append((feat[sel] * (mass / mass.sum())[:, None]).sum(axis=0))
        means = np.asarray(means)
        centre = means.mean(axis=0)
        delta = means - centre
        total += (delta.T @ delta) / len(uniq)
        used.append(int(cls))
    need(used, "no class has enough anchor parents for a structure matrix")
    return total / len(used), used


def structure_penalty(matrix, eta, d):
    """Constant-trace blend of the identity and the normalised anchor scatter."""
    need(0.0 <= eta < 1.0, "eta must lie in [0,1)")
    trace = float(np.trace(matrix))
    if trace <= 0 or not np.isfinite(trace):
        return np.eye(d, dtype=np.float64), False
    normalised = d * matrix / trace
    return (1.0 - eta) * np.eye(d, dtype=np.float64) + eta * normalised, True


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
