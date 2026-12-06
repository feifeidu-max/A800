#!/usr/bin/env python3
"""Small, support-only adapters around the sealed HOP3D ridge implementation."""
import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

LAMBDAS = (0.01, 0.1, 1.0)
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)
VARIANTS = ('source', 'point_uniform', 'class_only', 'full', 'no_temperature', 'no_source_fusion')


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load ' + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array_sha(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode('ascii'))
    h.update(json.dumps(a.shape).encode('ascii'))
    h.update(a.tobytes())
    return h.hexdigest()


def fit_weights(op, labels, groups, classes, mode):
    """Only ridge fitting changes; original selection weights remain untouched."""
    if mode == 'full':
        return op.training_weights(labels, groups, classes)
    y = op._labels(labels, len(labels), op._classes(classes))
    op._groups(groups, len(y))
    counts = np.bincount(y, minlength=classes)
    need(np.all(counts > 0), 'each class must be present in every training fold')
    if mode == 'point_uniform':
        weights = np.full(len(y), 1.0 / len(y), dtype=np.float64)
    elif mode == 'class_only':
        weights = 1.0 / (classes * counts[y].astype(np.float64))
    else:
        raise ValueError('unknown ridge fit weighting: ' + str(mode))
    need(abs(float(weights.sum(dtype=np.float64)) - 1.0) <= 1e-12, 'weight mass mismatch')
    return weights


@contextlib.contextmanager
def fitting_weights(op, mode):
    """Override the original module's sole weight hook only while fitting."""
    if mode == 'full':
        yield
        return
    original = op.training_weights
    def replacement(labels, groups, classes):
        return fit_weights_proxy(original, op, labels, groups, classes, mode)
    op.training_weights = replacement
    try:
        yield
    finally:
        op.training_weights = original


def fit_weights_proxy(original, op, labels, groups, classes, mode):
    # Never recurse through the patched training_weights function.
    need(mode in ('point_uniform', 'class_only'), 'unsupported fitting hook')
    return fit_weights(op, labels, groups, classes, mode)


def fit_support(op, bank, classes, fold_ids, mode):
    with fitting_weights(op, mode):
        fit = op.fit_oof(bank['feat'], bank['label'], bank['room'], classes, fold_ids=fold_ids)
    # This call is deliberately outside the hook: same selection objective for every row.
    selected = op.select_support(bank['p0'], fit['scores_by_lambda'], bank['label'], bank['room'], classes)
    if selected['alpha'] > 0:
        with fitting_weights(op, mode):
            final = op.fit_final(bank['feat'], bank['label'], bank['room'], classes, selected['lambda_rel'])
        B = final['B']
        final_info = {'lambda_abs': final['lambda_abs'], 'residual': final['residual'], 'fit_count': 1}
    else:
        B = np.zeros((256, classes), dtype=np.float64)
        final_info = {'lambda_abs': None, 'residual': None, 'fit_count': 0}
    selected.pop('oof_prob')
    selected.update(fold_strategy=fit['fold_strategy'], fold_groups=fit['fold_groups'],
                    fold_count=fit['fold_count'], folds=fit['folds'], fit_count=fit['fit_count'],
                    final=final_info, fit_weighting=mode,
                    selection_weighting='class_physical_scene_point',
                    fit_weights_sha256=array_sha(fit_weights(op, bank['label'], bank['room'], classes, mode)),
                    selection_weights_sha256=array_sha(op.training_weights(bank['label'], bank['room'], classes)))
    return selected, B, fit


def select_fixed(op, bank, classes, scores, mode):
    """Re-select using original support objective; source-only fallback prohibited for pure."""
    need(mode in ('no_temperature', 'no_source_fusion'), 'unknown fixed ablation')
    need(set(scores) == set(LAMBDAS), 'incorrect gamma grid')
    arrays = {v: op._scores(scores[v], classes) for v in LAMBDAS}
    shape = arrays[LAMBDAS[0]].shape
    need(all(s.shape == shape for s in arrays.values()), 'OOF score shapes mismatch')
    p = op._probabilities(bank['p0'], shape)
    y, w = op._labels_weights(bank['label'], op.training_weights(bank['label'], bank['room'], classes), *shape)
    baseline = op._nll(p, y, w)
    grid = [] if mode == 'no_source_fusion' else [
        {'lambda_rel': None, 'temperature': 1.0, 'alpha': 0.0, 'nll': baseline}]
    temps = {}
    for value in LAMBDAS:
        if mode == 'no_temperature':
            T = 1.0
        else:
            temps[value] = op.fit_temperature(arrays[value], y, w)
            T = temps[value]['temperature']
        for alpha in ((1.0,) if mode == 'no_source_fusion' else ALPHAS[1:]):
            # fit_temperature already computes the same weighted NLL in stable
            # log-sum-exp form.  alpha=1 must not round tiny true probabilities
            # to zero by materializing softmax before taking the logarithm.
            nll = (temps[value]['nll_after'] if mode == 'no_source_fusion' else
                   op._nll(op.mix(p, arrays[value], T, alpha), y, w))
            need(np.isfinite(nll), 'support NLL must be finite')
            grid.append({'lambda_rel': value, 'temperature': T, 'alpha': alpha, 'nll': nll})
    minimum = min(row['nll'] for row in grid)
    tied = [row for row in grid if row['nll'] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (row['alpha'], -(row['lambda_rel'] or 0.0)))
    if mode == 'no_temperature' and baseline - winner['nll'] <= 1e-12:
        winner = grid[0]
    if mode == 'no_source_fusion':
        need(winner['alpha'] == 1.0 and winner['lambda_rel'] is not None, 'pure selection fell back to source')
    else:
        need(winner['temperature'] == 1.0, 'temperature must be exactly one')
    return dict(winner, baseline_nll=baseline, selected_nll=winner['nll'],
                improvement=baseline - winner['nll'], grid=grid, temp_by_lambda=temps,
                temperature_fit_count=0 if mode == 'no_temperature' else 3,
                fit_weighting='full', selection_weighting='class_physical_scene_point',
                source_fallback_allowed=mode != 'no_source_fusion')


def self_test(source_root):
    op = load(Path(source_root) / 'bundle_v1/scannetpp_raw/operators.py', '_component_synthetic_op')
    support = load(Path(source_root) / 'bundle_v1/scannetpp_raw/support.py', '_component_synthetic_support')
    rng = np.random.default_rng(2307)
    y = np.repeat(np.arange(3, dtype=np.int64), [6, 8, 10])
    n = len(y)
    rooms = np.array(['room' + str(i % 3) for i in range(n)])
    bank = {'feat': (rng.normal(size=(n, 256)) + 0.02).astype(np.float32), 'label': y,
            'room': rooms, 'scene': np.array(['s' + str(i % 3) for i in range(n)]),
            'point_id': np.arange(n, dtype=np.int64), 'coord': rng.normal(size=(n, 3)).astype(np.float32)}
    p = rng.random((n, 3)) + 0.1
    bank['p0'] = (p / p.sum(1, keepdims=True)).astype(np.float64)
    folds = support.make_fold_ids(bank, 1)
    original_weights = op.training_weights(y, rooms, 3)
    need(np.array_equal(original_weights, fit_weights(op, y, rooms, 3, 'full')), 'full weights differ')
    uniform = fit_weights(op, y, rooms, 3, 'point_uniform')
    class_only = fit_weights(op, y, rooms, 3, 'class_only')
    need(np.all(uniform == 1.0 / n), 'uniform weights differ')
    need(np.allclose([class_only[y == c].sum() for c in range(3)], [1/3] * 3, atol=1e-15, rtol=0), 'class mass differs')
    need(all(abs(float(w.sum()) - 1) < 1e-12 for w in (uniform, class_only)), 'mass mismatch')
    direct = op.fit_oof(bank['feat'], y, rooms, 3, fold_ids=folds)
    selected, B, fitted = fit_support(op, bank, 3, folds, 'full')
    err = max(float(np.max(np.abs(direct['scores_by_lambda'][v] - fitted['scores_by_lambda'][v]))) for v in LAMBDAS)
    need(err == 0.0, 'full OOF proxy differs')
    need(direct['fold_groups'] == fitted['fold_groups'] and np.array_equal(folds, support.make_fold_ids(bank, 1)), 'fold identity')
    for mode in ('point_uniform', 'class_only'):
        alternative, _, fit = fit_support(op, bank, 3, folds, mode)
        need(fit['fold_groups'] == direct['fold_groups'] and fit['fold_strategy'] == direct['fold_strategy'], 'folds changed')
        need(alternative['selection_weights_sha256'] == array_sha(original_weights), 'selection objective changed')
    t1 = select_fixed(op, bank, 3, direct['scores_by_lambda'], 'no_temperature')
    pure = select_fixed(op, bank, 3, direct['scores_by_lambda'], 'no_source_fusion')
    need(t1['temperature'] == 1.0 and all(r['temperature'] == 1.0 for r in t1['grid']), 'T1 mismatch')
    need(pure['alpha'] == 1.0 and all(r['alpha'] == 1.0 for r in pure['grid']) and not pure['source_fallback_allowed'], 'pure alpha mismatch')
    p2 = np.roll(bank['p0'], 1, axis=1)
    need(np.array_equal(op.mix(bank['p0'], direct['scores_by_lambda'][pure['lambda_rel']], pure['temperature'], 1.0),
                        op.mix(p2, direct['scores_by_lambda'][pure['lambda_rel']], pure['temperature'], 1.0)), 'pure prediction depends on source')
    # Reproduce the extreme true-class underflow reported by independent audit.
    extreme = np.array([[-0.25, 0.25], [0.25, -0.25]], dtype=np.float64)
    extreme_y = np.array([0, 0], dtype=np.int64)
    tiny_weight = 0.325 / (0.5 * 2197.0)
    extreme_w = np.array([tiny_weight, 1.0 - tiny_weight], dtype=np.float64)
    centered = extreme - extreme.max(axis=1, keepdims=True)
    stable_loss, _ = op._objective_derivative(centered, extreme_y, extreme_w, 2197.0)
    legacy_prob = op.mix(np.full((2, 2), 0.5), extreme, 1.0 / 2197.0, 1.0)
    need(legacy_prob[0, 0] == 0.0 and np.isfinite(stable_loss)
         and abs(stable_loss - 0.325) < 1e-12, 'extreme stable NLL regression')
    # Drive the actual pure selection branch at that inverse temperature; it
    # must not call the probability-space mix during candidate ranking.
    tiny_bank = {'p0': np.full((2, 2), 0.5), 'label': np.array([0, 1]),
                 'room': np.array(['a', 'b'])}
    old_fit_temperature, old_mix = op.fit_temperature, op.mix
    def force_extreme(scores, labels, weights):
        c = scores - scores.max(axis=1, keepdims=True)
        nll, _ = op._objective_derivative(c, labels, weights, 2197.0)
        return {'temperature': 1.0 / 2197.0, 'nll_after': nll}
    def forbidden_mix(*args, **kwargs):
        raise AssertionError('pure selection must not materialize softmax')
    try:
        op.fit_temperature, op.mix = force_extreme, forbidden_mix
        extreme_pure = select_fixed(op, tiny_bank, 2, {v: extreme for v in LAMBDAS}, 'no_source_fusion')
    finally:
        op.fit_temperature, op.mix = old_fit_temperature, old_mix
    need(extreme_pure['alpha'] == 1.0 and all(np.isfinite(r['nll']) for r in extreme_pure['grid']),
         'extreme pure candidate selection failed')
    # Exact independently reported 5000-point regression, including actual T fit.
    n_reg = 5000
    y_reg = np.repeat(np.arange(2, dtype=np.int64), 2500)
    score_reg = np.full((n_reg, 2), -0.0005, dtype=np.float64)
    score_reg[np.arange(n_reg), y_reg] = 0.0005
    score_reg[0] = [-0.25, 0.25]
    bank_reg = {'p0': np.full((n_reg, 2), 0.5, dtype=np.float64), 'label': y_reg,
                'room': np.full(n_reg, 'r')}
    selected_reg = select_fixed(op, bank_reg, 2, {v: score_reg for v in LAMBDAS}, 'no_source_fusion')
    inverse_reg = 1.0 / selected_reg['temperature']
    need(abs(inverse_reg - 2197.002330419) < 1e-4
         and abs(selected_reg['selected_nll'] - 0.3250618991) < 1e-9
         and selected_reg['lambda_rel'] == 1.0 and selected_reg['alpha'] == 1.0
         and selected_reg['source_fallback_allowed'] is False
         and all(np.isfinite(r['nll']) for r in selected_reg['grid']), '5000-point pure regression')
    return {'status': 'pass', 'full_weight_exact': True, 'full_oof_max_abs': err,
            'uniform_and_class_mass': True, 'fold_ids_exact': True, 'selection_weights_fixed': True,
            'no_temperature_exact': t1['temperature'], 'pure_alpha_exact': pure['alpha'],
            'pure_independent_of_source': True, 'full_B_shape': list(B.shape),
            'extreme_inverse_temperature': 2197.0, 'extreme_true_probability_underflows': True,
            'extreme_stable_nll': stable_loss, 'extreme_pure_grid_finite': True,
            'reported_5000_inverse_temperature': inverse_reg,
            'reported_5000_nll': selected_reg['selected_nll'],
            'reported_5000_gamma': selected_reg['lambda_rel'],
            'reported_5000_alpha': selected_reg['alpha'],
            'reported_5000_source_fallback': selected_reg['source_fallback_allowed']}
