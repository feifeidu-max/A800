"""Numerical preflight and first real physical-parent-fold timing; reads no query GT."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'code_v1'))
import numpy as np
import core
import common
from fit import VARIANTS


def main():
    output = ROOT / 'preflight/numerical_preflight.json'
    common.need(not output.exists(), 'refuse existing preflight')
    device = common.setup_gpu()
    rng = np.random.default_rng(20261112)
    n, d, c = 60, 5, 4
    x = rng.normal(size=(n, d))
    y = np.tile(np.arange(c), n // c)
    g = np.asarray(['g%d' % i for i in range(n)])
    w = core.weights(y, g, c, 'class_room')
    z, scale = core.design(x, w)
    p0 = rng.uniform(0.1, 1.0, size=(n, c))
    p0 = p0 / p0.sum(1, keepdims=True)
    offset = core.source_offset(p0)
    theta = rng.normal(scale=0.01, size=(d + 1, c))
    value, grad = core.objective_numpy(theta.ravel(), z, offset, y, w, 0.01)
    errors = []
    for index in range(theta.size):
        h = 1e-6
        plus, minus = theta.ravel().copy(), theta.ravel().copy()
        plus[index] += h
        minus[index] -= h
        finite = (core.objective_numpy(plus, z, offset, y, w, 0.01)[0] -
                  core.objective_numpy(minus, z, offset, y, w, 0.01)[0]) / (2 * h)
        errors.append(abs(finite - grad[index]))
    common.need(max(errors) < 1e-7, 'finite-difference gradient')
    cpu, diag_cpu = core.fit(z, offset, y, w, 0.01, device='cpu')
    gpu, diag_gpu = core.fit(z, offset, y, w, 0.01, device=device)
    score_error = float(np.max(np.abs(z @ cpu - z @ gpu)))
    common.need(score_error <= 2e-4, 'CPU/GPU minimizer discrepancy')
    other, diag_other = core.fit(z, offset, y, w, 0.01,
                                 initial=rng.normal(scale=0.05, size=cpu.shape), device='cpu')
    common.need(abs(diag_cpu['attempts'][-1]['objective'] - diag_other['attempts'][-1]['objective']) < 1e-9,
                'different initialization objective discrepancy')
    identity = core.probability(offset, np.zeros_like(offset), 1.0)
    common.need(np.max(np.abs(identity - p0)) < 1e-12, 'zero residual endpoint')
    original = p0.astype(np.float32)
    common.need(np.array_equal(core.mixture(original, identity, 0), original), 'alpha zero exact copy')
    cal = core.calibrate(offset, z @ gpu, y, w)
    derivs = [core.inverse_objective(offset, z @ gpu, y, w, u)[1] for u in (0, 0.1, 1, 10)]
    common.need(np.all(np.diff(derivs) >= -1e-10), 'inverse temperature derivative monotonicity')
    result = {'passed': True, 'gradient_max_error': max(errors), 'cpu_gpu_scores_max_error': score_error,
              'initialization_objective_difference': abs(diag_cpu['attempts'][-1]['objective'] -
                                                        diag_other['attempts'][-1]['objective']),
              'calibration': cal, 'real_fold_timings': {}, 'query_gt_read': False}
    inventory = common.read_json(ROOT / 'preflight/asset_inventory.json')
    for key, asset in inventory['assets'].items():
        with np.load(str(Path(asset['support_dir']) / 'bank.npz'), allow_pickle=False) as bank:
            xx = np.asarray(bank['feat'], dtype=np.float64)
            yy = np.asarray(bank['label'], dtype=np.int64)
            gg = np.asarray(bank['room'])
            pp = np.asarray(bank['p0'], dtype=np.float64)
        fold = sorted(np.unique(gg))[0]
        keep = gg != fold
        common.need(not set(gg[keep]) & set(gg[~keep]), 'parent overlap')
        cc = pp.shape[1]
        lp = core.source_offset(pp)
        rows = []
        for variant in VARIANTS:
            ww = core.weights(yy[keep], gg[keep], cc, variant['weight'])
            zz, sc = core.design(xx[keep], ww, variant['bias_only'])
            oo = lp[keep] if variant['offset'] == 'source' else np.zeros_like(lp[keep])
            initial = None
            timings = []
            for lam in sorted(core.LAMBDAS, reverse=True):
                params, info = core.fit(zz, oo, yy[keep], ww, lam, initial=initial, device=device)
                timings.append(info)
                initial = params
            rows.append({'variant': variant['name'], 'scale': sc, 'timings': timings})
            print('preflight %s %s all lambdas done' % (key, variant['name']), flush=True)
        seconds = sum(t['elapsed_seconds'] for row in rows for t in row['timings'])
        estimate = seconds * len(np.unique(gg))
        result['real_fold_timings'][key] = {'fold': str(fold), 'fold_count': len(np.unique(gg)),
                                          'seconds': seconds, 'estimated_fit_seconds': estimate,
                                          'variants': rows}
        common.need(estimate < 8 * 3600, 'one-key fit estimate exceeds 8 GPU hours')
    common.write_json(output, result)
    print(json.dumps({'passed': True, 'gradient_error': max(errors),
                      'cpu_gpu_error': score_error,
                      'eta_seconds': {k: v['estimated_fit_seconds'] for k,v in result['real_fold_timings'].items()}},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
