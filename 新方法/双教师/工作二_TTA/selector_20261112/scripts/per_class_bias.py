"""Does a per-class decision bias help macro-IoU, and is the bias stable across folds?

Support-side only. Class IoU is always computed over ALL rows of the evaluated
subset, so false positives on other classes count against the class. For each
class a scalar offset is added to its score before argmax.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'code_v1'))
import numpy as np
import core

GRID = tuple(np.round(np.arange(-4.0, 4.01, 0.5), 2))


def iou_of(pred, truth, c):
    tp = np.count_nonzero((pred == c) & (truth == c))
    union = np.count_nonzero((pred == c) | (truth == c))
    return float(tp) / float(union) if union else None


def macro(pred, truth, classes):
    values = [iou_of(pred, truth, c) for c in range(classes)]
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else 0.0


def best_offset(base, truth, c, grid, rows):
    best, best_iou = 0.0, None
    for offset in grid:
        shifted = base[rows] + 0.0
        shifted[:, c] += offset
        pred = shifted.argmax(1)
        value = iou_of(pred, truth[rows], c)
        if value is None:
            continue
        if best_iou is None or value > best_iou + 1e-12:
            best, best_iou = float(offset), value
    return best, best_iou


def main():
    key, bank_dir, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if output.exists():
        raise RuntimeError('refuse existing output')
    with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as z:
        x = np.asarray(z['feat'], dtype=np.float64)
        y = np.asarray(z['label'], dtype=np.int64)
        groups = np.asarray(z['room'])
        p0 = np.asarray(z['p0'], dtype=np.float64)
    classes = p0.shape[1]
    folds = np.unique(groups)
    w = core.weights(y, groups, classes, 'class_room')
    oof = core.oof(x, y, groups, classes, 'class_room', groups)
    lam, alpha = 0.01, 0.4
    temp = core.fit_temperature(oof[lam], y, w)['temperature']
    base = core.mix(p0, oof[lam], temp, alpha)
    all_rows = np.arange(len(y))
    base_pred = base.argmax(1)
    baseline_macro = macro(base_pred, y, classes)
    per_class = {}
    offsets = {}
    for c in range(classes):
        offset, value = best_offset(base, y, c, GRID, all_rows)
        baseline = iou_of(base_pred, y, c)
        per_class[c] = {'baseline': baseline, 'oracle_offset': offset, 'oracle_iou': value,
                        'gain': (value - baseline) if (value is not None and baseline is not None) else None}
        offsets[c] = offset
    shifted = base.copy()
    for c, offset in offsets.items():
        shifted[:, c] += offset
    oracle_pred = shifted.argmax(1)
    oracle_macro = macro(oracle_pred, y, classes)
    fold_optima = {}
    for c in range(classes):
        values = []
        for fold in folds:
            rows = np.flatnonzero(groups == fold)
            if len(rows) < 2 or not np.any(y[rows] == c):
                continue
            offset, value = best_offset(base, y, c, GRID, rows)
            values.append(offset)
        if len(values) >= 3:
            fold_optima[c] = {'median': float(np.median(values)),
                              'iqr': float(np.subtract(*np.percentile(values, [75, 25]))),
                              'share_zero': float(np.mean(np.abs(values) < 1e-9)),
                              'folds': len(values),
                              'sign_consistency': float(abs(np.mean(np.sign(values))))}
    gains = [v['gain'] for v in per_class.values() if v['gain'] is not None]
    iqrs = [v['iqr'] for v in fold_optima.values()]
    report = {'key': key, 'folds': int(len(folds)), 'support_points': int(len(y)),
              'lambda': lam, 'alpha': alpha, 'temperature': temp, 'grid': list(GRID),
              'baseline_macro_iou': baseline_macro, 'oracle_macro_iou': oracle_macro,
              'per_class': per_class, 'fold_stability': fold_optima,
              'summary': {'classes': len(per_class),
                          'mean_gain': float(np.mean(gains)) if gains else 0.0,
                          'median_gain': float(np.median(gains)) if gains else 0.0,
                          'share_positive': float(np.mean(np.asarray(gains) > 0)) if gains else 0.0,
                          'macro_gain': oracle_macro - baseline_macro,
                          'mean_fold_iqr': float(np.mean(iqrs)) if iqrs else None,
                          'mean_sign_consistency': float(np.mean([v['sign_consistency'] for v in fold_optima.values()])) if fold_optima else None},
              'query_gt_read': False}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    s = report['summary']
    print('==', key, 'classes', s['classes'])
    print('macro IoU: baseline %.4f -> per-class oracle %.4f (gain %+.4f)'
          % (baseline_macro, oracle_macro, s['macro_gain']))
    print('per-class gain: mean %+.4f median %+.4f positive %.0f%%'
          % (s['mean_gain'], s['median_gain'], 100 * s['share_positive']))
    print('fold stability: mean IQR %.3f, mean |sign consistency| %.2f'
          % (s['mean_fold_iqr'] or 0, s['mean_sign_consistency'] or 0))


if __name__ == '__main__':
    main()
