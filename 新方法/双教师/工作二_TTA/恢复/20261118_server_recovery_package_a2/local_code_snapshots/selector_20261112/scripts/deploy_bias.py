"""Deployable per-class bias: tuned on other folds, applied to the held-out fold.

This is the honest test. An oracle per-class bias is an unattainable upper bound;
what matters is whether a bias estimated without the held-out parent still helps
macro-IoU on that parent.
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

GRID = tuple(np.round(np.arange(-3.0, 3.01, 0.5), 2))


def confusion(pred, truth, classes):
    flat = truth.astype(np.int64) * classes + pred.astype(np.int64)
    return np.bincount(flat, minlength=classes * classes).reshape(classes, classes)


def macro_from(cm):
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    present = union > 0
    return float(iou[present].mean()) if present.any() else 0.0


def tune(pred_scores, truth, c, grid):
    best, best_iou = 0.0, None
    for offset in grid:
        shifted = pred_scores.copy()
        shifted[:, c] += offset
        pred = shifted.argmax(1)
        tp = np.count_nonzero((pred == c) & (truth == c))
        union = np.count_nonzero((pred == c) | (truth == c))
        value = float(tp) / float(union) if union else None
        if value is None:
            continue
        if best_iou is None or value > best_iou + 1e-12:
            best, best_iou = float(offset), value
    return best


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
    scores = core.oof(x, y, groups, classes, 'class_room', groups)[0.01]
    temp = core.fit_temperature(scores, y, w)['temperature']
    base = core.mix(p0, scores, temp, 0.4)

    cm_base = np.zeros((classes, classes), dtype=np.int64)
    cm_deploy = np.zeros((classes, classes), dtype=np.int64)
    per_fold = []
    for fold in folds:
        held = groups == fold
        train = ~held
        shifted = base[held].copy()
        offsets = {}
        for c in range(classes):
            if not np.any(y[train] == c):
                continue
            offset = tune(base[train], y[train], c, GRID)
            offsets[str(c)] = offset
            shifted[:, c] += offset
        base_pred = base[held].argmax(1)
        deploy_pred = shifted.argmax(1)
        cm_base += confusion(base_pred, y[held], classes)
        cm_deploy += confusion(deploy_pred, y[held], classes)
        per_fold.append({'fold': str(fold),
                         'base': macro_from(confusion(base_pred, y[held], classes)),
                         'deploy': macro_from(confusion(deploy_pred, y[held], classes)),
                         'nonzero_offsets': int(sum(1 for v in offsets.values() if abs(v) > 1e-9))})
    baseline, deployed = macro_from(cm_base), macro_from(cm_deploy)
    gains = [f['deploy'] - f['base'] for f in per_fold]
    report = {'key': key, 'folds': int(len(folds)), 'lambda': 0.01, 'alpha': 0.4,
              'temperature': temp, 'grid': list(GRID),
              'baseline_macro_iou': baseline, 'deployed_macro_iou': deployed,
              'gain': deployed - baseline,
              'fold_wins': int(sum(1 for g in gains if g > 1e-9)),
              'fold_losses': int(sum(1 for g in gains if g < -1e-9)),
              'mean_fold_gain': float(np.mean(gains)),
              'median_fold_gain': float(np.median(gains)),
              'per_fold': per_fold, 'query_gt_read': False}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('==', key, 'folds', len(folds))
    print('macro IoU: baseline %.4f -> deployed %.4f (%+.4f)'
          % (baseline, deployed, deployed - baseline))
    print('per-fold: %d wins / %d losses / %d ties, mean gain %+.4f, median %+.4f'
          % (report['fold_wins'], report['fold_losses'],
             len(folds) - report['fold_wins'] - report['fold_losses'],
             report['mean_fold_gain'], report['median_fold_gain']))


if __name__ == '__main__':
    main()
