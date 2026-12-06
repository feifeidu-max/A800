"""Support-evidence learning curve: does macro-IoU still rise with more support points?

Stratified subsampling of the authorised support rows (same scenes, same labels),
then the same physical-parent LOO ridge + temperature + fusion. Reported metric is
held-out macro-IoU and weighted NLL, so the two can be compared as support grows.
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

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
REPEATS = 2
ALPHA = 0.4
LAM = 0.01


def macro_iou(pred, truth, classes):
    flat = truth.astype(np.int64) * classes + pred.astype(np.int64)
    cm = np.bincount(flat, minlength=classes * classes).reshape(classes, classes)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    present = union > 0
    return float(iou[present].mean()) if present.any() else 0.0


def stratified(y, fraction, rng):
    keep = []
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        take = max(2, int(round(len(rows) * fraction)))
        take = min(take, len(rows))
        keep.append(rng.choice(rows, size=take, replace=False))
    return np.sort(np.concatenate(keep))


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
    rows = []
    for fraction in FRACTIONS:
        repeats = 1 if fraction == 1.0 else REPEATS
        for repeat in range(repeats):
            rng = np.random.default_rng(20261112 + repeat)
            index = np.arange(len(y)) if fraction == 1.0 else stratified(y, fraction, rng)
            xs, ys, gs, ps = x[index], y[index], groups[index], p0[index]
            folds = np.unique(gs)
            w = core.weights(ys, gs, classes, 'class_room')
            scores = core.oof(xs, ys, gs, classes, 'class_room', gs)[LAM]
            temp = core.fit_temperature(scores, ys, w)['temperature']
            prob = core.mix(ps, scores, temp, ALPHA)
            pred = prob.argmax(1)
            rows.append({'fraction': fraction, 'repeat': repeat, 'points': int(len(ys)),
                         'folds': int(len(folds)),
                         'macro_iou': macro_iou(pred, ys, classes),
                         'nll': core.nll(prob, ys, w), 'temperature': temp})
            print('fraction %.2f repeat %d points %d macroIoU %.4f nll %.4f temp %.4f'
                  % (fraction, repeat, len(ys), rows[-1]['macro_iou'], rows[-1]['nll'], temp), flush=True)
    summary = {}
    for fraction in FRACTIONS:
        subset = [r for r in rows if r['fraction'] == fraction]
        summary[str(fraction)] = {
            'points': int(np.mean([r['points'] for r in subset])),
            'macro_iou': float(np.mean([r['macro_iou'] for r in subset])),
            'macro_iou_spread': float(np.max([r['macro_iou'] for r in subset]) -
                                      np.min([r['macro_iou'] for r in subset])),
            'nll': float(np.mean([r['nll'] for r in subset]))}
    with output.open('x', encoding='utf-8') as stream:
        json.dump({'key': key, 'alpha': ALPHA, 'lambda': LAM, 'rows': rows,
                   'summary': summary, 'query_gt_read': False}, stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('==', key)
    for fraction in FRACTIONS:
        s = summary[str(fraction)]
        print('  %4.0f%%  points %5d  macroIoU %.4f (±%.4f)  nll %.4f'
              % (100 * fraction, s['points'], s['macro_iou'], s['macro_iou_spread'], s['nll']))
    last = summary[str(FRACTIONS[-1])]['macro_iou'] - summary[str(FRACTIONS[-2])]['macro_iou']
    print('  marginal gain 75%%->100%%: %+.4f macro IoU' % last)


if __name__ == '__main__':
    main()
