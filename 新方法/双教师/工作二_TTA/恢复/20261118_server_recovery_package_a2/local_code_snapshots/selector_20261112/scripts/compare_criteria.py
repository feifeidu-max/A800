"""Compare support-side selection criteria on one sealed support bank (no query GT).

For the same candidate grid, each criterion picks one (weight rule, lambda,
temperature, alpha). The question is whether the criteria disagree at all, and
whether the HM-aligned ones pick a different point than weighted NLL.
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'code_v1'))
import numpy as np
import core
import criteria

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
RULES = ('uniform', 'class', 'class_room')
CRITERIA = ('nll_class_room', 'iou_all_foldmean', 'iou_novel_foldmean',
            'bacc_all_foldmean', 'bacc_novel_foldmean')


def main():
    key = sys.argv[1]
    bank_dir = Path(sys.argv[2])
    output = Path(sys.argv[3])
    if output.exists():
        raise RuntimeError('refuse existing output')
    with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as z:
        x = np.asarray(z['feat'], dtype=np.float64)
        y = np.asarray(z['label'], dtype=np.int64)
        groups = np.asarray(z['room'])
        p0 = np.asarray(z['p0'], dtype=np.float64)
    classes = p0.shape[1]
    num_base = 12
    novel = list(range(num_base, classes))
    everything = list(range(classes))
    folds = np.unique(groups)
    w_nll = core.weights(y, groups, classes, 'class_room')
    scores = {}
    temperatures = {}
    started = time.time()
    for rule in RULES:
        oof = core.oof(x, y, groups, classes, rule, groups)
        for lam in core.LAMBDAS:
            name = '%s|%.3f' % (rule, lam)
            scores[name] = oof[lam]
            temperatures[name] = core.fit_temperature(oof[lam], y, w_nll)
    candidates = []
    for rule in RULES:
        for lam in core.LAMBDAS:
            name = '%s|%.3f' % (rule, lam)
            temp = temperatures[name]['temperature']
            for alpha in core.A22:
                if alpha == 0:
                    prob = p0
                else:
                    prob = core.mix(p0, scores[name], temp, alpha)
                pred = prob.argmax(1)
                row = {'rule': rule, 'lambda': lam, 'temperature': temp, 'alpha': alpha,
                       'nll_class_room': core.nll(prob, y, w_nll),
                       'iou_all_foldmean': criteria.fold_balanced(
                           criteria.macro_iou, pred, y, groups, classes, everything, groups),
                       'iou_novel_foldmean': criteria.fold_balanced(
                           criteria.macro_iou, pred, y, groups, classes, novel, groups),
                       'bacc_all_foldmean': criteria.fold_balanced(
                           criteria.balanced_accuracy, pred, y, groups, classes, everything, groups),
                       'bacc_novel_foldmean': criteria.fold_balanced(
                           criteria.balanced_accuracy, pred, y, groups, classes, novel, groups)}
                row['iou_all_pooled'] = criteria.macro_iou(pred, y, classes, everything)
                row['iou_novel_pooled'] = criteria.macro_iou(pred, y, classes, novel)
                row['bacc_novel_pooled'] = criteria.balanced_accuracy(pred, y, classes, novel)
                candidates.append(row)
    picks = {}
    for name in CRITERIA:
        if name.startswith('nll'):
            best = min(candidates, key=lambda r: (r[name], r['alpha']))
        else:
            best = max(candidates, key=lambda r: (r[name], -r['alpha']))
        picks[name] = best
    baseline = {'rule': None, 'lambda': None, 'temperature': None, 'alpha': 0.0,
                'nll_class_room': core.nll(p0, y, w_nll), 'iou_all_pooled': None}
    result = {'key': key, 'folds': int(len(folds)), 'support_points': int(len(y)),
              'classes': int(classes), 'candidates': len(candidates),
              'source_nll': baseline['nll_class_room'], 'picks': picks,
              'disagreement': len({(p['rule'], p['lambda'], p['alpha']) for p in picks.values()}),
              'seconds': time.time() - started, 'query_gt_read': False}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('==', key, 'folds', len(folds), 'points', len(y), 'candidates', len(candidates))
    print('source NLL %.6f' % baseline['nll_class_room'])
    print('%-22s %-10s %-6s %-4s %8s %8s %8s' % ('criterion', 'rule', 'lambda', 'alpha',
                                                 'nll', 'iouAll', 'iouNovel'))
    for name in CRITERIA:
        p = picks[name]
        print('%-22s %-10s %-6.3g %-4.2f %8.5f %8.4f %8.4f' % (
            name, p['rule'], p['lambda'], p['alpha'], p['nll_class_room'],
            p['iou_all_foldmean'], p['iou_novel_foldmean']))
    print('distinct picks:', result['disagreement'])


if __name__ == '__main__':
    main()
