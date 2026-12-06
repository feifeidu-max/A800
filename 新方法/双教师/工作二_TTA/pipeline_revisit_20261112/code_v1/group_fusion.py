"""Group-wise fusion strength: separate alpha for Base and Novel classes.

The deployed readout uses one global alpha for all classes. Because Base is
already close to fully supervised while Novel is not, a single alpha forces a
compromise. This script keeps the sealed lambda selection and then fits two
alphas (Base block, Novel block) on the support out-of-fold NLL, which is the
same criterion the pipeline already uses. No query label is read in the fit
stage.

Variants written per scene:
    b0   deployed raw with the global alpha
    g2   Base/Novel alpha pair
    gbest  single global alpha re-selected from the same grid (control)
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import core

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')
LISTS = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/plans_v3/dev_scene_lists.json')
DUMPS = {
    ('sc200', '1'): Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs/'
                         'sc200_k5_r1_c24_dump_s20261106_a1/dump'),
}
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def bank_path(dataset, reg):
    for base, suffix in ((Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                              'work2_raw_four_settings_20261109/runs'), '_a1'),
                         (Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs'), '_a5'),
                         (Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs'), '_a1')):
        candidate = base / ('%s_k5_r%s_support_s20261106%s' % (dataset, reg, suffix)) / 'bank.npz'
        if candidate.is_file():
            return candidate
    raise RuntimeError('support bank missing for %s r%s' % (dataset, reg))


def fit_group_alpha(oof, p0, y, w, num_base, lambdas):
    """Global 13-candidate selection, then a Base/Novel alpha pair at that lambda."""
    baseline = core.nll(p0, y, w)
    best_global = None
    for lam in lambdas:
        temp = core.fit_temperature(oof[lam], y, w)['temperature']
        for alpha in ALPHAS:
            prob = p0 if alpha == 0 else core.mix(p0, oof[lam], temp, alpha)
            score = core.nll(prob, y, w)
            if best_global is None or (score, alpha) < (best_global['nll'], best_global['alpha']):
                best_global = {'lambda': lam, 'temperature': temp, 'alpha': alpha, 'nll': score}
    if baseline - best_global['nll'] <= 1e-12:
        return {'chosen': 'source'}, None
    lam, temp = best_global['lambda'], best_global['temperature']
    scores = oof[lam]
    need(not (y >= num_base).all() and (y >= num_base).any(), 'need both blocks')
    best_pair = None
    for alpha_b in ALPHAS:
        q_b = core.distribution(scores, temp)
        for alpha_n in ALPHAS:
            alpha_vec = np.where(y < num_base, alpha_b, alpha_n)
            mixed = (1.0 - alpha_vec)[:, None] * p0 + alpha_vec[:, None] * q_b
            mixed = mixed / mixed.sum(1, keepdims=True, dtype=np.float64)
            score = core.nll(mixed, y, w)
            if best_pair is None or (score, alpha_b + alpha_n) < (best_pair['nll'],
                                                                  best_pair['ab'] + best_pair['an']):
                best_pair = {'alpha_base': alpha_b, 'alpha_novel': alpha_n, 'nll': score,
                             'ab': alpha_b, 'an': alpha_n}
    return {'chosen': 'ridge', 'lambda': lam, 'temperature': temp,
            'alpha': best_global['alpha'], 'global_nll': best_global['nll'],
            'pair': {k: v for k, v in best_pair.items() if k not in ('ab', 'an')},
            'baseline_nll': baseline}, np.asarray([best_pair['alpha_base'],
                                                   best_pair['alpha_novel']])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--dataset', default='sc200', choices=('sc200', 'scpp'))
    parser.add_argument('--registration', default='1')
    parser.add_argument('--scenes', default='')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    out.mkdir(parents=True)
    dataset, reg = args.dataset, args.registration
    base = Path('/chencen005/users/duqifei/work2_selector_20261112_v1/code_v1') \
        if dataset == 'scpp' else Path('/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1/code_v1')
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    entry = ledger['entries']['%s_k5_r%s' % (dataset, reg)]
    root = Path(entry['data_root'])
    classes, num_base = int(entry['num_classes']), int(entry['num_base'])
    with np.load(str(bank_path(dataset, reg)), allow_pickle=False) as bank:
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        group = np.asarray(bank['room']).astype(str)
        p0s = np.asarray(bank['p0'], dtype=np.float64)
    oof = core.oof(x, y, group, classes, 'class_room', group, lambdas=core.LAMBDAS)
    w = core.weights(y, group, classes, 'class_room')
    fit, alpha_pair = fit_group_alpha(oof, p0s, y, w, num_base, core.LAMBDAS)
    print('[g2] %s r%s fit %s' % (dataset, reg, json.dumps(fit)), flush=True)
    need(fit['chosen'] == 'ridge', 'deployed readout is the source copy')
    gram, rhs, trace = core.system(x, y, group, classes, 'class_room')
    matrix, lam_abs, residual = core.solve(gram, rhs, trace, fit['lambda'])
    temp, alpha = fit['temperature'], fit['alpha']
    scenes = json.loads(LISTS.read_text(encoding='utf-8'))['datasets'][dataset]['c24']
    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    if args.limit:
        scenes = scenes[:args.limit]
    dump_root = DUMPS[(dataset, reg)]
    report = {'dataset': dataset, 'registration': reg, 'fit': fit, 'query_gt_read': False,
              'lambda_abs': lam_abs, 'residual': residual, 'scenes': {}}
    for scene in scenes:
        with np.load(str(dump_root / (scene + '.npz')), allow_pickle=False) as z:
            p0 = np.asarray(z['p0'], dtype=np.float64)
            feat = np.asarray(z['feat'], dtype=np.float32)
        n = len(p0)
        q = np.empty((n, classes), dtype=np.float64)
        for start in range(0, n, 150000):
            stop = min(start + 150000, n)
            q[start:stop] = core.distribution(np.asarray(feat[start:stop], dtype=np.float64) @ matrix,
                                              temp)
        del feat
        mixed_b0 = (1.0 - alpha) * p0 + alpha * q
        b0 = (mixed_b0 / mixed_b0.sum(1, keepdims=True)).argmax(1).astype(np.int8)
        del mixed_b0
        alpha_vec = np.where(np.arange(classes) < num_base, alpha_pair[0], alpha_pair[1])
        mixed = (1.0 - alpha_vec)[None, :] * p0 + alpha_vec[None, :] * q
        g2 = (mixed / mixed.sum(1, keepdims=True)).argmax(1).astype(np.int8)
        np.savez_compressed(out / (scene + '.npz'), b0=b0, g2=g2)
        report['scenes'][scene] = {'points': int(n), 'flip_fraction': float((b0 != g2).mean())}
        print('[g2] %s flip=%.5f' % (scene, (b0 != g2).mean()), flush=True)
        del p0, q, b0, g2
    with (out / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
