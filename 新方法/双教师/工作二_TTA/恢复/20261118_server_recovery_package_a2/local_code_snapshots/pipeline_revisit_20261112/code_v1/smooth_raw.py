"""Dataset-agnostic local smoothing of the fused raw probability.

Unlike b_reconstruct.py this operator does not need a 1 cm representative axis:
it smooths the raw-point probability directly, so it applies to ScanNet200 as
well as ScanNet++.  Weights are distance-only (the ScanNet++ ablation showed
colour/normal gating added nothing).  Fixed variants are declared before scoring:

    b0    raw branch (endpoint, must equal the sealed predictions)
    s050  beta 0.50
    s075  beta 0.75
    s100  beta 1.00

CPU only; no backbone forward; query labels are never opened here.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import core

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
SUPPORT_ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                    'work2_raw_four_settings_20261109/runs')
SUPPORT_FALLBACK = Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs')
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')
LISTS = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/plans_v3/dev_scene_lists.json')
DUMPS = {
    ('sc200', '1'): Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs/'
                         'sc200_k5_r1_c24_dump_s20261106_a1/dump'),
}
SIGMA_U = 0.02
RADIUS = 0.03
KNN = 3
BETAS = (0.5, 0.75, 1.0)
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def load_feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else BUNDLE / 'scannetpp_raw'
    spec = importlib.util.spec_from_file_location('_sm_fio_' + dataset, str(base / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bank_path(dataset, reg):
    key = '%s_k5_r%s_support_s20261106' % (dataset, reg)
    for base, suffix in ((SUPPORT_ROOT, '_a1'), (SUPPORT_FALLBACK, '_a5'), (SUPPORT_FALLBACK, '_a1')):
        candidate = base / (key + suffix) / 'bank.npz'
        if candidate.is_file():
            return candidate
    raise RuntimeError('sealed support bank not found for %s r%s' % (dataset, reg))


def sealed_readout(dataset, reg, classes):
    path = bank_path(dataset, reg)
    with np.load(str(path), allow_pickle=False) as bank:
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        group = np.asarray(bank['room']).astype(str)
        p0 = np.asarray(bank['p0'], dtype=np.float64)
    oof = core.oof(x, y, group, classes, 'class_room', group, lambdas=core.LAMBDAS)
    w_eval = core.weights(y, group, classes, 'class_room')
    baseline = core.nll(p0, y, w_eval)
    grid = [{'lambda': None, 'temperature': None, 'alpha': 0.0, 'nll': baseline}]
    for lam in core.LAMBDAS:
        summary = core.fit_temperature(oof[lam], y, w_eval)
        for alpha in ALPHAS:
            prob = p0 if alpha == 0 else core.mix(p0, oof[lam], summary['temperature'], alpha)
            grid.append({'lambda': lam, 'temperature': summary['temperature'],
                         'alpha': float(alpha), 'nll': core.nll(prob, y, w_eval)})
    best = min(grid, key=lambda r: (r['nll'], r['alpha']))
    if baseline - best['nll'] <= 1e-12:
        raise RuntimeError('sealed readout is the source copy')
    gram, rhs, trace = core.system(x, y, group, classes, 'class_room')
    matrix, lam_abs, residual = core.solve(gram, rhs, trace, best['lambda'])
    return {'matrix': matrix, 'temperature': best['temperature'], 'alpha': best['alpha'],
            'lambda_rel': best['lambda'], 'lambda_abs': lam_abs, 'residual': residual,
            'baseline_nll': baseline, 'nll': best['nll']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--dataset', default='sc200', choices=('sc200', 'scpp'))
    parser.add_argument('--registration', default='1')
    parser.add_argument('--scenes', default='')
    parser.add_argument('--knn', type=int, default=KNN)
    parser.add_argument('--mode', default='prob', choices=('prob', 'feat'))
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    out.mkdir(parents=True)
    dataset, reg = args.dataset, args.registration
    fio = load_feature_io(dataset)
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    entry = ledger['entries']['%s_k5_r%s' % (dataset, reg)]
    root = Path(entry['data_root'])
    classes = int(entry['num_classes'])
    scenes = json.loads(LISTS.read_text(encoding='utf-8'))['datasets'][dataset]['c24']
    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    if args.limit:
        scenes = scenes[:args.limit]
    dump_root = DUMPS[(dataset, reg)]
    readout = sealed_readout(dataset, reg, classes)
    report = {'dataset': dataset, 'registration': reg, 'query_gt_read': False,
              'knn': args.knn, 'radius': RADIUS, 'sigma_u': SIGMA_U, 'betas': list(BETAS),
              'readout': {k: v for k, v in readout.items() if k != 'matrix'},
              'scenes': {}, 'scene_order': scenes}
    matrix, temp, alpha = readout['matrix'], readout['temperature'], readout['alpha']
    for scene in scenes:
        started = time.time()
        with np.load(str(dump_root / (scene + '.npz')), allow_pickle=False) as z:
            p0 = np.asarray(z['p0'], dtype=np.float64)
            feat = np.asarray(z['feat'], dtype=np.float32)
        coord = np.load(root / 'val' / scene / 'coord.npy').astype(np.float64)
        n = len(coord)
        need(p0.shape == (n, classes) and feat.shape == (n, core.DIM), 'dump shape %s' % scene)
        p_raw = np.empty_like(p0)
        for start in range(0, n, 150000):
            stop = min(start + 150000, n)
            p_raw[start:stop] = core.mix(p0[start:stop],
                                         np.asarray(feat[start:stop], dtype=np.float64) @ matrix,
                                         temp, alpha)
        if args.mode == 'feat':
            tree = cKDTree(coord)
            dist, nbr = tree.query(coord, k=args.knn, distance_upper_bound=RADIUS, workers=4)
            if dist.ndim == 1:
                dist, nbr = dist[:, None], nbr[:, None]
            ok = np.isfinite(dist) & (nbr < n)
            weight = np.where(ok, np.exp(-(dist ** 2) / (2 * SIGMA_U ** 2)), 0.0)
            wsum = weight.sum(1)
            has = wsum > 0
            acc_f = np.zeros((n, core.DIM), dtype=np.float64)
            for slot in range(nbr.shape[1]):
                mm = np.where(ok[:, slot], nbr[:, slot], 0)
                acc_f += weight[:, slot][:, None] * np.asarray(feat[mm], dtype=np.float64)
            smooth_feat = np.where(has[:, None], acc_f / np.maximum(wsum, 1e-300)[:, None],
                                   np.asarray(feat, dtype=np.float64))
            del acc_f, feat
            p_smooth = np.empty_like(p0)
            for start in range(0, n, 150000):
                stop = min(start + 150000, n)
                p_smooth[start:stop] = core.mix(p0[start:stop],
                                                smooth_feat[start:stop] @ matrix, temp, alpha)
            del smooth_feat
            arrays = {'b0': p_raw.argmax(1).astype(np.int8)}
            for beta in BETAS:
                mixed = (1.0 - beta) * p_raw + beta * p_smooth
                arrays['f%03d' % int(round(beta * 100))] = mixed.argmax(1).astype(np.int8)
            np.savez_compressed(out / (scene + '.npz'), **arrays)
            report['scenes'][scene] = {'points': int(n), 'applied_fraction': float(has.mean()),
                                       'mean_neighbours': float(ok.sum(1).mean()),
                                       'seconds': time.time() - started}
            print('[smooth-feat] %s n=%d applied=%.4f nb=%.2f %.1fs'
                  % (scene, n, has.mean(), ok.sum(1).mean(), time.time() - started),
                  flush=True)
            del p_raw, p_smooth, coord, dist, nbr, ok, weight, p0
            continue
        del feat
        tree = cKDTree(coord)
        dist, nbr = tree.query(coord, k=args.knn, distance_upper_bound=RADIUS, workers=4)
        if dist.ndim == 1:
            dist, nbr = dist[:, None], nbr[:, None]
        valid = np.isfinite(dist) & (nbr < n)
        weight = np.where(valid, np.exp(-(dist ** 2) / (2 * SIGMA_U ** 2)), 0.0)
        acc = np.zeros((n, classes), dtype=np.float64)
        for slot in range(nbr.shape[1]):
            mm = np.where(valid[:, slot], nbr[:, slot], 0)
            acc += weight[:, slot][:, None] * p_raw[mm]
        wsum = weight.sum(1)
        has = wsum > 0
        p_new = np.where(has[:, None], acc / np.maximum(wsum, 1e-300)[:, None], p_raw)
        arrays = {'b0': p_raw.argmax(1).astype(np.int8)}
        for beta in BETAS:
            mixed = (1.0 - beta) * p_raw + beta * np.where(has[:, None], p_new, p_raw)
            arrays['s%03d' % int(round(beta * 100))] = mixed.argmax(1).astype(np.int8)
        np.savez_compressed(out / (scene + '.npz'), **arrays)
        report['scenes'][scene] = {'points': int(n), 'applied_fraction': float(has.mean()),
                                   'mean_neighbours': float(valid.sum(1).mean()),
                                   'seconds': time.time() - started}
        print('[smooth] %s n=%d applied=%.4f nb=%.2f %.1fs'
              % (scene, n, has.mean(), valid.sum(1).mean(), time.time() - started),
              flush=True)
        del p_raw, p_new, acc, coord, dist, nbr, valid, weight
    with (out / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
