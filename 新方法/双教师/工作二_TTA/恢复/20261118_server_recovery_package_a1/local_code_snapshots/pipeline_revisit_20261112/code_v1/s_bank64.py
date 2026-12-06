"""Equal-budget support-coverage experiment (S arms) on cached ScanNet++ C24 dumps.

CPU only, no backbone forward.

Stage `fit` never opens a query label file.  For every registration it fits the
sealed ridge readout on the authorised support bank under four arms (the full
bank plus three equal-budget 64-per-class subsampling arms), writes the fitted
parameters, then writes hard predictions for each fixed arm and parameter set.

Stage `score` reads only those frozen predictions plus the query labels and
writes the confusion matrices and metrics.

Arms
    S0          full sealed bank (deployment-identical baseline)
    S_random64  same quota, hash order within scene
    S_space64   same quota, coordinate FPS within scene
    S_joint64   same quota, space+feature joint FPS within scene
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import numpy as np
import core

CLASSES = 30
NUM_BASE = 12
CAP = 64
SPACE_SCALE = 0.5
HASH_TAG = 'work2-pipeline-support-v1'
BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
SUPPORT_ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                    'work2_raw_four_settings_20261109/runs')
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')
DUMP_ROOTS = {
    '1': Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs/'
              'scpp_k5_r1_c24_dump_s20261106_a1/dump'),
    '2': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r2_c24_s20261106'),
    '3': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r3_c24_s20261106'),
    '4': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r4_c24_s20261106'),
    '5': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r5_c24_s20261106'),
}
LISTS = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/plans_v3/dev_scene_lists.json')
ARMS = ('S0', 'S_random64', 'S_space64', 'S_joint64')
GRIDS = {'a13': (0.0, 0.05, 0.1, 0.2, 0.4), 'a22': core.A22}


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def hkey(*parts):
    text = '|'.join(HASH_TAG if i == 0 else str(v) for i, v in enumerate(parts))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def feature_io():
    spec = importlib.util.spec_from_file_location(
        '_s_bank_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump_path(reg, scene):
    root = DUMP_ROOTS[reg]
    nested = root / 'dump'
    return (nested / (scene + '.npz')) if nested.is_dir() else (root / (scene + '.npz'))


def allocate(counts, target, tie):
    """Split `target` over keys proportional to counts, one seat each first."""
    keys = sorted(counts)
    total = int(sum(counts.values()))
    target = int(min(target, total))
    out = {k: 0 for k in keys}
    if target <= 0 or not keys:
        return out
    if target >= len(keys):
        for k in keys:
            out[k] = 1
        rem = target - len(keys)
        if rem > 0:
            ideal = {k: rem * counts[k] / float(total) for k in keys}
            base = {k: int(math.floor(ideal[k])) for k in keys}
            for k in keys:
                out[k] += base[k]
            left = rem - sum(base.values())
            if left > 0:
                order = sorted(keys, key=lambda k: (-(ideal[k] - base[k]), tie(k)))
                for k in order[:left]:
                    out[k] += 1
    else:
        for k in sorted(keys, key=lambda k: (-counts[k], tie(k)))[:target]:
            out[k] = 1
    while True:
        over = [k for k in keys if out[k] > counts[k]]
        if not over:
            break
        for k in over:
            out[k] = counts[k]
        short = target - sum(out.values())
        if short <= 0:
            break
        room = [k for k in keys if out[k] < counts[k]]
        if not room:
            break
        for k in sorted(room, key=lambda k: (-(counts[k] - out[k]), tie(k)))[:short]:
            out[k] += 1
    return out


def dist_from(rows, s, arm, coord, xu):
    du = coord[rows] - coord[s]
    d2 = np.einsum('ij,ij->i', du, du)
    if arm == 'S_space64':
        return d2
    spatial = np.minimum(np.sqrt(np.maximum(d2, 0.0)) / SPACE_SCALE, 1.0) ** 2
    cosine = xu[rows] @ xu[s]
    return 0.25 * (1.0 - cosine) + 0.5 * spatial


def pick_points(rows, k, arm, coord, xu, pid, ctx):
    rows = np.asarray(rows, dtype=np.int64)
    k = int(min(k, len(rows)))
    if k >= len(rows):
        return rows.copy()
    if arm == 'S_random64':
        order = sorted(range(len(rows)),
                       key=lambda j: (hkey(*ctx, int(pid[rows[j]])), int(pid[rows[j]])))
        return np.sort(rows[order[:k]])
    if arm == 'S_space64':
        centred = coord[rows] - coord[rows].mean(axis=0, dtype=np.float64)
        d = np.einsum('ij,ij->i', centred, centred)
        first = sorted(range(len(rows)), key=lambda j: (d[j], int(pid[rows[j]])))[0]
    else:
        mean = xu[rows].mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean))
        need(norm > 0, 'zero mean feature')
        sim = xu[rows] @ (mean / norm)
        first = sorted(range(len(rows)), key=lambda j: (-sim[j], int(pid[rows[j]])))[0]
    chosen = [first]
    dmin = dist_from(rows, rows[first], arm, coord, xu)
    dmin[first] = -1.0
    for _ in range(k - 1):
        nxt = max(range(len(rows)), key=lambda j: (dmin[j], -int(pid[rows[j]])))
        chosen.append(nxt)
        dmin = np.minimum(dmin, dist_from(rows, rows[nxt], arm, coord, xu))
        dmin[nxt] = -1.0
    return np.sort(rows[chosen])


def select_rows(arm, train, ctx, y, group, scene, pid, coord, xu, rho):
    """Equal-budget subset of the training rows: quota per class, group, scene."""
    picked = []
    index = np.flatnonzero(train)
    labels = y[index]
    for c in range(CLASSES):
        rows_c = index[labels == c]
        need(len(rows_c) > 0, 'class missing from training fold: %d' % c)
        nc_train = int(len(rows_c))
        groups_c = group[rows_c]
        rc_train = int(len(np.unique(groups_c)))
        target = min(nc_train, max(rc_train, int(math.ceil(rho[c] * nc_train))))
        group_counts = {str(k): int((groups_c == k).sum()) for k in np.unique(groups_c)}
        group_alloc = allocate(group_counts, target, lambda k: hkey(*ctx, c, k))
        for gname, gnum in group_alloc.items():
            if gnum <= 0:
                continue
            rows_g = rows_c[groups_c == gname]
            scenes_g = scene[rows_g]
            scene_counts = {str(k): int((scenes_g == k).sum()) for k in np.unique(scenes_g)}
            scene_alloc = allocate(scene_counts, gnum, lambda k: hkey(*ctx, c, gname, k))
            for sname, snum in scene_alloc.items():
                if snum <= 0:
                    continue
                rows_s = rows_g[scenes_g == sname]
                picked.append(pick_points(rows_s, snum, arm, coord, xu, pid,
                                          ctx + (c, gname, sname)))
    out = np.sort(np.concatenate(picked))
    need(len(np.unique(out)) == len(out), 'duplicate support rows')
    need(bool(np.all(train[out])), 'selected row outside training fold')
    return out


def grid_select(oof, p0, y, w_eval, lambdas, alphas):
    baseline = core.nll(p0, y, w_eval)
    grid = [{'lambda': None, 'temperature': None, 'alpha': 0.0, 'nll': baseline}]
    for lam in lambdas:
        summary = core.fit_temperature(oof[lam], y, w_eval)
        for alpha in alphas:
            prob = p0 if alpha == 0 else core.mix(p0, oof[lam], summary['temperature'], alpha)
            grid.append({'lambda': lam, 'temperature': summary['temperature'],
                         'alpha': float(alpha), 'nll': core.nll(prob, y, w_eval)})
    best = min(grid, key=lambda r: (r['nll'], r['alpha']))
    if baseline - best['nll'] <= 1e-12:
        return {'lambda': None, 'temperature': None, 'alpha': 0.0, 'nll': baseline,
                'baseline_nll': baseline, 'chosen': 'source'}
    return dict(best, baseline_nll=baseline, chosen='ridge')


def fit_arm(arm, x, y, group, scene, pid, coord, xu, p0, rho, ctx,
            lambdas, alphas):
    n = len(y)
    per_fold = None
    if arm == 'S0':
        oof = core.oof(x, y, group, CLASSES, 'class_room', group, lambdas=lambdas)
        deployment = np.arange(n, dtype=np.int64)
        folds_used = int(len(np.unique(group)))
    else:
        folds = np.unique(group)
        per_fold = {str(f): select_rows(arm, group != f, ctx + (str(f),), y, group,
                                        scene, pid, coord, xu, rho)
                    for f in folds}
        deployment = select_rows(arm, np.ones(n, dtype=bool), ctx + ('deploy',), y,
                                 group, scene, pid, coord, xu, rho)
        oof = {lam: np.empty((n, CLASSES), dtype=np.float64) for lam in lambdas}
        for fold, rows in per_fold.items():
            held = np.flatnonzero(group == fold)
            gram, rhs, trace = core.system(x[rows], y[rows], group[rows], CLASSES, 'class_room')
            for lam in lambdas:
                matrix, _, _ = core.solve(gram, rhs, trace, lam)
                oof[lam][held] = x[held] @ matrix
        folds_used = int(len(per_fold))
    w_eval = core.weights(y, group, CLASSES, 'class_room')
    best = grid_select(oof, p0, y, w_eval, lambdas, alphas)
    gram, rhs, trace = core.system(x[deployment], y[deployment], group[deployment],
                                   CLASSES, 'class_room')
    models = {}
    for lam in lambdas:
        matrix, lam_abs, residual = core.solve(gram, rhs, trace, lam)
        models[lam] = {'matrix': matrix, 'lambda_rel': lam,
                       'lambda_abs': lam_abs, 'residual': residual}
    stats = {'support_rows': int(len(deployment)), 'folds': folds_used,
             'selection': best,
             'models': {str(k): {'lambda_rel': v['lambda_rel'],
                                 'lambda_abs': v['lambda_abs'],
                                 'residual': v['residual']}
                        for k, v in models.items()},
             'deployment_sha': hashlib.sha256(deployment.astype(np.int64).tobytes()).hexdigest(),
             'per_class_rows': {str(c): int((y[deployment] == c).sum()) for c in range(CLASSES)}}
    if per_fold is not None:
        stats['fold_rows_min'] = int(min(len(v) for v in per_fold.values()))
        stats['fold_rows_max'] = int(max(len(v) for v in per_fold.values()))
        stats['fold_sha'] = hashlib.sha256(
            json.dumps({k: v.tolist() for k, v in sorted(per_fold.items())},
                       sort_keys=True).encode('utf-8')).hexdigest()
    return models, best, deployment, stats


def load_bank(path):
    with np.load(str(path), allow_pickle=False) as bank:
        need(set(bank.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'room', 'p0'},
             'bank schema mismatch')
        return {k: np.array(bank[k]) for k in bank.files}


def command_fit(args):
    out = Path(args.out)
    need(not out.exists(), 'refuse existing output directory')
    out.mkdir(parents=True)
    (out / 'predictions').mkdir()
    grid = GRIDS[args.grid]
    ledger = read_json(LEDGER)
    scenes = read_json(LISTS)['datasets']['scpp']['c24']
    started = time.time()
    write_json(out / 'manifest.json', {
        'schema_version': 1, 'stage': 's_bank64_fit', 'grid': args.grid,
        'alphas': list(grid), 'lambdas': list(core.LAMBDAS), 'cap': CAP,
        'arms': list(args.arms), 'registrations': args.registrations,
        'code_sha256': sha_file(Path(__file__)), 'core_sha256': sha_file(HERE / 'core.py'),
        'ledger_sha256': sha_file(LEDGER), 'lists_sha256': sha_file(LISTS),
        'scene_order': scenes, 'query_gt_read': False,
        'note': 'CPU only; no backbone forward; query labels only in score stage'})
    summary = {}
    for reg in args.registrations:
        key = 'scpp_k5_r%s' % reg
        entry = ledger['entries'][key]
        need(entry['num_classes'] == CLASSES and entry['num_base'] == NUM_BASE, 'class map')
        bank_path = SUPPORT_ROOT / (key + '_support_s20261106_a1') / 'bank.npz'
        bank = load_bank(bank_path)
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        group = np.asarray(bank['room']).astype(str)
        scene = np.asarray(bank['scene']).astype(str)
        pid = np.asarray(bank['point_id'], dtype=np.int64)
        coord = np.asarray(bank['coord'], dtype=np.float64)
        p0 = np.asarray(bank['p0'], dtype=np.float64)
        need(x.shape[1] == core.DIM and p0.shape[1] == CLASSES, 'bank shape')
        need(float(np.abs(p0.sum(1) - 1).max()) <= 1e-5, 'bank probability not normalised')
        norms = np.linalg.norm(x, axis=1)
        need(bool(np.all(norms > 0)), 'zero-norm support feature')
        xu = x / norms[:, None]
        counts = {c: int((y == c).sum()) for c in range(CLASSES)}
        rho = {c: min(CAP, counts[c]) / float(counts[c]) for c in range(CLASSES)}
        rows, models_by_arm = {}, {}
        for arm in args.arms:
            models, best, deployment, stats = fit_arm(
                arm, x, y, group, scene, pid, coord, xu, p0, rho,
                (HASH_TAG, 'scpp', 5, reg, arm), core.LAMBDAS, grid)
            rows[arm] = stats
            models_by_arm[arm] = models
            print('[fit] reg%s %-10s rows=%4d lam=%s a=%.2f T=%.4f nll=%.6f'
                  % (reg, arm, stats['support_rows'], best['lambda'], best['alpha'],
                     best['temperature'] or 0.0, best['nll']), flush=True)
        tasks = []
        for arm in args.arms:
            sel = rows[arm]['selection']
            tasks.append(('sel', arm, sel['lambda'], sel['temperature'], sel['alpha']))
        if 's0param' in args.param_sets:
            s0 = rows['S0']['selection']
            for arm in args.arms:
                if arm == 'S0':
                    continue
                tasks.append(('s0param', arm, s0['lambda'], s0['temperature'], s0['alpha']))
        arrays = {i: [] for i in range(len(tasks))}
        for si, sname in enumerate(scenes):
            with np.load(str(dump_path(reg, sname)), allow_pickle=False) as z:
                feat, pq = z['feat'], np.asarray(z['p0'], dtype=np.float64)
                n = len(feat)
                need(pq.shape == (n, CLASSES), 'dump shape')
                need(float(np.abs(pq.sum(1) - 1).max()) <= 1e-5, 'dump probability')
                for ti, (_ps, arm, lam, temp, alpha) in enumerate(tasks):
                    if alpha == 0:
                        arrays[ti].append(pq.argmax(1).astype(np.int8))
                        continue
                    matrix = models_by_arm[arm][lam]['matrix']
                    pred = np.empty(n, dtype=np.int8)
                    for start in range(0, n, 150000):
                        stop = min(start + 150000, n)
                        scores = np.asarray(feat[start:stop], dtype=np.float64) @ matrix
                        prob = core.mix(pq[start:stop], scores, temp, alpha)
                        pred[start:stop] = prob.argmax(1).astype(np.int8)
                    arrays[ti].append(pred)
                del feat, pq
            print('[fit] reg%s scene %2d/%d done %.1fs'
                  % (reg, si + 1, len(scenes), time.time() - started), flush=True)
        for ti, (ps, arm, lam, temp, alpha) in enumerate(tasks):
            np.savez_compressed(out / 'predictions' / ('reg%s_%s_%s.npz' % (reg, arm, ps)),
                                **{s: arrays[ti][i] for i, s in enumerate(scenes)})
        write_json(out / ('fit_reg%s.json' % reg), {
            'registration': reg, 'bank_sha256': sha_file(bank_path),
            'bank_rows': int(len(y)), 'bank_groups': int(len(np.unique(group))),
            'rho': {str(c): rho[c] for c in rho},
            'no_compression_classes': [c for c in range(CLASSES) if counts[c] <= CAP],
            'class_counts': {str(c): counts[c] for c in range(CLASSES)},
            'tasks': [{'param_set': t[0], 'arm': t[1], 'lambda': t[2],
                       'temperature': t[3], 'alpha': t[4]} for t in tasks],
            'arms': rows})
        summary[reg] = rows
        print('[fit] reg%s complete %.1fs' % (reg, time.time() - started), flush=True)
    write_json(out / 'fit_summary.json', summary)


def command_score(args):
    out = Path(args.out)
    need((out / 'fit_summary.json').is_file(), 'fit stage not complete')
    need(not (out / 'metrics.json').exists(), 'refuse existing metrics')
    manifest = read_json(out / 'manifest.json')
    scenes = manifest['scene_order']
    fio = feature_io()
    ledger = read_json(LEDGER)
    results, confusions = {}, {}
    for reg in manifest['registrations']:
        entry = ledger['entries']['scpp_k5_r%s' % reg]
        root = Path(entry['data_root'])
        fit = read_json(out / ('fit_reg%s.json' % reg))
        per_arm = {}
        for task in fit['tasks']:
            ps, arm = task['param_set'], task['arm']
            name = 'reg%s_%s_%s' % (reg, arm, ps)
            with np.load(str(out / 'predictions' / (name + '.npz')), allow_pickle=False) as z:
                pred = {s: np.asarray(z[s]) for s in scenes}
            cm = np.zeros((CLASSES, CLASSES), dtype=np.int64)
            for s in scenes:
                raw = np.load(root / 'val' / s / 'segment.npy', allow_pickle=False)
                labels = fio.mask_raw_labels(raw, range(CLASSES), fio.RAW_CLASS_IDS)
                need(len(labels) == len(pred[s]), 'prediction length mismatch %s' % s)
                valid = labels >= 0
                flat = labels[valid].astype(np.int64) * CLASSES + pred[s][valid].astype(np.int64)
                cm += np.bincount(flat, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
                del raw, labels
            tp = np.diag(cm).astype(np.float64)
            union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
            iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
            base = float(iou[:NUM_BASE].mean() * 100)
            novel = float(iou[NUM_BASE:].mean() * 100)
            hm = 2 * base * novel / (base + novel) if base + novel else 0.0
            per_arm['%s|%s' % (arm, ps)] = {'base': base, 'novel': novel, 'hm': hm,
                                            'mioU': float(iou.mean() * 100)}
            confusions[name] = cm
            print('[score] reg%s %-18s HM=%.3f B=%.3f N=%.3f'
                  % (reg, arm + '|' + ps, hm, base, novel), flush=True)
        results[reg] = per_arm
    np.savez_compressed(out / 'confusions.npz', **confusions)
    regs = manifest['registrations']
    def mean_of(arm, ps, field='hm'):
        return float(np.mean([results[r]['%s|%s' % (arm, ps)][field] for r in regs]))
    aggregate = {}
    for arm in manifest['arms']:
        ps = 'sel'
        vals = [results[r]['%s|%s' % (arm, ps)]['hm'] for r in regs]
        aggregate[arm] = {
            'mean_hm': float(np.mean(vals)),
            'per_reg': {r: results[r]['%s|%s' % (arm, ps)]['hm'] for r in regs},
            'delta_vs_s0': float(np.mean(vals) - mean_of('S0', 'sel')),
            'positive_regs': int(sum(1 for r in regs
                                     if results[r]['%s|%s' % (arm, ps)]['hm']
                                     > results[r]['S0|sel']['hm']))}
    deployed = {}
    for r in regs:
        fit = read_json(out / ('fit_reg%s.json' % r))
        candidates = {a: fit['arms'][a]['selection']['nll'] for a in ('S_space64', 'S_joint64')
                      if a in fit['arms']}
        if not candidates:
            deployed[r] = {'arm': None, 'hm': results[r]['S0|sel']['hm'],
                           'hm_s0': results[r]['S0|sel']['hm']}
            continue
        pick = min(candidates, key=lambda a: (candidates[a], 0 if a == 'S_space64' else 1))
        deployed[r] = {'arm': pick, 'hm': results[r]['%s|sel' % pick]['hm'],
                       'hm_s0': results[r]['S0|sel']['hm']}
    deployed_vals = [deployed[r]['hm'] for r in regs]
    s0_vals = [deployed[r]['hm_s0'] for r in regs]
    write_json(out / 'metrics.json', {
        'grid': manifest['grid'], 'registrations': regs, 'per_registration': results,
        'aggregate': aggregate,
        'deployed_rule': {'per_reg': deployed,
                          'mean_hm': float(np.mean(deployed_vals)),
                          'delta_vs_s0': float(np.mean(deployed_vals) - np.mean(s0_vals)),
                          'positive_regs': int(sum(1 for r in regs
                                                   if deployed[r]['hm'] > deployed[r]['hm_s0']))}})
    print('[score] aggregate', json.dumps({k: {'mean_hm': round(v['mean_hm'], 3),
                                               'delta': round(v['delta_vs_s0'], 3),
                                               'pos': v['positive_regs']}
                                           for k, v in aggregate.items()}), flush=True)
    print('[score] deployed rule delta %+.3f pos %d/%d'
          % (float(np.mean(deployed_vals) - np.mean(s0_vals)),
             int(sum(1 for r in regs if deployed[r]['hm'] > deployed[r]['hm_s0'])), len(regs)),
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--stage', default='fit', choices=('fit', 'score'))
    parser.add_argument('--grid', default='a13', choices=sorted(GRIDS))
    parser.add_argument('--registrations', default='1,2,3,4,5')
    parser.add_argument('--arms', default=','.join(ARMS))
    parser.add_argument('--param-sets', default='sel')
    args = parser.parse_args(argv)
    args.registrations = [r.strip() for r in args.registrations.split(',') if r.strip()]
    args.arms = tuple(a.strip() for a in args.arms.split(',') if a.strip())
    args.param_sets = tuple(p.strip() for p in args.param_sets.split(',') if p.strip())
    need(all(a in ARMS for a in args.arms), 'unknown arm')
    need(all(p in ('sel', 's0param') for p in args.param_sets), 'unknown param set')
    if args.stage == 'fit':
        command_fit(args)
    else:
        command_score(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
