"""Candidate A: apply the sealed ridge readout per fragment, then average.

One ordinary frozen-student pass per scene, exactly the audited test recipe.
For every official fragment the script accumulates three quantities on the 1 cm
representative axis: the source softmax (production p0), the mean 256-D feature
(production raw input), and softmax(feature @ B / T) for the sealed support
readout.  Query labels are never opened here.

Outputs hard predictions for
    AM  softmax(mean_feature @ B / T)   (must reproduce the sealed raw branch)
    AV  mean_fragment softmax(feature @ B / T)
plus per-scene total-variation and flip diagnostics.
"""
import argparse
import importlib.util
import json
import math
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
SUPPORT_ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                    'work2_raw_four_settings_20261109/runs')
DUMP_ROOTS = {
    '1': Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs/'
              'scpp_k5_r1_c24_dump_s20261106_a1/dump'),
    '2': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r2_c24_s20261106'),
    '3': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r3_c24_s20261106'),
    '4': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r4_c24_s20261106'),
    '5': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r5_c24_s20261106'),
}
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4)
CLASSES = 30


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def load_feature_io():
    spec = importlib.util.spec_from_file_location(
        '_a_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump_path(reg, scene):
    root = DUMP_ROOTS[reg]
    nested = root / 'dump'
    return (nested / (scene + '.npz')) if nested.is_dir() else (root / (scene + '.npz'))


def point_folds(coord, scene, pid, y, classes):
    """1-shot support folds: per class, lexicographic coordinate split in halves."""
    fold = np.zeros(len(y), dtype=np.int64)
    for c in range(classes):
        rows = np.flatnonzero(y == c)
        need(len(rows) >= 2, 'class needs two support points: %d' % c)
        order = np.lexsort((pid[rows], scene[rows], coord[rows, 2], coord[rows, 1],
                            coord[rows, 0]))
        half = int(math.ceil(len(rows) / 2.0))
        fold[rows[order[:half]]] = 0
        fold[rows[order[half:]]] = 1
        need(np.unique(fold[rows]).size == 2, 'degenerate point fold: %d' % c)
    return fold


def sealed_readout(reg, shot='5'):
    """Refit the formal 13-candidate readout on the authorised bank."""
    key = 'scpp_k%s_r%s' % (shot, reg)
    with np.load(str(SUPPORT_ROOT / (key + '_support_s20261106_a1') / 'bank.npz'),
                 allow_pickle=False) as bank:
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        group = np.asarray(bank['room']).astype(str)
        p0 = np.asarray(bank['p0'], dtype=np.float64)
        if shot == '1':
            coord = np.asarray(bank['coord'], dtype=np.float64)
            scene = np.asarray(bank['scene']).astype(str)
            pid = np.asarray(bank['point_id'], dtype=np.int64)
    folds = point_folds(coord, scene, pid, y, CLASSES) if shot == '1' else group
    oof = core.oof(x, y, group, CLASSES, 'class_room', folds, lambdas=core.LAMBDAS)
    w_eval = core.weights(y, group, CLASSES, 'class_room')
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
        return {'lambda': None, 'temperature': None, 'alpha': 0.0, 'matrix': None,
                'baseline_nll': baseline, 'chosen': 'source'}
    gram, rhs, trace = core.system(x, y, group, CLASSES, 'class_room')
    matrix, lam_abs, residual = core.solve(gram, rhs, trace, best['lambda'])
    return {'lambda': best['lambda'], 'temperature': best['temperature'],
            'alpha': best['alpha'], 'matrix': matrix, 'baseline_nll': baseline,
            'chosen': 'ridge', 'lambda_abs': lam_abs, 'residual': residual,
            'nll': best['nll']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--registration', default='1')
    parser.add_argument('--scenes', default='')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--s0-predictions', default='')
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    out.mkdir(parents=True)
    reg = args.registration
    fio = load_feature_io()
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    entry = ledger['entries']['scpp_k5_r%s' % reg]
    scenes = json.loads(LISTS.read_text(encoding='utf-8'))['datasets']['scpp']['c24']
    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    if args.limit:
        scenes = scenes[:args.limit]
    readout = sealed_readout(reg)
    s0_ref = None
    if args.s0_predictions:
        with np.load(args.s0_predictions, allow_pickle=False) as z:
            s0_ref = {s: np.asarray(z[s]) for s in z.files}
    print('[a] readout %s' % json.dumps({k: v for k, v in readout.items()
                                         if k != 'matrix'}), flush=True)
    if readout['chosen'] == 'source':
        raise RuntimeError('selected readout is the source copy; candidate A is a no-op')
    matrix, temp, alpha = readout['matrix'], readout['temperature'], readout['alpha']
    extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                    device='cuda:0', seed=20261106)
    extractor._ensure_model()
    need(not extractor.model.training, 'model is not in eval mode')
    need(all(not p.requires_grad for p in extractor.model.parameters()), 'model not frozen')
    model_sha_before = extractor.sha256_model()
    torch = extractor._torch
    from pointcept.datasets.utils import collate_fn
    dtypes = torch.float32
    report = {'registration': reg, 'readout': {k: v for k, v in readout.items() if k != 'matrix'},
              'model_sha256_before': model_sha_before, 'scenes': {}, 'query_gt_read': False}
    for si, scene in enumerate(scenes):
        started = time.time()
        with np.load(str(dump_path(reg, scene)), allow_pickle=False) as z:
            dump_p0 = np.asarray(z['p0'], dtype=np.float64)
            dump_feat = np.asarray(z['feat'], dtype=np.float32)
        seed = fio.stable_seed(extractor.seed, 'val', scene)
        with extractor._rng(seed):
            dataset = extractor._dataset('val')
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
            raw_coord = dataset.raw_coord
            prepared.pop('segment')
            inverse = prepared.get('inverse')
            need(inverse is not None, 'missing 1cm inverse')
            fragments = prepared.pop('fragment_list')
            n_rep = int(np.asarray(inverse).max()) + 1
            acc_prob = np.zeros((n_rep, CLASSES), dtype=np.float32)
            acc_feat = np.zeros((n_rep, core.DIM), dtype=np.float32)
            acc_qv = np.zeros((n_rep, CLASSES), dtype=np.float32)
            count = np.zeros(n_rep, dtype=np.int32)
            captured = []

            def capture(_module, _inputs, output):
                feature = output.feat if hasattr(output, 'feat') else output
                need(isinstance(feature, torch.Tensor) and feature.ndim == 2
                     and feature.shape[1] == core.DIM, 'bad backbone feature')
                captured.append(feature.detach())

            handle = extractor.model.backbone.register_forward_hook(capture)
            try:
                with torch.no_grad():
                    for fragment in fragments:
                        batch = fio.query_model_input(collate_fn([fragment]))
                        index = batch['index'].cpu().numpy()
                        captured.clear()
                        batch = {k: (v.to(extractor.device, non_blocking=True)
                                     if isinstance(v, torch.Tensor) else v)
                                 for k, v in batch.items()}
                        logits = extractor.model(batch)['seg_logits']
                        need(len(captured) == 1 and captured[0].shape[0] == logits.shape[0],
                             'feature/logit alignment')
                        prob = torch.softmax(logits, dim=-1).float().cpu().numpy()
                        feat = captured[0].float()
                        acc_prob[index] += prob
                        acc_feat[index] += feat.cpu().numpy()
                        scores = (feat.to(torch.float64) @ torch.as_tensor(
                            matrix, dtype=torch.float64, device=feat.device))
                        qv = torch.softmax(scores / float(temp), dim=-1).float().cpu().numpy()
                        acc_qv[index] += qv
                        count[index] += 1
                        captured.clear()
                        del logits, prob, feat, scores, qv, batch
            finally:
                handle.remove()
            need(int(count.min()) > 0, 'unvisited representative')
            inv = np.asarray(inverse)
            rep_prob = acc_prob / acc_prob.sum(1, keepdims=True, dtype=np.float32)
            rep_feat = acc_feat / count[:, None]
            rep_qv = acc_qv / count[:, None]
            p0 = rep_prob[inv].astype(np.float64)
            mean_feat = rep_feat[inv].astype(np.float64)
            qv = rep_qv[inv].astype(np.float64)
            del acc_prob, acc_feat, acc_qv, rep_prob, rep_feat, rep_qv
        n = len(raw_coord)
        need(len(p0) == n and dump_p0.shape == (n, CLASSES), 'raw axis mismatch')
        p0_gap = float(np.abs(p0 - dump_p0).max())
        pred_am = np.empty(n, dtype=np.int8)
        pred_av = np.empty(n, dtype=np.int8)
        tv = np.empty(n, dtype=np.float32)
        feat_gap = 0.0
        flips = 0
        for start in range(0, n, 200000):
            stop = min(start + 200000, n)
            part = slice(start, stop)
            chunk_feat = mean_feat[part]
            feat_gap = max(feat_gap, float(np.abs(chunk_feat - dump_feat[part]).max()))
            scores = chunk_feat @ matrix
            qm = core.distribution(scores, temp)
            qv_part = qv[part]
            tv[part] = 0.5 * np.abs(qm - qv_part).sum(1)
            flips += int((qm.argmax(1) != qv_part.argmax(1)).sum())
            pred_am[part] = core.mix(dump_p0[part], scores, temp, alpha).argmax(1)
            mixed = (1.0 - alpha) * dump_p0[part] + alpha * qv_part
            pred_av[part] = (mixed / mixed.sum(1, keepdims=True)).argmax(1)
            del scores, qm, qv_part, mixed, chunk_feat
        rows = {'points': int(n), 'representatives': int(n_rep),
                'fragments': int(len(fragments)),
                'p0_max_abs_gap_vs_dump': p0_gap,
                'feature_max_abs_gap_vs_dump': feat_gap,
                'mean_tv_qm_qv': float(tv.mean()),
                'mean_visits_per_rep': float(count.mean()),
                'flip_fraction_qm_qv': float(flips) / n,
                'flip_fraction_raw_av': float((pred_am != pred_av).mean()),
                'seconds': time.time() - started}
        if s0_ref is not None:
            ref = s0_ref[scene]
            rows['agreement_am_vs_sealed_s0'] = float((pred_am == ref).mean())
        report['scenes'][scene] = rows
        np.savez_compressed(out / (scene + '.npz'), pred_am=pred_am, pred_av=pred_av,
                            tv=tv.astype(np.float16))
        print('[a] %s n=%d rep=%d frag=%d visits=%.2f p0gap=%.2e fgap=%.2e TV=%.4f flip=%.5f %.1fs'
              % (scene, n, n_rep, len(fragments), rows['mean_visits_per_rep'], p0_gap,
                 feat_gap, rows['mean_tv_qm_qv'], rows['flip_fraction_raw_av'],
                 rows['seconds']), flush=True)
        del p0, mean_feat, qv, pred_am, pred_av, tv, dump_p0, dump_feat, raw_coord, inverse
    report['model_sha256_after'] = extractor.sha256_model()
    need(report['model_sha256_after'] == model_sha_before, 'model state changed')
    with (out / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
