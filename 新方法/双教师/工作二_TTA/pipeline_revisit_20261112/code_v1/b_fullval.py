"""Candidate B on the full ScanNet++ validation set: forward plus reconstruction.

Same audited test recipe as production.  Per scene the script accumulates the
source softmax and the mean 256-D feature, forms the raw branch probability with
the sealed per-registration readout, rebuilds the 1 cm representative axis from
`inverse`, and writes fixed reconstruction variants.  No query label is opened.
"""
import argparse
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
from a_fragment import sealed_readout
from b_reconstruct import (COS_LIMIT, LEDGER, OFFSET_LIMIT, RADIUS, SIGMA_C, SIGMA_N,
                           SIGMA_U, load_feature_io)

CLASSES = 30
BETAS = (0.5, 0.75, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--registration', default='1')
    parser.add_argument('--shot', default='5', choices=('1', '5'))
    parser.add_argument('--scenes', default='')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    out.mkdir(parents=True)
    reg = args.registration
    fio = load_feature_io()
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    entry = ledger['entries']['scpp_k%s_r%s' % (args.shot, reg)]
    root = Path(entry['data_root'])
    scenes = [str(s) for s in entry['query_scenes']]
    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    if args.limit:
        scenes = scenes[:args.limit]
    readout = sealed_readout(reg, args.shot)
    if readout['chosen'] == 'source':
        raise RuntimeError('sealed readout is the source copy')
    matrix, temp, alpha = readout['matrix'], readout['temperature'], readout['alpha']
    extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                    device='cuda:0', seed=20261106)
    extractor._ensure_model()
    if extractor.model.training or any(p.requires_grad for p in extractor.model.parameters()):
        raise RuntimeError('model is not frozen')
    model_sha = extractor.sha256_model()
    torch = extractor._torch
    from pointcept.datasets.utils import collate_fn
    report = {'registration': reg, 'shot': args.shot, 'kind': 'full_val_reconstruction',
              'query_gt_read': False,
              'readout': {k: v for k, v in readout.items() if k != 'matrix'},
              'betas': list(BETAS), 'model_sha256_before': model_sha,
              'scenes': {}, 'scene_order': scenes}
    for scene_index, scene in enumerate(scenes):
        started = time.time()
        seed = fio.stable_seed(extractor.seed, 'val', scene)
        with extractor._rng(seed):
            dataset = extractor._dataset('val')
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
            coord = np.asarray(dataset.raw_coord, dtype=np.float64)
            prepared.pop('segment')
            inverse = np.asarray(prepared.get('inverse'))
            fragments = prepared.pop('fragment_list')
            n_rep = int(inverse.max()) + 1
            acc_p = np.zeros((n_rep, CLASSES), dtype=np.float32)
            acc_f = np.zeros((n_rep, core.DIM), dtype=np.float32)
            count = np.zeros(n_rep, dtype=np.int32)
            captured = []

            def capture(_module, _inputs, output):
                feature = output.feat if hasattr(output, 'feat') else output
                if not isinstance(feature, torch.Tensor) or feature.shape[1] != core.DIM:
                    raise RuntimeError('bad backbone feature')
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
                        if len(captured) != 1 or captured[0].shape[0] != logits.shape[0]:
                            raise RuntimeError('feature/logit misalignment')
                        acc_p[index] += torch.softmax(logits, dim=-1).float().cpu().numpy()
                        acc_f[index] += captured[0].float().cpu().numpy()
                        count[index] += 1
                        captured.clear()
                        del logits, batch
            finally:
                handle.remove()
            if int(count.min()) <= 0:
                raise RuntimeError('unvisited representative')
            rep_p = acc_p / acc_p.sum(1, keepdims=True, dtype=np.float32)
            rep_f = acc_f / count[:, None]
            p0 = rep_p[inverse].astype(np.float64)
            feat = rep_f[inverse].astype(np.float64)
            del acc_p, acc_f, rep_p, rep_f
        n = len(coord)
        if p0.shape != (n, CLASSES):
            raise RuntimeError('raw axis mismatch %s' % scene)
        p_raw = np.empty_like(p0)
        for start in range(0, n, 150000):
            stop = min(start + 150000, n)
            p_raw[start:stop] = core.mix(p0[start:stop], feat[start:stop] @ matrix, temp, alpha)
        del feat
        first = np.full(n_rep, n, dtype=np.int64)
        np.minimum.at(first, inverse, np.arange(n, dtype=np.int64))
        rep_coord = coord[first]
        rep_praw = p_raw[first]
        normal = np.load(root / 'val' / scene / 'normal.npy').astype(np.float64)
        color = np.load(root / 'val' / scene / 'color.npy').astype(np.float64) / 255.0
        rep_normal, rep_color = normal[first], color[first]
        normal_norm = np.linalg.norm(normal, axis=1)
        tree = cKDTree(rep_coord)
        dist, nbr = tree.query(coord, k=3, distance_upper_bound=RADIUS, workers=4)
        valid = np.isfinite(dist) & (nbr < n_rep)
        acc = np.zeros((n, CLASSES), dtype=np.float64)
        weight_sum = np.zeros(n, dtype=np.float64)
        for slot in range(nbr.shape[1]):
            ok = valid[:, slot].copy()
            mm = np.where(ok, nbr[:, slot], 0)
            du = coord - rep_coord[mm]
            dc = color - rep_color[mm]
            cos = np.abs(np.einsum('ij,ij->i', normal, rep_normal[mm]))
            off = np.minimum(np.abs(np.einsum('ij,ij->i', du, normal)),
                             np.abs(np.einsum('ij,ij->i', du, rep_normal[mm])))
            base = np.exp(-(dist[:, slot] ** 2) / (2 * SIGMA_U ** 2))
            colour = np.exp(-np.einsum('ij,ij->i', dc, dc) / (2 * SIGMA_C ** 2))
            orient = np.exp(-(1.0 - cos) / SIGMA_N)
            ok = ok & (normal_norm > 0) & (cos >= COS_LIMIT) & (off <= OFFSET_LIMIT)
            weight = np.where(ok, base * colour * orient, 0.0)
            acc += weight[:, None] * rep_praw[mm]
            weight_sum += weight
            del du, dc, cos, off, base, colour, orient, weight
        has = weight_sum > 0
        p_new = np.where(has[:, None], acc / np.maximum(weight_sum, 1e-300)[:, None], p_raw)
        arrays = {'b0': p_raw.argmax(1).astype(np.int8)}
        for beta in BETAS:
            mixed = (1.0 - beta) * p_raw + beta * np.where(has[:, None], p_new, p_raw)
            arrays['a%03d' % int(round(beta * 100))] = mixed.argmax(1).astype(np.int8)
        np.savez_compressed(out / (scene + '.npz'), **arrays)
        report['scenes'][scene] = {'points': int(n), 'representatives': int(n_rep),
                                   'applied_fraction': float(has.mean()),
                                   'seconds': time.time() - started}
        row = report['scenes'][scene]
        print('[fullval] %2d/%d %s n=%d applied=%.4f %.1fs'
              % (scene_index + 1, len(scenes), scene, row['points'],
                 row['applied_fraction'], row['seconds']), flush=True)
        del p0, p_raw, p_new, acc, coord, color, normal, rep_coord, rep_praw, inverse
    if extractor.sha256_model() != model_sha:
        raise RuntimeError('model state changed')
    report['model_sha256_after'] = model_sha
    with (out / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
