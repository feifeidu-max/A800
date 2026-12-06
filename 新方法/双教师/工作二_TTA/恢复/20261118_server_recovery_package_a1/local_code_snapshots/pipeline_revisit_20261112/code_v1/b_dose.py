"""Candidate B dose scan: higher beta and the no-gate variant.

Same reconstruction as b_reconstruct.py (kept unchanged as the sealed stage-3
script).  This script only writes the extra fixed variants, so the earlier
result cannot be silently altered:

    b0      raw branch (parity endpoint)
    d075    distance+colour+normal, beta 0.75, disagreement gate
    d100    distance+colour+normal, beta 1.00, disagreement gate
    a075    same weights, beta 0.75, no gate
    a100    same weights, beta 1.00, no gate

CPU only; no backbone forward; query labels are never opened here.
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
from b_reconstruct import (LEDGER, LISTS, COS_LIMIT, OFFSET_LIMIT, RADIUS, SIGMA_C,
                           SIGMA_N, SIGMA_U, dump_path, geometry_rng, load_feature_io)

CLASSES = 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--registration', default='1')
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
    entry = ledger['entries']['scpp_k5_r%s' % reg]
    root = Path(entry['data_root'])
    extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                    device='cuda:0', seed=20261106)
    scenes = json.loads(LISTS.read_text(encoding='utf-8'))['datasets']['scpp']['c24']
    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    if args.limit:
        scenes = scenes[:args.limit]
    readout = sealed_readout(reg)
    if readout['chosen'] == 'source':
        raise RuntimeError('sealed readout is the source copy')
    matrix, temp, alpha = readout['matrix'], readout['temperature'], readout['alpha']
    report = {'registration': reg, 'query_gt_read': False, 'kind': 'dose_scan',
              'readout': {k: v for k, v in readout.items() if k != 'matrix'},
              'fixed_betas': [0.75, 1.0], 'scene_order': scenes, 'scenes': {}}
    for scene in scenes:
        started = time.time()
        with np.load(str(dump_path(reg, scene)), allow_pickle=False) as z:
            p0_src = np.asarray(z['p0'], dtype=np.float64)
            feat = np.asarray(z['feat'], dtype=np.float32)
        coord = np.load(root / 'val' / scene / 'coord.npy').astype(np.float64)
        color = np.load(root / 'val' / scene / 'color.npy').astype(np.float64) / 255.0
        normal = np.load(root / 'val' / scene / 'normal.npy').astype(np.float64)
        n = len(coord)
        if p0_src.shape != (n, CLASSES) or color.shape != (n, 3) or normal.shape != (n, 3):
            raise RuntimeError('geometry/p0 shape mismatch %s' % scene)
        p0 = np.empty_like(p0_src)
        for start in range(0, n, 150000):
            stop = min(start + 150000, n)
            scores = np.asarray(feat[start:stop], dtype=np.float64) @ matrix
            p0[start:stop] = core.mix(p0_src[start:stop], scores, temp, alpha)
            del scores
        del feat, p0_src
        seed = fio.stable_seed(extractor.seed, 'val', scene)
        with geometry_rng(seed):
            dataset = extractor._dataset('val')
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
            prepared.pop('segment')
            prepared.pop('fragment_list')
            inverse = np.asarray(prepared.get('inverse'))
            raw_coord = np.asarray(dataset.raw_coord)
        n_rep = int(inverse.max()) + 1
        first = np.full(n_rep, n, dtype=np.int64)
        np.minimum.at(first, inverse, np.arange(n, dtype=np.int64))
        if int(first.max()) >= n:
            raise RuntimeError('inverse leaves an empty representative')
        rep_coord, rep_color = coord[first], color[first]
        rep_normal, rep_p0 = normal[first], p0[first]
        rep_arg = rep_p0.argmax(1)
        normal_norm = np.linalg.norm(normal, axis=1)
        tree = cKDTree(rep_coord)
        dist, nbr = tree.query(coord, k=3, distance_upper_bound=RADIUS, workers=4)
        valid = np.isfinite(dist) & (nbr < n_rep)
        acc = np.zeros((n, CLASSES), dtype=np.float64)
        weight_sum = np.zeros(n, dtype=np.float64)
        args_ok = np.ones((n, nbr.shape[1]), dtype=bool)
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
            args_ok[:, slot] = ok
            weight = np.where(ok, base * colour * orient, 0.0)
            acc += weight[:, None] * rep_p0[mm]
            weight_sum += weight
            del du, dc, cos, off, base, colour, orient, weight
        has = weight_sum > 0
        p_new = np.where(has[:, None], acc / np.maximum(weight_sum, 1e-300)[:, None], p0)
        am = np.where(args_ok, rep_arg[np.where(valid, nbr, 0)], -1)
        chosen = am >= 0
        gate = (np.where(chosen, am, -1).max(1) != np.where(chosen, am, 99).min(1)) & has
        arrays = {'b0': p0.argmax(1).astype(np.int8)}
        for name, beta, use_gate in (('d075', 0.75, True), ('d100', 1.0, True),
                                     ('a075', 0.75, False), ('a100', 1.0, False)):
            mask = gate if use_gate else has
            mixed = (1.0 - beta) * p0 + beta * np.where(mask[:, None], p_new, p0)
            arrays[name] = mixed.argmax(1).astype(np.int8)
        np.savez_compressed(out / (scene + '.npz'), **arrays)
        report['scenes'][scene] = {
            'points': int(n), 'representatives': int(n_rep),
            'applied_fraction_gate': float(gate.mean()),
            'applied_fraction_all': float(has.mean()),
            'seconds': time.time() - started}
        print('[dose] %s n=%d gate=%.4f all=%.4f %.1fs'
              % (scene, n, gate.mean(), has.mean(), time.time() - started), flush=True)
        del p0, coord, color, normal, rep_coord, rep_color, rep_normal, rep_p0
        del acc, p_new, arrays, inverse, raw_coord
    with (out / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
