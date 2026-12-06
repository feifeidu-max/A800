"""Candidate B: geometry-gated reconstruction of raw-point probabilities from
the 1 cm representative axis of the ScanNet++ test recipe.

CPU-only.  The 1 cm representatives are recovered exactly from the audited
`inverse` map (representative id = smallest raw row with that inverse value), so
no new forward pass is needed: the representative probability is a gather of the
raw branch, which is recomputed from the cached 256-D feature and the sealed
per-registration readout (B, T, alpha).

Variants written per scene (fixed, declared before scoring):
    b0          raw branch (softmax of mixed readout at the exact inverse)
    dist        distance-only weights, beta 0.5, disagreement gate
    full        distance+colour+normal weights, beta 0.5, disagreement gate
    full025     same weights, beta 0.25
    full_all    same weights, beta 0.5, no disagreement gate
Query labels are never opened here.
"""
import argparse
import contextlib
import importlib.util
import json
import random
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

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')
LISTS = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/plans_v3/dev_scene_lists.json')
DUMP_ROOTS = {
    '1': Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs/'
              'scpp_k5_r1_c24_dump_s20261106_a1/dump'),
    '2': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r2_c24_s20261106'),
    '3': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r3_c24_s20261106'),
    '4': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r4_c24_s20261106'),
    '5': Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/scpp_k5_r5_c24_s20261106'),
}
SIGMA_U = 0.02
SIGMA_C = 0.10
SIGMA_N = 0.10
RADIUS = 0.03
COS_LIMIT = float(np.cos(np.deg2rad(30.0)))
OFFSET_LIMIT = 0.01
CLASSES = 30


@contextlib.contextmanager
def geometry_rng(seed):
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def load_feature_io():
    spec = importlib.util.spec_from_file_location(
        '_b_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump_path(reg, scene):
    root = DUMP_ROOTS[reg]
    nested = root / 'dump'
    return (nested / (scene + '.npz')) if nested.is_dir() else (root / (scene + '.npz'))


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
    report = {'registration': reg, 'query_gt_read': False,
              'constants': {'sigma_u': SIGMA_U, 'sigma_c': SIGMA_C, 'sigma_n': SIGMA_N,
                            'radius': RADIUS, 'cos_limit': COS_LIMIT,
                            'offset_limit': OFFSET_LIMIT},
              'primary_beta': 0.5, 'scenes': {}}
    readout = sealed_readout(reg)
    if readout['chosen'] == 'source':
        raise RuntimeError('sealed readout is the source copy; nothing to reconstruct')
    matrix, temp, alpha = readout['matrix'], readout['temperature'], readout['alpha']
    report['readout'] = {k: v for k, v in readout.items() if k != 'matrix'}
    for scene in scenes:
        started = time.time()
        with np.load(str(dump_path(reg, scene)), allow_pickle=False) as z:
            p0_src = np.asarray(z['p0'], dtype=np.float64)
            feat = np.asarray(z['feat'], dtype=np.float32)
        coord = np.load(root / 'val' / scene / 'coord.npy').astype(np.float64)
        color = np.load(root / 'val' / scene / 'color.npy').astype(np.float64) / 255.0
        normal = np.load(root / 'val' / scene / 'normal.npy').astype(np.float64)
        n = len(coord)
        need = p0_src.shape == (n, CLASSES) and color.shape == (n, 3) and normal.shape == (n, 3)
        if not need:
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
        rep_coord = coord[first]
        rep_color = color[first]
        rep_normal = normal[first]
        rep_p0 = p0[first]
        rep_arg = rep_p0.argmax(1)
        normal_norm = np.linalg.norm(normal, axis=1)
        tree = cKDTree(rep_coord)
        dist, nbr = tree.query(coord, k=3, distance_upper_bound=RADIUS, workers=4)
        if dist.ndim == 1:
            dist = dist[:, None]
            nbr = nbr[:, None]
        valid = np.isfinite(dist) & (nbr < n_rep)
        acc_full = np.zeros((n, CLASSES), dtype=np.float64)
        w_full = np.zeros(n, dtype=np.float64)
        acc_dist = np.zeros((n, CLASSES), dtype=np.float64)
        w_dist = np.zeros(n, dtype=np.float64)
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
            acc_full += weight[:, None] * rep_p0[mm]
            w_full += weight
            acc_dist += np.where(ok, base, 0.0)[:, None] * rep_p0[mm]
            w_dist += np.where(ok, base, 0.0)
            del du, dc, cos, off, base, colour, orient, weight
        has = w_full > 0
        am = np.where(args_ok, rep_arg[np.where(valid, nbr, 0)], -1)
        chosen = am >= 0
        high = np.where(chosen, am, -1).max(1)
        low = np.where(chosen, am, 99).min(1)
        disagree = high != low
        p_full = np.where(has[:, None], acc_full / np.maximum(w_full, 1e-300)[:, None], p0)
        p_dist = np.where(w_dist[:, None] > 0,
                          acc_dist / np.maximum(w_dist, 1e-300)[:, None], p0)
        gate = disagree & has
        variants = {}
        variants['b0'] = p0.argmax(1)
        variants['dist'] = ((1 - 0.5) * p0 + 0.5 * np.where(gate[:, None], p_dist, p0)).argmax(1)
        variants['full'] = ((1 - 0.5) * p0 + 0.5 * np.where(gate[:, None], p_full, p0)).argmax(1)
        variants['full025'] = ((1 - 0.25) * p0 + 0.25 * np.where(gate[:, None], p_full, p0)).argmax(1)
        variants['full_all'] = ((1 - 0.5) * p0 + 0.5 * np.where(has[:, None], p_full, p0)).argmax(1)
        arrays = {k: np.asarray(v, dtype=np.int8) for k, v in variants.items()}
        np.savez_compressed(out / (scene + '.npz'), **arrays)
        report['scenes'][scene] = {
            'points': int(n), 'representatives': int(n_rep),
            'multi_rep_fraction': float((np.bincount(inverse) > 1).mean()),
            'mean_candidates': float(valid.sum(1).mean()),
            'applied_fraction': float(gate.mean()),
            'no_neighbour_fraction': float((~has).mean()),
            'mean_abs_delta_full': float(np.abs(p_full - p0)[gate].mean()) if gate.any() else 0.0,
            'flip_full_vs_b0': float((arrays['full'] != arrays['b0']).mean()),
            'seconds': time.time() - started}
        print('[b] %s n=%d rep=%d applied=%.4f flip=%.5f %.1fs'
              % (scene, n, n_rep, report['scenes'][scene]['applied_fraction'],
                 report['scenes'][scene]['flip_full_vs_b0'],
                 report['scenes'][scene]['seconds']), flush=True)
        del p0, coord, color, normal, rep_coord, rep_color, rep_normal, rep_p0
        del acc_full, acc_dist, p_full, p_dist, arrays, inverse, raw_coord
    with (out / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
