#!/usr/bin/env python3
"""Predict without query labels. Share one frozen forward across all storage formats."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np


def load_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = load_at('hcis_update_formats', Path(__file__).resolve().with_name('pack_updates.py'))
ROOT = Path('/chencen005/users/duqifei')
REPO = ROOT / 'work2_recovery_20261118_v1/repo'
EXTRACTOR = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1/joint_inference/feature_io.py'
WEIGHT = ROOT / 'from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
GPU = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'
N_CLASSES = 57
BATCH = 1024


def probability_sha(p):
    contiguous = np.ascontiguousarray(p, dtype='<f4')
    return P.digest(memoryview(contiguous).cast('B'))


def check_geometry(row):
    scene = row['scene']
    P.require(set(row['geometry']) == {'coord', 'color', 'normal'}, 'geometry only')
    for key in ('coord', 'color', 'normal'):
        item = row['geometry'][key]
        path = DATA / 'val' / scene / (key + '.npy')
        P.require(path.stat().st_size == item['bytes'] and P.file_sha(path) == item['sha256'], f'{scene}: {key} changed')


def apply_readout(torch, survivors, raw, p0, weight, t, a):
    # Keep the original FP64 multiply, temperature and fusion path for all three decoded representations.
    if not len(survivors):
        return p0.copy()
    scores = np.empty((len(raw), N_CLASSES), dtype=np.float64)
    with torch.no_grad():
        coef = torch.as_tensor(weight, device='cuda:0', dtype=torch.float64)
        for i in range(0, len(raw), BATCH):
            x = torch.as_tensor(raw[i:i+BATCH], device='cuda:0', dtype=torch.float64)
            scores[i:i+BATCH] = (x @ coef).cpu().numpy()
    centered = (scores - scores.max(axis=1, keepdims=True)) / t
    exponent = np.exp(centered)
    mix = (1 - a) * p0[survivors].astype(np.float64) + a * (exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64))
    p = p0.copy()
    p[survivors] = (mix / mix.sum(axis=1, keepdims=True, dtype=np.float64)).astype(np.float32)
    P.require(np.isfinite(p).all(), 'nonfinite blended probability')
    return p


def scene_predictions(torch, extractor, row, w, t, alpha, probe):
    scene, n = row['scene'], row['points']
    check_geometry(row)
    tick = time.perf_counter()
    q = extractor.extract_scene(scene, 'val')
    feat, p0 = q['feat'], q['prob']
    P.require(q['checks'].get('query_gt_loaded') is False and q['checks'].get('same_forward') is True and
              q['checks'].get('original_mapping') == 'identity', 'scene extraction contract')
    P.require(feat.shape == (n, 256) and p0.shape == (n, N_CLASSES) and p0.dtype == np.float32 and
              q['point_id'].dtype == np.int64 and np.array_equal(q['point_id'], np.arange(n, dtype=np.int64)),
              f'{scene}: query axes or point order')
    valid = np.isfinite(feat).all(1)
    norm = np.linalg.norm(feat[valid].astype(np.float64), axis=1)
    valid[valid] = np.isfinite(norm) & (norm > 0)
    survivors = np.flatnonzero(valid)
    pathological = np.flatnonzero(~valid)
    raw = feat[survivors]
    pred = [p0.argmax(axis=1).astype(np.uint8)]
    hashes = {'source': probability_sha(p0)}
    flip = {}
    errors = {}
    p64 = None
    for variant in P.VARIANTS:
        p = apply_readout(torch, survivors, raw, p0, w[variant], t, alpha)
        labels = p.argmax(axis=1).astype(np.uint8)
        pred.append(labels)
        hashes[variant] = probability_sha(p)
        if variant == 'fp64':
            if probe:
                p64 = p
        else:
            flip[variant] = int(np.count_nonzero(pred[1] != labels))
            if probe:
                error = np.abs(p64 - p)
                errors[variant] = {'mean_abs': float(error.mean(dtype=np.float64)),
                                   'p99_abs': float(np.quantile(error, .99)), 'max_abs': float(error.max())}
                del error
        del p
    torch.cuda.synchronize()
    packed = np.stack(pred).tobytes(order='C')
    record = {'scene': scene, 'points': n, 'prediction_sha256': P.digest(packed),
              'label_sha256': {b: P.digest(a.tobytes()) for b, a in zip(P.BRANCHES, pred)},
              'probability_sha256': hashes,
              'pathological_rows': pathological.size, 'pathological_indices': pathological.tolist(),
              'all_point_flips_vs_fp64': flip, 'fragments': q['timings']['fragments'],
              'combined_prediction_wall_s': time.perf_counter() - tick}
    if probe:
        record['probability_error_vs_fp64'] = errors
    return packed, record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir()
    (a.out / 'predictions').mkdir()
    label_access_attempts = []
    geometry_opens = set()

    def audit(event, values):
        if event != 'open' or not values or not isinstance(values[0], (str, bytes)):
            return
        name = os.fsdecode(values[0]).replace('\\', '/')
        leaf = name.rsplit('/', 1)[-1].lower()
        if (leaf in {'segment.npy', 'segment200.npy', 'instance.npy', 'semantic.npy', 'labels.npy',
                     'control_memory.npz', 'source_support.npz'} or '/ScanNet200/train/' in name
                or '/open3dis_cache/' in name or 'f2_anchor_isb_' in name):
            label_access_attempts.append(leaf)
            raise PermissionError('query worker may not open labels or training banks')
        if '/ScanNet200/val/' in name and name.lower().endswith(('.npy', '.npz')):
            P.require(leaf in {'coord.npy', 'color.npy', 'normal.npy'}, 'query geometry path not allowed')
            geometry_opens.add(name)

    sys.addaudithook(audit)
    tick = time.perf_counter()
    current_ns = os.readlink('/proc/self/ns/net')
    interfaces = sorted(name for _, name in socket.if_nameindex())
    P.require(os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and os.getuid() == int(os.environ['HCIS_OWNER_UID']),
              'GPU or user is outside scheduled guard')
    P.require(current_ns != os.environ['HCIS_ORIGINAL_NETNS'] and set(interfaces) <= {'lo', 'tunl0'}
              and not Path('/proc/net/route').read_text().splitlines()[1:], 'query worker lacks network isolation')
    P.require(os.environ.get('HCIS_GPU_RESERVATION_ID') == '36', 'unbound GPU reservation')
    inp = a.inputs / 'experiment_inputs.json'
    info = P.read_json(inp)
    input_sha = P.file_sha(inp)
    P.require(info['schema'] == 'hcis_sgca_int8_inputs_v1' and info['seed'] == P.SEED
              and tuple(info['branches']) == P.BRANCHES and tuple(info['probes']) == P.SMOKE
              and info['scene_plan_sha256'] == P.PLAN_SHA and info['archive_reference_seal_sha256'] == P.OLD_SEAL_SHA
              and info['checkpoint_sha256'] == P.CHECKPOINT_SHA and info['model_state_sha256'] == P.MODEL_SHA,
              'invalid experiment identity')
    rows = {r['scene']: r for r in info['scenes']}
    P.require(len(rows) == len(info['scenes']) == 312 and sum(r['points'] for r in rows.values()) == 49540568
              and set(rows) == set(info['references']), 'unexpected scene set')
    cfg = a.inputs / 'config_inference.py'
    P.require(P.file_sha(cfg) == P.CONFIG_SHA == info['recipe_sha256'] and P.file_sha(WEIGHT) == P.CHECKPOINT_SHA
              and P.file_sha(EXTRACTOR) == info['extractor_sha256'] == '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
              and P.file_sha(DATA / 'sc200_regis_5_10.txt') == info['registration_sha256']
              and P.file_sha(a.inputs / 'package_report.json') == info['pack_report_sha256'], 'bound resource changed')
    w = {}
    metadata = {}
    for b in P.VARIANTS:
        path = a.inputs / (b + '.npz')
        P.require(P.file_sha(path) == info['packages_sha256'][b], f'{b} package identity')
        metadata[b], w[b] = P.decode(path, b)
        for key in P.BASE_KEYS[1:]:
            P.require(np.array_equal(metadata[b][key], metadata['fp64'][key]), 'decision metadata changed')
    t, alpha = (float(metadata['fp64'][k]) for k in ('temperature', 'alpha'))

    io = load_at('hcis_frozen_geometry_extractor', EXTRACTOR)
    io._find_root = lambda _: REPO
    import torch

    P.require(torch.cuda.device_count() == 1, 'expected one visible GPU')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ex = io.FrozenExtractor(cfg, WEIGHT, device='cuda:0', seed=P.SEED)
    P.require(ex.data_root == DATA and ex.shot == 5 and ex.regis == 1 and
              ex.class_names == metadata['fp64']['vocabulary'].tolist(), 'geometry root, registration or class order changed')
    ex._ensure_model()
    dataset = ex._dataset('val')
    torch.cuda.synchronize()
    P.require(set(dataset.scene_to_idx) == set(rows) and len(dataset.scene_to_idx) == 312, 'official query membership changed')
    P.require(ex.sha256_model() == P.MODEL_SHA, 'frozen student state mismatch')
    runtime = {'seed': P.SEED, 'device': torch.cuda.get_device_name(0), 'uuid': GPU, 'reservation_id': 36,
               'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0],
               'numpy': np.__version__, 'readout_dtype': 'float64', 'tf32': False, 'mixed_precision': False,
               'cpu_threads': 4, 'readout_score_batch_size': BATCH, 'config_sha256': info['recipe_sha256'],
               'inputs_sha256': input_sha, 'initialized_wall_s': time.perf_counter() - tick,
               'network_namespace_isolated': True, 'network_interfaces': interfaces, 'query_labels_read': False,
               'single_source_forward_per_scan': True}
    P.emit(a.out / 'runtime.json', runtime)
    print('READY SC200 k5/regis1: {} on {}'.format(runtime['torch'], runtime['device']), flush=True)
    scan_start = time.perf_counter()
    results = {}
    torch.cuda.reset_peak_memory_stats()
    order = (*P.SMOKE, *(s for s in rows if s not in P.SMOKE))
    for i, scene in enumerate(order, 1):
        packed, result = scene_predictions(torch, ex, rows[scene], w, t, alpha, i <= 3)
        ref = info['references'][scene]
        for b in ('source', 'fp64'):
            result[b + '_labels_exact'] = result['label_sha256'][b] == ref['labels'][b]
            result[b + '_probs_exact'] = result['probability_sha256'][b] == ref['probabilities'][b]
        P.put(a.out / 'predictions' / (scene + '.bin'), packed)
        if not all(result[b + suffix] for b in ('source', 'fp64') for suffix in ('_labels_exact', '_probs_exact')):
            P.emit(a.out / 'baseline_mismatch.json', {'reference': ref, 'observed': result, 'completed_before_mismatch': i - 1})
            raise RuntimeError(f'{scene}: historical source or FP64 parity failed; run stopped')
        results[scene] = result
        if i <= 3:
            msg = ', '.join(f'{b} {result["all_point_flips_vs_fp64"][b]}/{result["points"]}' for b in ('fp16', 'int8'))
            print(f'PROBE {i}/3 {scene} source + FP64 exact; label changes: {msg}', flush=True)
        if i == 3:
            P.emit(a.out / 'probe_report.json', {'probe_rows': [results[s] for s in P.SMOKE],
                                                 'comparison_has_no_query_ground_truth': True})
            print('PROBE PASSED; remaining 309 scenes start', flush=True)
        if i % 12 == 0:
            print(f'PROGRESS {i}/312 scenes, {time.perf_counter() - scan_start:.1f} s', flush=True)
    P.require(not label_access_attempts and len(geometry_opens) == 312 * 3, 'read scope differs from geometry-only protocol')
    P.require(ex.sha256_model() == P.MODEL_SHA, 'student state changed during prediction')
    P.require(P.file_sha(inp) == input_sha, 'input manifest changed during prediction')
    for scene, rec in results.items():
        P.require(P.file_sha(a.out / 'predictions' / (scene + '.bin')) == rec['prediction_sha256'], 'output hash before sealing')
    summary = {'scenes': len(results), 'points': 49540568, 'historical_source_fp64_label_parity_scenes': len(results),
               'historical_source_fp64_probability_parity_scenes': len(results), 'audited_geometry_paths': len(geometry_opens),
               'query_label_attempts': len(label_access_attempts), 'evaluation_performed': False,
               'wall_seconds_from_start': time.perf_counter() - tick, 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
               'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    P.emit(a.out / 'prediction_summary.json', summary)
    seal = {'schema': 'hcis_sgca_int8_prediction_seal_v1', 'status': 'sealed', 'seed': P.SEED,
            'branches': list(P.BRANCHES), 'inputs_sha256': input_sha,
            'query_labels_read': False, 'evaluation_performed': False,
            'point_order': 'original NPY row index; C-contiguous (branches, points) uint8',
            'runtime_sha256': P.file_sha(a.out / 'runtime.json'), 'probe_sha256': P.file_sha(a.out / 'probe_report.json'),
            'prediction_summary_sha256': P.file_sha(a.out / 'prediction_summary.json'),
            'rows': [results[scene] for scene in rows]}
    P.emit(a.out / 'prediction_seal.json', seal)
    print('SEALED ' + P.file_sha(a.out / 'prediction_seal.json'), flush=True)


if __name__ == '__main__':
    main()
