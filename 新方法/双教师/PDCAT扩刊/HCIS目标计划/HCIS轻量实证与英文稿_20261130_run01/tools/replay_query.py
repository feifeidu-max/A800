import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np

ROOT = Path('/chencen005/users/duqifei')
REPO = ROOT / 'work2_recovery_20261118_v1/repo'
WORKER = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1/joint_inference/feature_io.py'
WEIGHT = ROOT / 'from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
GPU = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'
SEED = 20261106
SCENE = 'scene0088_01'


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(x)
    return h.hexdigest()


def emit(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def load_extractor():
    if file_sha(WORKER) != EXTRACTOR_SHA:
        raise ValueError('Existing server extractor does not match the bound version')
    spec = importlib.util.spec_from_file_location('frozen_geometry_extractor', WORKER)
    io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(io)
    io._find_root = lambda _: REPO
    return io


def compare(bundle, info, arm, probabilities, labels):
    key = f'{arm}_{SCENE}'
    ref = info['references'][key]
    path = bundle / 'refs' / (key + '.bin')
    if file_sha(path) != ref['prediction_sha256']:
        raise ValueError('Frozen reference labels do not match the input manifest')
    old = np.fromfile(path, dtype=np.uint8)
    wrong = int(np.count_nonzero(old != labels))
    ph = digest(np.ascontiguousarray(probabilities, dtype='<f4').tobytes())
    return {'points': int(len(old)), 'different_labels': wrong, 'different_label_fraction': wrong / len(old),
            'new_probability_sha256': ph, 'historical_probability_sha256': ref['probability_sha256'],
            'exact_probability_digest': ph == ref['probability_sha256'], 'output_uint8_bytes': labels.nbytes,
            'output_sha256': digest(labels.tobytes())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    args.output.mkdir()
    bundle = args.bundle.resolve()
    info = json.loads((bundle / 'manifest.json').read_bytes())
    cfg, readout = bundle / 'config_inference.py', bundle / 'readout.npz'
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU or os.getuid() != int(os.environ['HCIS_OWNER_UID']):
        raise RuntimeError('GPU UUID or user identity differs from the outer guard')
    interfaces = sorted(name for _, name in socket.if_nameindex())
    active_routes = Path('/proc/net/route').read_text().splitlines()[1:]
    if set(interfaces) - {'lo', 'tunl0'} or active_routes or os.readlink('/proc/self/ns/net') == os.environ['HCIS_ORIGINAL_NETNS']:
        raise RuntimeError('Process was not isolated from external network routes')
    if file_sha(WEIGHT) != info['checkpoint_sha256'] or file_sha(cfg) != info['generated_config_sha256'] or file_sha(readout) != info['readout_sha256']:
        raise ValueError('Checkpoint, recipe or readout identity differs')
    geom_root = Path('/chencen005/server_management/datasets/public/ScanNet200/val')
    for k, recorded in info['geometry_for_comparison'][SCENE]['geometry'].items():
        if k not in {'coord', 'color', 'normal'} or file_sha(geom_root / SCENE / (k + '.npy')) != recorded['sha256']:
            raise ValueError('Query geometry SHA mismatch')

    accessed = set()
    def audit(event, values):
        if event != 'open' or not values or not isinstance(values[0], (str, bytes)):
            return
        name = os.fsdecode(values[0]).replace('\\', '/')
        leaf = name.rsplit('/', 1)[-1]
        if 'f2_anchor_isb_' in name or leaf in ('segment.npy', 'segment200.npy', 'instance.npy', 'control_memory.npz', 'source_support.npz'):
            raise PermissionError('replay attempted a label, support bank or anchor path')
        if name.endswith('.npy') or leaf in ('sc200_regis_5_10.txt', 'readout.npz'):
            accessed.add(name)

    sys.addaudithook(audit)
    io = load_extractor()
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one visible GPU')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    extractor = io.FrozenExtractor(cfg, WEIGHT, device='cuda:0', seed=SEED)
    with np.load(readout, allow_pickle=False) as z:
        if list(z['vocabulary']) != extractor.class_names or str(z['checkpoint_sha256']) != info['checkpoint_sha256']:
            raise ValueError('Decision vocabulary or backbone mismatch')
        w = z['weight'].copy(order='F')
        t, a = float(z['temperature']), float(z['alpha'])
    if w.shape != (256, 57) or w.dtype != np.float64 or not np.isfinite(w).all() or t <= 0 or not 0 <= a <= 1:
        raise ValueError('Unexpected decision state')
    start = time.perf_counter()
    extractor._ensure_model()
    extractor._dataset('val')
    torch.cuda.synchronize()
    initialization_s = time.perf_counter() - start
    model_hash = extractor.sha256_model()
    if model_hash != MODEL_SHA:
        raise ValueError(f'Restored model state differs: {model_hash}')
    params = sum(p.numel() for p in extractor.model.parameters())
    state_cpu = {k: v.detach().cpu() for k, v in extractor.model.state_dict().items()}
    export = args.output / 'student_model_only.pt'
    with export.open('xb') as f:
        torch.save({'state_dict': state_cpu}, f)
    del state_cpu
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    q = extractor.extract_scene(SCENE, 'val')
    feat, p0 = q['feat'], q['prob']
    valid = np.isfinite(feat).all(1)
    valid[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1) > 0
    survivors = np.flatnonzero(valid)
    raw = feat[survivors]
    scores = np.empty((len(raw), 57), dtype=np.float64)
    with torch.no_grad():
        coef = torch.as_tensor(w, device='cuda:0', dtype=torch.float64)
        for i in range(0, len(raw), 1024):
            x = torch.as_tensor(raw[i:i+1024], device='cuda:0', dtype=torch.float64)
            scores[i:i+1024] = (x @ coef).cpu().numpy()
    centered = (scores - scores.max(axis=1, keepdims=True)) / t
    exponent = np.exp(centered)
    mix = (1 - a) * p0[survivors].astype(np.float64) + a * (exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64))
    p = p0.copy()
    p[survivors] = (mix / mix.sum(axis=1, keepdims=True, dtype=np.float64)).astype(np.float32)
    labels = p.argmax(axis=1).astype(np.uint8)
    with (args.output / 'query_output_uint8.bin').open('xb') as f:
        f.write(labels.tobytes())
    torch.cuda.synchronize()
    replay_s = time.perf_counter() - start
    factors = {'source_from_same_forward': compare(bundle, info, 'source_probability', p0, p0.argmax(1).astype(np.uint8)),
               'sgca': compare(bundle, info, 'linear', p, labels)}
    output = {'scene': SCENE, 'seed': SEED, 'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'cuda': torch.version.cuda, 'parameters_in_student': params, 'deployed_coefficient_count': w.size,
              'original_training_checkpoint_bytes': WEIGHT.stat().st_size, 'exported_student_only_bytes': export.stat().st_size,
              'exported_student_only_sha256': file_sha(export), 'model_state_sha256': model_hash,
              'inference_recipe_bytes': cfg.stat().st_size, 'incremental_decision_package_bytes': readout.stat().st_size,
              'registration_list_bytes': (extractor.data_root / 'sc200_regis_5_10.txt').stat().st_size,
              'registration_list_used_for_trial_identity_only': True,
              'initialization_s': initialization_s, 'single_replay_online_s': replay_s,
              'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'fragments': q['timings']['fragments'], 'points': int(len(labels)), 'valid_features': int(len(survivors)),
              'net_namespace_changed': True, 'network_interfaces': interfaces, 'ipv4_route_entries': len(active_routes),
              'audited_python_geometry_and_metadata_opens': sorted(accessed), 'comparisons': factors}
    emit(args.output / 'replay.json', output)
    print(json.dumps(output, indent=2), flush=True)
    return int(factors['sgca']['different_labels'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
