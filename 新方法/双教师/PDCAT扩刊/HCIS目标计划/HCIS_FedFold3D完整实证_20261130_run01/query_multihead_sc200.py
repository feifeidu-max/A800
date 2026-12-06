#!/usr/bin/env python3
"""Label-free official ScanNet200 query: one frozen forward, multiple readouts."""
import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import io as bytes_io
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time

import numpy as np


ROOT = Path('/chencen005/users/duqifei')
REPO = ROOT / 'work2_recovery_20261118_v1/repo'
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
DEFAULT_FROZEN = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
EXTRACTOR = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1/joint_inference/feature_io.py'
CHECKPOINT = ROOT / ('from_home/fewshot/HOP3D/exp/scannet200/'
                     'dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
STATE_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
MANIFEST_SHA = '8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43'
CONFIG_SHA = 'b13a3f4b4580af8d296c9a282b87ae241f605939ff7ee5bcb4e0382a6ace2b06'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
HEAD_SHA = '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b'
SUPPORT_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
E2_BASE = 'e2_scn200_5shot_regis1_readouts.npz'
R1_INPUTS = {
    E2_BASE: 'a53684e5031afbb0952d15cd0b4bfca7cbe34a7eade413459dd521b45f6ad5fe',
    'dp_candidates.npz': 'e8b9e2721e08de3d374408a167c4bc2a49898b1e78b3f63f125990cfec907a21',
    'dp_real.json': 'aa11ed9cc29577157f6b1742a7c15bc59e3cd2e77d12d01d7c0ea55599661968',
}
GPU_UUID = {'35': 'GPU-a9259000-9518-f407-b46e-d1331b8d7018',
            '57': 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'}
SEED, D, K, BLOCK = 20261106, 256, 57, 16384
N_SCENES, N_POINTS = 312, 49540568
GEOMETRY = ('coord', 'color', 'normal')
SCENE = re.compile(r'scene[0-9]{4}_[0-9]{2}')
DIGEST = re.compile(r'[0-9a-f]{64}')
E2_NAMES = ('sgca_central', 'sgca_archived_mix', 'central_uniform_ridge') + tuple(
    f'{t}__{m}' for t in ('iid', 'dirichlet_b01', 'dirichlet_b05', 'one_room')
    for m in ('sgca', 'local_only', 'fedavg', 'fedprox', 'fedproto'))
E4_NAMES = ('W_epsinf_clip_only', 'W_unclipped_probe_reference') + tuple(
    f'W_eps{e}_{m}' for e in ('0p5', '1', '2', '5', '10') for m in ('naive', 'second_order'))
SEAL_SCHEMA = 'hcis_fedfold_sc200_full_query_prediction_seal_v1'


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def sid(path):
    s = path.stat()
    need(stat.S_ISREG(s.st_mode), f'not a regular input: {path}')
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def regular(path):
    need(path.resolve(strict=True) == path and path.is_file(), f'input redirected: {path}')
    return path


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def bound_file(path, digest):
    regular(path)
    before = sid(path)
    need(file_sha(path) == digest and sid(path) == before, f'digest or identity mismatch: {path}')
    return before


def bound_bytes(path, digest):
    data = regular(path).read_bytes()
    need(sha(data) == digest, f'digest mismatch: {path}')
    return data


def json_bytes(value):
    return json.dumps(value, indent=2, allow_nan=False).encode('ascii') + b'\n'


def load_bound_module(path, digest, name):
    # Compile the verified bytes; never execute a neighbouring .pyc.
    code = bound_bytes(path, digest)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(code, str(path), 'exec'), module.__dict__)
    return module


@dataclass
class Readouts:
    e2: dict
    e4: dict
    asset_sha256: dict

    @property
    def branches(self):
        return ('source_p0',) + tuple('e2__' + k for k in self.e2) + tuple('e4__' + k for k in self.e4)


def load_e2(data, checkpoint_sha, registration, names):
    with np.load(bytes_io.BytesIO(data), allow_pickle=False, max_header_size=4096) as z:
        need(set(z.files) == {'schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha'}
             and z['schema'].item() == 'e2_readouts_v1' and tuple(z['name'].tolist()) == names,
             'E2 branch axis or schema differs')
        meta = json.loads(z['metadata'].item())
        w, b, valid, temp, alpha = (z[k] for k in ('W', 'bias', 'class_valid', 'temperature', 'alpha'))
    need(tuple(meta[k] for k in ('dataset', 'shot', 'registration', 'encoder_sha256')) ==
         ('ScanNet200', 5, registration, checkpoint_sha)
         and meta['class_order'] == 'frozen checkpoint native local indices [0,K)', 'E2 encoder binding differs')
    m = len(names)
    need(w.shape == (m, D, K) and b.shape == valid.shape == (m, K) and temp.shape == alpha.shape == (m,)
         and all(a.dtype == np.dtype('<f8') and np.isfinite(a).all() for a in (w, b, temp, alpha))
         and valid.dtype == np.dtype('bool') and valid.any(axis=1).all() and (temp > 0).all()
         and ((0 <= alpha) & (alpha <= 1)).all(), 'E2 weight or calibration layout differs')
    return {key: (w[i], b[i], valid[i], float(temp[i]), float(alpha[i])) for i, key in enumerate(names)}


def load_e4(data, expected_names, weight_digests=None):
    with np.load(bytes_io.BytesIO(data), allow_pickle=False, max_header_size=4096) as z:
        need(tuple(z.files) == expected_names, 'E4 branch axis differs')
        weights = {key: z[key] for key in expected_names}
    for key, w in weights.items():
        need(w.shape == (D, K) and w.dtype == np.dtype('<f8') and np.isfinite(w).all()
             and (weight_digests is None or sha(w.tobytes(order='C')) == weight_digests[key]),
             'invalid E4 FP64 candidate: ' + key)
    return weights


def r1_readouts(stage):
    data = {name: bound_bytes(stage / name, digest) for name, digest in R1_INPUTS.items()}
    doc = json.loads(data['dp_real.json'])
    inp, ev = doc['input'], doc['candidate_archive']
    axis = ('dataset', 'shot', 'registration', 'checkpoint_sha256_from_seal_not_loaded',
            'model_state_sha256_from_seal')
    need(doc['status'] == 'completed' and doc['protocol']['query_accessed'] is False
         and tuple(inp[k] for k in axis) == ('ScanNet200', 5, 1, CHECKPOINT_SHA, STATE_SHA)
         and ev['sha256'] == R1_INPUTS['dp_candidates.npz'] and ev['weights_are_full_support'] is True
         and ev['finite_epsilon_candidate_draw_index'] == 0
         and ev['scores'] == 'raw float features @ W, output columns are original local class IDs by index'
         and tuple(ev['weight_sha256_le_float64_C_order']) == E4_NAMES, 'E4 support evidence differs')
    return Readouts(load_e2(data[E2_BASE], CHECKPOINT_SHA, 1, E2_NAMES),
                    load_e4(data['dp_candidates.npz'], E4_NAMES, ev['weight_sha256_le_float64_C_order']),
                    dict(R1_INPUTS))


def predict(raw, p0, readouts, block=BLOCK):
    """Repeat the D12 probability rule in bounded FP64 CPU blocks."""
    n = len(raw)
    need(raw.dtype == p0.dtype == np.dtype('<f4') and raw.shape == (n, D) and p0.shape == (n, K)
         and n > 0 and block > 0, 'unexpected shared raw feature/probability layout')
    output = np.empty((len(readouts.branches), n), dtype=np.uint8, order='C')
    for start in range(0, n, block):
        span = slice(start, min(start + block, n))
        x = np.asarray(raw[span], dtype=np.float64, order='C')
        orig = p0[span]
        source = orig.astype(np.float64)
        mass = source.sum(axis=1, keepdims=True)
        need(np.isfinite(source).all() and ((0 <= source) & (source <= 1)).all()
             and np.allclose(mass, 1., atol=1e-5, rtol=0), 'invalid P0')
        source /= mass
        finite = np.isfinite(x).all(axis=1)
        good = finite & np.any(x != 0., axis=1)
        need(not readouts.e4 or finite.all(), 'pure E4 cannot score a nonfinite point; no substitution')
        keep = x if good.all() else x[good]
        base = orig.argmax(axis=1)
        output[0, span] = base
        for i, (w, b, valid, temp, alpha) in enumerate(readouts.e2.values(), 1):
            # A zero/nonfinite feature falls back to normalized P0, regardless of the head.
            out = output[i, span]
            out[:] = base
            if len(keep) == 0 or alpha == 0.:
                continue
            z = keep @ w + b
            need(np.isfinite(z).all(), 'nonfinite E2 affine scores')
            z[:, ~valid] = -np.inf
            z -= z.max(axis=1, keepdims=True)
            z /= temp
            np.exp(z, out=z)
            z /= z.sum(axis=1, keepdims=True)
            p = source if good.all() else source[good]
            out[good] = ((1. - alpha) * p + alpha * z).argmax(axis=1)
        for i, w in enumerate(readouts.e4.values(), 1 + len(readouts.e2)):
            z = x @ w
            need(np.isfinite(z).all(), 'nonfinite E4 scores')
            output[i, span] = z.argmax(axis=1)
    return output


def load_manifest(frozen):
    doc = json.loads(bound_bytes(frozen / 'experiment_inputs.json', MANIFEST_SHA))
    need(doc['seed'] == SEED and doc['checkpoint_sha256'] == CHECKPOINT_SHA
         and doc['model_state_sha256'] == STATE_SHA and doc['recipe_sha256'] == CONFIG_SHA
         and doc['extractor_sha256'] == EXTRACTOR_SHA and doc['registration_sha256'] == SUPPORT_SHA,
         'official manifest binding differs')
    rows = doc['scenes']
    names = [r['scene'] for r in rows]
    need(len(names) == len(set(names)) == N_SCENES and all(SCENE.fullmatch(s) for s in names)
         and sum(r['points'] for r in rows) == N_POINTS and set(doc['references']) == set(names),
         'official ScanNet200 scene or point axis differs')
    for row in rows:
        need(type(row['points']) is int and row['points'] > 0 and set(row['geometry']) == set(GEOMETRY),
             'bad scene geometry axis')
        for kind, item in row['geometry'].items():
            need(item['shape'] == [row['points'], 3] and DIGEST.fullmatch(item['sha256'])
                 and item['dtype'] == ('uint8' if kind == 'color' else 'float32')
                 and type(item['bytes']) is int and item['bytes'] > 0, 'bad geometry metadata')
    return rows, doc['references']


class ReadAudit:
    """Only the current scene's three geometry files and selected registration text."""
    def __init__(self, data, repo, support):
        self.data, self.repo, self.support = data, repo, support
        self.current = set()
        self.opens = {}

    def __call__(self, event, values):
        if event != 'open' or not values or not isinstance(values[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(values[0])))
        basename = path.name.lower()
        need(basename not in {'segment.npy', 'segment200.npy', 'instance.npy', 'semantic.npy', 'labels.npy'}
             and 'open3dis_cache' not in path.parts and 'f2_anchor_isb_' not in str(path),
             'query worker may not open labels or teacher assets')
        in_data = self.data in path.parents
        in_repo = self.repo in path.parents
        if in_data or in_repo:
            flags = values[2]
            need(not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND),
                 'query worker may not modify frozen inputs')
        if in_data and path != self.support:
            need(path in self.current, 'query worker may open only current scene geometry')
            self.opens[path] = self.opens.get(path, 0) + 1


def geometry_paths(row):
    root = DATA / 'val' / row['scene']
    return {root / (key + '.npy'): row['geometry'][key] for key in GEOMETRY}


def verify_geometry(paths):
    states = {}
    for path, item in paths.items():
        states[path] = bound_file(path, item['sha256'])
        need(states[path][2] == item['bytes'], f'geometry size mismatch: {path}')
    return states


def check_identity_axis(inverse, points):
    if inverse is not None:
        a = np.asarray(inverse)
        need(a.shape == (points,) and np.issubdtype(a.dtype, np.integer)
             and np.array_equal(a, np.arange(points)), 'SC200 inverse is not original row order')


def extract_room(torch, fio, ex, dataset, collate_fn, scene, n):
    """Run native logits and capture raw features from the same backbone call."""
    current = []

    def capture(_module, _inputs, output):
        value = output.feat if hasattr(output, 'feat') else output
        current.append(value.detach())

    fragments = None
    counts = None
    with ex._rng(fio.stable_seed(ex.seed, 'val', scene)), torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
        try:
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
            placeholder = np.asarray(prepared.pop('segment'))
            origin = np.asarray(prepared.get('origin_segment', [-1]))
            need(placeholder.size == n == len(dataset.raw_coord) and np.all(placeholder == fio.IGNORE_INDEX)
                 and np.all(origin == fio.IGNORE_INDEX), 'only placeholder labels and original raw point counts expected')
            check_identity_axis(prepared.get('inverse'), n)
            fragments = prepared.pop('fragment_list')
            del prepared, placeholder, origin
            del dataset.raw_coord
            acc = fio.FragmentAccumulator(n, K)
            hook = ex.model.backbone.register_forward_hook(capture)
            try:
                for i, fragment in enumerate(fragments):
                    batch = fio.query_model_input(collate_fn([fragment]))
                    index = batch['index'].cpu().numpy()
                    need(index.ndim == 1 and 0 < len(index) <= 102400, 'invalid fragment index axis')
                    batch = {k: v.to(ex.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                             for k, v in batch.items()}
                    z = ex.model(batch)['seg_logits']
                    need(z.shape == (len(index), K) and len(current) == 1 and current[0].shape == (len(index), D),
                         'each fragment requires exactly one aligned native backbone forward')
                    p = torch.softmax(z, dim=-1).float().cpu().numpy()
                    f = current.pop().float().cpu().numpy()
                    acc.add(index, p, f)
                    fragments[i] = None
                    del z, p, f, batch, fragment, index
                    if ex.cfg.get('empty_cache', False):
                        torch.cuda.empty_cache()
            finally:
                hook.remove()
                current.clear()
            need(acc.fragments == len(fragments) > 0, 'some official fragments were not processed')
            counts = {'fragments': acc.fragments, 'backbone_forwards': acc.fragments,
                      'min_point_visits': int(acc.count.min()), 'max_point_visits': int(acc.count.max())}
            p0, raw = acc.finish(None, n)
            return raw, p0, counts
        finally:
            if hasattr(dataset, 'raw_coord'):
                del dataset.raw_coord


def safe_directories(stage, frozen, out):
    for p in (stage, frozen):
        need(p.is_absolute() and p.resolve(strict=True) == p and p.is_dir() and p.parent == ROOT,
             'unexpected staging directory')
    parent = out.parent
    need(out.is_absolute() and parent.resolve(strict=True) == parent and stage in out.parents
         and not out.exists() and not out.is_symlink(), 'write only to a fresh result under --stage')


def check_launcher():
    reservation = os.environ.get('HCIS_GPU_RESERVATION_ID')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    need(reservation in GPU_UUID and visible == GPU_UUID[reservation]
         and os.getuid() == int(os.environ.get('HCIS_OWNER_UID', '-1')), 'wrong launcher GPU, reservation or owner')
    original_netns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(original_netns and os.readlink('/proc/self/ns/net') != original_netns
         and {name for _, name in socket.if_nameindex()} <= {'lo', 'tunl0'}
         and not Path('/proc/net/route').read_text().splitlines()[1:], 'isolated network namespace required')
    return {'gpu_uuid': visible, 'reservation_id': int(reservation), 'network_isolated': True}


def write_predictions(out, rows, arms, infer, result_meta):
    """Write one scene at a time, and expose the seal only after full readback."""
    out.mkdir(mode=0o700, exist_ok=False)
    pdir = out / 'predictions'
    pdir.mkdir(mode=0o700)
    records = []
    started = time.perf_counter()
    with (out / 'run_rows.jsonl').open('x', encoding='utf-8') as log:
        for i, item in enumerate(rows, 1):
            scene, n = item['scene'], item['points']
            need(SCENE.fullmatch(scene), 'invalid scene ID')
            pred, extra = infer(item)
            need(pred.shape == (len(arms), n) and pred.dtype == np.uint8 and pred.flags.c_contiguous
                 and int(pred.max()) < K, f'{scene}: unexpected raw axis, class or storage layout')
            payload = memoryview(pred).cast('B')
            digest = sha(payload)
            with (pdir / (scene + '.bin')).open('xb') as dest:
                need(dest.write(payload) == len(payload), 'short prediction write')
            del payload, pred
            row = dict(extra, scene=scene, points=n, sha256=digest)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            records.append(row)
            if i <= 3 or i % 10 == 0 or i == len(rows):
                print(f'ROOMS {i}/{len(rows)} {scene}; wall={time.perf_counter()-started:.1f}s', flush=True)
    need(len(records) == len(rows) == len({r['scene'] for r in records})
         and {p.name for p in pdir.iterdir()} == {r['scene'] + '.bin' for r in records}, 'incomplete result set')
    for row in records:
        path = pdir / (row['scene'] + '.bin')
        need(regular(path).stat().st_size == len(arms) * row['points'] and file_sha(path) == row['sha256'],
             'pre-seal prediction digest or byte count differs: ' + row['scene'])
    total = sum(r['points'] for r in records)
    axes = json.dumps([(r['scene'], r['points']) for r in records], separators=(',', ':')).encode('ascii')
    meta = result_meta()
    doc = dict(meta, schema=SEAL_SCHEMA, status='sealed', scope='official_sc200_full_validation',
               dataset='ScanNet200', shot=5, seed=SEED, query_labels_read=False, evaluation_performed=False,
               branches=list(arms), rows=records, num_classes=K, layout='uint8 C-order B x N',
               point_order='original raw NPY rows', axes_sha256=sha(axes), total_points=total,
               prediction_bytes=len(arms) * total, features_or_scores_written=False,
               wall_seconds=time.perf_counter() - started)
    seal = json_bytes(doc)
    pending = out / '.prediction_seal.pending'
    with pending.open('xb') as f:
        f.write(seal)
        f.flush()
        os.fsync(f.fileno())
    need(pending.read_bytes() == seal, 'seal readback differs')
    pending.rename(out / 'prediction_seal.json')
    print(json.dumps({'output': str(out), 'seal_sha256': sha(seal), 'scenes': len(records),
                      'branches': len(arms), 'points': total}), flush=True)


def run_r1(args):
    safe_directories(args.stage, args.frozen_stage, args.out)
    launcher = check_launcher()
    rows, refs = load_manifest(args.frozen_stage)
    readouts = r1_readouts(args.stage)
    config = args.frozen_stage / 'config_inference.py'
    support = DATA / 'sc200_regis_5_10.txt'
    audit = ReadAudit(DATA, REPO, support)
    sys.addaudithook(audit)
    assets = {config: CONFIG_SHA, CHECKPOINT: CHECKPOINT_SHA, support: SUPPORT_SHA,
              REPO / 'pointcept/models/default.py': HEAD_SHA}
    stamps = {p: bound_file(p, d) for p, d in assets.items()}
    fio = load_bound_module(EXTRACTOR, EXTRACTOR_SHA, 'hcis_sc200_query_frozen_extractor')
    fio._find_root = lambda _: REPO
    import torch
    need(torch.cuda.device_count() == 1, 'launcher must expose exactly one GPU')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ex = fio.FrozenExtractor(config, CHECKPOINT, device='cuda:0', seed=SEED)
    need(ex.data_root == DATA and ex.regis == 1 and ex.shot == 5 and ex.num_classes == K
         and ex.config_sha256 == CONFIG_SHA and ex.checkpoint_sha256 == CHECKPOINT_SHA,
         'frozen registration, config or class axis differs')
    ex._ensure_model()
    need(not ex.model.training and not any(p.requires_grad for p in ex.model.parameters())
         and ex.sha256_model() == STATE_SHA, 'unexpected initialized model state')
    from pointcept.datasets.utils import collate_fn
    dataset = ex._dataset('val')
    need(set(dataset.scene_to_idx) == {r['scene'] for r in rows}, 'official validation membership differs')

    def infer(item):
        start = time.perf_counter()
        paths = geometry_paths(item)
        audit.current = set(paths)
        try:
            geom = verify_geometry(paths)
            ready = time.perf_counter()
            raw, p0, details = extract_room(torch, fio, ex, dataset, collate_fn, item['scene'], item['points'])
            extracted = time.perf_counter()
            need(all(sid(p) == old and audit.opens.get(p, 0) >= 2 for p, old in geom.items()),
                 'geometry changed or was not consumed by the extractor')
            pred = predict(raw, p0, readouts)
            del raw, p0
            details.update(geometry_seconds=ready - start, extract_seconds=extracted - ready,
                           readout_seconds=time.perf_counter() - extracted,
                           archived_source_label_equal=sha(pred[0]) == refs[item['scene']]['labels']['source'])
            return pred, details
        finally:
            audit.current.clear()

    def result_meta():
        need(len(audit.opens) == N_SCENES * len(GEOMETRY) and ex.sha256_model() == STATE_SHA
             and not ex.model.training, 'query input boundary or frozen model identity changed')
        need(all(sid(p) == old for p, old in stamps.items()), 'model assets changed during query')
        bound_bytes(args.frozen_stage / 'experiment_inputs.json', MANIFEST_SHA)
        for name, digest in readouts.asset_sha256.items():
            bound_file(args.stage / name, digest)
        return dict(model_family='dualteacher', registration=1, manifest_sha256=MANIFEST_SHA,
                    checkpoint_sha256=CHECKPOINT_SHA, model_state_sha256=STATE_SHA, config_sha256=CONFIG_SHA,
                    extractor_sha256=EXTRACTOR_SHA, registration_sha256=SUPPORT_SHA, script_sha256=file_sha(Path(__file__)),
                    input_candidate_sha256=readouts.asset_sha256, geometry_paths_verified=len(audit.opens),
                    source_rule='native per-fragment FP32 softmax sum then row normalization; argmax',
                    e2_rule='FP64 affine + class mask + support temperature + recorded P0 fusion; degenerate fallback',
                    e4_rule='pure argmax(raw_float64_feat @ bound_FP64_W); no fitting or fusion',
                    e2_branch_parameters={name: {'temperature': h[-2], 'alpha': h[-1]} for name, h in readouts.e2.items()},
                    runtime=dict(torch=str(torch.__version__), numpy=np.__version__, device=torch.cuda.get_device_name(0),
                                 readout_device='CPU FP64', **launcher))

    write_predictions(args.out, rows, readouts.branches, infer, result_meta)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=Path, required=True, help='readout candidate directory')
    p.add_argument('--frozen-stage', type=Path, default=DEFAULT_FROZEN, help='existing r1 official inventory and recipe')
    p.add_argument('--model', choices=('dualteacher',), default='dualteacher')
    p.add_argument('--registration', type=int, choices=(1,), default=1)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, help='fresh launcher result directory')
    mode.add_argument('--check-inputs-only', action='store_true', help='validate candidate packs on CPU, without query I/O')
    args = p.parse_args()
    if args.check_inputs_only:
        readouts = r1_readouts(args.stage.resolve(strict=True))
        print(json.dumps({'branches': list(readouts.branches), 'candidate_sha256': readouts.asset_sha256}))
        return
    run_r1(args)


if __name__ == '__main__':
    main()
