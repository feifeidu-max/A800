#!/usr/bin/env python3
"""Exact ScanNet200 k5r1 Phase1: sealed support or geometry-only query.

Use the recovered Pointcept Python -I -B and the existing HCIS launcher.
The verify phase is read-only and does not require torch or any GPU.
"""
import argparse
import ast
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path('/chencen005/users/duqifei')
RUN = ROOT / ('from_home/fewshot/HOP3D/exp/scannet200/'
              'hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1')
SOURCE, CONFIG, CHECKPOINT = RUN / 'code', RUN / 'config.py', RUN / 'model/model_best.pth'
CONFIG_SHA = 'd8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549'
CHECKPOINT_SHA = '4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d'
BACKBONE_SHA = '34da9fc3fc3a039ed328415870af3f497cf929411b1f590d8143c84df68fe679'
SOURCE_SHA = {
    'pointcept/datasets/transform.py': '8a4795a5c724df4bab1b193cc468848d2906d31867e842ee2c2253d13aed59c4',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py':
        '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b',
    'pointcept/models/utils/structure.py': 'ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90',
    'pointcept/models/utils/serialization/default.py':
        '3d20c6cd07bcdf770740f2188a790d23707ab55d67d9b69d5ac763921d3f1084',
    'pointcept/models/modules.py': 'c0af633cef37bdb69df550e005cb5d4f5ad787485289eb9fcced83e1fd07c3f8',
}
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
DUAL = ROOT / 'work2_anchor_readout_20261111_v1/runs/sc200_k5_r1_support_s20261106_a5'
HOP = ROOT / 'work2_hop3d_readout_20261123_v3/runs/sc200_k5_r1_support_s20261106_a1'
DUAL_SEAL = 'd7cbb97e71d539c2912af5071e156bd6639f7297fc06e7f7ce6d881a903f13a7'
HOP_SEAL = '45b8f60a43eb8aa39a4041992782bd3929142056a836c75ca6142364c5c9be45'
PAIRED_KEY_SHA = 'd26d5f099b043328745249f546bad6fb19de3d358a5ec31747adac7ab2d6d39a'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
ENTRIES_SHA = '6edff36ddb06a4a707e7ba79631fc05874b6fb914e2208048eaed61c8c5dbc77'
QUERY_MANIFEST = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP/experiment_inputs.json'
QUERY_MANIFEST_SHA = '8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43'
GPUS = {'35': ('5', 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
        '57': ('6', 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e')}
KEY, SEED, D, BASE, CLASSES = 'sc200_k5_r1', 20261106, 256, 12, 57
N_SUPPORT, N_SCANS, N_ROOMS, N_QUERY = 7142, 238, 194, 312
GEOMETRY = ('coord', 'color', 'normal')
COLUMNS = ('scene', 'point_id', 'label', 'room')
BATCH_KEYS = {'coord', 'grid_coord', 'index', 'feat', 'offset'}
SCENE = re.compile(r'scene[0-9]{4}_[0-9]{2}')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def json_sha(doc):
    return sha(json.dumps(doc, sort_keys=True, ensure_ascii=True, separators=(',', ':'),
                          allow_nan=False).encode('ascii'))


def stream_sha(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
        digest.update(chunk)
    return digest.hexdigest()


def regular(path):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
         'expected a canonical regular file: ' + str(path))
    return path


def file_sha(path):
    with regular(path).open('rb') as stream:
        return stream_sha(stream)


def checked_blob(path, expected=None):
    blob = regular(path).read_bytes()
    need(expected is None or sha(blob) == expected, 'hash mismatch: ' + str(path))
    return blob


def sealed_blob(root, seal, name):
    return checked_blob(root / name, seal['files'][name])


def support_header(seal):
    need((seal['schema_version'], seal['stage'], seal['status'], seal['key'], seal['seed']) ==
         (1, 'support', 'complete', KEY, SEED), 'wrong support seal')
    tags = seal['inputs']
    need((tags['dataset'], tags['key'], tags['shot'], tags['regis'], tags['support_sha256']) ==
         ('sc200', KEY, 5, 1, REGISTRATION_SHA), 'wrong support registration')


def keys(bank):
    return list(zip(*(bank[k].tolist() for k in COLUMNS[:3])))


def support_arrays(blob, value):
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as z:
        bank = {k: z[k] for k in (*COLUMNS, value)}
    need(all(bank[k].shape == (N_SUPPORT,) for k in COLUMNS) and
         bank['scene'].dtype.kind == bank['room'].dtype.kind == 'U' and
         bank['point_id'].dtype == np.int64 and bank['label'].dtype == np.int64 and
         np.all(bank['point_id'] >= 0) and np.all((bank['label'] >= 0) & (bank['label'] < CLASSES)) and
         len(np.unique(bank['label'])) == CLASSES and len(np.unique(bank['scene'])) == N_SCANS and
         len(np.unique(bank['room'])) == N_ROOMS and
         all(SCENE.fullmatch(s) and r == s[:9] for s, r in zip(bank['scene'], bank['room'])), 'bad support columns')
    key = keys(bank)
    need(len({(s, p) for s, p, _ in key}) == N_SUPPORT and json_sha(sorted(key)) == PAIRED_KEY_SHA,
         'whitelisted training point/label changed')
    need(bank[value].dtype == np.float32 and bank[value].shape == (N_SUPPORT, 3 if value == 'coord' else D) and
         np.isfinite(bank[value]).all(), 'bad support ' + value)
    return bank


def load_reference(root, expected):
    seal = json.loads(checked_blob(root / 'seal.json', expected))
    support_header(seal)
    plan = json.loads(sealed_blob(root, seal, 'plan.json'))
    manifest = json.loads(sealed_blob(root, seal, 'support_manifest.json'))
    need((plan['split'], plan['shot'], plan['regis'], plan['seed'], plan['num_base'], plan['num_classes'],
          plan['registration_sha256'], plan['registration_entries_sha256']) ==
         ('train', 5, 1, SEED, BASE, CLASSES, REGISTRATION_SHA, ENTRIES_SHA) and
         manifest['same_pass_checked'] and manifest['plan_sha256'] == plan['plan_sha256'] and
         manifest['mode'] == 'full', 'not the complete registered training support')
    bank = support_arrays(sealed_blob(root, seal, 'bank.npz'), 'coord')
    order = np.asarray(sorted(range(N_SUPPORT), key=keys(bank).__getitem__))
    bank = {k: v[order] for k, v in bank.items()}
    rows = {r['scene']: r for r in manifest['scenes']}
    need(len(rows) == len(manifest['scenes']) == N_SCANS and
         set(rows) == set(plan['scenes']) == set(bank['scene']) == set(plan['allowed_by_scene']),
         'support scene inventory changed')
    sites = {}
    for scene, row in rows.items():
        checks, allow = row['checks'], row['allowed_classes']
        need(row['room'] == plan['scene_parents'][scene] == scene[:9] and row['same_pass_checked'] and
             checks['query_gt_loaded'] is False and checks['point_id_is_raw_row'] is True and
             checks['same_forward'] is True and checks['class_order'] == 'base_first' and
             set(allow) == set(plan['allowed_by_scene'][scene]) and type(row['raw_points']) is int and row['raw_points'] > 0,
             'invalid reference raw-row provenance: ' + scene)
        sites[scene] = dict(room=row['room'], allowed_classes=sorted(allow), raw_points=row['raw_points'])
    need(all(p < sites[s]['raw_points'] and c in sites[s]['allowed_classes'] for s, p, c in keys(bank)),
         'point outside reference scene/class authorization')
    return bank, sites, seal['files']['bank.npz']


def same_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def reference_pair():
    dual, sites, dual_bank_sha = load_reference(DUAL, DUAL_SEAL)
    hop, hop_sites, hop_bank_sha = load_reference(HOP, HOP_SEAL)
    need(sites == hop_sites and all(same_bytes(dual[k], hop[k]) for k in dual),
         'dual-teacher and HOP3D disagree pointwise on keys, rooms or coordinates')
    return dual, sites, dict(dual_seal_sha256=DUAL_SEAL, hop3d_seal_sha256=HOP_SEAL,
                             dual_bank_sha256=dual_bank_sha, hop3d_bank_sha256=hop_bank_sha,
                             paired_key_sha256=PAIRED_KEY_SHA)


def config_value(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        need(not node.args and all(k.arg is not None for k in node.keywords), 'unexpected config dict')
        return {k.arg: config_value(k.value) for k in node.keywords}
    if isinstance(node, ast.List):
        return [config_value(v) for v in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(config_value(v) for v in node.elts)
    return ast.literal_eval(node)


def checked_recipe():
    doc = ast.parse(checked_blob(CONFIG, CONFIG_SHA))
    values = {node.targets[0].id: node.value for node in doc.body if isinstance(node, ast.Assign)
              and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    model, data = (config_value(values[k]) for k in ('model', 'data'))
    need((model['type'], model['num_classes'], model['backbone_out_channels'], model['backbone']['type'],
          model['backbone']['in_channels'], data['num_classes']) ==
         ('OrthoProtoSegmentorBase', BASE, D, 'PT-v3m1', 6, BASE), 'wrong Phase1 model architecture')
    test = data['test']
    pre = [dict(type='CenterShift', apply_z=True), dict(type='NormalizeColor')]
    voxel = dict(type='GridSample', grid_size=0.02, hash_type='fnv', mode='test',
                 keys=GEOMETRY, return_grid_coord=True)
    post = [dict(type='CenterShift', apply_z=False), dict(type='ToTensor'),
            dict(type='Collect', keys=('coord', 'grid_coord', 'index'), feat_keys=('color', 'normal'))]
    aug = [[dict(type='RandomRotateTargetAngle', angle=[0], axis='z', center=[0, 0, 0], p=1)]]
    need(test['test_mode'] is True and test['transform'] == pre and test['test_cfg'] ==
         dict(voxelize=voxel, crop=None, post_transform=post, aug_transform=aug), 'wrong Phase1 2 cm recipe')
    for rel, expected in SOURCE_SHA.items():
        need(file_sha(SOURCE / rel) == expected, 'historical source changed: ' + rel)
    return model['backbone'], test


def stable_seed(split, scene):
    return int(json_sha([SEED, split, scene])[:8], 16)


def query_rows(manifest_path, only):
    doc = json.loads(checked_blob(manifest_path, QUERY_MANIFEST_SHA))
    rows = {r['scene']: r for r in doc['scenes']}
    need(doc['seed'] == SEED and doc['registration_sha256'] == REGISTRATION_SHA and
         len(rows) == len(doc['scenes']) == N_QUERY and all(SCENE.fullmatch(s) for s in rows),
         'wrong frozen query inventory')
    need(len(only) == len(set(only)) and set(only) <= set(rows), 'unregistered or duplicate query scene')
    return {scene: row for scene, row in rows.items() if not only or scene in only}


def geometry_audit(split, scenes):
    allowed = {str(DATA / split / s / (k + '.npy')) for s in scenes for k in GEOMETRY}
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    dataset_markers = (str(DATA) + '/', '/data/ScanNet200/', '/datasets/public/ScanNet200/')

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if any(mark in path for mark in dataset_markers):
                need(path in allowed and not (args[2] & writes), 'non-authorized dataset read/write')

    sys.addaudithook(audit)


def geometry(split, scene, n, metadata=None, root=DATA):
    need(split in ('train', 'val') and SCENE.fullmatch(scene) and type(n) is int and n > 0,
         'invalid scene geometry authorization')
    need(metadata is None or set(metadata) == set(GEOMETRY), 'unexpected geometry manifest fields')
    arrays = {}
    for k in GEOMETRY:
        file = regular(root / split / scene / (k + '.npy'))
        with file.open('rb') as stream:
            if metadata is not None:
                ref = metadata[k]
                need(os.fstat(stream.fileno()).st_size == ref['bytes'] and stream_sha(stream) == ref['sha256'],
                     'query geometry identity mismatch: ' + scene + '/' + k)
                stream.seek(0)
            v = np.load(stream, allow_pickle=False, max_header_size=4096)
        need(v.shape == (n, 3) and v.dtype == (np.uint8 if k == 'color' else np.float32) and
             np.isfinite(v).all(), 'bad raw geometry: ' + scene + '/' + k)
        arrays[k] = v.astype(np.float32, copy=False)
    return arrays


class FragmentMean:
    """Cover the whole raw axis, but accumulate only requested support rows."""

    def __init__(self, n, selected=None):
        self.n, self.fragments = n, 0
        self.visits = np.zeros(n, dtype=np.int32)
        self.slots = None
        self.selected = selected
        if selected is not None:
            need(selected.ndim == 1 and selected.dtype == np.int64 and selected.size and
                 np.all((selected >= 0) & (selected < n)) and len(np.unique(selected)) == len(selected),
                 'bad requested raw point indices')
            self.slots = np.full(n, -1, dtype=np.int32)
            self.slots[selected] = np.arange(len(selected), dtype=np.int32)
        self.total = np.zeros((n if selected is None else len(selected), D), dtype=np.float32)

    def map(self, index):
        need(index.ndim == 1 and index.dtype.kind in 'iu' and index.size and
             np.all((index >= 0) & (index < self.n)) and len(np.unique(index)) == len(index),
             'official fragment has a repeated or invalid raw row')
        if self.slots is None:
            return None, index
        target = self.slots[index]
        take = np.flatnonzero(target >= 0)
        return take, target[take]

    def add(self, index, target, values):
        need(values.shape == (len(target), D) and values.dtype == np.float32 and np.isfinite(values).all(),
             'invalid Phase1 feature rows')
        self.total[target] += values
        self.visits[index] += 1
        self.fragments += 1

    def finish(self):
        need(self.fragments > 0 and self.visits.min() > 0, 'official fragments did not cover raw rows')
        count = self.visits if self.selected is None else self.visits[self.selected]
        self.total /= count[:, None]
        return self.total, dict(fragments=self.fragments, min_point_visits=int(self.visits.min()),
                                max_point_visits=int(self.visits.max()), original_mapping='identity')


def gpu_guard():
    import ctypes
    import pwd
    import socket
    import uuid

    rid = os.environ.get('HCIS_GPU_RESERVATION_ID')
    need(rid in GPUS, 'GPU5 #35 or GPU6 #57 launcher required')
    gpu, expected = GPUS[rid]
    need(os.environ.get('HCIS_GPU_INDEX') == gpu and os.environ.get('CUDA_VISIBLE_DEVICES') == expected and
         os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and
         os.environ.get('HCIS_OWNER_UID') == str(os.getuid()) and pwd.getpwuid(os.getuid()).pw_name == 'duqifei',
         'launcher GPU or owner mismatch')
    parent_ns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(parent_ns and os.readlink('/proc/self/ns/net') != parent_ns and
         {name for _, name in socket.if_nameindex()} <= {'lo', 'tunl0'} and
         not Path('/proc/net/route').read_text().splitlines()[1:], 'isolated launcher network required')
    need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
         'guarded CPU4 thread settings required')
    import torch

    need(sys.version_info[:2] == (3, 8) and torch.__version__ == '2.1.0+cu118' and
         torch.version.cuda == '11.8' and np.__version__ == '1.24.3', 'use the recovered Pointcept environment')
    need(torch.cuda.device_count() == 1, 'exactly one GPU must be visible')
    driver = ctypes.CDLL('libcuda.so.1')
    dev, identifier = ctypes.c_int(), (ctypes.c_ubyte * 16)()
    need(driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(dev), 0) == 0 and
         driver.cuDeviceGetUuid(ctypes.byref(identifier), dev.value) == 0 and
         'GPU-' + str(uuid.UUID(bytes=bytes(identifier))) == expected, 'driver device UUID mismatch')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch, dict(gpu=int(gpu), uuid=expected, reservation_id=int(rid), amp=False, tf32=False,
                       python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__)


@contextmanager
def scene_rng(torch, seed, cuda):
    old_py, old_np = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0] if cuda else []):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(old_py)
        np.random.set_state(old_np)


def backbone_sha(torch, backbone):
    h = hashlib.sha256()
    for name, value in sorted(backbone.state_dict().items()):
        t = value.detach().cpu().contiguous()
        h.update(json_sha([name, str(t.dtype), list(t.shape)]).encode('ascii'))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_backbone(torch, backbone_cfg):
    sys.path.insert(0, str(SOURCE))
    from pointcept.models import build_model

    with regular(CHECKPOINT).open('rb') as stream:
        need(stream_sha(stream) == CHECKPOINT_SHA, 'Phase1 checkpoint identity changed')
        stream.seek(0)
        # The fixed historical checkpoint contains legacy optimizer objects.
        source = torch.load(stream, map_location='cpu', weights_only=False)['state_dict']
    state = {k[7:] if k.startswith('module.') else k: v for k, v in source.items()}
    need(len(state) == len(source) and tuple(state['base_proto'].shape) == (BASE, D),
         'checkpoint is not the 12-class Phase1 source')
    with scene_rng(torch, SEED, False):
        model = build_model(backbone_cfg)
    model.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith('backbone.')}, strict=True)
    return model.requires_grad_(False).eval()


class Extractor:
    def __init__(self, torch, backbone, recipe):
        from pointcept.datasets.transform import Compose, TRANSFORMS
        from pointcept.datasets.utils import collate_fn
        from pointcept.models.utils.structure import Point

        cfg = recipe['test_cfg']
        self.pre = Compose(recipe['transform'])
        self.aug = Compose(cfg['aug_transform'][0])
        self.voxel = TRANSFORMS.build(cfg['voxelize'])
        self.post = Compose(cfg['post_transform'])
        self.torch, self.collate, self.Point = torch, collate_fn, Point
        self.model = backbone.to('cuda:0')

    def scene(self, arrays, seed, selected=None):
        t = self.torch
        accum = FragmentMean(len(arrays['coord']), selected)
        with scene_rng(t, seed, True), t.no_grad(), t.autocast(device_type='cuda', enabled=False):
            fragments = self.voxel(self.aug(self.pre(arrays)))
            need(not self.model.training, 'Phase1 backbone left eval mode')
            for i, fragment in enumerate(fragments):
                batch = self.collate([self.post(fragment)])
                need(set(batch) == BATCH_KEYS, 'unexpected official model input fields')
                index = batch['index'].numpy()
                take, target = accum.map(index)
                batch = {k: v.to('cuda:0', non_blocking=True) for k, v in batch.items()}
                # The source model constructs a Point before calling PT-v3m1.
                point = self.model(self.Point(batch))
                need(isinstance(point, self.Point) and point.feat.shape == (len(index), D) and
                     point.feat.dtype == t.float32 and t.equal(point.index, batch['index']),
                     'Phase1 output did not preserve the fragment point axis')
                feat = point.feat if take is None else point.feat.index_select(0, t.as_tensor(take, device='cuda:0'))
                accum.add(index, target, feat.cpu().numpy())
                fragments[i] = None
                del batch, point, feat, fragment
        return accum.finish()


def fit_raw_sgca(bank, classes=CLASSES):
    x, y = bank['feat'].astype(np.float64), bank['label']
    _, rid = np.unique(bank['room'], return_inverse=True)
    n = np.zeros((int(rid.max()) + 1, classes), dtype=np.int64)
    np.add.at(n, (rid, y), 1)
    rc = (n > 0).sum(axis=0)
    need(np.all(rc > 0), 'raw SGCA needs real support for every target class')
    a = 1.0 / (classes * rc[y] * n[rid, y])
    need(abs(float(a.sum()) - 1) < 1e-12, 'invalid SGCA weighting')
    g = x.T @ (x * a[:, None])
    h = x.T @ (np.eye(classes)[y] * a[:, None])
    lam = 0.01 * float(np.trace(g)) / x.shape[1]
    need(np.isfinite(lam) and lam > 0, 'invalid SGCA ridge scale')
    mat = g + np.eye(x.shape[1]) * lam
    w = np.linalg.solve(mat, h)
    residual = float(np.linalg.norm(mat @ w - h) / max(float(np.linalg.norm(h)), 1e-30))
    need(np.isfinite(w).all() and residual < 1e-8, 'invalid SGCA solve')
    return w, dict(ridge_relative=0.01, lambda_absolute=lam, relative_solve_residual=residual,
                   score='raw feature mean @ W', fusion=False, intercept=False)


def raw_labels(features, weight, batch_size=8192):
    result = np.empty(len(features), dtype=np.uint8)
    for i in range(0, len(features), batch_size):
        s = slice(i, i + batch_size)
        scores = features[s].astype(np.float64) @ weight
        need(np.isfinite(scores).all(), 'raw SGCA emitted non-finite scores')
        result[s] = scores.argmax(axis=1)
    return result


def fresh_output(out):
    stage = Path(__file__).resolve().parent
    need(stage.parent == ROOT and stage.name.startswith(('hcis_fedfold_full_', 'hcis_e6_')) and
         stage.stat().st_mode & 0o077 == 0 and stage.stat().st_uid == os.getuid(), 'private HCIS stage required')
    need(out is not None and out.is_absolute() and out.parent.resolve(strict=True) == out.parent and
         out.parent.stat().st_uid == os.getuid() and out.parent.stat().st_mode & 0o077 == 0 and
         (out.parent == stage or out.parent.parent == stage) and out.name not in ('', '.', '..'),
         'expected new output in the private worker stage')
    need(not os.path.lexists(out), 'output already exists; refusing to overwrite')
    return out


def save_json(out, name, value):
    with (out / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        print(file=stream)


def save_npz(out, name, arrays):
    with (out / name).open('xb') as stream:
        np.savez(stream, **arrays)


def support_seal(out, bank, rows, tags, model_sha, runtime):
    plan = dict(split='train', shot=5, regis=1, seed=SEED, num_base=BASE, num_classes=CLASSES,
                scenes=list(rows), allowed_by_scene={s: r['allowed_classes'] for s, r in rows.items()},
                scene_parents={s: r['room'] for s, r in rows.items()}, registration_sha256=REGISTRATION_SHA,
                registration_entries_sha256=ENTRIES_SHA)
    plan['plan_sha256'] = json_sha(plan)
    files = dict(plan=plan, identity=dict(inputs=tags, seed=SEED, model_state_sha256=model_sha),
                 support_manifest=dict(mode='full', same_pass_checked=True, plan_sha256=plan['plan_sha256'],
                                       scenes=[dict(scene=s, **r) for s, r in rows.items()]), runtime=runtime)
    for name, doc in files.items():
        save_json(out, name + '.json', doc)
    save_npz(out, 'bank.npz', bank)
    saved = support_arrays((out / 'bank.npz').read_bytes(), 'feat')
    need(all(same_bytes(v, saved[k]) for k, v in bank.items()), 'support seal write roundtrip mismatch')
    seal = dict(schema_version=1, status='complete', stage='support', key=KEY, seed=SEED, inputs=tags,
                extra=dict(model_state_sha256=model_sha, paired_key_sha256=PAIRED_KEY_SHA, rows=len(bank['label']),
                           source_head_used=False, query_gt_loaded=False),
                files={n: file_sha(out / n) for n in ['bank.npz', *(k + '.json' for k in files)]})
    save_json(out, 'seal.json', seal)
    return seal


def load_phase1_support(path):
    stage = next((p for p in path.parents if p.parent == ROOT), None)
    need(stage is not None and stage.name.startswith(('hcis_fedfold_full_', 'hcis_e6_')) and
         stage.stat().st_mode & 0o077 == 0 and stage.stat().st_uid == os.getuid(),
         'query requires support in a private HCIS stage')
    blob = checked_blob(path / 'seal.json')
    seal = json.loads(blob)
    support_header(seal)
    tags = seal['inputs']
    identity = json.loads(sealed_blob(path, seal, 'identity.json'))
    model_sha = seal['extra']['model_state_sha256']
    need(identity == dict(inputs=tags, seed=SEED, model_state_sha256=model_sha) and
         (tags['checkpoint_sha256'], tags['config_sha256'], tags['source_sha256']) ==
         (CHECKPOINT_SHA, CONFIG_SHA, SOURCE_SHA) and seal['extra']['source_head_used'] is False and
         seal['extra']['paired_key_sha256'] == PAIRED_KEY_SHA, 'support is not the exact Phase1 model')
    bank = support_arrays(sealed_blob(path, seal, 'bank.npz'), 'feat')
    need(keys(bank) == sorted(keys(bank)), 'matching requires the canonical support order')
    return bank, model_sha, sha(blob)


def run_support(out, extractor, reference, sites, tags, model_sha, runtime):
    bank = {k: reference[k] for k in COLUMNS}
    bank['feat'] = np.empty((N_SUPPORT, D), dtype=np.float32)
    rows = {}
    for i, scene in enumerate(sorted(sites), 1):
        started = time.monotonic()
        row = sites[scene]
        n = row['raw_points']
        loc = np.flatnonzero(reference['scene'] == scene)
        points = reference['point_id'][loc]
        arrays = geometry('train', scene, n)
        need(same_bytes(arrays['coord'][points], reference['coord'][loc]),
             'raw-row coordinate mismatch against both reference banks: ' + scene)
        seed = stable_seed('train', scene)
        bank['feat'][loc], checks = extractor.scene(arrays, seed, points)
        rows[scene] = dict(**row, same_pass_checked=True, selected_points=len(points),
                           checks=dict(**checks, query_gt_loaded=False, train_segment_loaded=False,
                                       point_id_is_raw_row=True, raw_coordinate_pair_checked=True,
                                       same_forward=True, class_order='base_first', dataset='ScanNet200',
                                       feature_dim=D, official_test_recipe=True, scene_seed=seed,
                                       support_train_exposure='phase1_base_training_not_disjoint',
                                       source_head_used=False, amp=False), seconds=time.monotonic() - started)
        print(f'SUPPORT {i}/{len(sites)} {scene} {checks["fragments"]} fragments', flush=True)
    need(backbone_sha(extractor.torch, extractor.model) == model_sha, 'frozen backbone mutated during support')
    return support_seal(out, bank, rows, tags, model_sha, runtime)


def run_query(out, extractor, rows, weight, readout, tags, model_sha, runtime):
    predictions = out / 'predictions'
    predictions.mkdir(mode=0o700)
    records, files = [], {}
    for i, (scene, row) in enumerate(rows.items(), 1):
        started = time.monotonic()
        seed = stable_seed('val', scene)
        arrays = geometry('val', scene, row['points'], row['geometry'])
        features, checks = extractor.scene(arrays, seed)
        labels = raw_labels(features, weight)
        path = predictions / (scene + '.npy')
        with path.open('xb') as stream:
            np.save(stream, labels, allow_pickle=False)
        digest = file_sha(path)
        files['predictions/' + path.name] = digest
        records.append(dict(scene=scene, points=len(labels), sha256=digest, argmax_sha256=sha(labels.tobytes()),
                            scene_seed=seed, seconds=time.monotonic() - started, **checks))
        print(f'QUERY {i}/{len(rows)} {scene} {checks["fragments"]} fragments', flush=True)
        del features
    need(backbone_sha(extractor.torch, extractor.model) == model_sha, 'frozen backbone mutated during query')
    save_npz(out, 'raw_sgca.npz', {'W': weight})
    save_json(out, 'runtime.json', runtime)
    files.update({n: file_sha(out / n) for n in ('raw_sgca.npz', 'runtime.json')})
    seal = dict(schema_version=1, status='complete', stage='query', key=KEY, seed=SEED,
                inputs=tags, files=files, extra=dict(query_gt_loaded=False, train_segment_loaded=False,
                    source_head_used=False, model_state_sha256=model_sha, scenes=records,
                    full_query_inventory=len(rows) == N_QUERY, raw_sgca=readout, class_order='base_first',
                    label_dtype='uint8', label_shape='one local index per original point'))
    save_json(out, 'seal.json', seal)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('support', 'query', 'verify'), required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--support', type=Path, help='completed Phase1 support result for query')
    parser.add_argument('--query-manifest', type=Path, default=QUERY_MANIFEST)
    parser.add_argument('--scene', action='append', default=[], help='optional declared query scene, repeatable')
    a = parser.parse_args()
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'run with python -I -B')
    backbone_cfg, recipe = checked_recipe()
    if a.phase in ('support', 'verify'):
        need(a.support is None and not a.scene, 'support and verify always use the full sealed support')
        reference, sites, provenance = reference_pair()
        if a.phase == 'verify':
            need(a.out is None and file_sha(CHECKPOINT) == CHECKPOINT_SHA, 'invalid verify arguments or checkpoint')
            print(json.dumps(dict(status='verified', rows=N_SUPPORT, scans=N_SCANS, rooms=N_ROOMS, **provenance)))
            return
        split, rows = 'train', sites
    else:
        need(a.support is not None, '--phase query requires --support')
        bank, expected_model_sha, support_sha = load_phase1_support(a.support)
        weight, readout = fit_raw_sgca(bank)
        split, rows = 'val', query_rows(a.query_manifest, a.scene)
        provenance = dict(paired_key_sha256=PAIRED_KEY_SHA, query_manifest_sha256=QUERY_MANIFEST_SHA,
                          support_seal_sha256=support_sha)
    out = fresh_output(a.out)
    geometry_audit(split, rows)
    torch, runtime = gpu_guard()
    backbone = load_backbone(torch, backbone_cfg)
    model_sha = backbone_sha(torch, backbone)
    need(model_sha == BACKBONE_SHA, 'strict Phase1 backbone digest mismatch')
    if a.phase == 'query':
        need(model_sha == expected_model_sha, 'query backbone differs from the sealed support backbone')
    tags = dict(dataset='sc200', key=KEY, shot=5, regis=1, config_sha256=CONFIG_SHA,
                checkpoint_sha256=CHECKPOINT_SHA, support_sha256=REGISTRATION_SHA, source_sha256=SOURCE_SHA,
                teacher_control='frozen_exact_phase1_backbone_only', **provenance)
    runtime.update(worker_sha256=file_sha(Path(__file__).resolve()), query_gt_loaded=False,
                   train_segment_loaded=False, only_geometry_files=list(GEOMETRY), source_classes=BASE,
                   readout_task_classes=CLASSES, voxel_size_m=0.02, phase1_test_crop=None,
                   backbone_state_sha256=model_sha, source_head_executed=False)
    extractor = Extractor(torch, backbone, recipe)
    out.mkdir(mode=0o700)
    if a.phase == 'support':
        run_support(out, extractor, reference, sites, tags, model_sha, runtime)
    else:
        run_query(out, extractor, rows, weight, readout, tags, model_sha, runtime)
    print(json.dumps(dict(status='complete', phase=a.phase, out=str(out), scenes=len(rows),
                          model_state_sha256=model_sha, seal_sha256=file_sha(out / 'seal.json'))), flush=True)


if __name__ == '__main__':
    main()
