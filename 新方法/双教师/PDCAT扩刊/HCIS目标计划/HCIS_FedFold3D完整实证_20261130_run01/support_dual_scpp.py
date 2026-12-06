#!/usr/bin/env python3
"""Extract one sealed ScanNet++ 5-shot dual-teacher bank under launch_pool.py.

Worker arguments: --out <guard-owned result path> --key scpp_k5_r{1..5}.
CPU consumers: load_e2_support(result_dir, expected_seal_sha256).
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import types
import uuid
import zipfile

import numpy as np


USER = Path('/chencen005/users/duqifei')
REPO = USER / 'work2_recovery_20261118_v1/repo'
FROZEN = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109'
BUNDLE = FROZEN / 'bundle_v1'
HOP = USER / 'work2_hop3d_readout_20261123_v3'
DATA = Path('/chencen005/server_management/datasets/public/ScanNetpp')
TRAIN_SPLIT = 'train_grid1mm_chunk6x6_stride3x3'
TRAIN = DATA / TRAIN_SPLIT
SEED, BASE, CLASSES, DIM = 20261106, 12, 30, 256
SOURCE_MODEL = 'DualTeacher_frozen_student'
LEDGER_SHA = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
MANIFEST_SHA = 'c335bf8b8dec8e12a13c5d556add7758ef39b510a7251e5e94bb70776a95ec14'
HOP_REPORT_SHA = '9ab2bd0e0776ca3d4c6942eba38386b8cb2395d3a1890e8804cab858091d0d67'
GEOMETRY_INVENTORY_SHA = 'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'
CODE = {
    'scannetpp_raw/feature_io.py': '759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63',
    'scannetpp_raw/support.py': '46573ad25640f12305bcba439c6e263898fccf80658d008144b46c7abfb548ca',
    'joint_inference/feature_io.py': '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    'joint_inference/build_memory.py': '6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37',
}
BACKBONE = {
    'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py':
        '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b',
    'pointcept/models/utils/structure.py': 'ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90',
    'pointcept/utils/config.py': '669e0c6dbc8218ce31d3cc4acc56ad35a9d7ab995c0aa515a65a3ee3fffa70b1',
}
# Config, checkpoint, registration, original model-state hash, metadata-only plan, rows, physical rooms.
PINS = {
    1: ('d379c398298b742ccfaf37f55e8832232fe4b6314ae944cd9243bb4a777e0ba8',
        'eb87de929c9733c1a054d7669d19f688d8e65ddcd2a206e4f4dab2f00d84e707',
        '943d325783f4f789b825b8cdf997996949f8ecca31b39bfe9fe815675eb23986',
        'bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac',
        'dfdda947531162fad453bcb8828f8436813083de5d044917f55c3df19bba512e', 3682, 83),
    2: ('5a4a1332e2f2510d1a511dda6c54c4f437a92ee07764c045f1357d2216a053f6',
        'e8826f394bbbd60e6da88cc6a1bb439713370d299df45127662417bace3dea35',
        'e81722c7404d0df2e4747929649051f68e8aa159a7629042b3e842baef06af6b',
        '24fca9bfd6d0838e9005e69513fe36c7b13a17f5ad83d8fe20aa40094272b0f3',
        '14250fe3a0d2a3a8698f6da2b14a2fe06a8958a6118e771764583a52574f15a2', 3724, 79),
    3: ('cc650ada938f8a9de163a8310372d4f1e7c418d62baf71d10fabb50a2b27b119',
        'c060683be14bb8fafdcee77a777a7b7c6838eb9c8b90077e06fc65be3ab5e2ac',
        '4f8719c28b6de044ffbc15df4844561231c3fe39f2585f8f610644ec6177d997',
        '5814b4eb362332f9fbba645826925a9d71136a5f479f7aac72bc2ef21effbfe6',
        '21eedfd26c4d199033fcfc66d55c426995c543d723136027f75a29d23473b5ac', 3688, 80),
    4: ('cfc657cd2dfa110e5e00524044e6773e6a289aaec3296ca649af9589d7c73e0e',
        'cd085176ee87241f8d0476e2e2a43fb6012d9de03bd8aac737313a64e80bd1b8',
        '76eeb8346cbe330e86a63d0c8bcd38cafce223b4d5702d2fd252d8003d96e14b',
        'cea3078877ffefd36d099c4f60b43c06895d8224d192b0c09498050c24b9e0ad',
        'd189080b3a8572b514f6e9ca47e2d3132fc008a11668c44830db6c2dff34be49', 3728, 80),
    5: ('8c0ce8fd05fba0bcd3ecf874e34df710fb8e6ee9e06315586e132b2e1950493e',
        '9d58d2c21ea84872f6f5e2472cb2c84397428b0b6c92badd99fb5ccac6bdc8b1',
        'efff02801473ceda65e89d5ea21c22c5e5f0412c611377fa96c6e56fa01341aa',
        '56ce8cf8f1c6fd51833c4788536ebf36232cb3a773126b6d6fcb1dc4c56920c0',
        'ffcfe19f1ebb419038dbc7f6e59ff5387d3f66a0b2805d6d7c8e11509e18f782', 3709, 81),
}
KEYS = tuple(f'scpp_k5_r{r}' for r in PINS)
GPU = {
    '35': (5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
    '57': (6, 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'),
}
FIELDS = ('scene', 'point_id', 'coord', 'feat', 'label', 'room', 'p0')
MEMBERS = ('bank.npz', 'plan.json', 'support_manifest.json', 'identity.json', 'runtime.json', 'cost.json')
GEOMETRY = ('coord.npy', 'color.npy', 'normal.npy')
SEGMENT = 'segment.npy'
CHUNK = re.compile(r'([0-9a-f]{10})_[0-9]+')
HEX = re.compile(r'[0-9a-f]{64}')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_sha(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':'), allow_nan=False).encode('utf-8'))


def regular(path):
    need(path.resolve(strict=True) == path and path.is_file(), 'not a canonical regular file: ' + str(path))
    return path


def file_sha(path):
    h = hashlib.sha256()
    with regular(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bound_bytes(path, expected, limit):
    need(isinstance(expected, str) and HEX.fullmatch(expected), 'expected SHA-256')
    with regular(path).open('rb') as f:
        raw = f.read(limit + 1)
    need(len(raw) <= limit and digest(raw) == expected, 'artifact hash/size mismatch: ' + str(path))
    return raw


def read_json(path, expected):
    return json.loads(bound_bytes(path, expected, 16 * 1024**2))


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=True, sort_keys=True, allow_nan=False, indent=2)
        f.write('\n')


def module(relative):
    path = BUNDLE / relative
    raw = bound_bytes(path, CODE[relative], 1024**2)
    result = types.ModuleType('_hcis_dual_scpp_' + path.stem)
    result.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), result.__dict__)
    return result


def parent(scene):
    match = CHUNK.fullmatch(scene)
    need(match is not None, 'invalid training chunk: ' + scene)
    return match.group(1)


def pinned_inputs(r):
    config_sha, checkpoint_sha, registration_sha, _, plan_sha, _, _ = PINS[r]
    return dict(key=f'scpp_k5_r{r}', dataset='scpp', shot=5, regis=r, config_sha256=config_sha,
                checkpoint_sha256=checkpoint_sha, support_sha256=registration_sha,
                query_inventory_sha256=GEOMETRY_INVENTORY_SHA, manifest_sha256=MANIFEST_SHA,
                ledger_sha256=LEDGER_SHA, plan_reference_sha256=plan_sha)


def rebind_plan(plan, queries, registration, helper, registration_sha):
    r = registration['regis']
    need((plan['version'], plan['seed'], plan['num_classes'], plan['num_base'], plan['regis'],
          plan['shot'], plan['split']) == (1, SEED, CLASSES, BASE, r, 5, 'train')
         and plan['plan_sha256'] == canonical_sha({k: v for k, v in plan.items() if k != 'plan_sha256'})
         and plan['registration_entries_sha256'] == canonical_sha(registration['entries'])
         and registration['sha256'] == plan['registration_sha256'] == registration_sha
         and plan['helper_sha256'] == CODE['joint_inference/build_memory.py'], 'incompatible training plan')
    scenes, class_scenes = set(plan['scenes']), plan['class_scenes']
    need(len(queries) == len(set(queries)) == 50 and all(re.fullmatch(r'[0-9a-f]{10}', q) for q in queries)
         and sorted(queries) == plan['query_parents'] and len(scenes) == len(plan['scenes'])
         and {s: parent(s) for s in scenes} == plan['scene_parents']
         and not (set(queries) & set(plan['scene_parents'].values()))
         and set(class_scenes) == {str(c) for c in range(CLASSES)}
         and {s for chunks in class_scenes.values() for s in chunks} == scenes, 'train/query inventory mismatch')
    novel = {str(c): [] for c in range(BASE, CLASSES)}
    allowed = {s: list(range(BASE)) for s in scenes}
    for entry in registration['entries']:
        s, c = entry['scene'], entry['class_id']
        novel[str(c)].append(s)
        allowed[s].append(c)
    inspected = {row['scene']: row for row in plan['base_inspection']}
    need(all(sorted(class_scenes[c]) == sorted(chunks) for c, chunks in novel.items())
         and {s: sorted(known) for s, known in allowed.items()} == plan['allowed_by_scene']
         and all(len(class_scenes[str(c)]) == len({parent(s) for s in class_scenes[str(c)]}) == 2
                 and all(inspected[s]['base_counts'][str(c)] > 0 and inspected[s]['split'] == 'train'
                         for s in class_scenes[str(c)]) for c in range(BASE)), 'unauthorized class or base chunk')
    # Rebind paths only; the scene, class, and geometry patch budgets stay fixed.
    plan = dict(plan, registration_path=registration['path'], helper_path=str(helper))
    del plan['plan_sha256']
    plan['plan_sha256'] = canonical_sha(plan)
    return plan


def assets(key):
    r = int(key[-1])
    inputs = pinned_inputs(r)
    ledger = read_json(FROZEN / 'plans_v1/source_ledger.json', LEDGER_SHA)
    manifest = read_json(FROZEN / 'plans_v1/manifest.json', MANIFEST_SHA)
    entry = ledger['entries'][key]
    need(ledger['query_gt_read'] is False and ledger['checkpoint_tensors_loaded'] is False
         and manifest['ledger_sha256'] == LEDGER_SHA
         and all(manifest['code'][p] == sha for p, sha in CODE.items())
         and all(entry[k] == inputs[k] for k in ('dataset', 'shot', 'regis', 'config_sha256',
                                                'checkpoint_sha256', 'support_sha256', 'query_inventory_sha256'))
         and (entry['num_base'], entry['num_classes'], entry['dual_teacher_strict']) == (BASE, CLASSES, True)
         and entry['training_type'] == 'ScanNetPPDataset_DualTeacherAnchorTrain', 'frozen ledger mismatch')
    config = FROZEN / 'source_v1' / f'{key}_config.py'
    checkpoint = USER / 'from_home/fewshot/HOP3D/exp/scannetpp' / (
        f'dualteach_pp_k5_regis{r}_bs2accum4_20260902/model/regis{r}_model_last.pth')
    registration_path = DATA / f'scpp_regis_5_{10*r}.txt'
    need(str(checkpoint) == entry['checkpoint_path'] and regular(checkpoint).stat().st_size == entry['checkpoint_bytes']
         and config.name == Path(entry['config_path']).name
         and registration_path.name == Path(entry['support_path']).name
         and (REPO / 'data/ScanNetpp').resolve(strict=True) == DATA, 'not the frozen dataset, config or checkpoint')
    for p, expected in {config: inputs['config_sha256'], registration_path: inputs['support_sha256'],
                        **{REPO / k: v for k, v in {**entry['source_sha256'], **BACKBONE}.items()},
                        **{BUNDLE / k: v for k, v in CODE.items()}}.items():
        need(file_sha(p) == expected, 'frozen source mismatch: ' + str(p))
    inputs['source_sha256'] = entry['source_sha256']
    fio, support = module('scannetpp_raw/feature_io.py'), module('scannetpp_raw/support.py')
    registration = fio.parse_support_manifest(registration_path, 5, r)
    plan = read_json(HOP / 'runs' / f'{key}_support_s{SEED}_a1/plan.json', PINS[r][4])
    plan = rebind_plan(plan, entry['query_scenes'], registration,
                       BUNDLE / 'joint_inference/build_memory.py', inputs['support_sha256'])
    report = read_json(HOP / 'reports/support_banks_all20_verified_a1.json', HOP_REPORT_SHA)
    expected, = [row for row in report['rows'] if row['key'] == key]
    need(report['query_gt_read'] is False and expected['query_gt_read'] is False
         and expected['expected_geometry_only_n'] == expected['n'] == PINS[r][5]
         and expected['physical_groups'] == PINS[r][6], 'not the verified geometry-only support counts')
    return fio, support, plan, inputs, config, checkpoint, registration_path, expected['per_class_points']


def train_audit(registration_path):
    active, counts = set(), Counter()
    roots = (DATA.parent, REPO / 'data', Path('/datasets/public'))
    protected = (REPO, USER / 'from_home', HOP)
    dataset_names = set(GEOMETRY) | {SEGMENT, 'segment100.npy', 'segment200.npy', 'instance.npy'}
    write = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        flags = args[2]
        need('open3dis_cache' not in path.parts, 'teacher/anchor assets are forbidden')
        if any(root in path.parents for root in protected):
            need(not flags & write, 'frozen research assets are read-only')
        if path.name in dataset_names or any(root in path.parents for root in roots):
            actual = os.path.realpath(path)
            need(not flags & write and (Path(actual) == registration_path or actual in active),
                 'dataset access outside active train whitelist: ' + str(path))
            counts[actual] += 1

    @contextmanager
    def only(paths):
        need(not active, 'nested dataset read scope')
        active.update(str(regular(p)) for p in paths)
        try:
            yield
        finally:
            active.clear()

    sys.addaudithook(audit)
    return only, counts


def train_extractor(fio, plan, inputs, config, checkpoint, only):
    allowed = plan['allowed_by_scene']

    class TrainOnly(fio.FrozenExtractor):
        def list_scenes(self, split):
            need(split == 'train', 'train-only support worker')
            return list(plan['scenes'])

        def _scene_path(self, scene, split):
            need(split == 'train' and scene in allowed, 'chunk outside train whitelist')
            return super()._scene_path(scene, split)

        def _read_labels(self, scene, split, allowed_classes):
            path = self._scene_path(scene, split)
            need(set(allowed_classes) == set(allowed[scene]), 'label privileges differ from train plan')
            with only((path / SEGMENT,)):
                return super()._read_labels(scene, split, allowed_classes)

        def extract_scene(self, scene, split):
            path = self._scene_path(scene, split)
            with only(path / f for f in GEOMETRY):
                result = super().extract_scene(scene, split)
            n = result['checks']['raw_points']
            need(result['checks']['original_mapping'] == 'inverse'
                 and np.array_equal(result['point_id'], np.arange(n, dtype=np.int64)), 'raw-row inverse mismatch')
            return result

    r = inputs['regis']
    ex = TrainOnly(config, checkpoint, device='cuda:0', seed=SEED,
                   expected_metadata=dict(shot=5, regis=r, config_sha256=inputs['config_sha256'],
                                          checkpoint_sha256=inputs['checkpoint_sha256'],
                                          support_sha256=inputs['support_sha256']))
    need(ex.root == REPO and ex.data_root == DATA and ex.config_path == config and ex.weight_path == checkpoint
         and ex.support_manifest['entries_sha256'] == plan['registration_entries_sha256']
         and ex.source_sha256 == inputs['source_sha256'] and ex.cfg.model.backbone.type == 'PT-v3m1'
         and ex.cfg.train.type == 'GFS_VL_DualTeacherAccum_Trainer'
         and ex.cfg.data.train.type == 'ScanNetPPDataset_DualTeacherAnchorTrain'
         and ex.cfg.data.train.dual_teacher_strict is True and tuple(ex.class_names) == fio.CLASS_NAMES,
         'wrong source model, checkout or native class axis')
    return ex


def guarded_output(out):
    entry = Path(__file__).resolve(strict=True)
    stage = entry.parent
    need(out.is_absolute() and out.resolve() == out and out.name == 'result' and not out.exists()
         and out.parent.parent == stage and stage.parent == USER and stage.name.startswith('hcis_fedfold_full_'),
         'expected a fresh launch_pool result path')
    reservation = os.environ.get('HCIS_GPU_RESERVATION_ID')
    need(reservation in GPU, 'only guarded reservations 35 and 57 are in scope')
    gpu, expected = GPU[reservation]
    stamp = json.loads(regular(out.parent / 'launch_identity.json').read_bytes())
    need((stamp['book']['id'], stamp['book']['gpu'], stamp['book']['uuid']) == (int(reservation), gpu, expected)
         and stamp['worker_sha256'] == file_sha(entry)
         and os.environ.get('HCIS_GPU_INDEX') == str(gpu) and os.environ.get('CUDA_VISIBLE_DEVICES') == expected
         and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
         and os.environ.get('HCIS_OWNER_UID') == str(os.getuid()), 'guard and GPU identity mismatch')
    netns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(netns and os.readlink('/proc/self/ns/net') != netns
         and set(name for _, name in socket.if_nameindex()) <= {'lo', 'tunl0'}
         and not Path('/proc/net/route').read_text().splitlines()[1:], 'network namespace is not isolated')
    need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')),
         'expected guard CPU4 environment')
    return dict(physical_gpu=gpu, reservation_id=int(reservation), device_uuid=expected, logical_device='cuda:0',
                isolated_network_namespace=True, worker_sha256=stamp['worker_sha256'])


def configure_cuda(runtime):
    import torch

    driver = ctypes.CDLL('libcuda.so.1')
    device, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
    need(torch.cuda.device_count() == 1 and driver.cuInit(0) == 0
         and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
         and driver.cuDeviceGetUuid(ctypes.byref(raw), device.value) == 0
         and 'GPU-' + str(uuid.UUID(bytes=bytes(raw))) == runtime['device_uuid'], 'visible CUDA UUID mismatch')
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime.update(torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                   python=sys.version.split()[0], cpu_threads=4, amp=False, tf32=False)
    return torch


def validate_bank(bank, plan, manifest, r):
    _, _, _, _, _, n, groups = PINS[r]
    need(set(bank) == set(FIELDS) and manifest['mode'] == 'full' and manifest['same_pass_checked'] is True
         and manifest['plan_sha256'] == plan['plan_sha256'], 'not a full authorized support bank')
    scene, point, xyz, feat, label, room, p0 = (bank[k] for k in FIELDS)
    need(scene.shape == point.shape == label.shape == room.shape == (n,)
         and scene.dtype.kind == room.dtype.kind == 'U' and point.dtype == label.dtype == np.int64
         and xyz.shape == (n, 3) and feat.shape == (n, DIM) and p0.shape == (n, CLASSES)
         and all(v.dtype == np.float32 and np.isfinite(v).all() for v in (xyz, feat, p0))
         and np.all(np.any(feat != 0, axis=1)) and np.all((0 <= p0) & (p0 <= 1))
         and np.allclose(p0.sum(1, dtype=np.float64), 1, rtol=0, atol=1e-5)
         and np.array_equal(np.unique(label), np.arange(CLASSES)) and len(np.unique(room)) == groups,
         'bank shape, features, simplex, class coverage or room count mismatch')
    checks_by_scene = {}
    for row in manifest['scenes']:
        s, room_id, checks = row['scene'], row['room'], row['checks']
        need(s not in checks_by_scene and room_id == parent(s) == plan['scene_parents'][s]
             and room_id not in plan['query_parents'] and row['allowed_classes'] == plan['allowed_by_scene'][s]
             and row['same_pass_checked'] is True and row['raw_points'] == row['extracted_points'] == checks['raw_points']
             and checks['query_gt_loaded'] is False and checks['same_forward'] is True
             and checks['point_id_is_raw_row'] is True and checks['original_mapping'] == 'inverse'
             and checks['class_order'] == 'base_first' and checks['dataset'] == 'ScanNetpp'
             and checks['support_train_exposure'] is True and checks['feature_dim'] == DIM,
             'missing same-forward/identity/whitelist evidence')
        checks_by_scene[s] = (room_id, row['raw_points'], set(row['allowed_classes']))
    need(set(checks_by_scene) == set(plan['scenes']), 'incomplete support scene records')
    points = set(zip(scene.tolist(), point.tolist()))
    need(len(points) == n, 'repeated raw point')
    for s, i, c, group in zip(scene.tolist(), point.tolist(), label.tolist(), room.tolist()):
        expected, raw, allowed = checks_by_scene[s]
        need(expected == group and 0 <= i < raw and c in allowed, 'row outside train label or physical whitelist')
    expected = {(row['scene'], int(c)): v['unique_points'] for row in manifest['scenes']
                for c, v in row['coverage'].items() if v['unique_points']}
    need(Counter(zip(scene.tolist(), label.tolist())) == expected, 'bank differs from per-scene sampling evidence')


def extract(out, key):
    started = time.monotonic()
    runtime = guarded_output(out)
    fio, support, plan, inputs, config, checkpoint, registration, counts_by_class = assets(key)
    only, reads = train_audit(registration)
    ex = train_extractor(fio, plan, inputs, config, checkpoint, only)
    torch = configure_cuda(runtime)
    out.mkdir(mode=0o700)
    count = 0

    def done(row):
        nonlocal count
        count += 1
        print(f"{key} train {count}/{len(plan['scenes'])} {row['scene']}", flush=True)

    with torch.autocast(device_type='cpu', enabled=False), torch.autocast(device_type='cuda', enabled=False):
        before = ex.sha256_model()
        need(before == PINS[inputs['regis']][3] and not ex.model.training
             and all(not p.requires_grad for p in ex.model.parameters())
             and ex.model.base_proto.shape == (BASE, DIM)
             and ex.model.novel_proto.shape == (CLASSES - BASE, DIM), 'frozen model identity mismatch')
        bank, manifest = support.build(ex, plan, parent, SEED, check='full', on_scene=done)
        need(ex.sha256_model() == before and not ex.model.training
             and all(not p.requires_grad for p in ex.model.parameters()), 'source parameters or buffers changed')
    validate_bank(bank, plan, manifest, inputs['regis'])
    need(np.bincount(bank['label'], minlength=CLASSES).tolist() == counts_by_class,
         'support sampling does not match protocol geometry-only counts')
    expected_reads = {str(TRAIN / s / f) for s in plan['scenes'] for f in GEOMETRY + (SEGMENT,)}
    need({p for p in reads if p != str(registration)} == expected_reads
         and all(reads[p] == 1 for p in expected_reads), 'unexpected training data reads')
    torch.cuda.synchronize(0)
    with (out / 'bank.npz').open('xb') as f:
        np.savez_compressed(f, **bank)
    write_json(out / 'plan.json', plan)
    write_json(out / 'support_manifest.json', manifest)
    write_json(out / 'identity.json', dict(inputs=inputs, model_state_sha256=before, seed=SEED))
    write_json(out / 'runtime.json', dict(runtime, audited_train_reads=len(expected_reads),
                                          official_registration_reads=reads[str(registration)]))
    write_json(out / 'cost.json', dict(wall_seconds=time.monotonic() - started,
                                      peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                                      peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0))))
    extra = dict(source_model=SOURCE_MODEL, model_state_sha256=before,
                 model_state_tensor_count=len(ex.model.state_dict()), same_backbone=True,
                 class_order='base_first', class_names=ex.class_names, raw_class_ids=ex.raw_class_ids,
                 query_gt_loaded=False, query_data_read=False, anchor_bank_read=False,
                 source_model_update_count=0, geometry_count_report_sha256=HOP_REPORT_SHA,
                 asset_read_policy='official TXT + selected train segment/coord/color/normal; no query dataset')
    seal = dict(schema_version=1, status='complete', stage='support', key=key, seed=SEED, inputs=inputs,
                files={name: file_sha(out / name) for name in MEMBERS}, extra=extra)
    write_json(out / 'seal.json.tmp', seal)
    (out / 'seal.json.tmp').rename(out / 'seal.json')
    print(f"{key} complete: {len(bank['label'])} support rows; seal_sha256={file_sha(out / 'seal.json')}", flush=True)


def load_e2_support(result_dir, expected_seal_sha256):
    """CPU-only, hash-bound bridge to fed_baselines.run_registration(prefix, bundle, nsites)."""
    root = Path(result_dir).resolve(strict=True)
    seal = read_json(root / 'seal.json', expected_seal_sha256)
    key = seal['key']
    need(key in KEYS and (seal['schema_version'], seal['status'], seal['stage'], seal['seed'])
         == (1, 'complete', 'support', SEED) and set(seal['files']) == set(MEMBERS), 'invalid support seal')
    r = int(key[-1])
    inputs, extra, files = (seal[k] for k in ('inputs', 'extra', 'files'))
    state = PINS[r][3]
    need(all(inputs[k] == value for k, value in pinned_inputs(r).items())
         and extra['source_model'] == SOURCE_MODEL and extra['model_state_sha256'] == state
         and extra['class_order'] == 'base_first' and len(extra['class_names']) == len(extra['raw_class_ids']) == CLASSES
         and extra['same_backbone'] is True and extra['query_gt_loaded'] is False
         and extra['query_data_read'] is False and extra['anchor_bank_read'] is False
         and extra['source_model_update_count'] == 0 and extra['geometry_count_report_sha256'] == HOP_REPORT_SHA,
         'different frozen source or data role')
    identity = read_json(root / 'identity.json', files['identity.json'])
    need(identity == dict(inputs=inputs, model_state_sha256=state, seed=SEED), 'unbound model identity')
    plan = read_json(root / 'plan.json', files['plan.json'])
    need((plan['split'], plan['num_base'], plan['num_classes'], plan['shot'], plan['regis'], plan['seed'])
         == ('train', BASE, CLASSES, 5, r, SEED) and plan['registration_sha256'] == inputs['support_sha256']
         and plan['plan_sha256'] == canonical_sha({k: v for k, v in plan.items() if k != 'plan_sha256'}),
         'unbound training plan')
    manifest = read_json(root / 'support_manifest.json', files['support_manifest.json'])
    for name in ('runtime.json', 'cost.json'):
        need(file_sha(root / name) == files[name], 'incomplete sealed member: ' + name)
    max_bytes = 16 * 1024**2
    blob = bound_bytes(root / 'bank.npz', files['bank.npz'], max_bytes)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        need(sorted(z.namelist()) == sorted(k + '.npy' for k in FIELDS)
             and sum(item.file_size for item in z.infolist()) <= max_bytes, 'invalid support archive members')
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as src:
        bank = {k: src[k] for k in FIELDS}
    validate_bank(bank, plan, manifest, r)
    record = dict(kind='real_authorized_sealed_dualteacher_support', dataset='ScanNet++', dataset_key='scpp',
                  shot=5, registration=r, source_model=SOURCE_MODEL, encoder_sha256=inputs['checkpoint_sha256'],
                  model_state_sha256=state, native_base_classes=BASE, class_order='base_first_native_local_indices',
                  role='train_support', row_alignment_and_whitelist_verified=True,
                  room_definition='ten-hex physical parent of training chunk', scans=len(plan['scenes']),
                  input_feature_bytes=bank['feat'].nbytes, seal_sha256=expected_seal_sha256,
                  identity_sha256=files['identity.json'], plan_sha256=files['plan.json'],
                  support_manifest_sha256=files['support_manifest.json'],
                  support_npz=dict(file=str(root / 'bank.npz'), sha256=files['bank.npz'], arrays_read=list(FIELDS)))
    unique_raw_id = np.asarray([f'{s}:{p}' for s, p in zip(bank['scene'], bank['point_id'])])
    return dict(features=bank['feat'], labels=bank['label'], rooms=bank['room'], row_ids=unique_raw_id,
                source_prob=bank['p0']), record, None


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'run launch_pool Python with -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--key', choices=KEYS, required=True)
    args = parser.parse_args()
    extract(args.out, args.key)


if __name__ == '__main__':
    main()
