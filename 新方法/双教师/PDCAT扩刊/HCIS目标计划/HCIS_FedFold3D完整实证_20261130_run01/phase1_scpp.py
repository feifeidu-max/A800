#!/usr/bin/env python3
"""ScanNet++ 5-shot: exact Phase1 backbone on sealed support or geometry-only query."""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import NamedTuple

import numpy as np


ROOT = Path('/chencen005/users/duqifei')
SOURCE = ROOT / 'work2_recovery_20261118_v1/repo'
RUN = ROOT / 'from_home/fewshot/HOP3D/exp/default'
CONFIG, CHECKPOINT = RUN / 'config.py', RUN / 'model/model_best.pth'
CONFIG_SHA = '1a8bea5b21e8b532fd7027aba828b05fa4f4305f2c7f405ffc7da9e475fb74e3'
CHECKPOINT_SHA = 'b52d9c3230b46e5b30ab0699f667624d8d508f6c5b577b9249d72e04699c7331'
MODEL_SHA = '65359e694f01dc9b01eac154a823f6280d06ee8167485f8f5f54cb35e479712f'
SOURCE_SHA = {
    'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py':
        '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b',
    'pointcept/models/utils/structure.py': 'ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90',
    'pointcept/models/utils/serialization/default.py':
        '3d20c6cd07bcdf770740f2188a790d23707ab55d67d9b69d5ac763921d3f1084',
    'pointcept/models/modules.py': 'c0af633cef37bdb69df550e005cb5d4f5ad787485289eb9fcced83e1fd07c3f8',
    'pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py':
        '44a93927c9c9478ec01b430821581af350feb57ab6c8dd7a72f1b2d2b2a257ab',
}
HOP = ROOT / 'work2_hop3d_readout_20261123_v3'
LEDGER = HOP / 'plans_v1/source_ledger.json'
LEDGER_SHA = '9e2b93fc6cd96e5aa341e75e63f26626697bb442b8df06134623d679774b05d8'
QUERY_SHA = 'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'
DATA = Path('/chencen005/server_management/datasets/public/ScanNetpp')
TRAIN = 'train_grid1mm_chunk6x6_stride3x3'
SEED, BASE, CLASSES, D, N_QUERY = 20261106, 12, 30, 256, 50
GEOMETRY = ('coord', 'color', 'normal')
COLUMNS = ('scene', 'point_id', 'label', 'room')
STEM = {'train': re.compile(r'([0-9a-f]{10})_[0-9]+'), 'val': re.compile(r'[0-9a-f]{10}')}
HEX = re.compile(r'[0-9a-f]{64}')
GPU = {'35': (5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
       '57': (6, 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e')}
RAW_CLASS_IDS = (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11,
                 56, 19, 45, 16, 81, 48, 7, 27, 61, 28, 18, 37, 24, 38, 76)


class Pin(NamedTuple):
    seal: str
    bank: str
    keys: str
    registration: str
    entries: str
    rows: int
    chunks: int
    rooms: int


PINS = {
    1: Pin('4a548028f1512c182f14082d8e37acb1c6d8ab54ff93904d3f749b90c90fb27f',
           '031f39e99e26288730d07a981d3e9cae3a6970b827e98dc9c0b9af5b4e155c86',
           '1a1e4339964427c5bed4e85cf2956a5a85d9fc0ef2c8c33b767a19274dc655a8',
           '943d325783f4f789b825b8cdf997996949f8ecca31b39bfe9fe815675eb23986',
           'b1accbe9e610b447c8fc2a8f7b8bd0ca8cc9de622b65eac26b9bd8daa1214573', 3682, 95, 83),
    2: Pin('27b3f08577bd5c4e205a956d90e5397852ca3a7df5ff7c41940dce1871f12722',
           '21ba1d7f242ff88ca8c9960a1c5f21fa498fc0a8ea967d0128d78d81affb8df0',
           '3687ea26a46abcf7d6a998480b7c4b5e0a031c7b370fbd60daed57f8eec62a4a',
           'e81722c7404d0df2e4747929649051f68e8aa159a7629042b3e842baef06af6b',
           'aa30b806930804f085ff32378b64ddb48e0c9356af1372c50e5bd5c2edbc9d4c', 3724, 95, 79),
    3: Pin('c9ae5b8fb6cd6474e0575ca9a1866d819e8339639acce664a2a19c58fc773ccc',
           '989563aa8c3aea474bb47cf218b1eeb42b206440fc403e1425a754f07af571ab',
           '2585cfdb845299b39a1763477409d1b668fe8443ea5e62c6d6acba7075b53029',
           '4f8719c28b6de044ffbc15df4844561231c3fe39f2585f8f610644ec6177d997',
           '66de872841b7bff3984c8113c394b32dcf05e681b85e5e9332f00a35e11a7129', 3688, 95, 80),
    4: Pin('19ede3c06e75fa5d31983f8cf246d40de00fe2431784c977089dea03eff20119',
           '44f17f2f202435daedf9663b2bd4adb98f6f9b765fca023090946d2baeb186a5',
           '0bdc3e07b9fc5f271741286b814fb6abe8d2bee84c8fa7c05bc4ac975725dac5',
           '76eeb8346cbe330e86a63d0c8bcd38cafce223b4d5702d2fd252d8003d96e14b',
           'f2c3bb2d4433f2a2b25513d3d12c6d169655a2ab7370f4057fdcedd0e0bcf3a7', 3728, 95, 80),
    5: Pin('09209e21392fd4429214e6d87ad15b313043fd7729559780d77412331d606305',
           'e4f1381039989451c49846563f4a041226f7e2eb999a5e961f8814ae9c521b2e',
           'a95d1779b22d49b61253eafb4ab38082321a83a2fce893e12e03533a3e03ac93',
           'efff02801473ceda65e89d5ea21c22c5e5f0412c611377fa96c6e56fa01341aa',
           '97281e4652c73395aa441e8fad6200552ad7cf84af137207116e73ccbcb18a87', 3709, 94, 81),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def key(r):
    return f'scpp_k5_r{r}'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'),
                          allow_nan=False).encode('ascii'))


def stream_sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024**2), b''):
        h.update(block)
    return h.hexdigest()


def regular(path):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
         'expected a canonical regular file: ' + str(path))
    return path


def file_sha(path):
    with regular(path).open('rb') as stream:
        return stream_sha(stream)


def bound(path, digest=None):
    with regular(path).open('rb') as stream:
        blob = stream.read(16 * 1024**2 + 1)
    need(len(blob) <= 16 * 1024**2 and (digest is None or (HEX.fullmatch(digest) and sha(blob) == digest)),
         'asset digest or size mismatch: ' + str(path))
    return blob


def read_sealed(root, seal, name):
    return bound(root / name, seal['files'][name])


def keys(bank):
    return list(zip(*(bank[k].tolist() for k in COLUMNS[:3])))


def stable_seed(split, scene):
    return int(canonical_sha([SEED, split, scene])[:8], 16)


def bank_arrays(blob, pin, column):
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as z:
        bank = {k: z[k] for k in (*COLUMNS, column)}
    n = pin.rows
    s, p, y, room = (bank[k] for k in COLUMNS)
    need(all(v.shape == (n,) for v in (s, p, y, room)) and s.dtype.kind == room.dtype.kind == 'U'
         and p.dtype == y.dtype == np.int64 and np.all(p >= 0) and np.array_equal(np.unique(y), np.arange(CLASSES))
         and len(np.unique(s)) == pin.chunks and len(np.unique(room)) == pin.rooms
         and all(STEM['train'].fullmatch(c) and c[:10] == h for c, h in zip(s, room)), 'invalid support columns')
    pairs = keys(bank)
    need(len({(c, i) for c, i, _ in pairs}) == n and canonical_sha(sorted(pairs)) == pin.keys,
         'reference training point/label whitelist changed')
    values = bank[column]
    need(values.shape == (n, 3 if column == 'coord' else D) and values.dtype == np.float32
         and np.isfinite(values).all(), 'invalid support ' + column)
    return bank


def support_header(seal, r):
    info = seal['inputs']
    need((seal['schema_version'], seal['status'], seal['stage'], seal['key'], seal['seed']) ==
         (1, 'complete', 'support', key(r), SEED) and
         (info['dataset'], info['key'], info['shot'], info['regis'], info['support_sha256']) ==
         ('scpp', key(r), 5, r, PINS[r].registration), 'wrong complete support registration')


def reference(r):
    pin = PINS[r]
    root = HOP / 'runs' / f'{key(r)}_support_s{SEED}_a1'
    seal = json.loads(bound(root / 'seal.json', pin.seal))
    support_header(seal, r)
    need(seal['files']['bank.npz'] == pin.bank and seal['inputs']['query_inventory_sha256'] == QUERY_SHA,
         'unexpected HOP3D support lineage')
    plan = json.loads(read_sealed(root, seal, 'plan.json'))
    manifest = json.loads(read_sealed(root, seal, 'support_manifest.json'))
    need((plan['split'], plan['shot'], plan['regis'], plan['seed'], plan['num_base'], plan['num_classes'],
          plan['registration_sha256'], plan['registration_entries_sha256']) ==
         ('train', 5, r, SEED, BASE, CLASSES, pin.registration, pin.entries) and
         manifest['mode'] == 'full' and manifest['same_pass_checked'] is True and
         manifest['plan_sha256'] == plan['plan_sha256'] == canonical_sha(
             {k: v for k, v in plan.items() if k != 'plan_sha256'}), 'wrong HOP3D support plan or manifest')
    bank = bank_arrays(read_sealed(root, seal, 'bank.npz'), pin, 'coord')
    rows = keys(bank)
    order = sorted(range(pin.rows), key=rows.__getitem__)
    bank = {k: v[order] for k, v in bank.items()}
    sites = {row['scene']: row for row in manifest['scenes']}
    need(len(sites) == len(manifest['scenes']) == len(plan['scenes']) == pin.chunks and
         set(sites) == set(plan['scenes']) == set(plan['allowed_by_scene']) == set(bank['scene']) and
         len(plan['query_parents']) == len(set(plan['query_parents'])) == N_QUERY and
         not set(bank['room']) & set(plan['query_parents']), 'invalid train-only scene inventory')
    for scene, row in sites.items():
        c = row['checks']
        need(row['room'] == plan['scene_parents'][scene] == scene[:10] and row['same_pass_checked'] is True and
             row['allowed_classes'] == plan['allowed_by_scene'][scene] and
             type(row['raw_points']) is int and row['raw_points'] == c['raw_points'] > 0 and
             c['query_gt_loaded'] is False and c['point_id_is_raw_row'] is True and c['same_forward'] is True and
             c['class_order'] == 'base_first' and c['original_mapping'] == 'inverse' and
             c['scene_seed'] == stable_seed('train', scene), 'invalid native reference provenance: ' + scene)
    need(all(i < sites[s]['raw_points'] and y in sites[s]['allowed_classes'] for s, i, y in rows),
         'row is outside reference authorization')
    provenance = dict(reference_seal_sha256=pin.seal, reference_bank_sha256=pin.bank,
                      reference_plan_sha256=seal['files']['plan.json'], reference_plan_payload_sha256=plan['plan_sha256'],
                      paired_key_sha256=pin.keys)
    return bank, sites, provenance


def assignments(blob):
    return {n.targets[0].id: n.value for n in ast.parse(blob).body if isinstance(n, ast.Assign)
            and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}


def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        need(not node.args and all(k.arg is not None for k in node.keywords), 'nonliteral config dict')
        return {k.arg: literal(k.value) for k in node.keywords}
    if isinstance(node, ast.List):
        return [literal(v) for v in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(literal(v) for v in node.elts)
    return ast.literal_eval(node)


def recipe():
    for path, digest in SOURCE_SHA.items():
        need(file_sha(SOURCE / path) == digest, 'audited source changed: ' + path)
    top = next(p for p in SOURCE_SHA if p.endswith('/top100.py'))
    tax = assignments(bound(SOURCE / top, SOURCE_SHA[top]))
    top100, names, bases = (literal(tax[k]) for k in ('CLASS_LABELS_100', 'CLASS_LABELS_BASE_NOVEL', 'CLASS_LABELS_BASE'))
    need(tuple(top100.index(k) for k in names) == RAW_CLASS_IDS and tuple(names[:BASE]) == tuple(bases),
         'wrong 30-class base-first vocabulary')
    cfg = assignments(bound(CONFIG, CONFIG_SHA))
    model, data, original_bases = (literal(cfg[k]) for k in ('model', 'data', 'CLASS_LABELS_BASE'))
    need((model['type'], model['num_classes'], model['backbone_out_channels'], model['backbone']['type'],
          model['backbone']['in_channels']) == ('OrthoProtoSegmentorBase', BASE, D, 'PT-v3m1', 6)
         and tuple(original_bases) == tuple(bases), 'wrong historical Phase1 backbone configuration')
    pre = [dict(type='CenterShift', apply_z=True), dict(type='NormalizeColor'),
           dict(type='Copy', keys_dict=dict(segment='origin_segment')),
           dict(type='GridSample', grid_size=0.01, hash_type='fnv', mode='train', keys=(*GEOMETRY, 'segment'),
                return_inverse=True)]
    voxel = dict(type='GridSample', grid_size=0.02, hash_type='fnv', mode='test', keys=GEOMETRY, return_grid_coord=True)
    post = [dict(type='CenterShift', apply_z=False), dict(type='ToTensor'),
            dict(type='Collect', keys=('coord', 'grid_coord', 'index'), feat_keys=('color', 'normal'))]
    aug = [[dict(type='RandomRotateTargetAngle', angle=[0], axis='z', center=[0, 0, 0], p=1)]]
    test = data['test']
    need(test == dict(type='ScanNetPPDataset_BASETrain', split='val', data_root='data/ScanNetpp',
                      transform=pre, test_mode=True, test_cfg=dict(voxelize=voxel,
                         crop=dict(type='SphereCrop', point_max=102400, mode='all'), post_transform=post,
                         aug_transform=aug)), 'wrong historical 1 cm inverse or 2 cm test fragment recipe')
    return model['backbone'], test, tuple(names)


def query_inventory(r):
    doc = json.loads(bound(LEDGER, LEDGER_SHA))
    entry = doc['entries'][key(r)]
    scenes, data = entry['query_scenes'], entry['query_geometry']
    need(doc['query_gt_read'] is False and entry['data_root'] == str(DATA) and
         entry['support_sha256'] == PINS[r].registration and
         entry['query_inventory_sha256'] == canonical_sha(data) == QUERY_SHA and
         len(scenes) == len(data) == len(set(scenes)) == N_QUERY and set(scenes) == set(data) and
         all(STEM['val'].fullmatch(s) for s in scenes), 'wrong official 50-scene query inventory')
    for scene in scenes:
        need(set(data[scene]) == set(GEOMETRY) and all(
            set(x) == {'bytes', 'sha256'} and type(x['bytes']) is int and x['bytes'] > 0 and HEX.fullmatch(x['sha256'])
            for x in data[scene].values()), 'bad pinned query geometry entry')
    return {scene: data[scene] for scene in scenes}


def install_geometry_audit(split, scenes):
    allowed = {str(DATA / (TRAIN if split == 'train' else 'val') / s / (k + '.npy'))
               for s in scenes for k in GEOMETRY}
    opens = Counter()
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    protected = (SOURCE, RUN, HOP, DATA.parent, Path('/datasets/public'))
    label_files = {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy',
                   'label.npy', 'labels.npy', 'label_ids.npy', 'semantic.npy'}

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        name = os.path.abspath(os.fsdecode(args[0]))
        path = Path(name)
        need(path.name not in label_files, 'opening a dataset label is prohibited')
        if any(p in path.parents for p in protected):
            need(not args[2] & writes, 'historical assets are read-only')
        if DATA.parent in path.parents or Path('/datasets/public') in path.parents or SOURCE / 'data' in path.parents:
            need(name in allowed and not args[2] & writes, 'dataset open outside the geometry whitelist')
            opens[name] += 1

    sys.addaudithook(audit)
    return allowed, opens


def geometry(split, scene, expected=None, meta=None):
    need(split in STEM and STEM[split].fullmatch(scene), 'scene does not match requested split')
    root = DATA / (TRAIN if split == 'train' else 'val') / scene
    arrays = {}
    for k in GEOMETRY:
        # Path.open uses an additional audited opener on the recovered Python 3.8.
        with open(regular(root / (k + '.npy')), 'rb') as f:
            if meta is not None:
                ref = meta[k]
                need(os.fstat(f.fileno()).st_size == ref['bytes'] and stream_sha(f) == ref['sha256'],
                     'query geometry changed: ' + scene + '/' + k)
                f.seek(0)
            x = np.load(f, allow_pickle=False, max_header_size=4096)
        need(x.ndim == 2 and x.shape[1] == 3 and len(x) > 0 and x.dtype.kind in 'fiu', 'bad geometry array')
        arrays[k] = x.astype(np.float32, copy=False)
    n = len(arrays['coord']) if expected is None else expected
    need(all(x.shape == (n, 3) and np.isfinite(x).all() for x in arrays.values()), 'geometry point axis changed')
    return arrays


def validate_inverse(inverse, raw, reduced):
    need(inverse.shape == (raw,) and inverse.dtype.kind in 'iu' and 0 < reduced <= raw and
         inverse.min() == 0 and inverse.max() == reduced - 1 and
         np.all(np.bincount(inverse, minlength=reduced) > 0), 'invalid native 1 cm inverse')


def raw_selection(inverse, requested):
    if requested is None:
        return None, None
    need(requested.ndim == 1 and requested.size and requested.dtype == np.int64 and
         requested.min() >= 0 and requested.max() < len(inverse), 'bad original-row support selection')
    return np.unique(inverse[requested], return_inverse=True)


class FragmentMean:
    def __init__(self, n, selected=None):
        self.selected = selected
        self.visits = np.zeros(n, dtype=np.int32)
        self.total = np.zeros((n if selected is None else len(selected), D), dtype=np.float32)
        self.slots = None
        self.fragments = 0
        if selected is not None:
            self.slots = np.full(n, -1, dtype=np.int32)
            self.slots[selected] = np.arange(len(selected), dtype=np.int32)

    def map(self, index):
        need(index.ndim == 1 and 0 < len(index) <= 102400 and index.dtype.kind in 'iu' and
             index.min() >= 0 and index.max() < len(self.visits) and len(np.unique(index)) == len(index),
             'fragment indices do not map one-to-one to the 1 cm representative axis')
        if self.slots is None:
            return None, index
        slots = self.slots[index]
        take = np.flatnonzero(slots >= 0)
        return take, slots[take]

    def add(self, index, dest, feat):
        need(feat.shape == (len(dest), D) and feat.dtype == np.float32 and np.isfinite(feat).all(),
             'invalid fragment feature rows')
        self.total[dest] += feat
        self.visits[index] += 1
        self.fragments += 1

    def finish(self):
        lo, hi = int(self.visits.min()), int(self.visits.max())
        need(lo > 0, 'official fragments failed to cover all native representatives')
        count = self.visits if self.selected is None else self.visits[self.selected]
        self.total /= count[:, None]
        return self.total, dict(fragments=self.fragments, min_point_visits=lo, max_point_visits=hi)


@contextmanager
def seeded(torch, seed, cuda=False):
    py, num = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0] if cuda else []):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(py)
        np.random.set_state(num)


def model_sha(torch, model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        t = value.detach().cpu().contiguous()
        h.update(canonical_sha([name, str(t.dtype), list(t.shape)]).encode('ascii'))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_backbone(torch, cfg):
    sys.path.insert(0, str(SOURCE))
    from pointcept.models import build_model

    with regular(CHECKPOINT).open('rb') as f:
        need(stream_sha(f) == CHECKPOINT_SHA, 'historical Phase1 checkpoint digest mismatch')
        f.seek(0)
        # The digest-bound original checkpoint contains legacy optimizer objects.
        source = torch.load(f, map_location='cpu', weights_only=False)['state_dict']
    state = {k[7:] if k.startswith('module.') else k: v for k, v in source.items()}
    need(len(source) == len(state) and tuple(state['base_proto'].shape) == (BASE, D),
         'wrong 12-class Phase1 source checkpoint')
    with seeded(torch, SEED):
        m = build_model(cfg)
    m.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith('backbone.')}, strict=True)
    m.requires_grad_(False).eval()
    need(model_sha(torch, m) == MODEL_SHA, 'original Phase1 backbone-state digest mismatch')
    return m


class NativeGeometry:
    def __init__(self, test):
        from pointcept.datasets.transform import Compose, TRANSFORMS
        from pointcept.datasets.utils import collate_fn

        cfg = test['test_cfg']
        self.pre, self.aug = Compose(test['transform']), Compose(cfg['aug_transform'][0])
        self.voxel, self.crop = (TRANSFORMS.build(cfg[k]) for k in ('voxelize', 'crop'))
        self.post, self.collate = Compose(cfg['post_transform']), collate_fn

    def representatives(self, arrays):
        n = len(arrays['coord'])
        data = self.pre(dict(arrays, segment=np.full(n, -1, dtype=np.int32)))
        raw, compact = data.pop('origin_segment'), data.pop('segment')
        inverse = data.pop('inverse')
        q = len(data['coord'])
        need(set(data) == set(GEOMETRY) and raw.shape == (n,) and compact.shape == (q,) and
             np.all(raw == -1) and np.all(compact == -1), 'only constant placeholders may enter 1 cm sampling')
        validate_inverse(inverse, n, q)
        return data, inverse

    def fragments(self, reps):
        parts = self.voxel(self.aug(reps))
        for i, part in enumerate(parts):
            for crop in self.crop(part):
                batch = self.collate([self.post(crop)])
                need(set(batch) == {'coord', 'grid_coord', 'index', 'feat', 'offset'}, 'wrong model fields')
                yield batch
            parts[i] = None


class Extractor:
    def __init__(self, torch, backbone, test):
        from pointcept.models.utils.structure import Point

        self.torch, self.Point = torch, Point
        self.model = backbone.to('cuda:0')
        self.native = NativeGeometry(test)

    def scene(self, arrays, seed, requested=None):
        t = self.torch
        need(not self.model.training, 'Phase1 backbone not frozen in eval mode')
        with seeded(t, seed, True), t.no_grad(), t.autocast(device_type='cuda', enabled=False):
            reduced, inverse = self.native.representatives(arrays)
            n = len(reduced['coord'])
            points, restore = raw_selection(inverse, requested)
            acc = FragmentMean(n, points)
            for batch in self.native.fragments(reduced):
                index = batch['index'].numpy()
                take, dest = acc.map(index)
                batch = {k: v.to('cuda:0', non_blocking=True) for k, v in batch.items()}
                result = self.model(self.Point(batch))
                need(isinstance(result, self.Point) and result.feat.shape == (len(index), D) and
                     result.feat.dtype == t.float32 and t.equal(result.index, batch['index']),
                     'backbone output no longer in fragment input order')
                feat = result.feat if take is None else result.feat.index_select(0, t.as_tensor(take, device='cuda:0'))
                acc.add(index, dest, feat.cpu().numpy())
                del result, batch, feat
            means, checks = acc.finish()
        checks.update(representatives=n, raw_points=len(inverse), original_mapping='inverse', scene_seed=seed,
                      inverse_sha256=sha(np.ascontiguousarray(inverse, dtype='<i8').tobytes()))
        if restore is not None:
            return means[restore], None, checks
        return means, inverse, checks


def fit_raw_sgca(bank, classes=CLASSES):
    x, y = bank['feat'].astype(np.float64), bank['label']
    rooms, rid = np.unique(bank['room'], return_inverse=True)
    count = np.zeros((len(rooms), classes), dtype=np.int64)
    np.add.at(count, (rid, y), 1)
    rc = (count > 0).sum(0)
    need(np.all(rc > 0), 'SGCA requires support for every target class')
    a = 1.0 / (classes * rc[y] * count[rid, y])
    need(abs(float(a.sum()) - 1.0) < 1e-12, 'invalid SGCA point weights')
    g, h = x.T @ (x * a[:, None]), x.T @ (np.eye(classes)[y] * a[:, None])
    lam = 0.01 * float(np.trace(g)) / x.shape[1]
    need(np.isfinite(lam) and lam > 0, 'invalid trace-relative ridge scale')
    mat = g + np.eye(x.shape[1]) * lam
    w = np.linalg.solve(mat, h)
    residual = float(np.linalg.norm(mat @ w - h) / max(float(np.linalg.norm(h)), 1e-30))
    need(np.isfinite(w).all() and residual < 1e-8, 'invalid SGCA solve')
    return w, dict(ridge_relative=0.01, lambda_absolute=lam, relative_solve_residual=residual,
                   score='raw FP32 fragment-mean feature @ FP64 W', fusion=False, intercept=False)


def readout_labels(means, inverse, weight, step=8192):
    pred = np.empty(len(means), dtype=np.uint8)
    for i in range(0, len(means), step):
        tile = slice(i, i + step)
        scores = means[tile].astype(np.float64) @ weight
        need(np.isfinite(scores).all(), 'invalid raw SGCA score')
        pred[tile] = scores.argmax(1)
    return pred[inverse]


def chunk_jobs(refs):
    jobs = defaultdict(dict)
    for r, (bank, sites, _) in refs.items():
        for scene in sites:
            jobs[scene][r] = np.flatnonzero(bank['scene'] == scene)
    return dict(sorted(jobs.items(), key=lambda item: (1 not in item[1], item[0])))


def checked_chunk(scene, requests, refs):
    rows = [refs[r][1][scene] for r in requests]
    n = rows[0]['raw_points']
    arrays = geometry('train', scene, expected=n)
    seen = {}
    for row, (r, loc) in zip(rows, requests.items()):
        bank = refs[r][0]
        ids, labels = bank['point_id'][loc], bank['label'][loc]
        need(n == row['raw_points'] and arrays['coord'][ids].tobytes() == bank['coord'][loc].tobytes(),
             'original training rows do not match the sealed HOP3D coordinates: ' + scene)
        need(all(seen.setdefault(p, c) == c for p, c in zip(ids.tolist(), labels.tolist())),
             'registrations disagree on a shared raw point label: ' + scene)
    return arrays, np.asarray(sorted(seen), dtype=np.int64)


def tags_for(r):
    return dict(dataset='scpp', key=key(r), shot=5, regis=r, config_sha256=CONFIG_SHA,
                checkpoint_sha256=CHECKPOINT_SHA, source_sha256=SOURCE_SHA, support_sha256=PINS[r].registration,
                teacher_control='frozen_exact_phase1_backbone_only')


def write_json(out, name, value):
    with (out / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        print(file=f)


def write_npz(out, name, arrays):
    with (out / name).open('xb') as f:
        np.savez(f, **arrays)


def complete(out, stage, r, tags, names, extra):
    seal = dict(schema_version=1, status='complete', stage=stage, key=key(r), seed=SEED, inputs=tags, extra=extra,
                files={n: file_sha(out / n) for n in names})
    write_json(out, 'seal.json', seal)
    return file_sha(out / 'seal.json')


def write_support(out, r, bank, rows, provenance, runtime):
    pin = PINS[r]
    plan = dict(version=1, split='train', shot=5, regis=r, seed=SEED, num_base=BASE, num_classes=CLASSES,
                scenes=sorted(rows), allowed_by_scene={s: rows[s]['allowed_classes'] for s in rows},
                scene_parents={s: rows[s]['room'] for s in rows}, registration_sha256=pin.registration,
                registration_entries_sha256=pin.entries, reference_plan_sha256=provenance['reference_plan_sha256'])
    plan['plan_sha256'] = canonical_sha(plan)
    tags = dict(**tags_for(r), **provenance)
    manifest = dict(mode='full', same_pass_checked=True, plan_sha256=plan['plan_sha256'],
                    scenes=[dict(scene=s, **rows[s]) for s in plan['scenes']])
    write_json(out, 'plan.json', plan)
    write_json(out, 'support_manifest.json', manifest)
    write_json(out, 'identity.json', dict(inputs=tags, model_state_sha256=MODEL_SHA, seed=SEED))
    write_json(out, 'runtime.json', runtime)
    write_npz(out, 'bank.npz', bank)
    saved = bank_arrays(bound(out / 'bank.npz'), pin, 'feat')
    need(all(saved[k].dtype == bank[k].dtype and saved[k].tobytes() == bank[k].tobytes()
             for k in bank), 'support bank roundtrip changed')
    extra = dict(model_state_sha256=MODEL_SHA, source_head_used=False, query_gt_loaded=False,
                 query_data_read=False, train_segment_loaded=False, paired_key_sha256=pin.keys, rows=pin.rows)
    return complete(out, 'support', r, tags,
                    ('plan.json', 'support_manifest.json', 'identity.json', 'runtime.json', 'bank.npz'), extra)


def run_support(out, ex, refs, runtime, expected_opens, opens):
    pending = chunk_jobs(refs)
    banks = {r: dict({k: b[k] for k in COLUMNS}, feat=np.empty((len(b['label']), D), dtype=np.float32))
             for r, (b, _, _) in refs.items()}
    rows = {r: {} for r in refs}
    for i, (scene, requests) in enumerate(pending.items(), 1):
        start = time.monotonic()
        arrays, selected = checked_chunk(scene, requests, refs)
        mean, _, evidence = ex.scene(arrays, stable_seed('train', scene), selected)
        for r, loc in requests.items():
            ref = refs[r][1][scene]
            # The equal seeded 1 cm and 2 cm pipeline must reproduce native coverage.
            need(all(evidence[k] == ref['checks'][k] for k in ('min_point_visits', 'max_point_visits')),
                 'native fragment coverage differs from sealed HOP3D: ' + scene)
            dest = np.searchsorted(selected, banks[r]['point_id'][loc])
            banks[r]['feat'][loc] = mean[dest]
            rows[r][scene] = dict(room=ref['room'], allowed_classes=ref['allowed_classes'], raw_points=ref['raw_points'],
                                  selected_points=len(loc), same_pass_checked=True, seconds=time.monotonic() - start,
                                  checks=dict(**evidence, query_gt_loaded=False, train_segment_loaded=False,
                                    source_head_used=False, same_forward=True, point_id_is_raw_row=True,
                                    raw_coordinate_pair_checked=True, class_order='base_first', dataset='ScanNet++',
                                    feature_dim=D, support_train_exposure='phase1_base_training_not_disjoint'))
        print(f'SUPPORT {i}/{len(pending)} {scene} {evidence["fragments"]} fragments', flush=True)
    need(set(opens) == expected_opens and all(n == 1 for n in opens.values()), 'unexpected dataset read trace')
    need(model_sha(ex.torch, ex.model) == MODEL_SHA, 'frozen Phase1 backbone changed during support')
    output = {}
    for r, (_, _, provenance) in refs.items():
        child = out if len(refs) == 1 else out / key(r)
        if child != out:
            child.mkdir(mode=0o700)
        output[key(r)] = write_support(child, r, banks[r], rows[r], provenance, runtime)
    return output


def read_phase1_support(path, r, expected_sha):
    stage = next((p for p in path.parents if p.parent == ROOT), None)
    need(stage is not None and stage.name.startswith(('hcis_fedfold_full_', 'hcis_e6_')) and
         stage.stat().st_mode & 0o077 == 0 and stage.stat().st_uid == os.getuid(), 'private HCIS support required')
    blob = bound(path / 'seal.json', expected_sha)
    seal = json.loads(blob)
    support_header(seal, r)
    tags = seal['inputs']
    ident = json.loads(read_sealed(path, seal, 'identity.json'))
    plan = json.loads(read_sealed(path, seal, 'plan.json'))
    need(all(tags[k] == v for k, v in tags_for(r).items()) and
         (tags['reference_seal_sha256'], tags['reference_bank_sha256'], tags['paired_key_sha256']) ==
         (PINS[r].seal, PINS[r].bank, PINS[r].keys) and
         ident == dict(inputs=tags, seed=SEED, model_state_sha256=MODEL_SHA) and
         seal['extra']['model_state_sha256'] == MODEL_SHA and seal['extra']['source_head_used'] is False and
         seal['extra']['train_segment_loaded'] is False and seal['extra']['query_data_read'] is False and
         (plan['registration_entries_sha256'], plan['split']) == (PINS[r].entries, 'train'), 'wrong Phase1 support lineage')
    bank = bank_arrays(read_sealed(path, seal, 'bank.npz'), PINS[r], 'feat')
    need(keys(bank) == sorted(keys(bank)), 'unexpected support row order')
    return bank, sha(blob)


def run_query(out, r, ex, inventory, weight, stats, support_sha, names, runtime, expected_opens, opens):
    pred_dir = out / 'predictions'
    pred_dir.mkdir(mode=0o700)
    records, exports = [], []
    for i, (scene, meta) in enumerate(inventory.items(), 1):
        start = time.monotonic()
        arrays = geometry('val', scene, meta=meta)
        features, inverse, evidence = ex.scene(arrays, stable_seed('val', scene))
        pred = readout_labels(features, inverse, weight)
        need(len(pred) == evidence['raw_points'], 'query label array left the original point axis')
        path = pred_dir / (scene + '.npy')
        with path.open('xb') as f:
            np.save(f, pred, allow_pickle=False)
        exports.append('predictions/' + path.name)
        records.append(dict(scene=scene, points=len(pred), argmax_sha256=sha(pred.tobytes()),
                            seconds=time.monotonic() - start, **evidence))
        print(f'QUERY {i}/{len(inventory)} {scene} {evidence["fragments"]} fragments', flush=True)
        del features, arrays, inverse, pred
    need(len(records) == N_QUERY and set(opens) == expected_opens and all(n == 1 for n in opens.values()),
         'incomplete 50-scene query pass or unexpected dataset reads')
    need(model_sha(ex.torch, ex.model) == MODEL_SHA, 'frozen Phase1 backbone changed during query')
    write_json(out, 'runtime.json', runtime)
    write_npz(out, 'raw_sgca.npz', {'W': weight})
    tags = dict(**tags_for(r), support_seal_sha256=support_sha, paired_key_sha256=PINS[r].keys,
                query_inventory_sha256=QUERY_SHA, source_ledger_sha256=LEDGER_SHA)
    extra = dict(model_state_sha256=MODEL_SHA, source_head_used=False, query_gt_loaded=False,
                 train_segment_loaded=False, class_order='base_first', class_names=names,
                 raw_class_ids=RAW_CLASS_IDS, label_dtype='uint8', full_query_inventory=True,
                 raw_sgca=stats, reconstruction='native 1 cm inverse only', scenes=records)
    return complete(out, 'query', r, tags, ('runtime.json', 'raw_sgca.npz', *exports), extra)


def guarded_runtime(out):
    import ctypes
    import pwd
    import socket
    import uuid

    entry = Path(__file__).resolve(strict=True)
    stage = entry.parent
    need(out is not None and out.is_absolute() and out.resolve() == out and not os.path.lexists(out) and
         out.name == 'result' and out.parent.parent == stage and stage.parent == ROOT and
         stage.name.startswith(('hcis_fedfold_full_', 'hcis_e6_')) and stage.stat().st_mode & 0o077 == 0 and
         stage.stat().st_uid == os.getuid() == out.parent.stat().st_uid and out.parent.stat().st_mode & 0o077 == 0,
         'expected a fresh launch_pool result under the private work disk')
    rid = os.environ.get('HCIS_GPU_RESERVATION_ID')
    need(rid in GPU, 'only reservations 35 and 57 are in scope')
    gpu, expected = GPU[rid]
    stamp = json.loads(bound(out.parent / 'launch_identity.json'))
    worker_sha = file_sha(entry)
    need((stamp['book']['id'], stamp['book']['gpu'], stamp['book']['uuid']) == (int(rid), gpu, expected) and
         stamp['worker_sha256'] == worker_sha and os.environ.get('HCIS_GPU_INDEX') == str(gpu) and
         os.environ.get('HCIS_OWNER_UID') == str(os.getuid()) and pwd.getpwuid(os.getuid()).pw_name == 'duqifei' and
         os.environ.get('CUDA_VISIBLE_DEVICES') == expected and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID',
         'launcher identity mismatch')
    parent_ns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(parent_ns and os.readlink('/proc/self/ns/net') != parent_ns and
         {name for _, name in socket.if_nameindex()} <= {'lo', 'tunl0'} and
         not Path('/proc/net/route').read_text().splitlines()[1:], 'launcher network is not isolated')
    need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
         'expected CPU4 launcher settings')
    import torch

    need(sys.version_info[:2] == (3, 8) and torch.__version__ == '2.1.0+cu118' and
         torch.version.cuda == '11.8' and np.__version__ == '1.24.3', 'use the recovered Pointcept environment')
    driver = ctypes.CDLL('libcuda.so.1')
    dev, ident = ctypes.c_int(), (ctypes.c_ubyte * 16)()
    need(torch.cuda.device_count() == 1 and driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(dev), 0) == 0
         and driver.cuDeviceGetUuid(ctypes.byref(ident), dev.value) == 0 and
         'GPU-' + str(uuid.UUID(bytes=bytes(ident))) == expected, 'driver GPU UUID changed')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch, dict(physical_gpu=gpu, reservation_id=int(rid), device_uuid=expected, worker_sha256=worker_sha,
                       python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__,
                       amp=False, tf32=False, inverse_grid_m=0.01, test_grid_m=0.02, max_fragment_points=102400,
                       geometry_files=GEOMETRY, source_classes=BASE, target_classes=CLASSES, source_head_used=False)


def selftest():
    inverse = np.array([2, 0, 1, 2, 0, 1], dtype=np.int64)
    validate_inverse(inverse, 6, 3)
    raw = np.array([3, 1, 0], dtype=np.int64)
    picked, restore = raw_selection(inverse, raw)
    dense, sparse = FragmentMean(3), FragmentMean(3, picked)
    for ids, values in (([2, 0], [2., 1.]), ([1, 2], [7., 4.])):
        ids = np.asarray(ids, dtype=np.int64)
        feat = np.zeros((len(ids), D), dtype=np.float32)
        feat[:, 0] = values
        for target in (dense, sparse):
            take, offset = target.map(ids)
            target.add(ids, offset, feat if take is None else feat[take])
    full, counts = dense.finish()
    subset, other = sparse.finish()
    np.testing.assert_array_equal(full[:, 0], [1., 7., 3.])
    np.testing.assert_array_equal(subset[restore], full[inverse[raw]])
    need(counts == other and counts['max_point_visits'] == 2, 'representative coverage regression')
    # Deliberately distinct representative labels expose an incorrect raw-axis restore.
    means = np.eye(3, D, dtype=np.float32)
    bank = dict(feat=means, label=np.arange(3, dtype=np.int64), room=np.array(['a', 'b', 'c']))
    w, report = fit_raw_sgca(bank, 3)
    need(report['fusion'] is False and report['intercept'] is False, 'raw readout semantics changed')
    np.testing.assert_array_equal(readout_labels(means, inverse, w, step=2), inverse.astype(np.uint8))
    print('ScanNet++ Phase1 inverse, sparse support and raw SGCA selftest: passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=('support', 'query', 'verify', 'selftest'))
    ap.add_argument('--regis', default='1', choices=('1', '2', '3', '4', '5', 'all'),
                    help='one registration, or all five for support/verify')
    ap.add_argument('--out', type=Path, help='fresh output set by launch_pool.py')
    ap.add_argument('--support', type=Path, help='absolute path to one completed Phase1 support result')
    ap.add_argument('--support-seal-sha256', help='optionally pin the completed support seal for query')
    a = ap.parse_args()
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'requires python -I -B')
    if a.phase == 'selftest':
        need(a.out is None and a.support is None and a.support_seal_sha256 is None, 'selftest is in-memory only')
        selftest()
        return
    cfg, test, names = recipe()
    if a.phase in ('support', 'verify'):
        need(a.support is None and a.support_seal_sha256 is None, 'support/verify use the pinned HOP3D whitelist')
        regs = tuple(PINS) if a.regis == 'all' else (int(a.regis),)
        refs = {r: reference(r) for r in regs}
        scenes, split = chunk_jobs(refs), 'train'
        if a.phase == 'verify':
            need(a.out is None and 'torch' not in sys.modules, 'verify is read-only CPU')
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            import torch

            torch.set_num_threads(2)
            m = load_backbone(torch, cfg)
            print(json.dumps(dict(status='verified', model_state_sha256=MODEL_SHA, checkpoint_sha256=CHECKPOINT_SHA,
                                  tensors=len(m.state_dict()), distinct_chunks=len(scenes),
                                  support={key(r): dict(rows=PINS[r].rows, paired_key_sha256=PINS[r].keys)
                                           for r in regs})), flush=True)
            return
    else:
        need(a.regis != 'all' and a.support is not None, 'query needs a single registration and --support')
        r = int(a.regis)
        bank, support_sha = read_phase1_support(a.support, r, a.support_seal_sha256)
        weight, stats = fit_raw_sgca(bank)
        scenes, split = query_inventory(r), 'val'
    expected, reads = install_geometry_audit(split, scenes)
    torch, runtime = guarded_runtime(a.out)
    ex = Extractor(torch, load_backbone(torch, cfg), test)
    a.out.mkdir(mode=0o700)
    if a.phase == 'support':
        seals = run_support(a.out, ex, refs, runtime, expected, reads)
    else:
        seals = {key(r): run_query(a.out, r, ex, scenes, weight, stats, support_sha, names, runtime, expected, reads)}
    print(json.dumps(dict(status='complete', phase=a.phase, out=str(a.out),
                          model_state_sha256=MODEL_SHA, seal_sha256=seals)), flush=True)


if __name__ == '__main__':
    main()
