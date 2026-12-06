#!/usr/bin/env python3
"""Paired ScanNet++ 5-shot/r1/20261106 native and folded SGCA inference.

The guarded launcher owns the reservation, locks, occupancy checks and timeout.
This worker runs one backbone forward per fragment. It keeps the historical
SGCA reduction and reconstruction common to both arms; it does not benchmark
score streaming, quantization, or two independent end-to-end processes.
"""
import argparse
from collections import Counter
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import uuid

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


USER_ROOT = Path('/chencen005/users/duqifei')
RECOVERY = USER_ROOT / 'work2_recovery_20261118_v1'
REPO = RECOVERY / 'repo'
PROJECT = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109'
DATA = Path('/chencen005/server_management/datasets/public/ScanNetpp')
PIPELINE = USER_ROOT / 'work2_pipeline_revisit_20261112_v1'
HISTORY = PIPELINE / 'runs/bfull_reg1_a2'
HISTORY_REPORT = HISTORY / 'report.json'
CONFIG = PROJECT / 'source_v1/scpp_k5_r1_config.py'
CHECKPOINT = USER_ROOT / ('from_home/fewshot/HOP3D/exp/scannetpp/'
                          'dualteach_pp_k5_regis1_bs2accum4_20260902/model/regis1_model_last.pth')
REGISTRATION = DATA / 'scpp_regis_5_10.txt'
LEDGER = PROJECT / 'plans_v1/source_ledger.json'
BUNDLE = PROJECT / 'bundle_v1'
EXTRACTOR = BUNDLE / 'scannetpp_raw/feature_io.py'
PARENT = BUNDLE / 'joint_inference/feature_io.py'
SELECTION_DIR = PROJECT / 'runs/scpp_k5_r1_select_s20261106_a1'
SELECTION = SELECTION_DIR / 'selection.json'
SELECT_SEAL = SELECTION_DIR / 'seal.json'
MATRIX = SELECTION_DIR / 'models.npz'
QUERY_SEAL = PROJECT / 'runs/scpp_k5_r1_query_s20261106_a1/seal.json'

ASSETS = {
    CONFIG: 'd379c398298b742ccfaf37f55e8832232fe4b6314ae944cd9243bb4a777e0ba8',
    CHECKPOINT: 'eb87de929c9733c1a054d7669d19f688d8e65ddcd2a206e4f4dab2f00d84e707',
    REGISTRATION: '943d325783f4f789b825b8cdf997996949f8ecca31b39bfe9fe815675eb23986',
    LEDGER: 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471',
    EXTRACTOR: '759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63',
    PARENT: '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    SELECTION: '5e05112c198584cbbaa4d79573dde8a0f5ac0aa307a4a17b88e19789ea66efa2',
    SELECT_SEAL: 'd38cb9a920e018a8125b7cd495072cec720b678e9a64c94509694abe830b9618',
    MATRIX: '351bb61ebd9fd376bc54b2c99553a282ae9e83666a7f1f73fe2e9d1db4c13ad9',
    QUERY_SEAL: '6c832b8a8c5f9ec01e503400a4117aae451860f3f261dbabf6fe98397363cbea',
    HISTORY_REPORT: 'fb47c1a71bb7c6f60f60f4e5f8cdd203a329d1fde5dff587b45e12fb461997a7',
    REPO / 'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py':
        '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b',
    REPO / 'pointcept/models/utils/structure.py': 'ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90',
    PIPELINE / 'code_v1/b_fullval.py': '9e2373a2d2a40480bcc415b36c10a012de98cb33fb3eb643ccbb65e0aa0c672d',
    PIPELINE / 'code_v1/b_reconstruct.py': '38066c2ec4c87f47b24bb747166beb2096229cef6bfe34de2ca22b4f4264981a',
    PIPELINE / 'code_v1/core.py': '214cdfc8901fb2b663157457df252cca62ba59eb0d5b41ff42630654892aae75',
}
MATRIX_SHA = 'c40c7138030a9299a718496b3702a9011db860f5cc57bc8772769cee4bb32648'
MODEL_SHA = 'bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac'
HISTORY_INDEX_SHA = 'c7fd60ace2ebfcd24fa7b9594057f73826b2b446f8340ad5af7b0359adff4d83'
GEOMETRY_SHA = 'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'
APPROVED = {
    '35': ('5', 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
    '57': ('6', 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'),
    '36': ('7', 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'),
}
RESERVATION = os.environ.get('HCIS_GPU_RESERVATION_ID', '')
GPU_INDEX, GPU = APPROVED.get(RESERVATION, ('', ''))
KEY, SEED, SHOT, REGIS = 'scpp_k5_r1', 20261106, 5, 1
NUM_BASE, NUM_NOVEL, DIM = 12, 18, 256
CLASSES = NUM_BASE + NUM_NOVEL
TEMPERATURE, ALPHA, BETA = 0.08377729126522108, 0.4, 0.75
GATE_ROOMS = ('f9f95681fd', 'acd95847c5', '578511c8a9')
GEOMETRY = ('coord', 'color', 'normal')
STAGES = ('source', 'b0', 'a075')
LABEL_KEYS = STAGES + tuple('folded_' + key for key in STAGES)
MARGINS = np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
PROBABILITY_ATOL, MAX_FLIP_FRACTION = 5e-4, 1e-4
RADIUS, SIGMA_U, SIGMA_C, SIGMA_N = 0.03, 0.02, 0.10, 0.10
COS_LIMIT, OFFSET_LIMIT = float(np.cos(np.deg2rad(30.0))), 0.01
BLOCK, CPU_THREADS = 32768, 4


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_array(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=True, allow_nan=False, indent=2)
        stream.write('\n')


def index_sha(rows):
    return hashlib.sha256(''.join(f'{key}:{rows[key]}\n' for key in sorted(rows)).encode('ascii')).hexdigest()


def slices(n, step=BLOCK):
    for start in range(0, n, step):
        yield slice(start, min(n, start + step))


class FoldedHead:
    @torch.no_grad()
    def __init__(self, model):
        sb, sn = model.base_proto, model.novel_proto
        dim = sb.shape[1]
        need(sb.dtype == sn.dtype == torch.float32 and sb.device == sn.device and sn.shape[1] == dim,
             'expected same-device native FP32 prototypes')
        for head in (model.classifier, model.classifier_n):
            need(type(head) is nn.Sequential and not head.training and
                 [type(layer) for layer in head] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear] and
                 [(x.in_features, x.out_features) for x in (head[0], head[2], head[4])]
                 == [(dim, dim), (dim, dim), (dim, 1)] and
                 all(x.bias is None and x.weight.dtype == torch.float32 for x in (head[0], head[2], head[4])),
                 'classifier does not satisfy the exact bias-free ReLU fold')
        sb, sn = F.normalize(sb, p=2, dim=-1), F.normalize(sn, p=2, dim=-1)
        s1, s2 = sb.double(), sn.double()
        # Native residual is x - (x S1.T) S1, even for non-orthogonal rows.
        self.projection = torch.cat((s1, s2 - (s2 @ s1.T) @ s1), dim=0).T.contiguous()
        self.positive = torch.cat((model.classifier(sb), model.classifier_n(sn))).flatten().double()
        self.negative = torch.cat((model.classifier(-sb), model.classifier_n(-sn))).flatten().double()
        need(all(bool(torch.isfinite(x).all()) for x in (self.projection, self.positive, self.negative)),
             'non-finite folded parameters')

    def __call__(self, feature):
        coef = feature.float().double() @ self.projection
        return (coef.clamp_min(0) * self.positive + (-coef).clamp_min(0) * self.negative).float()


def first_for_inverse(inverse, n_raw, n_rep):
    need(inverse.shape == (n_raw,) and inverse.dtype.kind in 'iu' and n_rep > 0 and n_raw >= n_rep
         and int(inverse.min()) >= 0 and int(inverse.max()) < n_rep, 'invalid raw-to-1cm inverse')
    first = np.full(n_rep, n_raw, dtype=np.int64)
    for block in slices(n_raw):
        np.minimum.at(first, inverse[block], np.arange(block.start, block.stop, dtype=np.int64))
    need(np.all(first < n_raw), 'missing inverse representative')
    return first


def linear_pair(features, counts, native, folded, weight, temperature, alpha):
    """Historical full-val SGCA: FP32 sums, FP64 divide, scores, and mix."""
    need(np.all(counts > 0) and 0.0 <= alpha <= 1.0 and temperature > 0, 'bad SGCA input')
    a, b = native.astype(np.float64), folded.astype(np.float64)
    if alpha == 0:
        return a, b, 0
    f = features.astype(np.float64) / counts[:, None]
    valid = np.isfinite(f).all(axis=1) & np.any(f != 0, axis=1)
    scores = (f if valid.all() else f[valid]) @ weight
    q = np.exp((scores - scores.max(axis=1, keepdims=True)) / temperature)
    q /= q.sum(axis=1, keepdims=True, dtype=np.float64)
    for p in (a, b):
        row = (1.0 - alpha) * p[valid] + alpha * q
        p[valid] = row / row.sum(axis=1, keepdims=True, dtype=np.float64)
    return a, b, int(len(valid) - np.count_nonzero(valid))


class Reconstruct:
    def __init__(self, coord, color, normal, first, workers=CPU_THREADS):
        from scipy.spatial import cKDTree
        need(all(v.shape == (len(coord), 3) and np.isfinite(v).all() for v in (coord, color, normal)),
             'invalid reconstruction geometry')
        self.coord = coord.astype(np.float64, copy=False)
        self.color = color.astype(np.float64, copy=False) / 255.0
        self.normal = normal.astype(np.float64, copy=False)
        self.first, self.workers = first, workers
        self.tree = cKDTree(self.coord[first])

    def neighbors(self, block):
        coord, color, normal = self.coord[block], self.color[block], self.normal[block]
        dist, nbr = self.tree.query(coord, k=3, distance_upper_bound=RADIUS, workers=self.workers)
        normal_norm = np.linalg.norm(normal, axis=1)
        good = np.isfinite(dist) & (nbr < len(self.first))
        nbr = np.where(good, nbr, 0)
        weights = np.zeros(dist.shape, dtype=np.float64)
        for slot in range(3):
            raw = self.first[nbr[:, slot]]
            other_normal = self.normal[raw]
            du = coord - self.coord[raw]
            dc = color - self.color[raw]
            cosine = np.abs(np.einsum('ij,ij->i', normal, other_normal))
            offset = np.minimum(np.abs(np.einsum('ij,ij->i', du, normal)),
                                np.abs(np.einsum('ij,ij->i', du, other_normal)))
            eligible = good[:, slot] & (normal_norm > 0) & (cosine >= COS_LIMIT) & (offset <= OFFSET_LIMIT)
            base = np.exp(-(dist[:, slot] ** 2) / (2 * SIGMA_U ** 2))
            colour = np.exp(-np.einsum('ij,ij->i', dc, dc) / (2 * SIGMA_C ** 2))
            orient = np.exp(-(1.0 - cosine) / SIGMA_N)
            weights[:, slot] = np.where(eligible, base * colour * orient, 0.0)
        return nbr, weights

    @staticmethod
    def mix(rep_prob, inverse_block, nbr, weights, beta=BETA):
        raw = rep_prob[inverse_block]
        if beta == 0:
            return raw
        acc = np.zeros_like(raw)
        mass = np.zeros(len(raw), dtype=np.float64)
        for slot in range(3):
            w = weights[:, slot]
            acc += w[:, None] * rep_prob[nbr[:, slot]]
            mass += w
        new = np.where(mass[:, None] > 0, acc / np.maximum(mass, 1e-300)[:, None], raw)
        return (1.0 - beta) * raw + beta * new


class Compare:
    def __init__(self):
        self.rows = self.elements = self.flips = self.outside_bound = 0
        self.total = self.max_abs = 0.0
        self.max_flipped_margin = None
        self.count = np.zeros(len(MARGINS) + 1, dtype=np.int64)
        self.flip_count = self.count.copy()

    def add(self, native, folded):
        need(native.shape == folded.shape and native.ndim == 2 and native.shape[1] >= 2
             and np.isfinite(native).all() and np.isfinite(folded).all(), 'bad probability comparison')
        a, b = native.argmax(axis=1), folded.argmax(axis=1)
        flip = a != b
        error = np.abs(native.astype(np.float64, copy=False) - folded.astype(np.float64, copy=False))
        top = np.partition(native, -2, axis=1)[:, -2:].astype(np.float64)
        margin = top.max(1) - top.min(1)
        bands = np.searchsorted(MARGINS, margin, side='left')
        self.rows += len(native)
        self.elements += len(native) * native.shape[1]
        self.flips += int(flip.sum())
        self.total += float(error.sum(dtype=np.float64))
        self.max_abs = max(self.max_abs, float(error.max()))
        self.count += np.bincount(bands, minlength=len(self.count))
        self.flip_count += np.bincount(bands[flip], minlength=len(self.count))
        if flip.any():
            cap = 2.0 * error[flip].max(axis=1) + 8 * np.finfo(np.float64).eps
            self.outside_bound += int((margin[flip] > cap).sum())
            max_margin = float(margin[flip].max())
            self.max_flipped_margin = max_margin if self.max_flipped_margin is None else max(self.max_flipped_margin, max_margin)
        return a.astype(np.uint8), b.astype(np.uint8)

    def result(self):
        need(self.rows > 0, 'empty comparison')
        return dict(points=self.rows, max_abs=self.max_abs, mean_abs=self.total / self.elements,
                    flips=self.flips, flip_fraction=self.flips / self.rows,
                    max_native_margin_at_flip=self.max_flipped_margin,
                    flips_outside_2x_row_abs_bound=self.outside_bound,
                    margin_bin_upper_inclusive=MARGINS.tolist() + [None],
                    margin_counts=self.count.tolist(), margin_flip_counts=self.flip_count.tolist())


def install_query_audit():
    accesses = Counter()
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    data, val, history = map(str, (DATA, DATA / 'val', HISTORY))
    dataset_alias = str(REPO / 'data/ScanNetpp')
    forbidden_labels = {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy',
                        'semantic.npy', 'label.npy', 'labels.npy', 'label_ids.npy'}

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        basename = os.path.basename(path)
        need(basename.lower() not in forbidden_labels and '/open3dis_cache/' not in path and
             '/regionplc_val_evidence/' not in path and '/regionplc_train_evidence_pp/' not in path,
             'blocked query-side label or teacher asset')
        if path.startswith((data + '/', dataset_alias + '/')):
            path = os.path.realpath(path)
            need(not (args[2] & writes), 'dataset is read-only')
            if path == str(REGISTRATION):
                return
            rel = path[len(val) + 1:].split('/') if path.startswith(val + '/') else []
            need(len(rel) == 2 and re.fullmatch('[0-9a-f]{10}', rel[0]) and
                 rel[1] in {name + '.npy' for name in GEOMETRY}, 'blocked non-geometry dataset read')
            accesses[rel[0] + '/' + rel[1]] += 1
        if path.startswith(history + '/'):
            need(not (args[2] & writes) and
                 (path == str(HISTORY_REPORT) or re.fullmatch('[0-9a-f]{10}\\.npz', basename)),
                 'history allows only prediction arrays and report, read-only')

    sys.addaudithook(audit)
    return accesses


def load_assets():
    for path, expected in ASSETS.items():
        need(sha_file(path) == expected, 'asset hash mismatch: ' + str(path))
    entry = read_json(LEDGER)['entries'][KEY]
    query = read_json(QUERY_SEAL)
    selected = read_json(SELECT_SEAL)
    selection = read_json(SELECTION)
    history = read_json(HISTORY_REPORT)
    scenes = entry['query_scenes']
    need(len(scenes) == len(set(scenes)) == 50 and all(re.fullmatch('[0-9a-f]{10}', s) for s in scenes)
         and scenes == history['scene_order'] and scenes == [r['scene'] for r in query['extra']['scenes']]
         and set(entry['query_geometry']) == set(scenes) == set(history['scenes']), 'unexpected scene inventory')
    need(entry['query_inventory_sha256'] == query['inputs']['query_inventory_sha256'] == GEOMETRY_SHA
         and query['key'] == KEY and query['seed'] == SEED and query['status'] == 'complete'
         and query['extra']['query_gt_loaded'] is False
         and query['extra']['selection_seal_sha256'] == ASSETS[SELECT_SEAL]
         and query['extra']['model_state_sha256'] == selected['extra']['model_state_sha256']
         == selection['model_state_sha256'] == history['model_sha256_before']
         == history['model_sha256_after'] == MODEL_SHA, 'unrecognized seal lineage')
    need(selected['files']['models.npz'] == ASSETS[MATRIX] and selected['files']['selection.json'] == ASSETS[SELECTION]
         and entry['checkpoint_sha256'] == ASSETS[CHECKPOINT] and entry['config_sha256'] == ASSETS[CONFIG]
         and entry['support_sha256'] == ASSETS[REGISTRATION]
         and history['query_gt_read'] is False and history['betas'][1] == BETA
         and selection['lambda_rel'] == 0.1 and selection['alpha'] == ALPHA
         and selection['temperature'] == TEMPERATURE
         and abs(history['readout']['temperature'] - TEMPERATURE) < 1e-15
         and history['readout']['alpha'] == ALPHA, 'calibration or source identity changed')
    for path, expected in entry['source_sha256'].items():
        need(sha_file(REPO / path) == expected, 'frozen Pointcept source changed: ' + path)
    with np.load(MATRIX, allow_pickle=False) as z:
        need(z.files == ['B'], 'unexpected readout archive schema')
        weight = z['B']
    need(weight.shape == (DIM, CLASSES) and weight.dtype == np.float64 and np.isfinite(weight).all()
         and sha_array(weight, '<f8') == MATRIX_SHA, 'unexpected readout matrix')
    hashes = {s: sha_file(HISTORY / (s + '.npz')) for s in scenes}
    need(index_sha(hashes) == HISTORY_INDEX_SHA, 'historical prediction index changed')
    ranked = sorted(scenes, key=lambda s: (history['scenes'][s]['points'], s))
    need(tuple(ranked[i] for i in (0, 24, 49)) == GATE_ROOMS, 'unexpected gate room ranking')
    need(all(r['points'] == history['scenes'][r['scene']]['points'] for r in query['extra']['scenes']),
         'history and original seal raw axes disagree')
    return entry, history['scenes'], hashes, weight


def verify_geometry(scene, row):
    root = DATA / 'val' / scene
    need(root.resolve(strict=True) == root, 'unexpected geometry directory alias')
    need(set(row) == set(GEOMETRY), 'unexpected query file keys')
    for name in GEOMETRY:
        path, ref = root / (name + '.npy'), row[name]
        need(not path.is_symlink() and path.is_file() and path.stat().st_size == ref['bytes']
             and sha_file(path) == ref['sha256'], 'geometry mismatch: ' + str(path))


def gpu_runtime():
    import pwd
    need(pwd.getpwuid(os.getuid()).pw_name == 'duqifei' and
         str(os.getuid()) == os.environ.get('HCIS_OWNER_UID') and
         RESERVATION in APPROVED and os.environ.get('HCIS_GPU_INDEX') == GPU_INDEX and
         os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID',
         'guarded reservation and physical GPU identity required')
    netns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(netns and os.readlink('/proc/self/ns/net') != netns and
         set(name for _, name in socket.if_nameindex()) <= {'lo', 'tunl0'} and
         not Path('/proc/net/route').read_text().splitlines()[1:], 'no isolated network namespace')
    need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
         'CPU4 environment required')
    import scipy
    need(sys.version_info[:2] == (3, 8) and torch.__version__ == '2.1.0+cu118' and torch.version.cuda == '11.8'
         and np.__version__ == '1.24.3' and scipy.__version__ == '1.10.1', 'Pointcept runtime version mismatch')
    need(torch.cuda.device_count() == 1, 'expected one visible GPU')
    driver = ctypes.CDLL('libcuda.so.1')
    device, value = ctypes.c_int(), (ctypes.c_ubyte * 16)()
    need(driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
         and driver.cuDeviceGetUuid(ctypes.byref(value), device.value) == 0
         and 'GPU-' + str(uuid.UUID(bytes=bytes(value))) == GPU, 'driver GPU UUID mismatch')
    torch.set_num_threads(CPU_THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(uuid=GPU, reservation_id=int(os.environ['HCIS_GPU_RESERVATION_ID']),
                device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, numpy=np.__version__, scipy=scipy.__version__,
                python=sys.version.split()[0], cpu_threads=CPU_THREADS, amp=False, tf32=False,
                isolated_network_namespace=True)


def setup_extractor(scenes):
    spec = importlib.util.spec_from_file_location('_hcis_scpp_frozen_extractor', EXTRACTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ex = module.FrozenExtractor(CONFIG, CHECKPOINT, device='cuda:0', seed=SEED,
                                expected_metadata=dict(shot=SHOT, regis=REGIS, config_sha256=ASSETS[CONFIG],
                                                       checkpoint_sha256=ASSETS[CHECKPOINT],
                                                       support_sha256=ASSETS[REGISTRATION]))
    need(ex.root == REPO and ex.data_root == DATA and ex.list_scenes('val') == scenes and
         tuple(ex.class_names) == module.CLASS_NAMES and ex.num_base == NUM_BASE and ex.num_classes == CLASSES
         and ex.cfg.get('empty_cache', False) is False, 'unexpected frozen extractor recipe')
    ex._ensure_model()
    need(not ex.model.training and all(not p.requires_grad for p in ex.model.parameters())
         and ex.sha256_model() == MODEL_SHA, 'frozen model state mismatch')
    need(ex.model.base_proto.shape == (NUM_BASE, DIM) and ex.model.novel_proto.shape == (NUM_NOVEL, DIM),
         'invalid classifier axes')
    return module, ex, FoldedHead(ex.model)


@torch.no_grad()
def forward_scene(scene, fio, ex, head, expected):
    from pointcept.datasets.utils import collate_fn

    started = time.perf_counter()
    captured = []
    event_backbone = torch.cuda.Event(enable_timing=True)

    def capture(_module, _inputs, output):
        event_backbone.record()
        captured.append(output.feat if hasattr(output, 'feat') else output)

    event_begin, event_native, event_fold = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    cuda_seconds = dict(h2d_and_backbone=0.0, native_head_and_softmax=0.0, folded_head_and_softmax=0.0)
    logit_max = logit_total = d2h_seconds = aggregate_seconds = 0.0
    logit_elements = fragment_max = bytes_feature = bytes_native = bytes_folded = 0
    seed = fio.stable_seed(SEED, 'val', scene)
    with ex._rng(seed), torch.autocast(device_type='cuda', enabled=False):
        dataset = ex._dataset('val')
        prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
        coord = dataset.raw_coord
        placeholder = np.asarray(prepared.pop('segment'))
        origin = np.asarray(prepared.pop('origin_segment'))
        inverse = np.asarray(prepared.pop('inverse'))
        nr, nv = len(coord), len(placeholder)
        need(nr == expected['points'] and nv == expected['representatives'] and origin.shape == (nr,)
             and np.all(placeholder == fio.IGNORE_INDEX) and np.all(origin == fio.IGNORE_INDEX),
             'unexpected placeholder or original/representative point axis')
        first = first_for_inverse(inverse, nr, nv)
        fragments = prepared.pop('fragment_list')
        acc = fio.FragmentAccumulator(nv, CLASSES, DIM)
        folded_sum = np.zeros_like(acc.prob)
        prepare_seconds = time.perf_counter() - started
        handle = ex.model.backbone.register_forward_hook(capture)
        try:
            for i, fragment in enumerate(fragments):
                batch = fio.query_model_input(collate_fn([fragment]))
                index = batch['index'].numpy()
                need(index.ndim == 1 and 0 < len(index) <= 102400, 'unexpected fragment size')
                fragment_max = max(fragment_max, len(index))
                event_begin.record()
                batch = {k: v.to('cuda:0', non_blocking=True) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                native_logits = ex.model(batch)['seg_logits']
                need(len(captured) == 1 and captured[0].shape == (len(index), DIM) and
                     native_logits.shape == (len(index), CLASSES), 'same-backbone forward alignment failed')
                feature = captured.pop().float()
                p = torch.softmax(native_logits, dim=1).float()
                event_native.record()
                folded_logits = head(feature)
                pf = torch.softmax(folded_logits, dim=1).float()
                event_fold.record()
                err = (native_logits - folded_logits).abs()
                stats = torch.stack((err.max().double(), err.sum(dtype=torch.float64)))
                t = time.perf_counter()
                h_p, h_pf, h_f = p.cpu().numpy(), pf.cpu().numpy(), feature.cpu().numpy()
                mx, total = stats.cpu().tolist()
                d2h_seconds += time.perf_counter() - t
                cuda_seconds['h2d_and_backbone'] += event_begin.elapsed_time(event_backbone) / 1000.0
                cuda_seconds['native_head_and_softmax'] += event_backbone.elapsed_time(event_native) / 1000.0
                cuda_seconds['folded_head_and_softmax'] += event_native.elapsed_time(event_fold) / 1000.0
                logit_max, logit_total = max(logit_max, mx), logit_total + total
                logit_elements += err.numel()
                bytes_feature += h_f.nbytes
                bytes_native += h_p.nbytes
                bytes_folded += h_pf.nbytes
                t = time.perf_counter()
                acc.add(index, h_p, h_f)
                need(np.isfinite(h_pf).all() and np.allclose(h_pf.sum(1), 1.0, rtol=0, atol=1e-5),
                     'invalid folded softmax')
                folded_sum[index] += h_pf
                aggregate_seconds += time.perf_counter() - t
                fragments[i] = None
                del batch, fragment, h_p, h_pf, h_f, p, pf, feature, native_logits, folded_logits, err, stats
        finally:
            handle.remove()
    need(acc.fragments == len(fragments) > 0 and int(acc.count.min()) > 0, 'incomplete representative coverage')
    # Same FP32 row normalization and fragment order as FrozenExtractor.
    for arr in (acc.prob, folded_sum):
        arr /= arr.sum(1, keepdims=True, dtype=np.float32)
    report = dict(scene_seed=seed, raw_points=nr, representatives=nv, inverse_sha256=sha_array(inverse, '<i8'),
                  fragments=acc.fragments, backbone_forwards=acc.fragments, fragment_max=fragment_max,
                  min_visits=int(acc.count.min()), max_visits=int(acc.count.max()),
                  total_visits=int(acc.count.sum(dtype=np.int64)),
                  logit_max_abs=logit_max, logit_mean_abs=logit_total / logit_elements,
                  timing=dict(prepare_s=prepare_seconds, fragment_aggregate_cpu_s=aggregate_seconds,
                              cuda_events_s=cuda_seconds, host_copy_wait_s=d2h_seconds),
                  d2h_bytes=dict(shared_features=bytes_feature, native_probabilities=bytes_native,
                                 folded_probabilities=bytes_folded, diagnostics=16 * acc.fragments))
    return acc, folded_sum, coord, inverse, first, report


def finish_scene(scene, acc, folded, coord, inverse, first, weight, report, history_sha):
    root = DATA / 'val' / scene
    t = time.perf_counter()
    native_rep = np.empty(acc.prob.shape, dtype=np.float64)
    folded_rep = np.empty_like(native_rep)
    invalid_features = 0
    for block in slices(len(acc.count)):
        a, b, invalid = linear_pair(acc.feat[block], acc.count[block], acc.prob[block], folded[block],
                                    weight, TEMPERATURE, ALPHA)
        native_rep[block], folded_rep[block] = a, b
        invalid_features += invalid
    acc.feat = None
    report['timing']['shared_linear_readout_s'] = time.perf_counter() - t
    report['invalid_feature_representatives'] = invalid_features
    t = time.perf_counter()
    geom = Reconstruct(coord, np.load(root / 'color.npy', allow_pickle=False),
                       np.load(root / 'normal.npy', allow_pickle=False), first)
    report['timing']['geometry_and_tree_s'] = time.perf_counter() - t
    t = time.perf_counter()
    predictions = {key: np.empty(len(inverse), dtype=np.uint8) for key in LABEL_KEYS}
    comparisons = {key: Compare() for key in STAGES}
    reconstructed = 0
    for block in slices(len(inverse)):
        sub = inverse[block]
        nbr, wt = geom.neighbors(block)
        reconstructed += int(np.any(wt > 0, axis=1).sum())
        probs = ((acc.prob[sub], folded[sub]), (native_rep[sub], folded_rep[sub]),
                 (geom.mix(native_rep, sub, nbr, wt), geom.mix(folded_rep, sub, nbr, wt)))
        for key, (a, b) in zip(STAGES, probs):
            predictions[key][block], predictions['folded_' + key][block] = comparisons[key].add(a, b)
    report['timing']['inverse_reconstruction_and_numeric_checks_s'] = time.perf_counter() - t
    report['reconstruction_applied_points'] = reconstructed
    report['numeric'] = {key: cmp.result() for key, cmp in comparisons.items()}
    t = time.perf_counter()
    hist_file = HISTORY / (scene + '.npz')
    need(sha_file(hist_file) == history_sha, 'historical prediction changed during run')
    with np.load(hist_file, allow_pickle=False) as hist:
        need(set(hist.files) == {'b0', 'a050', 'a075', 'a100'}, 'unexpected history prediction schema')
        history = {key: hist[key] for key in ('b0', 'a075')}
    report['historical'] = {'archive_sha256': history_sha}
    for key, values in history.items():
        need(values.shape == (len(inverse),) and values.dtype == np.int8 and
             int(values.min()) >= 0 and int(values.max()) < CLASSES, 'invalid historical prediction arrays')
        report['historical'][key] = dict(labels_sha256=sha_array(values, 'u1'),
                                         native_mismatches=int((predictions[key] != values).sum()),
                                         folded_mismatches=int((predictions['folded_' + key] != values).sum()))
    report['timing']['history_verification_s'] = time.perf_counter() - t
    report['labels_sha256'] = {key: sha_array(a, 'u1') for key, a in predictions.items()}
    return predictions


def parity_passed(row):
    return all(row['historical'][key]['native_mismatches'] == 0 for key in ('b0', 'a075')) and all(
        row['numeric'][key]['max_abs'] <= PROBABILITY_ATOL and
        row['numeric'][key]['flip_fraction'] <= MAX_FLIP_FRACTION and
        row['numeric'][key]['flips_outside_2x_row_abs_bound'] == 0 for key in STAGES)


def read_gate(path, expected, worker_sha):
    need(re.fullmatch('[0-9a-f]{64}', expected) and sha_file(path) == expected, 'gate file SHA mismatch')
    gate = read_json(path)
    need(gate.get('phase') == 'gate' and gate.get('status') == 'passed' and gate.get('key') == KEY
         and gate.get('seed') == SEED and gate.get('worker_sha256') == worker_sha
         and gate.get('model_state_sha256') == MODEL_SHA and gate.get('history_index_sha256') == HISTORY_INDEX_SHA
         and gate.get('query_geometry_sha256') == GEOMETRY_SHA
         and gate.get('matrix_sha256') == MATRIX_SHA and gate.get('scene_order') == list(GATE_ROOMS)
         and [r['scene'] for r in gate['rooms']] == list(GATE_ROOMS)
         and all(parity_passed(r) for r in gate['rooms']), 'full stage requires this worker\'s successful three-room gate')
    return gate


def checked_stage_path(path):
    need(not path.is_symlink(), 'refuse a symlink for a staged artifact')
    absolute = path.resolve()
    need(any(p.parent == USER_ROOT and p.name.startswith('hcis_fedfold_full_')
             for p in absolute.parents), 'artifact must be inside the new guarded staging tree')
    return absolute


def execute(args):
    import resource

    started = time.perf_counter()
    worker_sha = sha_file(Path(__file__).resolve())
    if args.phase == 'full':
        gate = checked_stage_path(args.gate)
        need(gate.name == 'gate.json', 'full stage needs the three-room gate terminal receipt')
        read_gate(gate, args.gate_sha256, worker_sha)
    out = checked_stage_path(args.out)
    need(out.parent.is_dir(), 'the guarded launcher must create the parent job directory')
    out.mkdir(mode=0o700, exist_ok=False)
    (out / 'predictions').mkdir()
    (out / 'scans').mkdir()
    access = install_query_audit()
    try:
        entry, reference, history_hashes, weight = load_assets()
        fio_assets_seconds = time.perf_counter() - started
        runtime = gpu_runtime()
        t = time.perf_counter()
        with torch.autocast(device_type='cuda', enabled=False):
            fio, ex, head = setup_extractor(entry['query_scenes'])
        model_setup_seconds = time.perf_counter() - t
        scenes = list(GATE_ROOMS) if args.phase == 'gate' else list(entry['query_scenes'])
        summary = dict(schema=1, phase=args.phase, key=KEY, seed=SEED, shot=SHOT, regis=REGIS,
                       worker_sha256=worker_sha, parent_gate_sha256=args.gate_sha256,
                       model_state_sha256=MODEL_SHA, history_index_sha256=HISTORY_INDEX_SHA,
                       query_geometry_sha256=GEOMETRY_SHA, matrix_sha256=MATRIX_SHA,
                       asset_sha256={str(path): h for path, h in ASSETS.items()},
                       source_sha256=entry['source_sha256'], scene_order=scenes,
                       class_names=ex.class_names, raw_class_ids=ex.raw_class_ids,
                       label_axis='implicit original row, uint8 base-first (0..29)',
                       prediction_keys=list(LABEL_KEYS), query_gt_read=False, runtime=runtime,
                       accepted_probability_atol=PROBABILITY_ATOL, accepted_flip_fraction=MAX_FLIP_FRACTION,
                       calibration=dict(temperature=TEMPERATURE, alpha=ALPHA, beta=BETA,
                                        radius_m=RADIUS, k=3, sigma_u=SIGMA_U, sigma_c=SIGMA_C, sigma_n=SIGMA_N,
                                        cos_limit=COS_LIMIT, offset_limit_m=OFFSET_LIMIT),
                       scope='same backbone forward; shared FP32 feature sums and historical FP64 SGCA; '
                             'paired GPU peak and D2H, no standalone speedup claim', rooms=[])
        write_json(out / 'started.json', summary)
        for i, scene in enumerate(scenes):
            t = time.perf_counter()
            print(f'[{args.phase}] start {i + 1}/{len(scenes)} {scene}', flush=True)
            verify_geometry(scene, entry['query_geometry'][scene])
            geom_seconds = time.perf_counter() - t
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            acc, pf, coord, inverse, first, row = forward_scene(scene, fio, ex, head, reference[scene])
            row.update(scene=scene, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
            row['timing']['geometry_hash_s'] = geom_seconds
            predictions = finish_scene(scene, acc, pf, coord, inverse, first, weight, row, history_hashes[scene])
            del acc, pf, coord, inverse, first
            need(set(k for k in access if k.startswith(scene + '/')) ==
                 {f'{scene}/{k}.npy' for k in GEOMETRY}, 'missing geometry access audit')
            pred_path = out / 'predictions' / (scene + '.npz')
            write_at = time.perf_counter()
            with pred_path.open('xb') as stream:
                np.savez_compressed(stream, **predictions)
            row.update(prediction_file=str(pred_path.relative_to(out)), prediction_sha256=sha_file(pred_path),
                       prediction_bytes=pred_path.stat().st_size, process_peak_rss_bytes=
                       resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            row.update(parity_passed=parity_passed(row), seconds=time.perf_counter() - t)
            row['timing']['prediction_write_and_hash_s'] = time.perf_counter() - write_at
            write_json(out / 'scans' / (scene + '.json'), row)
            summary['rooms'].append(row)
            print(f'[{args.phase}] {scene}: {row["seconds"]:.1f}s parity={row["parity_passed"]}', flush=True)
            del predictions
            if args.phase == 'gate':
                need(row['parity_passed'], 'three-room gate failed: ' + scene)
        need(ex.sha256_model() == MODEL_SHA and not ex.model.training, 'frozen model changed during query')
        need(set(access) == {f'{s}/{key}.npy' for s in scenes for key in GEOMETRY}, 'unexpected geometry read inventory')
        summary.update(status='passed' if all(row['parity_passed'] for row in summary['rooms']) else 'parity_failed',
                       geometry_open_counts=dict(sorted(access.items())),
                       prediction_index_sha256=index_sha({row['scene']: row['prediction_sha256'] for row in summary['rooms']}),
                       budget=dict(wall_seconds=time.perf_counter() - started, assets_verified_s=fio_assets_seconds,
                                   model_setup_s=model_setup_seconds,
                                   paired_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in summary['rooms']),
                                   paired_peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in summary['rooms']),
                                   peak_rss_bytes=max(r['process_peak_rss_bytes'] for r in summary['rooms']),
                                   output_prediction_bytes=sum(r['prediction_bytes'] for r in summary['rooms']),
                                   raw_points=sum(r['raw_points'] for r in summary['rooms'])))
        write_json(out / 'measurements.json', summary)
        need(summary['status'] == 'passed', 'historical or folded parity failed; see measurements')
        final = out / ('gate.json' if args.phase == 'gate' else 'completed.json')
        write_json(final, summary)
        print(f'{final} sha256={sha_file(final)}', flush=True)
    except Exception as exc:
        write_json(out / 'failed.json', dict(phase=args.phase, status='failed', error=str(exc),
                                            seconds=time.perf_counter() - started))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', choices=('gate', 'full'), default='gate')
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--gate-sha256')
    args = parser.parse_args()
    if ((args.phase == 'full' and (args.gate is None or args.gate_sha256 is None)) or
            (args.phase == 'gate' and (args.gate is not None or args.gate_sha256 is not None))):
        parser.error('--gate and --gate-sha256 are required for, and only accepted by, --phase full')
    execute(args)


if __name__ == '__main__':
    main()
