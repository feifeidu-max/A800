#!/usr/bin/env python3
"""N8 shared-QKV worker. Real model execution is launcher-only on GPU7.

CPU-importable helpers and fixtures never load Pointcept, a checkpoint, or labels.
Each fragment runs the complete source model once. The adapter only replays its
captured last block and evaluates three fixed neighbourhoods; it never reruns the
extractor or backbone. All predictions are sealed before the dev-only GT reader.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import threading
import time
import traceback

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D')
EXTRACTOR = ROOT / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'
CONFIG = ROOT / 'dual_teacher_v4/work2/cfg_regis1.py'
CHECKPOINT = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
CONTROL = ROOT / 'dual_teacher_v4/work2_selective_20261106/runs/dev'
BANK = ROOT / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
BANK_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'
SOURCE_SHA = {
    'pointcept/datasets/defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py': '868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362',
    'pointcept/datasets/scannet.py': '22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934',
    'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/engines/test.py': '7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
}
ATTENTION_SOURCE = 'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py'
STRUCTURE_SOURCE = 'pointcept/models/utils/structure.py'
PTV3_SHA = '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b'
STRUCTURE_SHA = 'ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90'
SCENES = ('scene0392_00', 'scene0181_01', 'scene0276_00', 'scene0445_01',
          'scene0336_01', 'scene0656_01', 'scene0617_00')
BRANCHES = ('source', 'global_geometry', 'window_geometry', 'shuffled_geometry')
CONTROLS, MAIN = (0, 2, 3), 1
SEED, SPLIT, MAX_K = 20261106, 'train', 64
OLD_STRONG = 92.40153554657172
BUDGETS = {'smoke': 300, 'dev': 1800}
GEOMETRY = ('coord', 'color', 'normal')
ROOT_ARTIFACTS = ('runtime.json', 'input_identity.json', 'model_state.json', 'costs.json')
SCENE_ARTIFACTS = ('predictions.npz', 'fragment_parity.json', 'costs.json', 'commit.json')
PRED_FIELDS = {'branch', 'prob', 'pred', 'counts', 'coord', 'point_id', 'replay_pred'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def array_sha(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(canonical_sha([a.dtype.str, list(a.shape)]).encode('ascii'))
    h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if not replace:
        with path.open('xb') as stream:
            stream.write(data)
    else:
        tmp = path.with_name(path.name + '.tmp')
        try:
            with tmp.open('xb') as stream:
                stream.write(data)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    return sha(path)


def save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez(stream, **arrays)
    return sha(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), 'duplicate NPZ fields')
        return {k: archive[k] for k in archive.files}


def scene_seed(scene):
    return int(canonical_sha([SEED, SPLIT, scene])[:8], 16)


def shuffle_seed(scene, fragment):
    message = '20261107|N8|geometry_shuffle|%s|%d' % (scene, fragment)
    return int.from_bytes(hashlib.sha256(message.encode('utf-8')).digest()[:8], 'big')


class Deadline:
    def __init__(self, seconds, clock=time.monotonic):
        require(math.isfinite(seconds) and seconds > 0, 'invalid wall budget')
        self.clock, self.seconds = clock, float(seconds)
        self.started = self.clock()

    def elapsed(self):
        return self.clock() - self.started

    def check(self):
        if self.elapsed() >= self.seconds:
            raise TimeoutError('N8 fixed wall budget exhausted')


class TerminalState:
    """All three terminal writes and a final deadline check precede success."""
    def __init__(self, out, budget, stage):
        self.out, self.budget, self.stage = Path(out), budget, stage
        self.lock = threading.RLock()
        self.success_verified = threading.Event()
        self.failure = None
        self.summary = None
        self.state = dict(status='running', completed=False, stage=stage, phase='start',
                          index=0, total=1 if stage == 'smoke' else 7, pid=os.getpid(),
                          device='cuda:0', physical_gpu=7, cpu_threads=4,
                          decision='incomplete', method_success=False, formal_eligible=False,
                          unlock_locked_validation=False, budget_seconds=budget.seconds)

    def start(self):
        with self.lock:
            self.budget.check()
            for name in ('run.json', 'progress.json'):
                write_json(self.out / name, self.state)
            self.budget.check()

    def progress(self, phase, index=0, scene=None, **extra):
        with self.lock:
            require(self.failure is None and not self.success_verified.is_set(), 'progress after terminal')
            self.budget.check()
            self.state.update(phase=phase, index=index, scene=scene,
                              elapsed_seconds=self.budget.elapsed(), **extra)
            for name in ('run.json', 'progress.json'):
                write_json(self.out / name, self.state, replace=True)
            self.budget.check()
            print('[N8] %s %d/%d %s' % (phase, index, self.state['total'], scene or ''), flush=True)

    def publish(self, name, value, npz=False):
        with self.lock:
            require(self.failure is None and not self.success_verified.is_set(), 'publish after terminal')
            self.budget.check()
            result = save_npz(self.out / name, value) if npz else write_json(self.out / name, value)
            self.budget.check()
            return result

    def _existing(self, name):
        try:
            return read_json(self.out / name)
        except (OSError, ValueError):
            return {}

    def fail(self, status, error):
        with self.lock:
            if self.success_verified.is_set():
                return False
            if self.failure is None:
                self.failure = dict(status=status, error_type=type(error).__name__, error=str(error),
                                    failed_at_elapsed_seconds=self.budget.elapsed())
            final = dict(self.state, **self.failure)
            final.update(completed=False, decision='incomplete', success_verified=False, smoke_passed=False,
                         engineering_passed=False, performance_gates_passed=False,
                         method_success=False, formal_eligible=False, unlock_locked_validation=False,
                         elapsed_seconds=self.budget.elapsed())
            result = dict(self.summary if self.summary is not None else self._existing('summary.json'))
            if 'performance_gates' in result:
                result['diagnostic_performance_gates'] = dict(result['performance_gates'])
                result['performance_gates'] = {key: False for key in result['performance_gates']}
            result.update(final)
            errors = []
            for name, value in (('summary.json', result), ('run.json', final), ('progress.json', final)):
                try:
                    write_json(self.out / name, value, replace=True)
                except Exception as problem:
                    errors.append(name + ': ' + str(problem))
            self.state.update(final)
            if errors:
                raise OSError('terminal publication failed: ' + '; '.join(errors))
            return True

    def complete(self, summary):
        with self.lock:
            require(self.failure is None and not self.success_verified.is_set(), 'already terminal')
            self.summary = dict(summary)
            try:
                self.budget.check()
                result = dict(summary, status='completed', completed=True,
                              budget_seconds=self.budget.seconds, elapsed_seconds=self.budget.elapsed())
                self.summary = result
                final = dict(self.state, status='completed', completed=True, phase='finished',
                             index=self.state['total'], decision=result['decision'],
                             engineering_passed=True, performance_gates_passed=result['performance_gates_passed'],
                             elapsed_seconds=self.budget.elapsed())
                for name, value in (('summary.json', result), ('run.json', final), ('progress.json', final)):
                    write_json(self.out / name, value, replace=True)
                self.budget.check()
                self.success_verified.set()
                self.state.update(final)
                return result
            except Exception as error:
                self.fail('timeout' if isinstance(error, TimeoutError) else 'failed', error)
                raise

    def watchdog(self, exit_process=os._exit):
        with self.lock:
            if self.success_verified.is_set():
                return
            try:
                self.budget.check()
            except TimeoutError as error:
                try:
                    self.fail('timeout', error)
                finally:
                    if not self.success_verified.is_set():
                        exit_process(2)


class ProbabilityAccumulator:
    """Exact FrozenExtractor float32 index-sum and row-sum normalization."""
    def __init__(self, points, classes=57):
        require(points > 0, 'empty aggregation domain')
        self.prob = np.zeros((points, classes), dtype=np.float32)
        self.count = np.zeros(points, dtype=np.int32)
        self.fragments = 0

    def add(self, index, prob):
        index, prob = np.asarray(index), np.asarray(prob)
        require(index.ndim == 1 and index.dtype.kind in 'iu' and len(index) > 0,
                'fragment index must be nonempty integers')
        require(np.all((index >= 0) & (index < len(self.count))) and len(np.unique(index)) == len(index),
                'fragment index repeated/out of range')
        require(prob.dtype == np.float32 and prob.shape == (len(index), self.prob.shape[1])
                and np.isfinite(prob).all() and np.all(prob >= 0)
                and np.allclose(prob.sum(1), 1, rtol=0, atol=1e-5), 'invalid softmax probabilities')
        self.prob[index] += prob
        self.count[index] += 1
        self.fragments += 1

    def finish(self, inverse, raw_count):
        require(self.fragments > 0 and np.all(self.count > 0), 'incomplete fragment coverage')
        self.prob /= self.prob.sum(1, keepdims=True)
        if inverse is None:
            require(len(self.prob) == raw_count, 'raw count changed without inverse')
            return self.prob, self.count
        inverse = np.asarray(inverse)
        require(inverse.dtype.kind in 'iu' and inverse.shape == (raw_count,)
                and np.all((inverse >= 0) & (inverse < len(self.count))), 'invalid original inverse')
        return self.prob[inverse], self.count[inverse]


def to_numpy(value):
    return value.detach().cpu().contiguous().numpy() if hasattr(value, 'detach') else np.asarray(value)


def tensor_sha(value):
    return array_sha(to_numpy(value))


def rng_state(torch):
    ns = np.random.get_state()
    return dict(python=canonical_sha(random.getstate()),
                numpy=canonical_sha([ns[0], ns[2], ns[3], ns[4]]) + hashlib.sha256(ns[1].tobytes()).hexdigest(),
                torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                torch_cuda=hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest())


def state_snapshot(torch):
    return dict(rng=rng_state(torch), backend=dict(
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        default_dtype=str(torch.get_default_dtype()),
        matmul_precision=torch.get_float32_matmul_precision(), cpu_threads=torch.get_num_threads()))


def exact_tensor(torch, actual, expected, name):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype
            and bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
            and torch.equal(actual, expected), 'source replay exact parity failed: ' + name)


def actual_windows(order, inverse, cu_seqlens, patch_size=1024):
    order, inverse, cu = (to_numpy(v) for v in (order, inverse, cu_seqlens))
    require(order.ndim == inverse.ndim == cu.ndim == 1 and all(a.dtype.kind in 'iu' for a in (order, inverse, cu)),
            'invalid source serialization arrays')
    n = len(inverse)
    require(n > 0 and patch_size == 1024 and len(cu) >= 2 and cu[0] == 0 and cu[-1] == len(order)
            and np.all(np.diff(cu) > 0) and np.all(np.diff(cu) <= patch_size), 'invalid source window boundaries')
    require(np.all((order >= 0) & (order < n)) and np.all((inverse >= 0) & (inverse < len(order)))
            and np.array_equal(order[inverse], np.arange(n)), 'source inverse does not restore tokens')
    require(np.array_equal(cu[:-1], np.arange(len(cu) - 1) * patch_size), 'batch1 source window origins changed')
    query_window = (inverse // patch_size).astype(np.int64)
    windows = [order[int(lo):int(hi)].astype(np.int64, copy=True) for lo, hi in zip(cu[:-1], cu[1:])]
    for w, keys in enumerate(windows):
        rows = np.flatnonzero(query_window == w)
        require(len(keys) > 0 and np.all(np.isin(rows, keys)), 'query missing from its actual padded window')
    return windows, query_window


def shuffled_coords(coords, seed):
    """Independent local PCG64 cycle for structural/tie checks; no global RNG."""
    xyz = np.asarray(coords, dtype=np.float64)
    permutation = np.arange(len(xyz), dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    for i in range(len(xyz) - 1, 0, -1):
        j = int(rng.integers(0, i))
        permutation[i], permutation[j] = permutation[j], permutation[i]
    return xyz[permutation]


def check_neighbors(neighbors, coords, windows, query_window, k, scope):
    """Independent structural checks, including membership of borrowed tail keys."""
    a, xyz = np.asarray(neighbors), np.asarray(coords, dtype=np.float64)
    n = len(xyz)
    require(a.dtype == np.int32 and a.shape == (n, k) and 1 <= k <= MAX_K
            and np.all((a >= 0) & (a < n)), 'neighbor schema/degree')
    require(np.array_equal(a[:, 0], np.arange(n)), 'neighbor self must be first')
    crosses, cross_queries = 0, 0
    for start in range(0, n, 512):
        ids = a[start:start + 512]
        sorted_ids = np.sort(ids, axis=1)
        require(k == 1 or not np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]), 'duplicate neighbor')
        rest = ids[:, 1:]
        if k > 2:
            d2 = np.sum((xyz[rest] - xyz[start:start + len(ids), None, :]) ** 2, axis=2)
            ordered = (d2[:, 1:] > d2[:, :-1]) | ((d2[:, 1:] == d2[:, :-1]) & (rest[:, 1:] > rest[:, :-1]))
            require(bool(ordered.all()), 'neighbor distance/id tie order')
        row_windows = query_window[start:start + len(ids)]
        for window in np.unique(row_windows):
            selected = ids[row_windows == window]
            keys = np.unique(windows[int(window)])
            positions = np.searchsorted(keys, selected)
            inside = (positions < len(keys)) & (keys[np.minimum(positions, len(keys) - 1)] == selected)
            if scope == 'window':
                require(bool(inside.all()), 'window branch used a key outside the actual padded query window')
            crosses += int((~inside).sum())
            cross_queries += int(np.any(~inside, axis=1).sum())
    return dict(neighbors_sha256=array_sha(a), k=int(k), queries=n,
                actual_cross_window_keys=crosses, queries_with_cross_window_keys=cross_queries,
                self_first=True, unique_neighbors=True, distance_tie_order=True)


def fragment_recipe(extractor, feature_io, scene, collate_fn):
    """Called inside the original scene RNG context, exactly like extract_scene."""
    dataset = extractor._dataset(SPLIT)
    prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
    raw_coord = np.asarray(dataset.raw_coord)
    segment = np.asarray(prepared.pop('segment'))
    require(segment.ndim == 1 and len(segment) > 0 and np.all(segment == -1), 'non-placeholder transform labels')
    if 'origin_segment' in prepared:
        require(np.all(np.asarray(prepared['origin_segment']) == -1), 'non-placeholder original labels')
    inverse = prepared.get('inverse')
    if inverse is not None:
        inverse = to_numpy(inverse)
    fragments = prepared.pop('fragment_list')
    require(len(fragments) > 0 and raw_coord.dtype == np.float32 and raw_coord.ndim == 2
            and raw_coord.shape[1] == 3 and np.isfinite(raw_coord).all(), 'invalid prepared scene')
    # No real labels are forwarded. Collation occurs lazily in the original order.
    def batches():
        for fragment in fragments:
            yield feature_io.query_model_input(collate_fn([fragment]))
    return raw_coord, len(segment), inverse, len(fragments), batches()


def timed(torch, callback):
    torch.cuda.synchronize(0)
    started = time.perf_counter()
    result = callback()
    torch.cuda.synchronize(0)
    return result, time.perf_counter() - started


def adapter_cost(adapter, wall):
    cost = dict(getattr(adapter, 'last_cost', {}))
    required = ('attention_s', 'tail_s', 'head_s', 'transfer_s', 'total_s')
    require(all(k in cost and math.isfinite(float(cost[k])) and float(cost[k]) >= 0 for k in required),
            'adapter must expose complete finite last_cost')
    cost = {k: float(cost[k]) for k in required}
    cost['external_wall_s'] = float(wall)
    return cost


def add_cost_total(cost):
    source = (cost['preprocess_s'] + cost['input_transfer_s'] + cost['source_full_s']
              + cost['source_output_s'] + cost['aggregation_s']['source'])
    extra = (cost['shared_neighborhood_setup_s'] + cost['branches']['global_geometry']['build_s']
             + cost['branches']['global_geometry']['external_wall_s']
             + cost['branches']['global_geometry']['output_s'] + cost['aggregation_s']['global_geometry'])
    reference_lower = (cost['preprocess_s'] + cost['input_transfer_s'] + cost['source_prefix_s']
                       + cost['source_output_s'] + cost['aggregation_s']['source'])
    require(reference_lower > 0 and math.isfinite(source + extra + reference_lower)
            and reference_lower <= source + 1e-6, 'invalid measured source/prefix/main cost')
    cost.update(source_deployment_s=source, source_full_with_capture_recipe_s=source,
                reference_lower_s=reference_lower, main_conservative_upper_bound_s=source + extra,
                diagnostic_source_with_capture_ratio=(source + extra) / source,
                conservative_lower_reference_ratio=(source + extra) / reference_lower,
                main_cost_ratio=(source + extra) / reference_lower, source_prefix_subtraction_s=0.0,
                baseline_full_without_capture_measured=False)
    return cost


def scene_forward(extractor, feature_io, torch, adapter, neighbors_module, scene, terminal):
    from pointcept.datasets.utils import collate_fn
    started = time.perf_counter()
    initial = state_snapshot(torch)
    cost = dict(scene=scene, preprocess_s=0.0, input_transfer_s=0.0, source_full_s=0.0, source_prefix_s=0.0,
                source_output_s=0.0, shared_neighborhood_setup_s=0.0, replay_debug_s=0.0,
                replay_output_s=0.0, aggregation_s={name: 0.0 for name in BRANCHES + ('source_replay',)},
                branches={name: {key: 0.0 for key in ('build_s', 'attention_s', 'tail_s', 'head_s',
                          'transfer_s', 'total_s', 'external_wall_s', 'output_s')} for name in BRANCHES[1:]})
    parity_rows = []
    with extractor._rng(scene_seed(scene)):
        t0 = time.perf_counter()
        coord, points, inverse, fragment_count, batches = fragment_recipe(extractor, feature_io, scene, collate_fn)
        cost['preprocess_s'] = time.perf_counter() - t0
        accumulators = {}
        for name in BRANCHES + ('source_replay',):
            t0 = time.perf_counter()
            accumulators[name] = ProbabilityAccumulator(points)
            cost['aggregation_s'][name] += time.perf_counter() - t0
        with torch.no_grad():
            for fragment_index in range(fragment_count):
                terminal.budget.check()
                terminal.progress('source_and_shared_QKV', SCENES.index(scene), scene,
                                  fragment_index=fragment_index, fragment_total=fragment_count)
                t0 = time.perf_counter()
                batch = next(batches)
                index = to_numpy(batch['index']).copy()
                batch = {key: value.to(extractor.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                         for key, value in batch.items()}
                torch.cuda.synchronize(0)
                cost['input_transfer_s'] += time.perf_counter() - t0
                def source_pass():
                    with adapter.capture() as capture:
                        official = extractor.model(batch)
                    return official, capture
                (official, capture), source_s = timed(torch, source_pass)
                logits = official['seg_logits']
                require(logits.shape == (len(index), 57), 'source full fragment logits shape')
                exact_tensor(torch, logits, capture.logits, 'capture/logits')
                require(capture.qkv.shape == (len(index), 768) and capture.feat.shape == (len(index), 256)
                        and capture.coord.shape == (len(index), 3)
                        and to_numpy(capture.offset).tolist() == [len(index)], 'last-layer token/batch layout')
                require(capture.calls.get('qkv') == 1, 'source must invoke last QKV exactly once')
                prefix_s = float(capture.prefix_s)  # Required contract; no source-full fallback.
                require(math.isfinite(prefix_s) and 0 < prefix_s <= source_s, 'missing/invalid prefix lower-reference timing')
                cost['source_prefix_s'] += prefix_s
                after_source = state_snapshot(torch)
                (replayed_feat, replayed_logits, replayed_attention), replay_s = timed(torch, lambda: adapter.replay(capture))
                replay_cost = adapter_cost(adapter, replay_s)
                exact_tensor(torch, replayed_attention, capture.attention, 'attention')
                exact_tensor(torch, replayed_feat, capture.feat, 'feat')
                exact_tensor(torch, replayed_logits, logits, 'logits')
                require(state_snapshot(torch) == after_source, 'source replay consumed RNG/changed backend')
                cost['source_full_s'] += source_s
                cost['replay_debug_s'] += replay_s
                prob_source, output_s = timed(torch, lambda: torch.softmax(logits, dim=-1).float().cpu().numpy())
                cost['source_output_s'] += output_s
                prob_replay, output_s = timed(torch, lambda: torch.softmax(replayed_logits, dim=-1).float().cpu().numpy())
                cost['replay_output_s'] += output_s
                require(np.array_equal(prob_source, prob_replay), 'fragment source/replay softmax mismatch')
                fragment_prob = {'source': prob_source, 'source_replay': prob_replay}
                t0 = time.perf_counter()
                coords = to_numpy(capture.coord).copy()
                windows, query_window = actual_windows(capture.order, capture.inverse, capture.cu_seqlens, capture.patch_size)
                k = neighbors_module.common_k(windows, query_window, max_k=MAX_K)
                expected_k = min(MAX_K, min(len(np.unique(v)) for v in windows))
                require(type(k) is int and k == expected_k, 'three branches must use the common actual-window degree')
                setup_s = time.perf_counter() - t0
                cost['shared_neighborhood_setup_s'] += setup_s
                row = dict(fragment_index=fragment_index, tokens=len(index), source_full_s=source_s,
                           source_prefix_s=prefix_s, capture_cost=dict(capture.capture_cost),
                           replay_debug_s=replay_s, replay_cost=replay_cost, exact_attention=True, exact_feat=True,
                           exact_logits=True, exact_softmax=True, parity_atol=0, parity_rtol=0,
                           qkv_calls=1, calls=dict(capture.calls), k=k, source_windows=len(windows),
                           shared_neighborhood_setup_s=setup_s, source_index_sha256=array_sha(index),
                           source_qkv_sha256=tensor_sha(capture.qkv),
                           source_attention_sha256=tensor_sha(capture.attention), replay_attention_sha256=tensor_sha(replayed_attention),
                           source_feat_sha256=tensor_sha(capture.feat), replay_feat_sha256=tensor_sha(replayed_feat),
                           source_logits_sha256=tensor_sha(logits), replay_logits_sha256=tensor_sha(replayed_logits),
                           actual_order_sha256=tensor_sha(capture.order), source_inverse_sha256=tensor_sha(capture.inverse),
                           cu_seqlens=to_numpy(capture.cu_seqlens).tolist(), neighbors={})
                for branch in BRANCHES[1:]:
                    terminal.budget.check()
                    t0 = time.perf_counter()
                    seed = shuffle_seed(scene, fragment_index) if branch == 'shuffled_geometry' else None
                    scope = 'window' if branch == 'window_geometry' else 'global'
                    neighbors, diagnostics = neighbors_module.build_neighbors(coords, windows, query_window,
                                                                                scope=scope, seed=seed, k=k)
                    # Shuffled coordinates have their own tie-order check in the
                    # neighbour module. Structural membership still uses actual windows.
                    if seed is None:
                        checked = check_neighbors(neighbors, coords, windows, query_window, k, scope)
                    else:
                        checked = check_neighbors(neighbors, shuffled_coords(coords, seed), windows, query_window, k, scope='shuffled')
                    build_s = time.perf_counter() - t0
                    branch_logits, branch_s = timed(torch, lambda: adapter.branch(capture, neighbors))
                    measured = adapter_cost(adapter, branch_s)
                    require(branch_logits.shape == logits.shape and branch_logits.dtype == logits.dtype
                            and bool(torch.isfinite(branch_logits).all()), 'branch full logits layout/finite')
                    probability, output_s = timed(torch, lambda: torch.softmax(branch_logits, dim=-1).float().cpu().numpy())
                    fragment_prob[branch] = probability
                    values = dict(measured, build_s=build_s, output_s=output_s)
                    for key, value in values.items():
                        cost['branches'][branch][key] += value
                    row['neighbors'][branch] = dict(checked, diagnostics=diagnostics, shuffle_seed=seed, cost=values)
                    require(state_snapshot(torch) == after_source, 'neighborhood/branch consumed source RNG or changed backend')
                    del neighbors, branch_logits, probability
                for branch, accumulator in accumulators.items():
                    t0 = time.perf_counter()
                    accumulator.add(index, fragment_prob[branch])
                    cost['aggregation_s'][branch] += time.perf_counter() - t0
                parity_rows.append(row)
                del official, capture, logits, replayed_feat, replayed_logits, replayed_attention, fragment_prob, prob_source, prob_replay, batch
                if extractor.cfg.get('empty_cache', False) and extractor.device.startswith('cuda'):
                    torch.cuda.empty_cache()
        probabilities, counts, replay_pred = [], None, None
        for branch, accumulator in accumulators.items():
            t0 = time.perf_counter()
            probability, visits = accumulator.finish(inverse, len(coord))
            if counts is None:
                counts = visits.copy()
            require(np.array_equal(counts, visits), 'branch aggregation coverage differs')
            pred = probability.argmax(1).astype(np.int64)
            if branch == 'source_replay':
                replay_pred = pred
                require(np.array_equal(pred, probabilities[0].argmax(1)), 'source replay original-point argmax mismatch')
                require(np.array_equal(probability, probabilities[0]), 'source replay original-point probabilities mismatch')
            else:
                probabilities.append(probability)
            cost['aggregation_s'][branch] += time.perf_counter() - t0
    require(state_snapshot(torch) == initial, 'scene recipe failed to restore external RNG/backend')
    source = np.stack(probabilities)
    pred = source.argmax(2).astype(np.int64)
    add_cost_total(cost)
    cost['diagnostic_all_branch_scene_wall_s'] = time.perf_counter() - started
    cost['fragments'] = fragment_count
    result = dict(branch=np.asarray(BRANCHES), prob=source, pred=pred, counts=counts,
                  coord=coord.copy(), point_id=np.arange(len(coord), dtype=np.int64), replay_pred=replay_pred)
    checks = dict(scene=scene, split=SPLIT, scene_seed=scene_seed(scene), full_fragments=fragment_count,
                  all_fragment_exact=True, original_argmax_exact=bool(np.array_equal(pred[0], replay_pred)),
                  min_visits=int(counts.min()), max_visits=int(counts.max()), raw_points=len(coord),
                  original_mapping='identity' if inverse is None else 'inverse',
                  actual_cross_window_keys=sum(row['neighbors']['global_geometry']['actual_cross_window_keys'] for row in parity_rows),
                  main_vs_window_changed_points=int(np.count_nonzero(pred[1] != pred[2])),
                  labels_read=False, extra_full_model_forwards=0, same_prefix_QKV=True,
                  RNG_backend_before=initial, RNG_backend_after=state_snapshot(torch))
    return result, dict(scene=scene, fragments=parity_rows, checks=checks), cost


def expected_artifacts(scenes):
    return set(ROOT_ARTIFACTS) | {'scenes/%s/%s' % (scene, name) for scene in scenes for name in SCENE_ARTIFACTS}


def safe_child(root, relative):
    part = PurePosixPath(relative)
    require(isinstance(relative, str) and '\\' not in relative and not part.is_absolute()
            and all(p not in ('.', '..') and ':' not in p for p in part.parts), 'unsafe seal path')
    child = (Path(root) / relative).resolve()
    require(Path(root).resolve() in child.parents, 'seal path escapes output')
    return child


def verify_prediction_seal(out, scenes, check=lambda: None):
    seal = read_json(Path(out) / 'prediction_seal.json')
    require(seal['status'] == 'sealed' and seal['predictions_before_GT'] is True
            and seal['labels_read'] is False and tuple(seal['scenes']) == tuple(scenes)
            and tuple(seal['branches']) == BRANCHES and set(seal['files']) == expected_artifacts(scenes),
            'incomplete/non-exact prediction seal; GT remains forbidden')
    for relative, digest in seal['files'].items():
        check()
        require(sha(safe_child(out, relative)) == digest, 'sealed prediction artifact changed: ' + relative)
    require({p.relative_to(out).as_posix() for p in (Path(out) / 'scenes').rglob('*') if p.is_file()}
            == {p for p in expected_artifacts(scenes) if p.startswith('scenes/')}, 'unsealed scene files')
    return seal


def validate_saved(saved):
    require(set(saved) == PRED_FIELDS and tuple(saved['branch'].tolist()) == BRANCHES, 'saved prediction schema')
    ids, p, pred, coord, counts = (saved[k] for k in ('point_id', 'prob', 'pred', 'coord', 'counts'))
    n = len(ids)
    require(n > 0 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n))
            and coord.dtype == np.float32 and coord.shape == (n, 3) and np.isfinite(coord).all(), 'saved original-point identity')
    require(p.dtype == np.float32 and p.shape == (4, n, 57) and np.isfinite(p).all()
            and np.all(p >= 0) and np.allclose(p.sum(2), 1, rtol=0, atol=1e-5), 'saved complete probabilities')
    require(pred.dtype == np.int64 and pred.shape == (4, n) and np.array_equal(pred, p.argmax(2))
            and counts.dtype == np.int32 and counts.shape == (n,) and np.all(counts > 0), 'saved pred/coverage mismatch')
    require(saved['replay_pred'].dtype == np.int64 and np.array_equal(saved['replay_pred'], pred[0]), 'saved replay argmax mismatch')


def confusion_and_changes(target, predictions):
    y, pred = np.asarray(target), np.asarray(predictions)
    require(y.ndim == 1 and y.dtype.kind in 'iu' and np.all((y >= -1) & (y < 12)), 'only legal train base labels may be evaluated')
    require(pred.dtype.kind in 'iu' and pred.shape == (4, len(y)) and np.all((pred >= 0) & (pred < 57)), 'four full 57-way predictions required')
    mask = y >= 0
    target, predictions = y[mask].astype(np.int64), pred[:, mask]
    cm = np.asarray([np.bincount(target * 57 + row, minlength=57 * 57).reshape(57, 57) for row in predictions], dtype=np.int64)
    pair = np.zeros((4, 4, 3, 12), dtype=np.int64)
    for ref in range(4):
        for branch in range(4):
            a, b = predictions[ref], predictions[branch]
            for channel, selected in enumerate(((a != target) & (b == target), (a == target) & (b != target),
                                                (a != target) & (b != target) & (a != b))):
                pair[ref, branch, channel] = np.bincount(target[selected], minlength=12)
    return cm, pair


def metrics(cm):
    hit = np.diag(cm)[:12]
    target, pred = cm.sum(1), cm.sum(0)
    union = target[:12] + pred[:12] - hit
    iou = np.divide(100.0 * hit, union, out=np.zeros(12), where=union > 0)
    return dict(macro_iou=float(iou.mean()), class_iou=iou.tolist(), classes_present=bool(np.all(target[:12] > 0)),
                target_counts=target[:12].tolist(), prediction_counts=pred.tolist())


def summarize(cms, pairs, records, costs, scenes):
    stats = [metrics(cm) for cm in cms.sum(0)]
    best = min(CONTROLS, key=lambda i: (-stats[i]['macro_iou'], CONTROLS.index(i)))
    def comparison(ref):
        current = pairs[:, ref, MAIN]
        correct, damaged = current[:, 0].sum(1), current[:, 1].sum(1)
        return dict(control=BRANCHES[ref], corrected=int(correct.sum()), damaged=int(damaged.sum()),
                    net_corrected=int((correct - damaged).sum()), positive_net_scenes=int(np.count_nonzero(correct > damaged)),
                    per_scene={s: dict(corrected=int(correct[j]), damaged=int(damaged[j]), net_corrected=int(correct[j] - damaged[j]))
                               for j, s in enumerate(scenes)})
    strongest, source = comparison(best), comparison(0)
    gain = stats[MAIN]['macro_iou'] - stats[best]['macro_iou']
    gates = dict(base_classes_present=stats[0]['classes_present'], macro_gain_at_least_010pp=gain >= 0.10,
                 not_below_historical_strong_simple=stats[MAIN]['macro_iou'] >= OLD_STRONG,
                 net_positive_vs_source=source['net_corrected'] > 0,
                 net_positive_vs_same_strongest_control=strongest['net_corrected'] > 0,
                 at_least_five_positive_scenes=strongest['positive_net_scenes'] >= 5,
                 actual_cross_window_key=any(records[s]['actual_cross_window_keys'] > 0 for s in scenes),
                 main_differs_from_window=any(records[s]['main_vs_window_changed_points'] > 0 for s in scenes),
                 every_scene_conservative_cost_at_most_2=all(costs[s]['main_cost_ratio'] <= 2.0 for s in scenes),
                 all_fragment_engineering=all(records[s]['all_fragment_exact'] and records[s]['original_argmax_exact']
                                             and records[s]['min_visits'] > 0 for s in scenes))
    return dict(decision='continue_conditional' if all(gates.values()) else 'stop',
                performance_gates=gates, performance_gates_passed=all(gates.values()),
                results=[dict(branch=name, **stats[i], cm=cms[:, i].sum(0).tolist(),
                         per_scene={s: metrics(cms[j, i]) for j, s in enumerate(scenes)}) for i, name in enumerate(BRANCHES)],
                best_control=BRANCHES[best], best_control_index=best, macro_gain_pp=gain,
                main_vs_source=source, main_vs_best_control=strongest, historical_strong_simple=OLD_STRONG,
                historical_threshold_is_matched_control=False, method_success=False, formal_eligible=False,
                unlock_locked_validation=False)


def evaluate_sealed(out, extractor, dev, records, costs, terminal):
    # Single GT entry point. Every scene/file hash must pass before even hashing a label file.
    seal = verify_prediction_seal(out, SCENES, terminal.budget.check)
    seal_digest = sha(Path(out) / 'prediction_seal.json')
    cms, pairs, labels = [], [], {}
    eval_labels, eval_ids, eval_scenes, eval_pred = [], [], [], []
    for index, scene in enumerate(SCENES):
        terminal.progress('evaluate_sealed_base_train_labels', index, scene)
        saved = load_npz(Path(out) / 'scenes' / scene / 'predictions.npz')
        validate_saved(saved)
        label_path = extractor._scene_path(scene, SPLIT) / 'segment200.npy'
        before = sha(label_path)
        target = extractor.load_base_labels(scene, split=SPLIT)  # All novel/ignore stay -1.
        require(sha(label_path) == before, 'base label file changed during evaluation')
        labels[str(label_path)] = before
        require(target.shape == saved['point_id'].shape, 'base labels/raw points mismatch')
        cm, pair = confusion_and_changes(target, saved['pred'])
        require(cm[0].sum(1)[:12].tolist() == dev['identity']['scenes'][index]['base_counts'], 'fixed development base counts changed')
        cms.append(cm)
        pairs.append(pair)
        eval_labels.append(target.astype(np.int32, copy=True))
        eval_ids.append(saved['point_id'].copy())
        eval_scenes.append(np.full(len(target), scene))
        eval_pred.append(saved['pred'].copy())
    require(sha(Path(out) / 'prediction_seal.json') == seal_digest, 'prediction seal changed during scoring')
    verify_prediction_seal(out, SCENES, terminal.budget.check)
    cms, pairs = np.asarray(cms), np.asarray(pairs)
    result = summarize(cms, pairs, records, costs, SCENES)
    result.update(prediction_seal_sha256=seal_digest, labels_read=True, evaluation_label_sha256=labels,
                  scoring_scope='12 base class macro IoU on authorized train base points; novel and other labels ignored; all 57 predictions compete')
    arrays = dict(cm=cms, pair_changes=pairs, scene=np.asarray(SCENES), branch=np.asarray(BRANCHES),
                  label=np.concatenate(eval_labels), point_id=np.concatenate(eval_ids),
                  point_scene=np.concatenate(eval_scenes), pred=np.concatenate(eval_pred, axis=1))
    return result, arrays


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def execute(args, out, terminal):
    stage_scenes = SCENES[:1] if args.stage == 'smoke' else SCENES
    root, feature_path, config, checkpoint, control, bank, adapter_path, neighbor_path = (
        Path(v).resolve() for v in (args.root, args.feature_io, args.config, args.checkpoint,
                                   args.control_dir, args.bank_dir, args.adapter_path, args.neighbors_path))
    inputs, artifacts, io_seconds = {}, {}, [0.0]
    def bind(path, expected=None):
        terminal.budget.check()
        path = Path(path).resolve()
        value = sha(path)
        require(expected is None or value == expected, 'fixed input SHA mismatch: ' + str(path))
        require(str(path) not in inputs or inputs[str(path)] == value, 'input changed: ' + str(path))
        inputs[str(path)] = value
        terminal.budget.check()
        return value
    def put(name, value, npz=False):
        started = time.perf_counter()
        artifacts[name] = terminal.publish(name, value, npz=npz)
        io_seconds[0] += time.perf_counter() - started
        return artifacts[name]
    terminal.progress('verify_frozen_source_and_geometry')
    for name, expected in (('N8_ADAPTER_SHA256', adapter_path), ('N8_NEIGHBORS_SHA256', neighbor_path)):
        digest = os.environ.get(name, '')
        require(re.fullmatch('[0-9a-f]{64}', digest) is not None, name + ' must freeze helper bytes before loading')
        bind(expected, digest)
    bind(feature_path, EXTRACTOR_SHA)
    bind(config, CONFIG_SHA)
    bind(checkpoint, CHECKPOINT_SHA)
    bind(bank / 'manifest.json', BANK_SHA)
    bind(control / 'run.json', DEV_SHA)
    for name, digest in dict(SOURCE_SHA, **{ATTENTION_SOURCE: PTV3_SHA, STRUCTURE_SOURCE: STRUCTURE_SHA}).items():
        bind(root / name, digest)
    code_sha = {name: bind(Path(__file__).with_name(name)) for name in ('run_probe.py', 'test_run_probe.py')}
    manifest, dev = read_json(bank / 'manifest.json'), read_json(control / 'run.json')
    require(manifest['status'] == dev['status'] == 'completed' and manifest['source_sha256'] == SOURCE_SHA,
            'frozen bank/source metadata mismatch')
    require(dev['identity']['partition'] == 'development' and dev['identity']['split'] == SPLIT
            and dev['identity']['seed'] == SEED and tuple(row['scene'] for row in dev['identity']['scenes']) == SCENES
            and dev['identity']['bank_manifest_sha256'] == BANK_SHA, 'fixed seven train development scans required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '7'
            and all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'launcher must select only GPU7 and CPU4')
    require(not any(name == 'pointcept' or name.startswith('pointcept.') or name == 'pcseg'
                    or name.startswith('pcseg.') or name == 'softgroup_ops' for name in sys.modules),
            'fresh source-only worker required')
    initialization_started = time.perf_counter()
    feature_io = import_file(feature_path, '_n8_frozen_feature_io')
    extractor = feature_io.FrozenExtractor(config, checkpoint, device='cuda:0', seed=SEED)
    require(extractor.root == root and extractor.config_sha256 == CONFIG_SHA and extractor.checkpoint_sha256 == CHECKPOINT_SHA
            and extractor.support_manifest['sha256'] == REGISTRATION_SHA and extractor.source_sha256 == SOURCE_SHA
            and extractor.num_classes == 57 and extractor.num_base == 12 and extractor.shot == 5 and extractor.regis == 1
            and extractor.class_names == manifest['class_names'], 'source extractor identity mismatch')
    bind(extractor.support_manifest['path'], REGISTRATION_SHA)
    geometry_inputs = {}
    for scene in stage_scenes:
        geometry_inputs[scene] = {}
        for key in GEOMETRY:
            path = (extractor.data_root / SPLIT / scene / (key + '.npy')).resolve()
            expected = dev['identity']['query_input_sha256'].get(str(path))
            require(expected is not None, 'scene geometry not bound by fixed development identity')
            geometry_inputs[scene][key] = bind(path, expected)
    import torch
    torch.set_num_threads(4)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'exactly one visible CUDA GPU required')
    torch.cuda.set_device(0)
    before = state_snapshot(torch)
    require(extractor.sha256_model() == MODEL_SHA and state_snapshot(torch) == before, 'model load changed model/RNG/backend identity')
    require(not extractor.model.training and not any(p.requires_grad for p in extractor.model.parameters()), 'source must be frozen/eval')
    adapter_module = import_file(adapter_path, '_n8_last_attention_adapter')
    neighbors_module = import_file(neighbor_path, '_n8_fixed_neighbors')
    adapter = adapter_module.LastBlockAdapter(extractor.model)
    import scipy
    require(scipy.__version__ == '1.10.1', 'fixed SciPy 1.10.1 required')
    require(state_snapshot(torch) == before, 'helper loading consumed external RNG/backend')
    loaded_paths = {}
    for name, module in list(sys.modules.items()):
        if name == 'pointcept' or name.startswith('pointcept.'):
            path = Path(module.__file__).resolve()
            require(root in path.parents, 'Pointcept import escaped the frozen checkout')
            loaded_paths[name] = str(path)
    put('runtime.json', dict(python=sys.version, executable=sys.executable, torch=torch.__version__, numpy=np.__version__,
                            scipy=scipy.__version__, cuda=torch.version.cuda, physical_gpu=7, device='cuda:0', cpu_threads=4,
                            pointcept_modules=loaded_paths, native_model_loaded=False,
                            initialization_s=time.perf_counter() - initialization_started))
    records, scene_costs = {}, {}
    torch.cuda.reset_peak_memory_stats(0)
    for index, scene in enumerate(stage_scenes):
        terminal.progress('begin_complete_scene', index, scene)
        arrays, parity, cost = scene_forward(extractor, feature_io, torch, adapter, neighbors_module, scene, terminal)
        validate_saved(arrays)
        require(extractor.sha256_model() == MODEL_SHA and state_snapshot(torch) == before, 'source state changed after scene')
        for key in GEOMETRY:
            path = extractor.data_root / SPLIT / scene / (key + '.npy')
            bind(path, geometry_inputs[scene][key])
        relative = 'scenes/' + scene + '/'
        pred_sha = put(relative + 'predictions.npz', arrays, npz=True)
        parity_sha = put(relative + 'fragment_parity.json', parity)
        cost_sha = put(relative + 'costs.json', cost)
        checks = parity['checks']
        put(relative + 'commit.json', dict(status='committed', scene=scene, split=SPLIT,
            predictions_sha256=pred_sha, fragment_parity_sha256=parity_sha, costs_sha256=cost_sha,
            geometry_sha256=geometry_inputs[scene], model_state_sha256=MODEL_SHA,
            branches=list(BRANCHES), checks=checks, labels_read=False))
        records[scene], scene_costs[scene] = checks, cost
        del arrays, parity
        terminal.progress('scene_predictions_committed', index + 1, scene)
    require(state_snapshot(torch) == before and extractor.sha256_model() == MODEL_SHA, 'final source state changed')
    for path, digest in list(inputs.items()):
        bind(path, digest)
    put('model_state.json', dict(before=MODEL_SHA, after=MODEL_SHA, parameters_and_buffers_unchanged=True,
                                RNG_backend_before=before, RNG_backend_after=state_snapshot(torch),
                                source_sha256_before=inputs, source_sha256_after=dict(inputs), all_inputs_unchanged=True))
    put('input_identity.json', dict(input_sha256=inputs, source_code_sha256=code_sha, source_model_sha256=MODEL_SHA,
        stage=args.stage, scenes=list(stage_scenes), branches=list(BRANCHES), split=SPLIT, seed=SEED,
        scene_seed_rule='stable_seed(20261106,train,scene)', geometry_sha256=geometry_inputs,
        adapter_sha256=inputs[str(adapter_path)], neighbors_sha256=inputs[str(neighbor_path)],
        only_last_attention_changed=True, same_prefix_and_QKV=True, source_forward_per_fragment=1,
        source_replay_atol=0, source_replay_rtol=0, labels_read=False, query_GT_read=False,
        support_labels_used=False, frozen_parameters_and_buffers=True,
        exposure='Fixed seven train scans have prior development/source training exposure; not blind or encoder-unseen.'))
    pooled_source = sum(c['source_full_with_capture_recipe_s'] for c in scene_costs.values())
    pooled_reference = sum(c['reference_lower_s'] for c in scene_costs.values())
    pooled_main = sum(c['main_conservative_upper_bound_s'] for c in scene_costs.values())
    costs = dict(scene_costs=scene_costs, pooled_source_full_with_capture_recipe_s=pooled_source,
                 pooled_reference_lower_s=pooled_reference, pooled_main_conservative_upper_bound_s=pooled_main,
                 pooled_diagnostic_source_with_capture_ratio=pooled_main / pooled_source,
                 pooled_conservative_lower_reference_ratio=pooled_main / pooled_reference,
                 io_elapsed_before_cost_receipt_s=io_seconds[0], initialization_s=read_json(out / 'runtime.json')['initialization_s'],
                 research_elapsed_before_seal_s=terminal.budget.elapsed(),
                 peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)), peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)),
                 definition='Gate uses (source full with capture recipe + global geometry extra) / lower reference (prepare+collate/H2D+pre-capture-clone source prefix+source softmax/D2H+source aggregation). Complete baseline without capture was not benchmarked. Diagnostic capture ratio is not the cost gate. Main extra includes shared window/K metadata, geometry build, adapter transfer/attention/tail/head, outputs and aggregation.',
                 diagnostic_all_branches_are_deployment=False, source_replay_is_debug_only=True)
    put('costs.json', costs)
    require(set(artifacts) == expected_artifacts(stage_scenes), 'exact pre-evaluation artifact set required')
    seal = dict(schema_version=1, status='sealed', stage=args.stage, scenes=list(stage_scenes), branches=list(BRANCHES),
                files=artifacts, input_sha256=inputs, predictions_before_GT=True, labels_read=False,
                all_fragment_exact=True, point_identity_complete=True, model_state_sha256=MODEL_SHA)
    terminal.publish('prediction_seal.json', seal)
    verify_prediction_seal(out, stage_scenes, terminal.budget.check)
    engineering = dict(all_fragment_exact=all(r['all_fragment_exact'] for r in records.values()),
                       original_point_argmax_exact=all(r['original_argmax_exact'] for r in records.values()),
                       full_fragment_coverage=all(r['min_visits'] >= 1 for r in records.values()),
                       real_cross_window_key=any(r['actual_cross_window_keys'] > 0 for r in records.values()),
                       same_prefix_QKV=True, source_state_unchanged=True, all_inputs_unchanged=True,
                       all_predictions_sealed=True)
    require(all(engineering.values()), 'N8 engineering gate failed before any GT read')
    if args.stage == 'dev':
        result, evaluation = evaluate_sealed(out, extractor, dev, records, scene_costs, terminal)
        terminal.publish('evaluation.npz', evaluation, npz=True)
        terminal.publish('base_evaluation.json', result)
    else:
        result = dict(decision='smoke_passed', smoke_passed=True, performance_gates={}, performance_gates_passed=False,
                      labels_read=False, method_success=False, formal_eligible=False, unlock_locked_validation=False)
    result.update(stage=args.stage, engineering_passed=True, engineering_gates=engineering,
                  prediction_seal_sha256=sha(out / 'prediction_seal.json'), scenes=list(stage_scenes),
                  branches=list(BRANCHES), scene_checks=records, scene_costs=scene_costs, costs=costs,
                  model_sha256_before=MODEL_SHA, model_sha256_after=MODEL_SHA,
                  exact_replay_atol=0, exact_replay_rtol=0, extra_full_model_forwards=0,
                  prediction_artifacts=len(artifacts), source_forward_per_fragment=1,
                  independent_audit_passed=False, formal_eligible=False, unlock_locked_validation=False)
    return result


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'dev'), required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--adapter-path', required=True)
    parser.add_argument('--neighbors-path', required=True)
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--feature-io', default=str(EXTRACTOR))
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--checkpoint', default=str(CHECKPOINT))
    parser.add_argument('--control-dir', default=str(CONTROL))
    parser.add_argument('--bank-dir', default=str(BANK))
    parser.add_argument('--wall-seconds', type=float, default=None)
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    seconds = BUDGETS[args.stage]
    require(args.wall_seconds is None or args.wall_seconds == seconds, 'stage budget is fixed; cannot extend or change it')
    out = Path(args.out_dir).resolve()
    for source in (args.feature_io, args.config, args.checkpoint, args.adapter_path, args.neighbors_path):
        directory = Path(source).resolve().parent
        require(out != directory and directory not in out.parents and out not in directory.parents, 'output overlaps immutable code/model inputs')
    for source in (args.control_dir, args.bank_dir):
        directory = Path(source).resolve()
        require(out != directory and directory not in out.parents and out not in directory.parents, 'output overlaps immutable data')
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), 'fresh output required; no overwrite or resume')
    terminal = TerminalState(out, Deadline(seconds), args.stage)
    terminal.start()
    timer = threading.Timer(seconds, terminal.watchdog)
    timer.daemon = True
    timer.start()
    try:
        result = execute(args, out, terminal)
        terminal.complete(result)
        return 0  # A correctly recorded scientific stop is a normal completion.
    except Exception as error:
        detail = traceback.format_exc()
        try:
            (out / 'traceback.txt').write_text(detail, encoding='utf-8')
        finally:
            terminal.fail('timeout' if isinstance(error, TimeoutError) else 'failed', error)
        print(detail, file=sys.stderr, flush=True)
        return 2 if isinstance(error, TimeoutError) else 1
    finally:
        timer.cancel()


if __name__ == '__main__':
    sys.exit(main())
