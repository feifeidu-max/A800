#!/usr/bin/env python3
"""Measure one frozen inference pipeline after fixed dataset initialization."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
PROTOCOL_SHA = '8590c06b80e30f02be85aae44c83234a137da5ca7d59a8351e2fb9c3a3be4799'
FULL_WORKER_SHA = 'dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9'
CONFIRMATION_WORKER_SHA = 'b1e446626554b47a0d205abd088b0e2a5376aa5d847b613399308b40bc53319a'
CALIBRATION_WORKER_SHA = '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
CACHE_WORKER_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
CALIBRATION_CORE_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
FEE_CORE_SHA = '33c7346440906d3cfade901a53de46ebe40e182a303d505420eca3aacc0a694b'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
CALIBRATION_SELECTION_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
SCORE_SELECTION_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
REFERENCE_SEAL_SHA = '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12'
ARMS = ('source_probability', 'source_with_features', 'linear', 'random_linear', 'random_relu')
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')
POINTS = (91978, 145650, 200947)
QUANTILE_INDICES = (77, 155, 233)
SEED, CLASSES, INNER, OUTER = 20261106, 57, 1800, 1830
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'cost_seal.json', 'timeout.json', 'failure_cost.json'}


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, digest):
    need(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None, 'invalid SHA-256')
    need(sha(path) == digest, 'SHA mismatch: ' + str(path))


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(x, np.ndarray) and x.dtype.kind != 'O' for x in arrays.values()), 'unsafe output array')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def module_at(path, expected, name):
    bind(path, expected)
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load module')
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    bind(path, expected)
    return value


def overlaps(left, right):
    a, b = Path(left).resolve(), Path(right).resolve()
    return a == b or a in b.parents or b in a.parents


def quantile_rows(rows):
    ordered = sorted(rows, key=lambda row: (row['points'], row['scene']))
    need(len(ordered) == 312 and len({row['scene'] for row in ordered}) == 312, 'full plan inventory')
    chosen = [ordered[index] for index in QUANTILE_INDICES]
    need(tuple(row['scene'] for row in chosen) == SCENES and tuple(row['points'] for row in chosen) == POINTS,
         'fixed size quantile scenes mismatch')
    return chosen


def reference_inputs():
    return dict(plan=PLAN_SHA, protocol='d732faffad11ebbdd11bb7fdd2732685446d6e93b49e19caea9f28d87cdd16f3',
                worker=FULL_WORKER_SHA, extractor=EXTRACTOR_SHA, config=CONFIG_SHA, checkpoint=CHECKPOINT_SHA,
                confirmation_worker=CONFIRMATION_WORKER_SHA, calibration_worker=CALIBRATION_WORKER_SHA,
                cache_worker=CACHE_WORKER_SHA, operators=CALIBRATION_CORE_SHA,
                source_calibration_selection=CALIBRATION_SELECTION_SHA, old_score_selection=SCORE_SELECTION_SHA)


def verify_reference(ref, root, plan, check):
    seal_path = ref.safe_path(root, 'prediction_seal.json'); bind(seal_path, REFERENCE_SEAL_SHA)
    seal = read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and seal.get('inputs') == reference_inputs()
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True,
         'reference full seal identity')
    records, files = seal.get('scene_predictions'), seal.get('files')
    need(isinstance(records, list) and isinstance(files, dict) and len(records) == len(plan['scenes']) == 312
         and [r.get('scene') for r in records] == [r['scene'] for r in plan['scenes']], 'reference scene inventory')
    expected = {'runtime.json', 'input_identity.json', 'cost.json'}
    for record, row in zip(records, plan['scenes']):
        scene = row['scene']; paths = {'prediction': 'predictions_' + scene + '.npz',
                                       'sample': 'sample_' + scene + '.npz', 'checks': 'checks_' + scene + '.json'}
        need(record.get('points') == row['points'] and record.get('paths') == paths
             and isinstance(record.get('sha256'), dict) and set(record['sha256']) == set(paths)
             and all(files.get(path) == record['sha256'][kind] for kind, path in paths.items()),
             'reference scene member identity: ' + scene)
        expected.update(paths.values())
    need(set(files) == expected, 'reference full member inventory')
    for name, digest in files.items():
        check(); bind(ref.safe_path(root, name), digest)
    summary_path = ref.safe_path(root, 'summary.json'); summary_sha = sha(summary_path); summary = read_json(summary_path)
    bind(summary_path, summary_sha)
    need(summary.get('stage') == 'full' and summary.get('seed') == SEED and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('scene_count') == 312
         and summary.get('prediction_seal_sha256') == REFERENCE_SEAL_SHA and summary.get('query_labels_read') is False,
         'reference full summary')
    bind(seal_path, REFERENCE_SEAL_SHA)
    return seal, summary_sha


def verify_reference_members(ref, root, seal, summary_sha, check):
    bind(ref.safe_path(root, 'prediction_seal.json'), REFERENCE_SEAL_SHA)
    for name, digest in seal['files'].items():
        check(); bind(ref.safe_path(root, name), digest)
    bind(ref.safe_path(root, 'summary.json'), summary_sha)
    bind(ref.safe_path(root, 'prediction_seal.json'), REFERENCE_SEAL_SHA)


def reference_scene(ref, root, record, arm, ids, pred, prob_sha):
    branch = 'source' if arm in ARMS[:2] else arm; index = BRANCHES.index(branch)
    path = ref.safe_path(root, record['paths']['prediction'])
    bind(path, record['sha256']['prediction'])
    with np.load(path, allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'}, 'reference pred fields')
        ref_ids, ref_pred, name, branches = (data[key] for key in ('point_id', 'pred', 'scene', 'branches'))
        need(name.shape == () and str(name) == record['scene'] and ref_ids.dtype == np.int64
             and np.array_equal(ref_ids, ids) and tuple(branches) == BRANCHES
             and ref_pred.dtype == np.uint8 and ref_pred.shape == (5, len(ids))
             and np.array_equal(ref_pred[index], pred), 'reference prediction mismatch: ' + record['scene'])
    check_path = ref.safe_path(root, record['paths']['checks']); bind(check_path, record['sha256']['checks'])
    checks = read_json(check_path); hashes = checks.get('probability_sha256', {})
    need(checks.get('full_probability_saved') is False and hashes.get(branch) == prob_sha,
         'reference full probability SHA mismatch: ' + record['scene'])
    return branch


def probability_sha(prob):
    need(sys.byteorder == 'little' and isinstance(prob, np.ndarray) and prob.dtype == np.float32
         and prob.ndim == 2 and prob.shape[1] == CLASSES and prob.flags.c_contiguous, 'FP32 probability bytes')
    return hashlib.sha256(memoryview(prob).cast('B')).hexdigest()


def cpu_rss():
    try:
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == 'darwin' else value * 1024
    except (ImportError, AttributeError):
        return None


def sync(torch, device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(0)


def gpu_start(torch, device):
    if not str(device).startswith('cuda'):
        return dict(allocated_baseline_bytes=None, reserved_baseline_bytes=None)
    sync(torch, device); torch.cuda.reset_peak_memory_stats(0)
    return dict(allocated_baseline_bytes=int(torch.cuda.memory_allocated(0)),
                reserved_baseline_bytes=int(torch.cuda.memory_reserved(0)))


def gpu_finish(torch, device, result):
    if str(device).startswith('cuda'):
        sync(torch, device)
        result.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                      peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)))
    else:
        result.update(peak_allocated_bytes=None, peak_reserved_bytes=None)
    return result


def validate_probability(extracted, scene, io):
    need(set(extracted) == {'point_id', 'prob', 'timings', 'checks'}, 'probability extraction fields')
    ids, prob, checks, timing = (extracted[k] for k in ('point_id', 'prob', 'checks', 'timings'))
    n = len(ids)
    need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)) and n > 0
         and prob.dtype == np.float32 and prob.shape == (n, CLASSES)
         and checks.get('query_gt_loaded') is False and checks.get('point_id_is_raw_row') is True
         and checks.get('raw_points') == n and checks.get('scene_seed') == io.stable_seed(SEED, 'val', scene)
         and checks.get('feature_hook') is False and checks.get('feature_copy') is False
         and checks.get('feature_aggregation') is False and type(timing.get('fragments')) is int
         and timing['fragments'] > 0, 'probability-only extraction identity')
    return ids, prob


class Terminal:
    def __init__(self, out, arm, round_no, started=None):
        self.out, self.arm, self.round = Path(out), arm, round_no
        self.started = time.monotonic() if started is None else started
        self.expired, self.finished = threading.Event(), threading.Event()
        self.secondary = []; self.runtime = {}; self.cost = dict(inner_budget_seconds=INNER, outer_budget_seconds=OUTER, scenes=[])
        self.forward_attempted = self.forward_completed = self.completed_scenes = 0
        self.source_forward_executed = False
        self.active_scene = None

    def progress(self, phase, index, scene=None, fragment_index=None):
        self.check()
        value = dict(status='running', phase=phase, index=index, total=len(SCENES), scene=scene,
                     fragment_index=fragment_index, arm=self.arm, round=self.round, seed=SEED,
                     elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
        write_json(self.out / 'progress.json', value, replace=True)
        print('[SCORE-COST]', self.arm, self.round, phase, index, '/', len(SCENES), scene or '', flush=True)

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= INNER:
            self.expired.set(); raise TimeoutError('single pipeline cost budget exhausted')

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', cleanup_incomplete=True,
                           arm=self.arm, round=self.round, elapsed_seconds=time.monotonic()-self.started))
            finally:
                os._exit(2)


def initialize_dataset(extractor, io, torch, terminal, device='cuda:0'):
    """Construct the shared validation dataset under the first scene's RNG scope."""
    terminal.check()
    tick = time.perf_counter()
    try:
        with extractor._rng(io.stable_seed(SEED, 'val', SCENES[0])):
            extractor._dataset('val')
        sync(torch, device)
    finally:
        terminal.cost['dataset_initialization_seconds'] = time.perf_counter() - tick
    terminal.check()


def scene_loop(out, rows, extractor, io, fee, selection, models, cal, op, torch, terminal, full, ref,
               reference_root, reference_seal, device='cuda:0'):
    records = []; reference = {row['scene']: row for row in reference_seal['scene_predictions']}
    for scene_index, row in enumerate(rows):
        scene_started = time.perf_counter()
        terminal.check(); scene = row['scene']; terminal.active_scene = scene
        terminal.cost['active_scene'] = dict(scene=scene, source_forward_attempted=0, source_forward_fragment_calls=0)
        terminal.progress('scene', scene_index, scene=scene); started = time.perf_counter()
        geometry = full.verify_geometry(row, ref, terminal.check)
        geom_before_seconds = time.perf_counter() - started
        tick = time.perf_counter(); before = extractor.sha256_model()
        need(before == MODEL_SHA, 'source model SHA before scene')
        model_before_seconds = time.perf_counter() - tick
        terminal.cost['active_scene'].update(geometry_before_seconds=geom_before_seconds,
                                             model_before_seconds=model_before_seconds)
        before_attempted, before_completed = terminal.forward_attempted, terminal.forward_completed
        callback_count = [0]
        def pre(_module, _args):
            terminal.check(); terminal.forward_attempted += 1; terminal.source_forward_executed = True
            terminal.cost['active_scene']['source_forward_attempted'] = terminal.forward_attempted - before_attempted
        def post(_module, _args, _output):
            terminal.forward_completed += 1
            fragment = terminal.forward_completed - before_completed
            terminal.cost['active_scene']['source_forward_fragment_calls'] = fragment
            terminal.progress('fragment', scene_index, scene=scene, fragment_index=fragment)
        def on_fragment(index, total):
            terminal.check(); need(type(index) is int and type(total) is int and 1 <= index <= total, 'fragment callback axes')
            callback_count[0] += 1
        gpu = gpu_start(torch, device); tick = time.perf_counter(); pred_path = None
        before_hook = extractor.model.register_forward_pre_hook(pre)
        after_hook = extractor.model.register_forward_hook(post)
        try:
            extract_tick = time.perf_counter()
            if terminal.arm == 'source_probability':
                extracted = fee.extract_probability(extractor, io, scene, split='val', on_fragment=on_fragment)
                ids, source = validate_probability(extracted, scene, io)
            else:
                extracted = extractor.extract_scene(scene, split='val')
                query = full.validate_extraction(extracted, scene, SEED, io)
                ids, source = query['point_id'], query['prob']
            extraction_seconds = time.perf_counter() - extract_tick
            need(len(ids) == row['points'], 'extracted point count mismatch')
            cal.probability_gate(source, len(ids))
            if terminal.arm in ARMS[:2]:
                probability = source; pred = probability.argmax(1).astype(np.uint8)
                arm_checks = dict(variant='source', query_labels_read=False, source_model_forward_executed=False,
                                  source_model_update_count=0, point_id_is_raw_row=True)
                arm_times = dict(score_seconds=0., mix_seconds=0., blocks=0)
            else:
                result = fee.single_predict(query, terminal.arm, selection, models, cal, op, torch,
                                            device=device, check=terminal.check)
                need(set(result) == {'prob', 'pred', 'checks', 'timings'}, 'single branch output schema')
                probability, pred, arm_checks, arm_times = (result[k] for k in ('prob', 'pred', 'checks', 'timings'))
            cal.probability_gate(probability, len(ids))
            need(probability.dtype == np.float32 and probability.shape == (len(ids), CLASSES)
                 and pred.dtype == np.uint8 and pred.shape == (len(ids),) and np.array_equal(probability.argmax(1), pred),
                 'single branch prediction schema')
            pred_path = 'predictions_' + scene + '.npz'; save_tick = time.perf_counter()
            write_npz(Path(out) / pred_path, dict(scene=np.asarray(scene), point_id=ids.copy(), pred=pred.copy(),
                                                 arm=np.asarray(terminal.arm)))
            save_seconds = time.perf_counter() - save_tick
            sync(torch, device); online_seconds = time.perf_counter() - tick
            gpu = gpu_finish(torch, device, gpu)
            terminal.cost['active_scene'].update(online_wall_seconds=online_seconds, extraction_seconds=extraction_seconds,
                save_prediction_seconds=save_seconds, extractor_timings=extracted['timings'],
                source_extraction_checks=extracted['checks'], arm_checks=arm_checks,
                geometry_sha256=geometry, source_model_state_before=before,
                score_seconds=arm_times['score_seconds'], mix_seconds=arm_times['mix_seconds'],
                cpu_process_max_rss_bytes=cpu_rss(), **gpu)
        except BaseException as problem:
            terminal.cost['active_scene']['error'] = type(problem).__name__ + ': ' + str(problem)
            if pred_path is not None:
                terminal.cost['active_scene']['prediction_output'] = pred_path
            raise
        finally:
            before_hook.remove(); after_hook.remove()
        attempted = terminal.forward_attempted - before_attempted
        completed = terminal.forward_completed - before_completed
        fragments = extracted['timings']['fragments']
        need(attempted == completed == fragments and fragments > 0, 'source forward fragment count mismatch')
        if terminal.arm != 'source_probability':
            need(callback_count[0] == 0, 'unexpected probability-only callback')
        if terminal.arm == 'source_probability':
            need(callback_count[0] == fragments, 'source callback fragment count mismatch')
        terminal.progress('verification', scene_index, scene=scene)
        verify_tick = time.perf_counter(); prob_sha = probability_sha(probability)
        terminal.cost['active_scene'].update(probability_sha256=prob_sha, prediction_output=pred_path,
            reference_branch='source' if terminal.arm in ARMS[:2] else terminal.arm)
        branch = reference_scene(ref, reference_root, reference[scene], terminal.arm, ids, pred, prob_sha)
        after = extractor.sha256_model(); need(after == before == MODEL_SHA, 'source model state changed')
        need(full.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed during extraction')
        verification_seconds = time.perf_counter() - verify_tick
        sample_path, checks_path = 'sample_' + scene + '.npz', 'checks_' + scene + '.json'
        write_npz(Path(out) / sample_path, dict(scene=np.asarray(scene), point_id=ids[:16].copy(),
                                              prob=probability[:16].copy(), arm=np.asarray(terminal.arm)))
        checks = dict(scene=scene, arm=terminal.arm, round=terminal.round, inference_seed=SEED,
                      source_extraction=extracted['checks'], arm_checks=arm_checks, probability_sha256=prob_sha,
                      probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C',
                                                   shape=[len(ids), CLASSES]), full_probability_saved=False,
                      reference_branch=branch, reference_prediction_exact=True, reference_probability_sha_exact=True,
                      source_model_state_before=before, source_model_state_after=after,
                      source_model_forward_executed=True, query_labels_read=False, geometry_sha256=geometry)
        write_json(Path(out) / checks_path, checks)
        paths = dict(prediction=pred_path, sample=sample_path, checks=checks_path)
        record = dict(scene=scene, points=len(ids), paths=paths,
                      sha256={key: sha(Path(out) / value) for key, value in paths.items()})
        terminal.cost['scenes'].append(dict(scene=scene, points=len(ids), fragments=fragments,
            source_forward_attempted=attempted, source_forward_fragment_calls=completed,
            geometry_before_seconds=geom_before_seconds, model_before_seconds=model_before_seconds,
            online_wall_seconds=online_seconds, extraction_seconds=extraction_seconds,
            extractor_timings=extracted['timings'], score_seconds=arm_times['score_seconds'],
            mix_seconds=arm_times['mix_seconds'], blocks=arm_times['blocks'], save_prediction_seconds=save_seconds,
            verification_seconds=verification_seconds, scene_total_seconds=time.perf_counter()-scene_started,
            cpu_process_max_rss_bytes=cpu_rss(), **gpu))
        terminal.completed_scenes += 1; records.append(record)
        terminal.cost.pop('active_scene', None); terminal.active_scene = None
        terminal.progress('scene', scene_index + 1, scene=scene)
        terminal.check()
    return records


def verify_output(out, arm, round_no, inputs, check):
    out = Path(out); seal_path = out / 'cost_seal.json'; seal = read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('arm') == arm
         and seal.get('round') == round_no and seal.get('seed') == SEED and seal.get('inputs') == inputs
         and seal.get('query_labels_read') is False and seal.get('full_probability_saved') is False,
         'single pipeline seal identity')
    files, rows = seal.get('files'), seal.get('scene_records')
    need(isinstance(files, dict) and isinstance(rows, list) and tuple(row['scene'] for row in rows) == SCENES
         and {p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(files),
         'single pipeline output inventory')
    for name, digest in files.items():
        check(); need(Path(name).name == name, 'unsafe output member'); bind(out / name, digest)
    for row, n in zip(rows, POINTS):
        scene = row['scene']; paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                                         checks='checks_' + scene + '.json')
        need(row.get('points') == n and row.get('paths') == paths and set(row.get('sha256', {})) == set(paths)
             and all(files.get(name) == row['sha256'][kind] for kind, name in paths.items()), 'cost scene binding')
        with np.load(out / paths['prediction'], allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'arm'} and str(data['scene']) == scene
                 and str(data['arm']) == arm and data['point_id'].dtype == np.int64
                 and np.array_equal(data['point_id'], np.arange(n, dtype=np.int64))
                 and data['pred'].dtype == np.uint8 and data['pred'].shape == (n,) and np.all(data['pred'] < CLASSES),
                 'cost prediction output')
    return seal


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    need(PROTOCOL_SHA is not None, 'revised cost protocol not frozen')
    need(args.operators_sha256 == FEE_CORE_SHA, 'fixed fee core SHA mismatch')
    inputs = dict(plan=PLAN_SHA, protocol=PROTOCOL_SHA, worker=args.worker_sha256, operators=FEE_CORE_SHA,
                  extractor=EXTRACTOR_SHA, config=CONFIG_SHA, checkpoint=CHECKPOINT_SHA, full_worker=FULL_WORKER_SHA,
                  confirmation_worker=CONFIRMATION_WORKER_SHA, calibration_worker=CALIBRATION_WORKER_SHA,
                  cache_worker=CACHE_WORKER_SHA, calibration_core=CALIBRATION_CORE_SHA,
                  calibration_selection=CALIBRATION_SELECTION_SHA,
                  score_selection=SCORE_SELECTION_SHA, reference_prediction=REFERENCE_SEAL_SHA)
    paths = {key: Path(getattr(args, key)) for key in ('plan', 'protocol', 'operators', 'extractor', 'config',
                                                       'checkpoint', 'full_worker', 'confirmation_worker',
                                                       'calibration_worker', 'cache_worker')}
    paths['worker'] = Path(__file__)
    paths['calibration_core'] = paths['calibration_worker'].with_name('operators.py')
    for path in list(paths.values()) + [args.calibration_selection_dir, args.score_selection_dir, args.reference_prediction_dir]:
        need(not overlaps(out, path), 'output overlaps immutable input: ' + str(path))
    tick = time.perf_counter()
    for key, path in paths.items():
        check(); bind(path, inputs[key])
    full = module_at(paths['full_worker'], FULL_WORKER_SHA, '_cost_full_worker')
    ref = module_at(paths['cache_worker'], CACHE_WORKER_SHA, '_cost_cache_worker')
    cal = module_at(paths['calibration_worker'], CALIBRATION_WORKER_SHA, '_cost_calibration_worker')
    confirmation = module_at(paths['confirmation_worker'], CONFIRMATION_WORKER_SHA, '_cost_confirmation_worker')
    fee = module_at(paths['operators'], FEE_CORE_SHA, '_cost_single_operators')
    io = module_at(paths['extractor'], EXTRACTOR_SHA, '_cost_extractor')
    plan = read_json(paths['plan']); rows = quantile_rows(full.validate_plan(plan))
    need(not overlaps(out, plan['data_root']), 'output overlaps raw scene data')
    reference_seal, reference_summary_sha = verify_reference(ref, args.reference_prediction_dir, plan, check)
    terminal.cost['input_validation_seconds'] = time.perf_counter() - tick
    import torch
    terminal.torch = torch
    with full.preserve_runtime(torch, terminal):
        with ref.runtime_scope(torch, terminal):
            tick = time.perf_counter()
            op = module_at(paths['calibration_core'], CALIBRATION_CORE_SHA, '_cost_calibration_core')
            selection, models, selection_seal, old_seal = confirmation.load_fixed_selection(
                args.calibration_selection_dir, args.score_selection_dir, ref, cal, op, torch, check)
            terminal.cost['input_validation_seconds'] += time.perf_counter() - tick
            tick = time.perf_counter()
            extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=SEED)
            need(extractor.support_manifest['sha256'] == REGISTRATION_SHA, 'source registration SHA mismatch')
            extractor._ensure_model(); need(extractor.sha256_model() == MODEL_SHA, 'source model SHA mismatch')
            sync(torch, 'cuda:0'); terminal.cost['model_load_and_hash_seconds'] = time.perf_counter() - tick
            initialize_dataset(extractor, io, torch, terminal)
            computation = {'source_probability': 'FP32 source probability-only extraction',
                           'source_with_features': 'FP32 source extraction with shared 256-D feature aggregation',
                           'linear': 'FP32 source extraction with features; FP64 linear score and probability fusion',
                           'random_linear': 'FP32 source extraction with features; FP64 random-linear score and probability fusion',
                           'random_relu': 'FP32 source extraction with features; FP64 random-ReLU score and probability fusion'}
            terminal.runtime.update(inference_seed=SEED, computation=computation[args.arm],
                                    source_forward_executed=terminal.source_forward_executed,
                                    source_model_forward_executed=terminal.source_forward_executed,
                                    source_checkpoint_sha256=CHECKPOINT_SHA, arm=args.arm, round=args.round)
            write_json(out / 'input_identity.json', dict(inputs=inputs, inference_seed=SEED, arm=args.arm, round=args.round,
                source_model_state_sha256=MODEL_SHA, support_point_labels_read=False, support_registration_metadata_read=True,
                query_labels_read=False, full_probability_saved=False, same_checkpoint_regis=True))
            records = scene_loop(out, rows, extractor, io, fee, selection, models, cal, op, torch, terminal, full, ref,
                                 args.reference_prediction_dir, reference_seal)
            tick = time.perf_counter(); model_after = extractor.sha256_model()
            terminal.cost['final_model_hash_seconds'] = time.perf_counter() - tick
            need(model_after == MODEL_SHA, 'source model changed')
    tick = time.perf_counter()
    for key, path in paths.items():
        check(); bind(path, inputs[key])
    for root, digest, seal in ((args.calibration_selection_dir, CALIBRATION_SELECTION_SHA, selection_seal),
                               (args.score_selection_dir, SCORE_SELECTION_SHA, old_seal)):
        bind(ref.safe_path(root, 'selection_seal.json'), digest)
        for name, expected in seal['files'].items():
            check(); bind(ref.safe_path(root, name), expected)
        bind(ref.safe_path(root, 'selection_seal.json'), digest)
    verify_reference_members(ref, args.reference_prediction_dir, reference_seal, reference_summary_sha, check)
    terminal.cost['final_input_verification_seconds'] = time.perf_counter() - tick
    terminal.cost.update(fit_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=terminal.source_forward_executed, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, full_probability_saved=False,
        arm=args.arm, round=args.round, inference_seed=SEED, elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        prior_cost_scope='historical source support extraction, 1720 ridge solves, 3 final fits and 9 temperature fits excluded')
    terminal.runtime.update(source_forward_executed=terminal.source_forward_executed,
                            source_model_forward_executed=terminal.source_forward_executed)
    write_json(out / 'runtime.json', terminal.runtime); write_json(out / 'cost.json', terminal.cost)
    terminal.progress('seal', len(records))
    files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE)
    seal = dict(schema_version=1, status='sealed', arm=args.arm, round=args.round, seed=SEED, inputs=inputs,
                files={name: sha(out / name) for name in files}, scene_records=records,
                query_labels_read=False, full_probability_saved=False)
    write_json(out / 'cost_seal.json', seal)
    verify_output(out, args.arm, args.round, inputs, check)
    return dict(scene_count=len(records), cost_seal_sha256=sha(out / 'cost_seal.json')), inputs


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', required=True, choices=ARMS)
    ap.add_argument('--round', required=True, type=int, choices=(1, 2))
    for key in ('plan', 'protocol', 'worker-sha256', 'operators', 'operators-sha256', 'extractor', 'config',
                'checkpoint', 'full-worker', 'confirmation-worker', 'calibration-worker', 'cache-worker',
                'calibration-selection-dir', 'score-selection-dir', 'reference-prediction-dir', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.arm, args.round, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, inputs, error = {}, {}, None
    try:
        result, inputs = execute(args, terminal); terminal.check()
        need(result.get('scene_count') == len(SCENES), 'incomplete cost scenes')
    except BaseException as problem:
        error = TimeoutError('single pipeline cost budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel()
    ok = error is None and not terminal.secondary
    summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                   completed=ok, engineering_passed=ok, seed=SEED, arm=args.arm, round=args.round,
                   scene_count=terminal.completed_scenes, query_labels_read=False, fit_count=0,
                   temperature_fit_count=0, source_model_update_count=0,
                   source_model_forward_executed=terminal.source_forward_executed,
                   source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed,
                   automatic_next_stage=False, elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
    if error is not None:
        summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
            traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    try:
        for name in ('summary.json', 'run.json', 'progress.json'):
            write_json(out / name, summary, replace=True)
    finally:
        terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
