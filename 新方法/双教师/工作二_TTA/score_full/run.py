#!/usr/bin/env python3
"""Stream fixed calibrated predictions over the official validation recipe."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
CONFIRMATION_WORKER_SHA = 'b1e446626554b47a0d205abd088b0e2a5376aa5d847b613399308b40bc53319a'
CALIBRATION_WORKER_SHA = '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
CACHE_WORKER_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
OPERATORS_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
CALIBRATION_SELECTION_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
OLD_SCORE_SELECTION_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
PROTOCOL_SHA = 'd732faffad11ebbdd11bb7fdd2732685446d6e93b49e19caea9f28d87cdd16f3'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
SMOKE_SCENE = 'scene0081_00'
BUDGETS = {'smoke': (300, 330), 'full': (10800, 10830)}
CLASSES, BATCH = 57, 1024
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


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
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in arrays.values()), 'object NPZ forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def module_at(path, expected, name):
    need(sha(path) == expected, 'module SHA mismatch: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load verified module')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(sha(path) == expected, 'module changed during import: ' + str(path))
    return module


def overlaps(left, right):
    a, b = Path(left).resolve(), Path(right).resolve()
    return a == b or a in b.parents or b in a.parents


def probability_hashes(probs):
    need(sys.byteorder == 'little' and isinstance(probs, np.ndarray) and probs.dtype == np.float32
         and probs.ndim == 3 and probs.shape[0] == len(BRANCHES) and probs.shape[2] == CLASSES
         and probs.flags.c_contiguous, 'expected little-endian C-contiguous FP32 branch probabilities')
    return {branch: hashlib.sha256(memoryview(probs[index]).cast('B')).hexdigest()
            for index, branch in enumerate(BRANCHES)}


def probability_hash_format(n):
    return dict(algorithm='sha256', dtype='float32', byte_order='little', order='C',
                shape=[n, CLASSES], branches=list(BRANCHES), scope='each branch raw probability bytes')


@contextmanager
def preserve_runtime(torch, terminal, device='cuda:0'):
    """Restore caller RNG/backend state even when extraction or prediction fails."""
    cuda = device.startswith('cuda')
    if cuda:
        torch.cuda.init()
    rng = dict(python=random.getstate(), numpy=copy.deepcopy(np.random.get_state()),
               cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)
    backend = dict(threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                   dtype=torch.get_default_dtype(), matmul=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_enabled=torch.backends.cudnn.enabled,
                   cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                   deterministic=torch.are_deterministic_algorithms_enabled(),
                   warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                   precision=torch.get_float32_matmul_precision())
    try:
        yield
    finally:
        errors = []
        try:
            random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['cpu'])
            if cuda:
                torch.cuda.set_rng_state(rng['cuda'], 0)
        except BaseException as error:
            errors.append('RNG: ' + repr(error))
        try:
            torch.set_num_threads(backend['threads'])
            torch.set_float32_matmul_precision(backend['precision'])
            torch.backends.cuda.matmul.allow_tf32 = backend['matmul']
            torch.backends.cudnn.allow_tf32 = backend['cudnn_tf32']
            torch.backends.cudnn.enabled = backend['cudnn_enabled']
            torch.backends.cudnn.benchmark = backend['cudnn_benchmark']
            torch.backends.cudnn.deterministic = backend['cudnn_deterministic']
            torch.use_deterministic_algorithms(backend['deterministic'], warn_only=backend['warn_only'])
            if torch.get_default_dtype() != backend['dtype']:
                torch.set_default_dtype(backend['dtype'])
            need(torch.get_num_interop_threads() == backend['interop'], 'interop thread count changed')
        except BaseException as error:
            errors.append('backend: ' + repr(error))
        terminal.secondary.extend(errors)
        if errors and sys.exc_info()[0] is None:
            raise RuntimeError('; '.join(errors))


def validate_extraction(extracted, scene, seed, io):
    need(set(extracted) == {'point_id', 'coord', 'feat', 'prob', 'timings', 'checks'}, 'extractor return schema')
    ids = extracted['point_id']; n = len(ids)
    need(n > 0 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), 'raw point axis')
    need(extracted['coord'].dtype == np.float32 and extracted['coord'].shape == (n, 3)
         and np.isfinite(extracted['coord']).all() and extracted['feat'].dtype == np.float32
         and extracted['feat'].shape == (n, 256), 'raw coordinate/feature axes')
    checks, timing = extracted['checks'], extracted['timings']
    need(checks['query_gt_loaded'] is False and checks['same_forward'] is True and checks['amp'] is False
         and checks['point_id_is_raw_row'] is True and checks['raw_points'] == n
         and checks['scene_seed'] == io.stable_seed(seed, 'val', scene)
         and checks['min_point_visits'] >= 1 and checks['max_point_visits'] >= checks['min_point_visits']
         and checks['original_mapping'] in ('identity', 'inverse') and timing['fragments'] > 0, 'source extractor checks')
    return {key: extracted[key] for key in ('point_id', 'coord', 'feat', 'prob')}


def predict_and_save(out, scene, extracted, geometry_sha256, selection, models, cal, op, torch, terminal, device):
    query = {key: extracted[key] for key in ('point_id', 'coord', 'feat', 'prob')}
    started = time.perf_counter()
    probs, pred, checks, costs = cal.predict_scene(scene, query, selection, models, op, torch, terminal, device)
    n = len(query['point_id'])
    need(probs.shape == (len(BRANCHES), n, CLASSES) and probs.dtype == np.float32
         and pred.shape == (len(BRANCHES), n) and pred.dtype == np.uint8
         and all(np.array_equal(pred[i], probs[i].argmax(1)) for i in range(len(BRANCHES))), 'final prediction axes')
    hashes = probability_hashes(probs)
    checks = dict(adapter_checks=checks, source_extraction=extracted['checks'], probability_sha256=hashes,
                  probability_hash_format=probability_hash_format(n), geometry_sha256=geometry_sha256,
                  full_probability_saved=False, source_model_forward_executed=True, query_labels_read=False)
    paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                 checks='checks_' + scene + '.json')
    tick = time.perf_counter(); terminal.check()
    write_npz(out / paths['prediction'], dict(scene=np.asarray(scene), point_id=query['point_id'].copy(),
                                              pred=pred, branches=np.asarray(BRANCHES)))
    write_npz(out / paths['sample'], dict(scene=np.asarray(scene), point_id=query['point_id'][:16].copy(),
                                          prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    write_json(out / paths['checks'], checks)
    costs['save_seconds'] = time.perf_counter() - tick
    costs['prediction_wall_seconds'] = time.perf_counter() - started
    terminal.check()
    return dict(scene=scene, points=n, paths=paths, sha256={key: sha(out / path) for key, path in paths.items()},
                invalid_feature_count=checks['adapter_checks']['invalid_feature_count']), costs


def scene_loop(out, rows, extractor, io, seed, selection, models, cal, op, torch, terminal, ref, device='cuda:0'):
    records = []
    for index, row in enumerate(rows):
        scene_started = time.perf_counter(); attempted_before = terminal.forward_attempted
        completed_before = terminal.forward_completed
        terminal.cost['active_scene'] = dict(scene=row['scene'], status='running')
        scene = row['scene']; terminal.progress('scene', index, len(rows), scene=scene)
        tick = time.perf_counter(); geometry = verify_geometry(row, ref, terminal.check)
        geometry_before_seconds = time.perf_counter() - tick
        terminal.check(); before = extractor.sha256_model()
        need(before == MODEL_SHA, 'source model SHA before scene')
        before_count = terminal.forward_completed
        def before_forward(_module, _inputs):
            terminal.check()
            terminal.forward_attempted += 1
            terminal.source_forward_executed = True
            terminal.cost['active_scene'].update(source_forward_attempted=terminal.forward_attempted-attempted_before,
                                                 source_forward_fragment_calls=terminal.forward_completed-completed_before)
        def after_forward(_module, _inputs, _output):
            terminal.forward_completed += 1
            terminal.cost['active_scene']['source_forward_fragment_calls'] = terminal.forward_completed-completed_before
            terminal.progress('fragment', index, len(rows), scene=scene,
                              fragment_index=terminal.forward_completed - before_count)
        pre = extractor.model.register_forward_pre_hook(before_forward)
        post = extractor.model.register_forward_hook(after_forward)
        extracted = None
        try:
            tick = time.perf_counter(); extracted = extractor.extract_scene(scene, split='val')
            extract_wall = time.perf_counter() - tick
        finally:
            pre.remove(); post.remove()
            after = extractor.sha256_model()
            if after != before or after != MODEL_SHA:
                terminal.secondary.append('source model changed during scene ' + scene)
                if sys.exc_info()[0] is None:
                    raise ValueError('source model SHA after scene')
        query = validate_extraction(extracted, scene, seed, io)
        need(len(query['point_id']) == row['points'], 'extraction point count differs from geometry plan')
        tick = time.perf_counter(); need(verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed during extraction')
        geometry_after_seconds = time.perf_counter() - tick
        fragments = terminal.forward_completed - before_count
        need(fragments == extracted['timings']['fragments'], 'actual source fragment count mismatch')
        tick = time.perf_counter()
        record, cost = predict_and_save(out, scene, extracted, geometry, selection, models, cal, op, torch, terminal, device)
        cost.update(scene=scene, extraction_wall_seconds=extract_wall, extractor_timings=extracted['timings'],
                    geometry_verify_before_seconds=geometry_before_seconds, geometry_verify_after_seconds=geometry_after_seconds,
                    source_forward_fragment_calls=fragments, source_model_state_before=before,
                    source_model_state_after=after, scene_wall_seconds=time.perf_counter()-scene_started)
        terminal.cost['scenes'].append(cost); terminal.completed_scenes += 1
        terminal.cost.pop('active_scene', None)
        records.append(record)
        terminal.progress('scene_predictions', index + 1, len(rows), scene=scene)
        del query, extracted
    return records


def verify_output(out, stage, seed, inputs, expected_scenes, ref):
    out = Path(out); seal = read_json(out / 'prediction_seal.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('seed') == seed and seal.get('inputs') == inputs and tuple(seal['branches']) == BRANCHES
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('no_full_probability_saved') is True, 'prediction seal identity')
    files, rows = seal['files'], seal['scene_predictions']
    need([row['scene'] for row in rows] == expected_scenes
         and {p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(files), 'prediction inventory')
    for name, digest in files.items():
        ref.bind(ref.safe_path(out, name), digest)
    for row in rows:
        need(set(row['paths']) == {'prediction', 'sample', 'checks'}
             and all(files[path] == row['sha256'][key] for key, path in row['paths'].items()), 'prediction artifact binding')
        with np.load(str(ref.safe_path(out, row['paths']['prediction'])), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
                 and data['pred'].shape == (len(BRANCHES), row['points']) and np.all(data['pred'] < CLASSES)
                 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction output axes')
    return seal


class Terminal:
    def __init__(self, out, stage, seed, started=None):
        self.out, self.stage, self.seed = Path(out), stage, seed
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[stage]
        self.expired, self.finished, self.lock = threading.Event(), threading.Event(), threading.RLock()
        self.cost = dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[])
        self.runtime, self.secondary = {}, []
        self.completed_scenes = self.forward_attempted = self.forward_completed = 0
        self.source_forward_executed = False

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('score full inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, fragment_index=None):
        with self.lock:
            self.check()
            value = dict(status='running', stage=self.stage, seed=self.seed, phase=phase, index=index, total=total,
                         scene=scene, fragment_index=fragment_index, source_forward_fragment_calls=self.forward_completed,
                         elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True)
            print('[SCORE-FULL]', self.seed, phase, index, '/', total, scene or '', fragment_index or '', flush=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', stage=self.stage, seed=self.seed,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally:
                os._exit(2)

    def finish(self, result, error, inputs, scenes, ref):
        if error is None:
            try:
                self.check(); verify_output(self.out, self.stage, self.seed, inputs, scenes, ref)
                need(result.get('scene_count') == len(scenes), 'incomplete scene predictions')
            except BaseException as problem:
                error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, stage=self.stage, seed=self.seed, engineering_passed=ok,
                       fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
                       source_model_forward_executed=self.source_forward_executed,
                       source_forward_attempted=self.forward_attempted, source_forward_fragment_calls=self.forward_completed,
                       scene_count=result.get('scene_count', self.completed_scenes), query_labels_read=False,
                       evaluation_performed=False, formal_eligible=False, automatic_next_stage=False,
                       elapsed_seconds=time.monotonic()-self.started, secondary_errors=self.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'):
                write_json(self.out / name, summary, replace=True)
        finally:
            self.finished.set()
        return ok


def validate_plan(plan):
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'full_validation_fixed'
         and plan.get('split') == 'val' and plan.get('source_seeds') == list(SEEDS)
         and plan.get('official_index_sha256') == INDEX_SHA and plan.get('official_scene_count') == 312
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == 12
         and plan.get('checkpoint_sha256') == CHECKPOINT_SHA and plan.get('config_sha256') == CONFIG_SHA
         and plan.get('model_state_sha256') == MODEL_SHA and plan.get('registration_sha256') == REGISTRATION_SHA
         and plan.get('extractor_sha256') == EXTRACTOR_SHA
         and plan.get('calibration_selection_seal_sha256') == CALIBRATION_SELECTION_SHA
         and plan.get('score_selection_seal_sha256') == OLD_SCORE_SELECTION_SHA
         and plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False and plan.get('historical_validation_exposure') is True
         and plan.get('blind_test') is False, 'full validation plan identity')
    rows = plan['scenes']
    need(isinstance(rows, list) and len(rows) == 312 and all(isinstance(row, dict) for row in rows), 'full validation plan inventory')
    names = [row['scene'] for row in rows]
    need(names == sorted(names) and len(set(names)) == 312 and SMOKE_SCENE in names
         and all(isinstance(name, str) and re.fullmatch(r'scene\d{4}_\d{2}', name) for name in names),
         'full validation plan scene order')
    data_root = PurePosixPath(plan['data_root'])
    for row in rows:
        scene, n = row['scene'], row['points']
        need(row['physical_room'] == scene[:9] and type(n) is int and n > 0
             and set(row['geometry']) == {'coord', 'color', 'normal'}, 'full validation plan scene axes')
        for kind, entry in row['geometry'].items():
            need(entry['path'] == str(data_root / 'val' / scene / (kind + '.npy'))
                 and entry['shape'] == [n, 3] and entry['dtype'] in ('float32', 'float64', 'uint8')
                 and type(entry['bytes']) is int and entry['bytes'] > 0
                 and isinstance(entry['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', entry['sha256']),
                 'full validation geometry identity')
    return rows


def verify_geometry(row, ref, check):
    digests = {}
    for kind in ('coord', 'color', 'normal'):
        check(); item = row['geometry'][kind]; path = Path(item['path'])
        need(path.is_file() and not path.is_symlink() and path.stat().st_size == item['bytes'], 'geometry file identity')
        ref.bind(path, item['sha256'])
        digests[kind] = item['sha256']
    return digests


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    need(args.stage != 'smoke' or args.seed == SEEDS[0], 'smoke requires fixed first inference seed')
    need(PLAN_SHA is not None and PROTOCOL_SHA is not None, 'full plan/protocol not frozen')
    paths = dict(plan=Path(args.plan), protocol=Path(args.protocol), worker=Path(__file__),
                 extractor=Path(args.extractor), config=Path(args.config), checkpoint=Path(args.checkpoint),
                 confirmation_worker=Path(args.confirmation_worker), calibration_worker=Path(args.calibration_worker),
                 cache_worker=Path(args.cache_worker), operators=Path(args.operators))
    inputs = dict(plan=PLAN_SHA, protocol=PROTOCOL_SHA, worker=args.worker_sha256, extractor=EXTRACTOR_SHA,
                  config=CONFIG_SHA, checkpoint=CHECKPOINT_SHA, confirmation_worker=CONFIRMATION_WORKER_SHA,
                  calibration_worker=CALIBRATION_WORKER_SHA, cache_worker=CACHE_WORKER_SHA, operators=OPERATORS_SHA,
                  source_calibration_selection=CALIBRATION_SELECTION_SHA, old_score_selection=OLD_SCORE_SELECTION_SHA)
    for key, path in paths.items():
        check(); need(sha(path) == inputs[key], 'input SHA mismatch: ' + key)
    for path in list(paths.values()) + [args.calibration_selection_dir, args.score_selection_dir]:
        need(not overlaps(out, path), 'output overlaps immutable input')
    ref = module_at(paths['cache_worker'], CACHE_WORKER_SHA, '_score_full_cache')
    cal = module_at(paths['calibration_worker'], CALIBRATION_WORKER_SHA, '_score_full_calibration')
    confirmation = module_at(paths['confirmation_worker'], CONFIRMATION_WORKER_SHA, '_score_full_confirmation')
    plan = read_json(paths['plan']); rows = validate_plan(plan)
    need(not overlaps(out, plan['data_root']), 'output overlaps raw scene data')
    selected_rows = rows if args.stage == 'full' else [row for row in rows if row['scene'] == SMOKE_SCENE]
    expected_scenes = [row['scene'] for row in selected_rows]
    import torch
    terminal.torch = torch
    terminal.cost['model_load_and_hash_seconds'] = 0.
    with preserve_runtime(torch, terminal):
        with ref.runtime_scope(torch, terminal):
            op = module_at(paths['operators'], OPERATORS_SHA, '_score_full_operators')
            io = module_at(paths['extractor'], EXTRACTOR_SHA, '_score_full_extractor')
            selection, models, selection_seal, old_seal = confirmation.load_fixed_selection(
                args.calibration_selection_dir, args.score_selection_dir, ref, cal, op, torch, check)
            tick = time.perf_counter()
            extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=args.seed)
            need(extractor.support_manifest['sha256'] == REGISTRATION_SHA, 'source registration SHA mismatch')
            extractor._ensure_model()
            need(extractor.sha256_model() == MODEL_SHA, 'source model state mismatch')
            terminal.cost['model_load_and_hash_seconds'] = time.perf_counter() - tick
            terminal.runtime.update(computation='FP32 frozen source extraction; FP64 fixed ridge scores and calibrated fusion',
                                    source_forward_executed=True, source_model_forward_executed=True,
                                    inference_seed=args.seed, source_checkpoint_sha256=CHECKPOINT_SHA)
            write_json(out / 'input_identity.json', dict(inputs=inputs, inference_seed=args.seed,
                source_model_state_sha256=MODEL_SHA, source_model_saw_support=True, support_point_labels_read=False,
                support_registration_metadata_read=True, query_labels_read=False, shared_source_extraction_for_all_branches=True,
                historical_validation_exposure=True, blind_test=False, training_test_rng_bitwise_reproduced=False))
            records = scene_loop(out, selected_rows, extractor, io, args.seed, selection, models, cal, op, torch, terminal, ref)
            need(extractor.sha256_model() == MODEL_SHA, 'source model state changed')
    terminal.runtime.update(source_forward_executed=terminal.source_forward_executed,
                            source_model_forward_executed=terminal.source_forward_executed)
    write_json(out / 'runtime.json', terminal.runtime)
    for key, path in paths.items():
        check(); ref.bind(path, inputs[key])
    for root, expected, seal in ((args.calibration_selection_dir, CALIBRATION_SELECTION_SHA, selection_seal),
                                 (args.score_selection_dir, OLD_SCORE_SELECTION_SHA, old_seal)):
        ref.bind(ref.safe_path(root, 'selection_seal.json'), expected)
        for name, digest in seal['files'].items():
            check(); ref.bind(ref.safe_path(root, name), digest)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=terminal.source_forward_executed, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, batch_size=BATCH,
        amp=False, tf32=False, full_probability_saved=False, reused_old_ridge_solves=1720,
        reused_calibration_ridge_solves=3, reused_calibration_temperature_fits=9,
        prior_cost_scope='support extraction, ridge solves and temperature selection are historical and excluded here')
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE)
    check()
    seal = dict(schema_version=1, status='sealed', stage=args.stage, seed=args.seed, inputs=inputs,
        files={name: sha(out / name) for name in files}, branches=list(BRANCHES), scene_predictions=records,
        query_labels_read=False, evaluation_performed=False, formal_eligible=False, no_full_probability_saved=True)
    write_json(out / 'prediction_seal.json', seal)
    verify_output(out, args.stage, args.seed, inputs, expected_scenes, ref)
    return dict(scene_count=len(records), selection_seal_sha256=CALIBRATION_SELECTION_SHA,
                prediction_seal_sha256=sha(out / 'prediction_seal.json')), inputs, expected_scenes, ref


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=('smoke', 'full'))
    ap.add_argument('--seed', required=True, type=int, choices=SEEDS)
    for key in ('plan', 'protocol', 'worker-sha256', 'extractor', 'config', 'checkpoint', 'confirmation-worker',
                'calibration-worker', 'cache-worker', 'operators', 'calibration-selection-dir', 'score-selection-dir', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, args.seed, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error, inputs, scenes, ref = {}, None, {}, [], None
    try:
        terminal.check(); result, inputs, scenes, ref = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('score full inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started, fit_count=0,
                temperature_fit_count=0, source_model_forward_executed=terminal.source_forward_executed,
                source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, inputs, scenes, ref)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
