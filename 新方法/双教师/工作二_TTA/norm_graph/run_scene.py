#!/usr/bin/env python3
"""Same-run normalization and fixed historical spatial graph, without query GT."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
BRANCHES = ('source', 'norm_entropy', 'source_graph', 'norm_graph')
VIEWS = ('source', 'norm_entropy')
NORM_BRANCHES = ('source', 'zero_update', 'norm_entropy')
OLD_GRAPH_BRANCHES = tuple(u + '__' + s for u in ('source', 'CE42_half', 'CE43_half')
                           for s in ('no_graph', 'l1_t1', 'l1_t10', 'l2_t1', 'l2_t10'))
NORM_WORKER_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
NORM_OP_SHA = '6a8261a193566118764a84a1bfa2c17ba909595051c234157c0e6c7a0cb4f404'
NORM_PROTOCOL_SHA = 'd56bf476c08799b3f51d7b76fbe1e1fd299b2bb8eeda527750fb8445e58dbc46'
COMBINATION_PROTOCOL_SHA = '1f751b2157c309002928e25284310ffcf6fe576e60a2df4e54a561112d9a955f'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
GRAPH_SEAL_SHA = '779f59e43478611b05384d73fe166ff5d27795c0c42c9260c1cd15fcd9b7c769'
GRAPH_OP_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
CLASSES = 57
BUDGETS = {'smoke': (660, 690), 'full': (3660, 3690)}
GRAPH_KEYS = ('inverse', 'node_count', 'csr_indptr', 'csr_indices', 'csr_weight', 'isolated_mask', 'sigma2')


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None, 'invalid SHA-256')
    need(sha(path) == expected, 'SHA mismatch: ' + str(path))
    return expected


def safe_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe member path')
    rel = PurePosixPath(name)
    need(not rel.is_absolute() and '..' not in rel.parts and str(rel) == name, 'unsafe member path')
    path = Path(root)
    need(not path.is_symlink(), 'sealed root is symlink')
    for part in rel.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed member is symlink')
    need(path.is_file(), 'missing sealed member: ' + name)
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked_json(path, expected):
    bind(path, expected)
    result = read_json(path)
    bind(path, expected)
    return result


def checked_npz(path, expected, keys=None):
    bind(path, expected)
    with np.load(str(path), allow_pickle=False) as data:
        names = data.files if keys is None else keys
        need(set(names) <= set(data.files), 'missing NPZ fields')
        result = {name: data[name] for name in names}
    need(all(value.dtype.kind != 'O' for value in result.values()), 'object NPZ forbidden')
    bind(path, expected)
    return result


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in arrays.values()), 'invalid NPZ arrays')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush(); os.fsync(stream.fileno())


def load_module(path, expected, name):
    bind(path, expected)
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import verified module')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(path, expected)
    need(Path(module.__file__).resolve() == Path(path).resolve(), 'module file identity')
    return module


def probability_gate(q, n):
    need(isinstance(q, np.ndarray) and q.dtype == np.float32 and q.shape == (n, CLASSES)
         and np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
         and np.allclose(q.sum(1, dtype=np.float64), 1., rtol=0, atol=1e-5), 'unary probability schema')


def array_sha(value):
    a = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(a.dtype.str.encode('ascii')); digest.update(str(a.shape).encode('ascii'))
    digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def selected_scenes(mode):
    return ('scene0081_00',) if mode == 'smoke' else SCENES


def verify_graph_seal(root, expected, rows, cache, check):
    need(expected == GRAPH_SEAL_SHA, 'fixed graph seal SHA')
    seal = checked_json(safe_path(root, 'prediction_seal.json'), expected)
    inputs = seal['inputs']
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed'
         and tuple(seal['branches']) == OLD_GRAPH_BRANCHES and seal['query_labels_read'] is False
         and seal['query_targets_read'] is False and seal['evaluation_performed'] is False
         and inputs['scene_plan'] == PLAN_SHA and inputs['cache'] == CACHE_SHA
         and inputs['operators'] == GRAPH_OP_SHA, 'historical graph identity')
    need(tuple(row['scene'] for row in rows) == SCENES
         and tuple(row['scene'] for row in seal['scene_predictions']) == SCENES
         and tuple(row['scene'] for row in cache['scenes']) == SCENES, 'historical graph inventory')
    files = seal['files']
    for row, cached in zip(seal['scene_predictions'], cache['scenes']):
        name = row['scene']
        need(row['n_points'] == cached['points'] and row['path'] == 'predictions_' + name + '.npz'
             and row['sha256'] == files[row['path']]
             and re.fullmatch(r'[0-9a-f]{64}', files['graph_' + name + '.npz']) is not None, 'graph scene/point binding')
    check()
    cost = checked_json(safe_path(root, 'cost.json'), files['cost.json'])
    need(tuple(row['scene'] for row in cost['scenes']) == SCENES, 'historical graph cost scene order')
    bind(safe_path(root, 'prediction_seal.json'), expected)
    return seal, cost


def graph_gate(graph, n, op):
    inverse, count = op._node_inverse(graph['inverse'], graph['node_count'], n)
    matrix, isolated = op._matrix(graph)
    need(matrix.shape == (len(count), len(count)) and np.array_equal(isolated, graph['isolated_mask']), 'graph shape/isolated mismatch')
    sigma2 = float(np.asarray(graph['sigma2']))
    need(np.isfinite(sigma2) and sigma2 > 0, 'graph feature scale invalid')
    return inverse, count, isolated


def lift_gate(value, q, isolated):
    need(value.shape == q.shape and value.dtype == np.float64 and np.isfinite(value).all()
         and np.all((value >= 0) & (value <= 1)) and np.all(value[q == 0] == 0), 'lift finite/zero support')
    need(np.allclose(value[~isolated].sum(1, dtype=np.float64), 1., atol=1e-12, rtol=0)
         and np.array_equal(value[isolated], q[isolated]), 'lift normalization/isolated identity')


def graph_predict(source, adapted, graph, op, check, progress, times):
    n = len(source)
    probability_gate(source, n); probability_gate(adapted, n)
    inverse, count, isolated = graph_gate(graph, n, op)
    predictions = np.empty((4, n), dtype=np.uint8)
    predictions[0] = source.argmax(1).astype(np.uint8)
    predictions[1] = adapted.argmax(1).astype(np.uint8)
    size = min(n, 16)
    sample = dict(unary=np.stack((source[:size], adapted[:size])),
                   propagated=np.empty((2, size, CLASSES), np.float64),
                   message=np.empty((2, size, CLASSES), np.float64),
                   inverse=inverse[:size].copy(), isolated=isolated[inverse[:size]].copy())
    diagnostics = {}
    for i, (branch, unary) in enumerate(zip(('source_graph', 'norm_graph'), (source, adapted))):
        q = unary.astype(np.float64)
        check(); progress('graph_pool', branch)
        tick = time.perf_counter(); node = op.pool_probability(q, inverse, count)
        times[branch] = {'pool_seconds': time.perf_counter() - tick}
        check(); progress('graph_propagate', branch)
        tick = time.perf_counter(); result = op.propagate(node, graph, 2., 10)
        times[branch]['propagate_seconds'] = time.perf_counter() - tick
        message = result['message']
        need(message.dtype == np.float64 and message.shape == (len(count), CLASSES)
             and np.isfinite(message).all() and np.all(message[isolated] == 0), 'invalid graph message')
        check(); progress('graph_lift', branch)
        tick = time.perf_counter(); lifted = op.lift_probability(q, inverse, message, 2., isolated)
        times[branch]['lift_seconds'] = time.perf_counter() - tick
        lift_gate(lifted, q, isolated[inverse])
        predictions[i + 2] = lifted.argmax(1).astype(np.uint8)
        sample['propagated'][i] = lifted[:size]
        sample['message'][i] = message[inverse[:size]]
        diagnostics[branch] = dict(trace=result['trace'], isolated_points=int(isolated[inverse].sum()),
                                   zero_support_preserved=True, isolated_original_preserved=True)
        del node, result, message, lifted
    return predictions, sample, diagnostics


def save_sidecar(sidecar, scene, result, historical, graph_root, graph_seal, op, check, progress, cost):
    started = time.perf_counter()
    need(scene in SCENES, 'scene not in frozen inventory')
    q0, q1 = result['reference'], result['adapted']
    n = len(q0)
    probability_gate(q0, n); probability_gate(q1, n)
    ids = np.arange(n, dtype=np.int64)
    source_hash, adapted_hash = array_sha(q0), array_sha(q1)
    times = cost.setdefault('graph', {})
    progress('graph_load', None)
    tick = time.perf_counter()
    graph_name = 'graph_' + scene + '.npz'
    graph_path = safe_path(graph_root, graph_name)
    graph_sha = graph_seal['files'][graph_name]
    graph = checked_npz(graph_path, graph_sha, GRAPH_KEYS)
    old_name = 'predictions_' + scene + '.npz'
    old = checked_npz(safe_path(graph_root, old_name), graph_seal['files'][old_name],
                      ('scene', 'point_id', 'pred', 'branches'))
    need(str(old['scene']) == scene and np.array_equal(old['point_id'], ids)
         and old['pred'].dtype == np.uint8 and old['pred'].shape == (len(OLD_GRAPH_BRANCHES), n)
         and tuple(old['branches']) == OLD_GRAPH_BRANCHES, 'historical graph/raw point axis mismatch')
    times['graph_load_seconds'] = time.perf_counter() - tick
    check()
    prediction, sample, diagnostics = graph_predict(q0, q1, graph, op, check, progress, times)
    need(array_sha(q0) == source_hash and array_sha(q1) == adapted_hash, 'graph mutated unary input')
    need(prediction.shape == (4, n) and prediction.dtype == np.uint8 and np.all(prediction < CLASSES)
         and np.array_equal(prediction[0], q0.argmax(1)) and np.array_equal(prediction[1], q1.argmax(1)), 'four-branch prediction schema')
    probability_gate(historical, n)
    checks = dict(query_labels_read=False, graph_rebuilt=False, graph_origin='historical source features',
                  graph_member=graph_name, graph_sha256=graph_sha, raw_axis_identity=True,
                  source_vs_historical_cache=dict(max_abs_diff=float(np.max(np.abs(q0-historical))),
                                                   argmax_different=int(np.count_nonzero(q0.argmax(1) != historical.argmax(1)))),
                  source_vs_historical_graph_unary_argmax_different=int(np.count_nonzero(prediction[0] != old['pred'][0])),
                  source_graph_vs_historical_graph_argmax_different=int(np.count_nonzero(prediction[2] != old['pred'][4])),
                  historical_comparison_role='diagnostic only, not a parity gate',
                  lambda_value=2., steps=10, graph=diagnostics)
    paths = {name: 'sidecar/' + stem + '_' + scene + suffix for name, stem, suffix in
             (('prediction', 'predictions', '.npz'), ('unary', 'unary', '.npz'), ('sample', 'sample', '.npz'),
              ('checks', 'checks', '.json'), ('cost', 'cost', '.json'))}
    tick = time.perf_counter(); progress('graph_save', None)
    write_npz(sidecar / Path(paths['unary']).name,
              dict(scene=np.asarray(scene), point_id=ids, prob=np.stack((q0, q1)), views=np.asarray(VIEWS)))
    times['unary_save_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    write_npz(sidecar / Path(paths['prediction']).name,
              dict(scene=np.asarray(scene), point_id=ids, pred=prediction, branches=np.asarray(BRANCHES)))
    write_npz(sidecar / Path(paths['sample']).name,
              dict(scene=np.asarray(scene), point_id=ids[:16].copy(), views=np.asarray(VIEWS),
                   branches=np.asarray(BRANCHES), **sample))
    write_json(sidecar / Path(paths['checks']).name, checks)
    times['other_save_seconds'] = time.perf_counter() - tick
    times['sidecar_wall_seconds'] = time.perf_counter() - started
    write_json(sidecar / Path(paths['cost']).name, dict(scene=scene, **times))
    bind(graph_path, graph_sha); bind(safe_path(graph_root, old_name), graph_seal['files'][old_name])
    check()
    return dict(scene=scene, points=n, paths=paths,
                sha256={key: sha(sidecar / Path(path).name) for key, path in paths.items()},
                graph_sha256=graph_sha)


def install_hooks(worker, context):
    old_load, old_save, old_progress = worker.load_source, worker.save_scene, worker.Terminal.progress
    def load_source(*args, **kwargs):
        result = old_load(*args, **kwargs)
        context['extractor'], context['norm_ops'], context['torch'] = result[0], result[2], result[3]
        return result
    def progress(terminal, phase, index, total, scene=None, branch=None, fragment_index=None, fragment_total=None):
        old_progress(terminal, phase, index, total, scene, branch, fragment_index, fragment_total)
        context['progress'](phase, index, total, scene, branch, fragment_index, fragment_total)
    def save_scene(out, scene, result, historical, cost, check):
        record = old_save(out, scene, result, historical, cost, check)
        extractor, ops, torch = context['extractor'], context['norm_ops'], context['torch']
        cuda = extractor.device.startswith('cuda')
        initial_rng = worker.capture_rng(torch, cuda)
        initial_backend = worker.backend_state(torch)
        initial_model = ops.state_fingerprint(extractor.model)
        initial_model_sha = extractor.sha256_model()
        primary = None
        try:
            def graph_progress(phase, branch):
                context['progress'](phase, len(context['records']), len(context['selected']), scene, branch, None, None)
            def both_check():
                check(); context['check']()
            side = save_sidecar(context['sidecar'], scene, result, historical, context['graph_root'],
                                context['graph_seal'], context['graph_ops'], both_check, graph_progress, cost)
            need(scene == context['selected'][len(context['records'])], 'sidecar scene order')
            need(side['points'] == record['points'], 'norm/sidecar point count')
            original = checked_npz(Path(out) / record['paths']['prediction'], record['sha256']['prediction'],
                                   ('scene', 'point_id', 'pred', 'branches'))
            combo = checked_npz(context['root'] / side['paths']['prediction'], side['sha256']['prediction'],
                                ('scene', 'point_id', 'pred', 'branches'))
            need(str(original['scene']) == scene and np.array_equal(original['point_id'], combo['point_id'])
                 and tuple(original['branches']) == NORM_BRANCHES
                 and np.array_equal(original['pred'][0], combo['pred'][0])
                 and np.array_equal(original['pred'][2], combo['pred'][1]), 'same-run norm/sidecar prediction mismatch')
            context['records'].append(side)
        except BaseException as error:
            primary = error
            raise
        finally:
            failures = []
            try:
                need(ops.state_fingerprint(extractor.model) == initial_model and extractor.sha256_model() == initial_model_sha,
                     'graph sidecar changed model')
            except BaseException as error:
                failures.append('model: ' + repr(error))
            try:
                need(worker.rng_equal(initial_rng, worker.capture_rng(torch, cuda)), 'graph sidecar changed RNG')
            except BaseException as error:
                failures.append('RNG: ' + repr(error))
            try:
                need(worker.backend_state(torch) == initial_backend, 'graph sidecar changed backend')
            except BaseException as error:
                failures.append('backend: ' + repr(error))
            if failures:
                context['cleanup_errors'].extend(failures)
                if primary is None:
                    raise RuntimeError('; '.join(failures))
        return record
    worker.load_source, worker.save_scene, worker.Terminal.progress = load_source, save_scene, progress
    return old_load, old_save, old_progress


def restore_hooks(worker, saved):
    worker.load_source, worker.save_scene, worker.Terminal.progress = saved


def norm_arguments(args, out):
    mapping = [('mode', args.mode), ('scene-plan', args.scene_plan), ('scene-plan-sha256', args.scene_plan_sha256),
               ('source-cache-dir', args.source_cache_dir), ('source-cache-seal-sha256', args.source_cache_seal_sha256),
               ('extractor', args.extractor), ('extractor-sha256', args.extractor_sha256),
               ('config', args.config), ('config-sha256', args.config_sha256),
               ('checkpoint', args.checkpoint), ('checkpoint-sha256', args.checkpoint_sha256),
               ('operators', args.norm_operators), ('operators-sha256', args.norm_operators_sha256),
               ('protocol', args.norm_protocol), ('protocol-sha256', args.norm_protocol_sha256),
               ('worker-sha256', args.norm_worker_sha256), ('out-dir', str(out))]
    return [value for name, item in mapping for value in ('--' + name, str(item))]


def verify_combo(out, mode):
    out = Path(out)
    seal = read_json(out / 'prediction_seal.json')
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['mode'] == mode
         and tuple(seal['branches']) == BRANCHES and seal['query_labels_read'] is False
         and seal['evaluation_performed'] is False and seal['formal_eligible'] is False, 'combination seal metadata')
    rows = seal['scene_predictions']
    need(tuple(row['scene'] for row in rows) == selected_scenes(mode), 'combination scene inventory')
    for name, digest in seal['files'].items():
        bind(safe_path(out, name), digest)
    norm = seal['norm_run']
    need(seal['files'][norm['prediction_seal_path']] == norm['prediction_seal_sha256']
         and seal['files'][norm['summary_path']] == norm['summary_sha256'], 'norm run link')
    inner = read_json(safe_path(out, norm['prediction_seal_path']))
    for name, digest in inner['files'].items():
        need(seal['files'].get('norm_run/' + name) == digest, 'norm sealed member not recursively bound')
    for row in rows:
        need(set(row['paths']) == {'prediction', 'unary', 'sample', 'checks', 'cost'}, 'sidecar scene paths')
        need(all(seal['files'][name] == row['sha256'][key] for key, name in row['paths'].items()), 'sidecar scene hash binding')
        with np.load(str(safe_path(out, row['paths']['prediction'])), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
                 and data['pred'].shape == (4, row['points']) and np.all(data['pred'] < CLASSES)
                 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'sealed prediction schema')
    return seal


class Terminal:
    def __init__(self, out, mode, started=None):
        self.out, self.mode = Path(out), mode
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[mode]
        self.expired, self.finished = threading.Event(), threading.Event()
        self.progress_lock = threading.RLock()
        self.last_progress = {}
        self.cleanup_errors = []
        self.records = []

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= self.inner:
            self.expired.set()
            raise TimeoutError('combination worker inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None, fragment_index=None, fragment_total=None):
        with self.progress_lock:
            self.check()
            value = dict(status='running', mode=self.mode, phase=phase, index=index, total=total, scene=scene,
                         branch=branch, fragment_index=fragment_index, fragment_total=fragment_total,
                         elapsed_seconds=time.monotonic() - self.started, query_labels_read=False)
            self.last_progress = value
            write_json(self.out / 'progress.json', value, replace=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', mode=self.mode,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True), replace=True)
            finally:
                os._exit(2)

    def finish(self, result, error):
        if error is None:
            try:
                self.check(); verify_combo(self.out, self.mode)
                need(len(self.records) == len(selected_scenes(self.mode)) and not self.cleanup_errors, 'incomplete sidecar or cleanup')
            except BaseException as problem:
                error = problem
        ok = error is None and not self.cleanup_errors
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, mode=self.mode, scene_count=result.get('scene_count', len(self.records)),
                       fit_count=result.get('fit_count', 0), query_labels_read=False,
                       prediction_seal_sha256=result.get('prediction_seal_sha256'), engineering_passed=ok,
                       elapsed_seconds=time.monotonic()-self.started, evaluation_performed=False,
                       formal_eligible=False, method_success=False, automatic_next_stage=False,
                       cleanup_errors=self.cleanup_errors)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        if not ok:
            summary['failure_phase'] = self.last_progress
        try:
            write_json(self.out / 'summary.json', summary, replace=True)
            write_json(self.out / 'run.json', summary, replace=True)
            write_json(self.out / 'progress.json', summary, replace=True)
        finally:
            self.finished.set()
        return ok


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    fixed = {'norm_worker': NORM_WORKER_SHA, 'norm_operators': NORM_OP_SHA,
             'norm_protocol': NORM_PROTOCOL_SHA, 'combination_protocol': COMBINATION_PROTOCOL_SHA,
             'scene_plan': PLAN_SHA, 'source_cache_seal': CACHE_SHA, 'extractor': EXTRACTOR_SHA,
             'config': CONFIG_SHA, 'checkpoint': CHECKPOINT_SHA, 'graph_seal': GRAPH_SEAL_SHA,
             'graph_operators': GRAPH_OP_SHA}
    need(all(getattr(args, key + '_sha256') == value for key, value in fixed.items()), 'fixed input SHA mismatch')
    paths = {key: Path(getattr(args, key)) for key in ('norm_worker', 'norm_operators', 'norm_protocol',
             'combination_protocol', 'scene_plan', 'extractor', 'config', 'checkpoint', 'graph_operators')}
    paths['wrapper'] = Path(__file__)
    hashes = {key: getattr(args, key + '_sha256') for key in paths}
    for key, path in paths.items():
        check(); bind(path, hashes[key])
    for path in list(paths.values()) + [Path(args.source_cache_dir), Path(args.graph_dir)]:
        value = path.resolve(); target = out.resolve()
        need(target != value and target not in value.parents and value not in target.parents, 'output overlaps immutable input')
    worker = load_module(paths['norm_worker'], NORM_WORKER_SHA, '_norm_graph_frozen_worker')
    graph_ops = load_module(paths['graph_operators'], GRAPH_OP_SHA, '_norm_graph_frozen_graph_ops')
    rows = worker.validate_plan(read_json(paths['scene_plan']))
    plan = read_json(paths['scene_plan'])
    data_root = Path(plan['data_root']).resolve()
    need(out.resolve() != data_root and out.resolve() not in data_root.parents and data_root not in out.resolve().parents,
         'output overlaps geometry data')
    cache = worker.verify_cache(args.source_cache_dir, CACHE_SHA, rows, check)
    graph_seal, historical_cost = verify_graph_seal(args.graph_dir, GRAPH_SEAL_SHA, rows, cache, check)
    selected = selected_scenes(args.mode)
    for scene in selected:
        check(); bind(safe_path(args.graph_dir, 'graph_' + scene + '.npz'), graph_seal['files']['graph_' + scene + '.npz'])
        bind(safe_path(args.graph_dir, 'predictions_' + scene + '.npz'), graph_seal['files']['predictions_' + scene + '.npz'])
    sidecar = out / 'sidecar'
    sidecar.mkdir(exist_ok=False)
    context = dict(root=out, sidecar=sidecar, graph_root=Path(args.graph_dir), graph_seal=graph_seal,
                   graph_ops=graph_ops, selected=selected, records=terminal.records, check=check,
                   progress=terminal.progress, cleanup_errors=terminal.cleanup_errors)
    saved = install_hooks(worker, context)
    norm_rc = None
    tick = time.perf_counter()
    try:
        terminal.progress('norm_start', 0, len(selected))
        norm_rc = worker.main(norm_arguments(args, out / 'norm_run'))
    finally:
        restore_hooks(worker, saved)
    norm_wall = time.perf_counter() - tick
    check()
    norm_root = out / 'norm_run'
    summary_path = norm_root / 'summary.json'
    norm_summary = read_json(summary_path) if summary_path.is_file() else {}
    need(norm_rc == 0 and not terminal.cleanup_errors,
         'normalization worker or sidecar failed: ' + str(norm_summary.get('primary_error', 'no norm summary')))
    norm_seal = worker.verify_output(norm_root, args.mode)
    norm_seal_sha = sha(norm_root / 'prediction_seal.json')
    need(norm_summary.get('completed') is True and norm_summary.get('engineering_passed') is True
         and norm_summary.get('mode') == args.mode and norm_summary.get('scene_count') == len(selected)
         and norm_summary.get('fit_count') == len(selected) and norm_summary.get('query_labels_read') is False
         and norm_summary.get('prediction_seal_sha256') == norm_seal_sha
         and tuple(row['scene'] for row in norm_seal['scene_predictions']) == selected, 'norm worker terminal result')
    need(tuple(row['scene'] for row in terminal.records) == selected, 'sidecar scene inventory')
    check()
    for key, path in paths.items():
        bind(path, hashes[key])
    bind(safe_path(args.graph_dir, 'prediction_seal.json'), GRAPH_SEAL_SHA)
    bind(safe_path(args.source_cache_dir, 'cache_seal.json'), CACHE_SHA)
    prior_graph = {row['scene']: row['graph_build_seconds'] for row in historical_cost['scenes']}
    graph_cost = dict(graph_seal_sha256=GRAPH_SEAL_SHA, graph_built_this_run=False,
                      historical_graph_build_seconds_by_scene={scene: prior_graph[scene] for scene in selected},
                      historical_12_scene_graph_build_seconds=sum(prior_graph.values()),
                      historical_source_cache_extraction='existing source cache; original extraction cost not included in current runtime',
                      norm_worker_wall_seconds=norm_wall, wrapper_elapsed_before_seal_seconds=time.monotonic()-terminal.started,
                      inner_budget_seconds=terminal.inner, outer_budget_seconds=terminal.outer,
                      deployment_scope='adaptation two forwards and one backward plus graph; measured experiment includes controls',
                      query_labels_read=False)
    write_json(out / 'cost.json', graph_cost)
    norm_link = dict(prediction_seal_path='norm_run/prediction_seal.json', prediction_seal_sha256=norm_seal_sha,
                     summary_path='norm_run/summary.json', summary_sha256=sha(summary_path))
    files = {'cost.json': sha(out / 'cost.json'), norm_link['prediction_seal_path']: norm_seal_sha,
             norm_link['summary_path']: norm_link['summary_sha256']}
    for name, digest in norm_seal['files'].items():
        check(); bind(safe_path(norm_root, name), digest); files['norm_run/' + name] = digest
    for row in terminal.records:
        for key, name in row['paths'].items():
            check(); bind(safe_path(out, name), row['sha256'][key]); files[name] = row['sha256'][key]
    inputs = dict(hashes, source_cache=CACHE_SHA, graph_seal=GRAPH_SEAL_SHA)
    seal = dict(schema_version=1, status='sealed', mode=args.mode, branches=list(BRANCHES), inputs=inputs,
                files=files, scene_predictions=terminal.records, norm_run=norm_link,
                graph_member_sha256={row['scene']: row['graph_sha256'] for row in terminal.records},
                query_labels_read=False, evaluation_performed=False, formal_eligible=False)
    check(); write_json(out / 'prediction_seal.json', seal)
    verify_combo(out, args.mode)
    return dict(scene_count=len(terminal.records), fit_count=norm_summary['fit_count'],
                prediction_seal_sha256=sha(out / 'prediction_seal.json'))


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('smoke', 'full'), required=True)
    for key in ('norm-worker', 'norm-worker-sha256', 'norm-operators', 'norm-operators-sha256',
                'norm-protocol', 'norm-protocol-sha256', 'combination-protocol', 'combination-protocol-sha256',
                'scene-plan', 'scene-plan-sha256', 'source-cache-dir', 'source-cache-seal-sha256',
                'extractor', 'extractor-sha256', 'config', 'config-sha256', 'checkpoint', 'checkpoint-sha256',
                'graph-dir', 'graph-seal-sha256', 'graph-operators', 'graph-operators-sha256', 'wrapper-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.mode, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start()
    result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('combination worker inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
        try:
            write_json(out / 'failure_cost.json', dict(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                       completed_scenes=[row['scene'] for row in terminal.records], last_progress=terminal.last_progress,
                       cleanup_errors=terminal.cleanup_errors))
        except BaseException as secondary:
            terminal.cleanup_errors.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel()
        completed = terminal.finish(result, error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
