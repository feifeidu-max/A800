#!/usr/bin/env python3
"""Fixed scene soft-frequency weighted normalization adaptation without query GT."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

REFERENCE_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
PROTOCOL_SHA = 'c7499725c5b717c8303651a93f475064b3bacac98da222f4c63dfaf4fb3bf1bd'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BRANCHES = ('source', 'zero_update', 'entropy_full', 'entropy_half', 'soft_balance')
ARMS = (('zero_update', 0.), ('entropy_full', .001), ('entropy_half', .0005), ('soft_balance', .001))
BUDGETS = {'smoke': (900, 930), 'full': (5400, 5430)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}
CLASSES = 57


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def save_arrays(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'object arrays forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush(); os.fsync(stream.fileno())


def load_module(path, expected, name):
    need(sha(path) == expected, 'module SHA before import')
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load verified module')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(sha(path) == expected and Path(module.__file__).resolve() == Path(path).resolve(), 'module changed during import')
    return module


def state_norm(arm):
    total = 0.
    for key, before in arm['source'].items():
        if key == 'names':
            continue
        after = arm['after'][key]
        delta = after.astype(np.float64) - before.astype(np.float64)
        total += float(np.square(delta).sum(dtype=np.float64))
    return float(np.sqrt(total))


def compare_arms(full, other):
    need(full['names'] == other['names'], 'normalization names differ across branches')
    keys = [key for key in full['source'] if key != 'names']
    dot = full_grad2 = other_grad2 = difference2 = full_update2 = other_update2 = 0.
    for key in keys:
        source = full['source'][key]
        need(key in other['source'] and np.array_equal(source, other['source'][key]), 'branch source parameters differ')
        delta_full = full['after'][key].astype(np.float64) - source.astype(np.float64)
        delta_other = other['after'][key].astype(np.float64) - source.astype(np.float64)
        full_update2 += float(np.square(delta_full).sum(dtype=np.float64))
        other_update2 += float(np.square(delta_other).sum(dtype=np.float64))
        difference2 += float(np.square(delta_other - delta_full).sum(dtype=np.float64))
        grad_full, grad_other = full['gradients'].get(key), other['gradients'].get(key)
        if grad_full is not None:
            grad_full = grad_full.astype(np.float64)
            full_grad2 += float(np.square(grad_full).sum(dtype=np.float64))
        if grad_other is not None:
            grad_other = grad_other.astype(np.float64)
            other_grad2 += float(np.square(grad_other).sum(dtype=np.float64))
        if grad_full is not None and grad_other is not None:
            dot += float((grad_full * grad_other).sum(dtype=np.float64))
    need(full_grad2 > 0 and other_grad2 > 0 and full_update2 > 0, 'invalid branch gradient/update norm')
    return dict(gradient_cosine=float(dot / np.sqrt(full_grad2 * other_grad2)),
                gradient_norm_ratio=float(np.sqrt(other_grad2 / full_grad2)),
                gradient_relative_norm_difference=float((np.sqrt(other_grad2)-np.sqrt(full_grad2))/np.sqrt(full_grad2)),
                full_update_norm=float(np.sqrt(full_update2)), other_update_norm=float(np.sqrt(other_update2)),
                update_norm_ratio=float(np.sqrt(other_update2 / full_update2)),
                update_relative_difference=float(np.sqrt(difference2 / full_update2)))


def arm_arrays(arms):
    names = arms['zero_update']['names']
    result = {'names': np.asarray(names)}
    for label, arm in arms.items():
        need(arm['names'] == names, 'normalization parameter inventory changed')
        for kind in ('source', 'after', 'gradients'):
            for key, value in arm[kind].items():
                if key != 'names':
                    result[label + '_' + kind + '_' + key] = value
    return result


def validate_weights(weights, n):
    pi, classes, points = (weights[k] for k in ('pi', 'class_weight', 'point_weight'))
    need(isinstance(pi, np.ndarray) and pi.dtype == np.float64 and pi.shape == (CLASSES,)
         and np.isfinite(pi).all() and np.all(pi >= 0) and abs(float(pi.sum())-1.) <= 1e-5, 'scene class proportion schema')
    need(isinstance(classes, np.ndarray) and classes.dtype == np.float64 and classes.shape == (CLASSES,)
         and np.isfinite(classes).all() and np.all((classes >= 1) & (classes <= 2)), 'class weights schema')
    need(isinstance(points, np.ndarray) and points.dtype == np.float64 and points.shape == (n,)
         and np.isfinite(points).all() and np.all(points > 0)
         and abs(float(points.mean(dtype=np.float64))-1.) <= 1e-12, 'point weights schema')
    need(isinstance(weights['diagnostics'], dict), 'weight diagnostics schema')


def weight_statistics(weights, visit_sum):
    s = weights['point_weight']
    return dict(diagnostics=weights['diagnostics'], weight_sum=visit_sum,
                pi=weights['pi'].tolist(), class_weight=weights['class_weight'].tolist(),
                point_weight_min=float(s.min()), point_weight_max=float(s.max()),
                point_weight_mean=float(s.mean(dtype=np.float64)),
                point_weight_quantiles={str(q): float(np.quantile(s, q)) for q in (0., .01, .1, .25, .5, .75, .9, .99, 1.)})


def scene_run(ref, extractor, io, ops, torch, collate, scene, n, check, cost, progress=lambda *args: None):
    cuda = extractor.device.startswith('cuda')
    model = extractor.model
    initial_rng = ref.capture_rng(torch, cuda)
    initial_backend = ref.backend_state(torch)
    initial_fingerprint = ops.state_fingerprint(model)
    initial_sha = extractor.sha256_model()
    snapshot = ops.snapshot_model(model)
    primary = None
    try:
        need(initial_sha == MODEL_SHA, 'source model SHA before scene')
        cost['phase'] = 'reference'; progress('source', None, None, None)
        ref.sync(torch, cuda); tick = time.perf_counter()
        reference = extractor.extract_scene(scene, split='val')
        ref.sync(torch, cuda); cost['reference_wall_seconds'] = time.perf_counter() - tick
        ref.validate_reference(reference, scene, n)
        need(ops.state_fingerprint(model) == initial_fingerprint
             and ref.rng_equal(initial_rng, ref.capture_rng(torch, cuda)), 'source reference changed model/RNG')
        cost['reference_timings'] = reference['timings']
        cost['reference_forward_fragment_calls'] = int(reference['timings']['fragments'])
        cost['phase'] = 'weight_statistics'; progress('weights', None, None, None)
        tick = time.perf_counter(); weights = ops.build_weights(reference['prob'])
        validate_weights(weights, n)
        cost['weight_statistics_seconds'] = time.perf_counter() - tick
        cost['phase'] = 'prepare'; progress('prepare', None, None, None)
        tick = time.perf_counter()
        with extractor._rng(ref.scene_seed(scene)):
            prepared = ref.prepare_fragments(extractor, io, scene, torch, cuda)
            cost['prepare_seconds'] = time.perf_counter() - tick
            need(len(prepared['raw']) == n and reference['coord'].tobytes() == prepared['raw'].tobytes(), 'prepared raw axis mismatch')
            tick = time.perf_counter()
            balanced_weights = ops.fragment_weights(prepared['indices'], prepared['counts'], weights['point_weight'])
            need(len(balanced_weights) == len(prepared['indices'])
                 and all(isinstance(w, np.ndarray) and w.dtype == np.float64 and w.shape == idx.shape
                         and np.isfinite(w).all() and np.all(w > 0)
                         for w, idx in zip(balanced_weights, prepared['indices'])), 'balanced fragment weights schema')
            weight_sum = sum(float(w.sum(dtype=np.float64)) for w in balanced_weights)
            need(abs(weight_sum - 1.) <= 1e-12, 'balanced visit weights do not sum to one')
            cost['fragment_weights_seconds'] = time.perf_counter() - tick
            base = prepared['weights']
            base_hash = ref.tree_fingerprint(base)
            balanced_hash = ref.tree_fingerprint(balanced_weights)
            probabilities = np.empty((len(BRANCHES), n, CLASSES), dtype=np.float32)
            probabilities[0] = reference['prob']
            arms = {}
            for branch_index, (label, lr) in enumerate(ARMS, 1):
                check()
                ops.restore_model(model, snapshot)
                need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore before branch')
                arm_prepared = dict(prepared)
                arm_prepared['weights'] = balanced_weights if label == 'soft_balance' else base
                branch_cost = cost[label] = {'gradient_pass': {}}
                cost['phase'] = label + '_gradient'
                def arm_progress(phase, part, total):
                    progress(phase, label, part, total)
                arm = ref.play_arm(extractor, io, ops, torch, collate, arm_prepared, lr,
                                   label == 'zero_update', check, arm_progress, branch_cost['gradient_pass'])
                need(ref.tree_fingerprint(prepared['fragments']) == prepared['input_hash']
                     and ref.tree_fingerprint(base) == base_hash and ref.tree_fingerprint(balanced_weights) == balanced_hash,
                     'fragment or weight input changed')
                cost['phase'] = label + '_evaluation'; branch_cost['evaluation_pass'] = {}
                prob, _ = ref.play_eval(extractor, io, ops, torch, collate, prepared, check, arm_progress,
                                        branch_cost['evaluation_pass'])
                ref.probability_gate(prob, n)
                probabilities[branch_index] = prob
                del prob
                need(ref.tree_fingerprint(prepared['fragments']) == prepared['input_hash'], 'eval changed fragment input')
                arms[label] = arm
                if label == 'zero_update':
                    grad_parity = ref.source_parity(reference['prob'], arm['grad_prob'])
                    zero_parity = ref.source_parity(reference['prob'], probabilities[branch_index])
                    arm['grad_prob'] = None
                ops.restore_model(model, snapshot)
                need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore after branch')
                ref.restore_rng(torch, prepared['post_rng'], cuda)
                need(ref.rng_equal(prepared['post_rng'], ref.capture_rng(torch, cuda)), 'branch RNG restoration failed')
            need(ref.backend_state(torch) == initial_backend, 'scene backend changed')
            diagnostics = dict(soft_vs_full=compare_arms(arms['entropy_full'], arms['soft_balance']),
                               half_vs_full=compare_arms(arms['entropy_full'], arms['entropy_half']))
            arm_checks = {}
            for label, lr in ARMS:
                arm = arms[label]
                arm_checks[label] = dict(lr=lr, loss=arm['loss'], fragment_losses=arm['fragment_losses'],
                                         grad_norm=arm['grad_norm'], norm_update_l2=state_norm(arm),
                                         gradient_tensors=len(arm['gradients'])-1, optimizer_steps=arm['counts']['update_steps'])
            result = dict(probabilities=probabilities, arms=arms, weights=weights,
                          checks=dict(query_labels_read=False, source_definition='independent frozen extractor',
                                      grad_source_vs_reference=grad_parity, zero_update_vs_reference=zero_parity,
                                      raw_axis_identity=True, inverse_none=True, constant_ignore_only=True,
                                      fragment_input_unchanged=True, base_visit_weight_sum=prepared['weight_sum'],
                                      soft_visit_weight_sum=weight_sum, scene_seed=ref.scene_seed(scene),
                                      min_visits=int(prepared['counts'].min()), max_visits=int(prepared['counts'].max()),
                                      fragments=len(prepared['fragments']), weights=weight_statistics(weights, weight_sum),
                                      branch_checks=arm_checks, branch_comparisons=diagnostics,
                                      norm_module_counts=ops.norm_module_counts(model),
                                      objective='mean of weighted fragment entropy over point visits; not entropy of aggregated probability'))
    except BaseException as error:
        primary = error
        raise
    finally:
        cost['phase_at_cleanup'] = cost.get('phase')
        failures = []
        try:
            ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint and extractor.sha256_model() == initial_sha == MODEL_SHA,
                 'full source model/gradient/flags restore failed')
            cost['model_restored'] = True
        except BaseException as error:
            failures.append('model: ' + repr(error))
        try:
            ref.restore_rng(torch, initial_rng, cuda)
            need(ref.rng_equal(initial_rng, ref.capture_rng(torch, cuda)), 'scene RNG restoration failed')
            cost['rng_restored'] = True
        except BaseException as error:
            failures.append('rng: ' + repr(error))
        if ref.backend_state(torch) != initial_backend:
            failures.append('backend changed during scene')
        cost['cleanup_errors'] = failures
        if failures and primary is None:
            raise RuntimeError('scene cleanup failure: ' + '; '.join(failures))
    result['checks'].update(model_restored=True, rng_restored=True, backend_unchanged=True,
                            model_sha256_before=initial_sha, model_sha256_after=extractor.sha256_model())
    return result


def save_scene(out, scene, result, historical, cost, check):
    tick = time.perf_counter()
    prob = result['probabilities']; n = prob.shape[1]
    need(prob.dtype == np.float32 and prob.shape == (len(BRANCHES), n, CLASSES), 'five-branch probability shape')
    ids = np.arange(n, dtype=np.int64)
    predictions = np.stack([p.argmax(1) for p in prob]).astype(np.uint8)
    weights = result['weights']
    paths = {kind: stem + '_' + scene + suffix for kind, stem, suffix in
             (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
              ('sample', 'sample', '.npz'), ('adaptation_state', 'adaptation_state', '.npz'),
              ('weights', 'weights', '.npz'), ('checks', 'checks', '.json'))}
    result['checks']['historical_cache_vs_reference'] = dict(max_abs_diff=float(np.max(np.abs(prob[0]-historical))),
        argmax_different=int(np.count_nonzero(prob[0].argmax(1) != historical.argmax(1))))
    result['checks']['historical_comparison_role'] = 'historical diagnostic only, not a parity gate'
    check()
    save_arrays(out / paths['prediction'], dict(scene=np.asarray(scene), point_id=ids, pred=predictions, branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['probability'], dict(scene=np.asarray(scene), point_id=ids, prob=prob, branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['sample'], dict(scene=np.asarray(scene), point_id=ids[:16].copy(),
                prob=prob[:, :16].copy(), branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['adaptation_state'], arm_arrays(result['arms']))
    save_arrays(out / paths['weights'], dict(scene=np.asarray(scene), point_id=ids, pi=weights['pi'],
                class_weight=weights['class_weight'], point_weight=weights['point_weight']))
    write_json(out / paths['checks'], result['checks'])
    cost['save_seconds'] = time.perf_counter() - tick
    check()
    return dict(scene=scene, points=n, paths=paths, sha256={k: sha(out / path) for k, path in paths.items()})


def verify_output(out, mode, ref):
    out = Path(out); seal = read_json(out / 'prediction_seal.json')
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['mode'] == mode
         and tuple(seal['branches']) == BRANCHES and seal['query_labels_read'] is False
         and seal['evaluation_performed'] is False and seal['formal_eligible'] is False, 'prediction seal metadata')
    rows = seal['scene_predictions']
    need(len(rows) == (1 if mode == 'smoke' else 12), 'incomplete prediction inventory')
    for name, digest in seal['files'].items():
        ref.bind(ref.safe_path(out, name), digest)
    need({path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE} == set(seal['files']), 'unsealed output')
    for row in rows:
        need(set(row['paths']) == {'prediction', 'probability', 'sample', 'adaptation_state', 'weights', 'checks'}
             and all(seal['files'][path] == row['sha256'][key] for key, path in row['paths'].items()), 'scene member binding')
        with np.load(str(out / row['paths']['prediction']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['pred'].shape == (5, row['points'])
                 and data['pred'].dtype == np.uint8 and np.all(data['pred'] < CLASSES)
                 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction schema')
        with np.load(str(out / row['paths']['probability']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'prob', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['prob'].shape == (5, row['points'], CLASSES)
                 and data['prob'].dtype == np.float32 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)),
                 'full probability schema')
    return seal


class Terminal:
    def __init__(self, out, mode, started=None):
        self.out, self.mode = Path(out), mode
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[mode]
        self.expired, self.finished = threading.Event(), threading.Event()
        self.lock = threading.RLock()
        self.cost = dict(scenes=[], inner_budget_seconds=self.inner, outer_budget_seconds=self.outer)
        self.secondary = []
        self.torch = None
        self.completed_scenes = 0
        self.fit_count = 0
        self.zero_lr_step_count = 0

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set()
            raise TimeoutError('soft-balance worker inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None, fragment_index=None, fragment_total=None):
        with self.lock:
            self.check()
            value = dict(status='running', mode=self.mode, phase=phase, index=index, total=total,
                         scene=scene, branch=branch, fragment_index=fragment_index, fragment_total=fragment_total,
                         elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True)
            write_json(self.out / 'run.json', value, replace=True)
            print('[SOFT]', phase, index, '/', total, scene or '', branch or '', flush=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', mode=self.mode,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally:
                os._exit(2)

    def capture_peak(self):
        if self.torch is not None:
            self.cost.update(peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated(0)),
                             peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved(0)))

    def finish(self, result, error, ref=None):
        if error is None:
            try:
                self.check(); verify_output(self.out, self.mode, ref)
                n = 1 if self.mode == 'smoke' else 12
                need(result.get('scene_count') == n and result.get('fit_count') == 3*n
                     and result.get('zero_lr_step_count') == n, 'incomplete scene updates')
            except BaseException as problem:
                error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, mode=self.mode, scene_count=result.get('scene_count', self.completed_scenes),
                       fit_count=result.get('fit_count', self.fit_count),
                       zero_lr_step_count=result.get('zero_lr_step_count', self.zero_lr_step_count),
                       query_labels_read=False, prediction_seal_sha256=result.get('prediction_seal_sha256'),
                       engineering_passed=ok, elapsed_seconds=time.monotonic()-self.started,
                       evaluation_performed=False, formal_eligible=False, method_success=False,
                       automatic_next_stage=False, secondary_errors=self.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'):
                write_json(self.out / name, summary, replace=True)
        finally:
            self.finished.set()
        return ok


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    expected = dict(reference_worker=REFERENCE_SHA, protocol=PROTOCOL_SHA, scene_plan=PLAN_SHA,
                    source_cache_seal=CACHE_SHA, extractor=EXTRACTOR_SHA, config=CONFIG_SHA, checkpoint=CHECKPOINT_SHA)
    need(all(getattr(args, key + '_sha256') == value for key, value in expected.items()), 'fixed CLI SHA mismatch')
    paths = {key: Path(getattr(args, key)) for key in ('reference_worker', 'operators', 'protocol',
                                                       'scene_plan', 'extractor', 'config', 'checkpoint')}
    paths['worker'] = Path(__file__)
    hashes = {key: getattr(args, key + '_sha256') for key in paths}
    need(all(isinstance(v, str) and len(v) == 64 for v in hashes.values()), 'input SHA syntax')
    for key, path in paths.items():
        check(); need(sha(path) == hashes[key], 'input SHA mismatch: ' + key)
    for path in list(paths.values()) + [Path(args.source_cache_dir)]:
        target, value = out.resolve(), path.resolve()
        need(target != value and target not in value.parents and value not in target.parents, 'output overlaps input')
    ref = load_module(paths['reference_worker'], REFERENCE_SHA, '_soft_balance_reference_worker')
    rows = ref.validate_plan(read_json(paths['scene_plan']))
    plan = read_json(paths['scene_plan']); data_root = Path(plan['data_root']).resolve()
    need(out.resolve() != data_root and out.resolve() not in data_root.parents and data_root not in out.resolve().parents,
         'output overlaps geometry data')
    cache = ref.verify_cache(args.source_cache_dir, CACHE_SHA, rows, check)
    selected = [row for row in rows if args.mode == 'full' or row['scene'] == 'scene0081_00']
    need(len(selected) == (1 if args.mode == 'smoke' else 12), 'selected scene count')
    for row in selected:
        for key in ref.GEOMETRY:
            check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
    for relative, digest in ref.SOURCE_SHA.items():
        check(); ref.bind(ref.ROOT / relative, digest)
    terminal.progress('load_source', 0, len(selected))
    tick = time.perf_counter()
    extractor, io, ops, torch, collate, runtime = ref.load_source(args, selected)
    terminal.torch = torch
    terminal.cost['source_model_load_seconds'] = time.perf_counter()-tick
    need(extractor.data_root.resolve() == data_root, 'source/plan data root mismatch')
    need(callable(getattr(ops, 'build_weights', None)) and callable(getattr(ops, 'fragment_weights', None)), 'soft operator API')
    registration = Path(extractor.support_manifest['path']); ref.bind(registration, ref.REGISTRATION_SHA)
    write_json(out / 'runtime.json', runtime)
    inputs = dict(hashes, source_cache=CACHE_SHA)
    write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=ref.SEED,
               source_sha256=ref.SOURCE_SHA, registration_sha256=ref.REGISTRATION_SHA,
               model_state_sha256=MODEL_SHA, query_labels_read=False))
    initial_rng = ref.capture_rng(torch, True); initial_state = ops.state_fingerprint(extractor.model)
    initial_backend = ref.backend_state(torch)
    cache_records = {row['scene']: row for row in cache['scenes']}
    records = []
    for index, row in enumerate(selected):
        scene = row['scene']; terminal.progress('scene', index, len(selected), scene)
        cost = dict(scene=scene, phase='start', wall_started=time.perf_counter()); terminal.cost['scenes'].append(cost)
        for key in ref.GEOMETRY:
            check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        tick = time.perf_counter()
        historical = ref.load_historical(args.source_cache_dir, cache_records[scene], check)
        cost['historical_cache_read_seconds'] = time.perf_counter()-tick
        def scene_progress(phase, branch, fragment_index, fragment_total):
            terminal.progress(phase, index, len(selected), scene, branch, fragment_index, fragment_total)
        result = scene_run(ref, extractor, io, ops, torch, collate, scene, cache_records[scene]['points'], check, cost, scene_progress)
        for key in ref.GEOMETRY:
            check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        records.append(save_scene(out, scene, result, historical, cost, check))
        cost['wall_seconds'] = time.perf_counter()-cost.pop('wall_started')
        terminal.completed_scenes += 1; terminal.fit_count += 3; terminal.zero_lr_step_count += 1
        terminal.progress('scene_predictions', index+1, len(selected), scene)
        del result, historical
    need(ops.state_fingerprint(extractor.model) == initial_state and extractor.sha256_model() == MODEL_SHA
         and ref.rng_equal(initial_rng, ref.capture_rng(torch, True)) and ref.backend_state(torch) == initial_backend,
         'worker final model/RNG/backend mismatch')
    for key, path in paths.items():
        check(); need(sha(path) == hashes[key], 'input changed: ' + key)
    ref.bind(registration, ref.REGISTRATION_SHA)
    for relative, digest in ref.SOURCE_SHA.items():
        check(); ref.bind(ref.ROOT / relative, digest)
    ref.bind(Path(args.source_cache_dir) / 'cache_seal.json', CACHE_SHA)
    for row in selected:
        for key in ref.GEOMETRY:
            check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
    terminal.capture_peak()
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started, reference_included=True,
        no_amp=True, no_automatic_oom_fallback=True, forward_passes_per_scene=9, backward_passes_per_scene=4,
        adaptation_updates_per_scene=3, zero_lr_updates_per_scene=1,
        single_soft_method_scope='source reference + gradient forward/backward + adapted evaluation: 3F/1B')
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE)
    check()
    seal = dict(schema_version=1, status='sealed', mode=args.mode, branches=list(BRANCHES),
                inputs=inputs, scene_predictions=records, files={name: sha(out / name) for name in files},
                query_labels_read=False, evaluation_performed=False, formal_eligible=False)
    write_json(out / 'prediction_seal.json', seal)
    verify_output(out, args.mode, ref)
    return dict(scene_count=len(records), fit_count=terminal.fit_count, zero_lr_step_count=terminal.zero_lr_step_count,
                prediction_seal_sha256=sha(out / 'prediction_seal.json'))


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('smoke', 'full'), required=True)
    for key in ('reference-worker', 'reference-worker-sha256', 'operators', 'operators-sha256',
                'protocol', 'protocol-sha256', 'scene-plan', 'scene-plan-sha256', 'source-cache-dir',
                'source-cache-seal-sha256', 'extractor', 'extractor-sha256', 'config', 'config-sha256',
                'checkpoint', 'checkpoint-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.mode, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start()
    result, error, ref = {}, None, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
        ref = load_module(args.reference_worker, REFERENCE_SHA, '_soft_balance_verify_worker')
    except BaseException as problem:
        error = TimeoutError('soft-balance worker inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
        try:
            terminal.capture_peak()
        except BaseException as secondary:
            terminal.secondary.append('peak memory: ' + repr(secondary))
        try:
            terminal.cost['completed_nonzero_steps'] = sum(
                arm.get('gradient_pass', {}).get('update_steps', 0)
                for scene_cost in terminal.cost['scenes'] for label in ('entropy_full', 'entropy_half', 'soft_balance')
                for arm in (scene_cost.get(label, {}),))
            terminal.cost['completed_zero_lr_steps'] = sum(
                scene_cost.get('zero_update', {}).get('gradient_pass', {}).get('update_steps', 0)
                for scene_cost in terminal.cost['scenes'])
            terminal.fit_count = terminal.cost['completed_nonzero_steps']
            terminal.zero_lr_step_count = terminal.cost['completed_zero_lr_steps']
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, ref)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
