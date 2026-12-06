#!/usr/bin/env python3
"""Stream frozen-source predictions for the fixed six-branch protocol."""
import time
_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
BUDGETS = {'smoke': (600, 630), 'full': (10800, 10830)}
SMOKE_SCENE = 'scene0081_00'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
SELECTION_JSON_SHA = '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
MODELS_SHA = 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
FIXED = dict(plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    protocol='39f19d777e1dd8da2797193c56196e26e1683cacf1216510e87f41d110330be2',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    runtime_worker='72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39')
CALIBRATION_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RIDGE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
OLD_PROTOCOL = '16ffc5d7c8ee25fc07fc333ddbdd413d51c40d2f6880026f8e65f715f0306521'
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json', 'failure_cost.json'}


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
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), 'invalid SHA')
    need(sha(path) == expected, 'SHA mismatch: ' + str(path))


def module_at(path, expected, name):
    bind(path, expected)
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'module import failed')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(path, expected)
    return module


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


def write_npz(path, values):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in values.values()), 'unsafe NPZ')
    with Path(path).open('xb') as stream:
        np.savez(stream, **values); stream.flush(); os.fsync(stream.fileno())


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def load_selection(root, adapter, ref, check):
    path = ref.safe_path(root, 'selection_seal.json')
    bind(path, SELECTION_SHA)
    seal = read_json(path)
    inputs = seal['inputs']
    need(all(inputs.get(k) == v for k, v in dict(protocol=OLD_PROTOCOL, core=FIXED['core'],
         worker=FIXED['adapter_worker'], cache_worker=FIXED['cache_worker'],
         runtime_worker=FIXED['runtime_worker'], old_selection_seal=adapter.OLD_SEAL).items()),
         'selection producer identity')
    need(seal['files'].get('selection.json') == SELECTION_JSON_SHA and seal['files'].get('models.npz') == MODELS_SHA,
         'selection artifact identity')
    selection, models, actual = adapter.verify_selection(root, SELECTION_SHA, inputs, ref, check)
    need(actual == seal, 'selection seal changed')
    for variant, temperature in (('raw', 0.06221638386260307), ('l2', 0.06341495690692206),
                                 ('cl2', 0.06721418799008673)):
        row = selection['variants'][variant]
        need(row['lambda_rel'] == .01 and row['alpha'] == .4 and row['temperature'] == temperature,
             'fixed selection parameters')
    need(selection['winner']['variant'] == 'cl2' and selection['fit_count'] == 1148
         and selection['temperature_fit_count'] == 6, 'fixed selection winner/cost')
    return selection, models, seal


def rebind_selection(root, seal, ref, check):
    bind(ref.safe_path(root, 'selection_seal.json'), SELECTION_SHA)
    for name, digest in seal['files'].items():
        if name != 'support_oof.npz':
            check(); bind(ref.safe_path(root, name), digest)
    bind(ref.safe_path(root, 'selection_seal.json'), SELECTION_SHA)


def save_scene(out, scene, extracted, geometry, selection, models, adapter, core, torch, terminal, device):
    start = time.perf_counter()
    query = {k: extracted[k] for k in ('point_id', 'coord', 'feat', 'prob')}
    probs, pred, checks, cost = adapter.predict_scene(query, selection, models, core, torch, terminal.check, device)
    n = len(query['point_id'])
    need(sys.byteorder == 'little' and probs.dtype == np.float32 and probs.flags.c_contiguous
         and probs.shape == (6, n, 57) and pred.dtype == np.uint8 and pred.shape == (6, n)
         and np.array_equal(pred, probs.argmax(axis=2).astype(np.uint8)), 'prediction axes')
    need(checks['source_model_forward_executed'] is False and checks['selected_branch'] == 'cl2_linear'
         and checks['source_zero_exact'] and checks['selected_exact']
         and probs[0].tobytes() == probs[1].tobytes() and probs[4].tobytes() == probs[5].tobytes(), 'branch identity')
    hashes = {name: hashlib.sha256(memoryview(probs[i]).cast('B')).hexdigest() for i, name in enumerate(BRANCHES)}
    info = dict(adapter_checks=checks, source_extraction=extracted['checks'], probability_sha256=hashes,
                probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57]),
                geometry_sha256=geometry, full_probability_saved=False, source_model_forward_executed=True, query_labels_read=False)
    paths = dict(prediction='predictions_'+scene+'.npz', sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json')
    tick = time.perf_counter(); terminal.check()
    write_npz(out/paths['prediction'], dict(scene=np.asarray(scene), point_id=query['point_id'].copy(), pred=pred, branches=np.asarray(BRANCHES)))
    write_npz(out/paths['sample'], dict(scene=np.asarray(scene), point_id=query['point_id'][:16].copy(), prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    write_json(out/paths['checks'], info)
    cost['save_seconds'] = time.perf_counter()-tick; cost['prediction_wall_seconds'] = time.perf_counter()-start
    terminal.check()
    return dict(scene=scene, points=n, paths=paths, sha256={k: sha(out/v) for k, v in paths.items()},
                invalid_feature_count=checks['invalid_feature_count']), cost


def scene_loop(out, rows, extractor, io, seed, selection, models, adapter, core, torch, terminal, ref, full, device='cuda:0'):
    records = []
    for index, row in enumerate(rows):
        started = time.perf_counter(); scene = row['scene']
        attempted, completed = terminal.forward_attempted, terminal.forward_completed
        terminal.cost['active_scene'] = dict(scene=scene, status='running')
        terminal.progress('scene', index, len(rows), scene)
        tick = time.perf_counter(); geometry = full.verify_geometry(row, ref, terminal.check)
        geom_before = time.perf_counter()-tick
        before = extractor.sha256_model(); need(before == MODEL_SHA, 'source state before scene')
        def pre_hook(_module, _inputs):
            terminal.check(); terminal.forward_attempted += 1; terminal.source_forward_executed = True
            terminal.cost['active_scene'].update(source_forward_attempted=terminal.forward_attempted-attempted,
                source_forward_fragment_calls=terminal.forward_completed-completed)
        def post_hook(_module, _inputs, _output):
            terminal.forward_completed += 1
            terminal.cost['active_scene']['source_forward_fragment_calls'] = terminal.forward_completed-completed
            terminal.progress('fragment', index, len(rows), scene, terminal.forward_completed-completed)
        pre = extractor.model.register_forward_pre_hook(pre_hook)
        post = extractor.model.register_forward_hook(post_hook)
        try:
            tick = time.perf_counter(); extracted = extractor.extract_scene(scene, split='val')
            extract_time = time.perf_counter()-tick
        finally:
            pre.remove(); post.remove()
            active_error = sys.exc_info()[0] is not None
            try:
                after = extractor.sha256_model()
                need(after == before == MODEL_SHA, 'source state after scene')
            except BaseException as error:
                terminal.secondary.append('source state after scene '+scene+': '+repr(error))
                if not active_error:
                    raise
            if active_error:
                try:
                    need(full.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed during failed extraction')
                except BaseException as error:
                    terminal.secondary.append('geometry after failed scene '+scene+': '+repr(error))
        query = full.validate_extraction(extracted, scene, seed, io)
        need(len(query['point_id']) == row['points'], 'geometry point count')
        tick = time.perf_counter()
        need(full.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed')
        geom_after = time.perf_counter()-tick
        fragments = terminal.forward_completed-completed
        need(fragments == terminal.forward_attempted-attempted == extracted['timings']['fragments'], 'fragment hook counts')
        record, cost = save_scene(out, scene, extracted, geometry, selection, models, adapter, core, torch, terminal, device)
        cost.update(scene=scene, extraction_wall_seconds=extract_time, extractor_timings=extracted['timings'],
            geometry_verify_before_seconds=geom_before, geometry_verify_after_seconds=geom_after,
            source_forward_fragment_calls=fragments, source_model_state_before=before, source_model_state_after=after,
            scene_wall_seconds=time.perf_counter()-started)
        terminal.cost['scenes'].append(cost); terminal.completed_scenes += 1
        terminal.cost.pop('active_scene', None); records.append(record)
        terminal.progress('scene_predictions', index+1, len(rows), scene)
    return records


def verify_output(out, stage, seed, inputs, scenes, ref):
    out = Path(out); seal = read_json(out/'prediction_seal.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('seed') == seed and seal.get('inputs') == inputs and seal.get('branches') == list(BRANCHES)
         and seal.get('scenes') == scenes and seal.get('selection_seal') == SELECTION_SHA
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True, 'seal identity')
    files, records = seal['files'], seal['scene_predictions']
    expected = {'input_identity.json', 'runtime.json', 'cost.json'} | {prefix+s+suffix for s in scenes for prefix, suffix in
        (('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json'))}
    need(set(files) == expected and len(files) == 3*len(scenes)+3 and
         {p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == expected
         and [r['scene'] for r in records] == scenes, 'sealed inventory')
    for name, digest in files.items():
        ref.bind(ref.safe_path(out, name), digest)
    for row in records:
        n = row['points']; m = min(n, 16); paths = row['paths']
        need(set(paths) == {'prediction', 'sample', 'checks'} and all(files[v] == row['sha256'][k] for k, v in paths.items()), 'record identity')
        pred = ref.checked_npz(ref.safe_path(out, paths['prediction']), files[paths['prediction']])
        sample = ref.checked_npz(ref.safe_path(out, paths['sample']), files[paths['sample']])
        need(set(pred) == {'scene', 'point_id', 'pred', 'branches'} and set(sample) == {'scene', 'point_id', 'prob', 'branches'}
             and str(pred['scene']) == str(sample['scene']) == row['scene']
             and tuple(pred['branches']) == tuple(sample['branches']) == BRANCHES
             and pred['point_id'].dtype == sample['point_id'].dtype == np.int64
             and np.array_equal(pred['point_id'], np.arange(n)) and np.array_equal(sample['point_id'], np.arange(m))
             and pred['pred'].dtype == np.uint8 and pred['pred'].shape == (6, n) and np.all(pred['pred'] < 57)
             and sample['prob'].dtype == np.float32 and sample['prob'].shape == (6, m, 57)
             and np.array_equal(sample['prob'].argmax(2), pred['pred'][:, :m]), 'saved axes')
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
            self.expired.set(); raise TimeoutError('inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, fragment_index=None):
        with self.lock:
            self.check()
            write_json(self.out/'progress.json', dict(status='running', stage=self.stage, seed=self.seed, phase=phase,
                index=index, total=total, scene=scene, fragment_index=fragment_index,
                source_forward_fragment_calls=self.forward_completed, elapsed_seconds=time.monotonic()-self.started,
                query_labels_read=False), replace=True)
            print('[FEATURE-FULL]', self.seed, phase, index, '/', total, scene or '', fragment_index or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try: write_json(self.out/'timeout.json', dict(status='timeout', stage=self.stage, seed=self.seed, cleanup_incomplete=True))
            finally: os._exit(2)


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    need(args.stage != 'smoke' or args.seed == SEEDS[0], 'smoke requires first seed')
    paths = {key: Path(getattr(args, key)) for key in FIXED}
    paths['worker'] = Path(__file__)
    inputs = dict(FIXED, worker=args.worker_sha256)
    for key, path in paths.items():
        check(); bind(path, inputs[key]); need(not overlaps(out, path), 'output overlaps immutable input')
    need(not overlaps(out, args.selection_dir), 'output overlaps selection')
    full = module_at(paths['full_reference'], FIXED['full_reference'], '_feature_full_reference')
    ref = module_at(paths['cache_worker'], FIXED['cache_worker'], '_feature_full_cache')
    runtime = module_at(paths['runtime_worker'], FIXED['runtime_worker'], '_feature_full_runtime')
    adapter = module_at(paths['adapter_worker'], FIXED['adapter_worker'], '_feature_full_adapter')
    plan = read_json(paths['plan']); rows = full.validate_plan(plan)
    need(not overlaps(out, plan['data_root']), 'output overlaps query data')
    rows = rows if args.stage == 'full' else [row for row in rows if row['scene'] == SMOKE_SCENE]
    scenes = [row['scene'] for row in rows]
    need(len(rows) == (312 if args.stage == 'full' else 1), 'scene count')
    need(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES') == '1', 'GPU1 identity')
    import torch
    terminal.torch = torch
    with full.preserve_runtime(torch, terminal):
        with runtime.runtime_scope(torch, terminal, device='cuda:0'):
            core = module_at(paths['core'], FIXED['core'], '_feature_full_core')
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
            need(not overlaps(out, core.calibration.__file__) and not overlaps(out, core.calibration._core.__file__), 'output overlaps dependency')
            io = module_at(paths['extractor'], FIXED['extractor'], '_feature_full_extractor')
            selection, models, selection_seal = load_selection(args.selection_dir, adapter, ref, check)
            inputs.update(selection_seal=SELECTION_SHA, selection_files=selection_seal['files'], selection_inputs=selection_seal['inputs'])
            tick = time.perf_counter()
            extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=args.seed)
            need(extractor.support_manifest['sha256'] == REGISTRATION_SHA, 'registration identity')
            extractor._ensure_model()
            need(len(extractor.model.state_dict()) == 494 and not extractor.model.training
                 and all(not p.requires_grad for p in extractor.model.parameters()) and extractor.sha256_model() == MODEL_SHA,
                 'strict frozen model state')
            terminal.cost['model_load_and_hash_seconds'] = time.perf_counter()-tick
            terminal.runtime.update(computation='FP32 source; FP64 scores and fusion', inference_seed=args.seed,
                source_checkpoint_sha256=FIXED['checkpoint'], source_model_state_sha256=MODEL_SHA,
                source_model_state_tensor_count=494, source_model_loaded=True, physical_gpu=1)
            records = scene_loop(out, rows, extractor, io, args.seed, selection, models, adapter, core, torch, terminal, ref, full)
            need(terminal.source_forward_executed is True, 'source forward not executed')
            write_json(out/'input_identity.json', dict(inputs=inputs, inference_seed=args.seed, source_model_state_sha256=MODEL_SHA,
                source_model_saw_support=True, support_point_labels_read=False, support_registration_metadata_read=True,
                query_labels_read=False, shared_source_extraction_for_all_branches=True, historical_validation_exposure=True,
                blind_test=False, training_test_rng_bitwise_reproduced=False, physical_gpu=1,
                source_model_forward_executed=terminal.source_forward_executed))
            need(extractor.sha256_model() == MODEL_SHA, 'source state changed')
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    need(not terminal.secondary, 'runtime restoration failed')
    terminal.runtime.update(source_forward_executed=terminal.source_forward_executed, source_model_forward_executed=terminal.source_forward_executed)
    write_json(out/'runtime.json', terminal.runtime)
    for key, path in paths.items(): check(); bind(path, inputs[key])
    bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    rebind_selection(args.selection_dir, selection_seal, ref, check)
    historical_cost = read_json(ref.safe_path(args.selection_dir, 'cost.json'))
    rebind_selection(args.selection_dir, selection_seal, ref, check)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started, fit_count=0,
        closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=terminal.source_forward_executed, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, batch_size=1024, amp=False, tf32=False,
        full_probability_saved=False, historical_support_solve_count=1148, historical_support_temperature_fit_count=6,
        historical_selection_cost=historical_cost, prior_cost_scope='historical support and raw costs excluded from current joint wall time')
    write_json(out/'cost.json', terminal.cost)
    files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE)
    check()
    seal = dict(schema_version=1, status='sealed', stage=args.stage, seed=args.seed, inputs=inputs,
        files={name: sha(out/name) for name in files}, branches=list(BRANCHES), scenes=scenes, scene_predictions=records,
        query_labels_read=False, evaluation_performed=False, formal_eligible=False, no_full_probability_saved=True, selection_seal=SELECTION_SHA)
    write_json(out/'prediction_seal.json', seal)
    verify_output(out, args.stage, args.seed, inputs, scenes, ref)
    rebind_selection(args.selection_dir, selection_seal, ref, check)
    for key, path in paths.items(): check(); bind(path, inputs[key])
    return dict(scene_count=len(records), selection_seal_sha256=SELECTION_SHA,
                prediction_seal_sha256=sha(out/'prediction_seal.json'))


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=tuple(BUDGETS)); ap.add_argument('--seed', required=True, type=int, choices=SEEDS)
    for key in ('plan', 'protocol', 'worker-sha256', 'extractor', 'config', 'checkpoint', 'full-reference',
                'cache-worker', 'runtime-worker', 'adapter-worker', 'core', 'selection-dir', 'out-dir'):
        ap.add_argument('--'+key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    for key in FIXED:
        need(not overlaps(out, getattr(args, key)), 'output overlaps immutable input')
    need(not overlaps(out, args.selection_dir) and not overlaps(out, __file__), 'output overlaps immutable input')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, args.seed, _ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started, fit_count=0,
                closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
                source_model_forward_executed=terminal.source_forward_executed, source_forward_attempted=terminal.forward_attempted,
                source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False)
            write_json(out/'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel(); ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, engineering_passed=ok, stage=args.stage, seed=args.seed,
            scene_count=result.get('scene_count', terminal.completed_scenes), fit_count=0, closed_form_solve_count=0,
            temperature_fit_count=0, source_model_update_count=0, source_model_forward_executed=terminal.source_forward_executed,
            source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed,
            query_labels_read=False, evaluation_performed=False, formal_eligible=False, automatic_next_stage=False,
            elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(out/name, summary, replace=True)
        finally: terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
