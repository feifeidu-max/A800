#!/usr/bin/env python3
"""Run registered frozen-source six-branch predictions and seal their outputs."""
import time
_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import os
from pathlib import Path
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
BRANCH_BY_VARIANT = {'raw': 'original_linear', 'l2': 'l2_linear', 'cl2': 'cl2_linear'}
SEEDS = (20261106, 20261107)
SMOKE_SCENE = 'scene0081_00'
BUDGETS = {'smoke': (600, 630), 'full': (10800, 10830)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json', 'failure_cost.json'}
CORE_SHA = '19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39'
ADAPTER_SHA = '38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
FULL_REFERENCE_SHA = 'dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9'
CACHE_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
CALIBRATION_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RIDGE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def expected_branch(selection):
    winner = selection['winner']
    if winner['alpha'] == 0:
        need(winner['variant'] is None, 'source winner variant')
        return 'source'
    need(winner['variant'] in BRANCH_BY_VARIANT, 'winner variant')
    return BRANCH_BY_VARIANT[winner['variant']]


def validate_source(extractor, entry, seed, plan):
    need(extractor.regis == entry['regis'] and extractor.shot == 5 and extractor.seed == seed
         and extractor.num_classes == 57 and extractor.num_base == 12, 'extractor registration identity')
    need(extractor.support_manifest['sha256'] == entry['registration_sha256'], 'registration identity')
    need(Path(extractor.data_root).resolve() == Path(plan['data_root']).resolve(), 'data root mismatch')
    extractor._ensure_model()  # FrozenExtractor strict-loads all keys, then freezes and evals.
    verify_source(extractor, entry)


def verify_source(extractor, entry):
    need(extractor.model is not None and not extractor.model.training
         and len(extractor.model.state_dict()) == 494
         and all(not parameter.requires_grad for parameter in extractor.model.parameters())
         and extractor.sha256_model() == entry['model_state_sha256'], 'frozen model state identity')


def save_scene(out, scene, extracted, geometry, selection, models, adapter, core, torch, terminal, common, device):
    query = {k: extracted[k] for k in ('point_id', 'coord', 'feat', 'prob')}
    started = time.perf_counter()
    probs, pred, checks, cost = adapter.predict_scene(query, selection, models, core, torch, terminal.check, device=device)
    n = len(query['point_id']); selected = expected_branch(selection); selected_index = BRANCHES.index(selected)
    need(sys.byteorder == 'little' and probs.dtype == np.float32 and probs.flags.c_contiguous
         and probs.shape == (6, n, 57) and np.isfinite(probs).all()
         and np.all((probs >= 0) & (probs <= 1))
         and np.allclose(probs.sum(axis=2, dtype=np.float64), 1., rtol=0, atol=1e-5)
         and pred.dtype == np.uint8 and pred.shape == (6, n)
         and np.array_equal(pred, probs.argmax(axis=2).astype(np.uint8)), 'prediction axes or probabilities')
    need(checks.get('source_model_forward_executed') is False and checks.get('query_labels_read') is False
         and checks.get('model_parameters_unchanged') is True and checks.get('source_zero_exact') is True
         and checks.get('selected_exact') is True and checks.get('selected_branch') == selected
         and probs[0].tobytes() == probs[1].tobytes()
         and probs[5].tobytes() == probs[selected_index].tobytes(), 'branch copy identity')
    hashes = {name: hashlib.sha256(memoryview(probs[i]).cast('B')).hexdigest() for i, name in enumerate(BRANCHES)}
    info = dict(adapter_checks=checks, source_extraction=extracted['checks'], probability_sha256=hashes,
                probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57]),
                geometry_sha256=geometry, full_probability_saved=False, source_model_forward_executed=True,
                query_labels_read=False)
    paths = dict(prediction='predictions_'+scene+'.npz', sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json')
    tick = time.perf_counter(); terminal.check()
    common.write_npz(out/paths['prediction'], dict(scene=np.asarray(scene), point_id=query['point_id'].copy(),
                                                    pred=pred, branches=np.asarray(BRANCHES)))
    common.write_npz(out/paths['sample'], dict(scene=np.asarray(scene), point_id=query['point_id'][:16].copy(),
                                                prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    common.write_json(out/paths['checks'], info)
    cost['save_seconds'] = time.perf_counter()-tick
    cost['prediction_wall_seconds'] = time.perf_counter()-started
    terminal.check()
    return dict(scene=scene, points=n, paths=paths, sha256={k: common.sha(out/v) for k, v in paths.items()},
                invalid_feature_count=checks['invalid_feature_count']), cost


def scene_loop(out, rows, extractor, io, seed, selection, models, adapter, core, torch, terminal, common, full_ref, ref, entry, device='cuda:0'):
    records = []
    for index, row in enumerate(rows):
        scene = row['scene']; start = time.perf_counter()
        attempted, completed = terminal.forward_attempted, terminal.forward_completed
        terminal.cost['active_scene'] = dict(scene=scene, status='running')
        terminal.progress('scene', index, len(rows), scene)
        tick = time.perf_counter(); geometry = full_ref.verify_geometry(row, ref, terminal.check)
        before_geometry_seconds = time.perf_counter()-tick
        verify_source(extractor, entry)
        def pre_hook(_module, _inputs):
            terminal.check(); terminal.forward_attempted += 1
            terminal.cost['active_scene']['source_forward_attempted'] = terminal.forward_attempted-attempted
        def post_hook(_module, _inputs, _output):
            terminal.forward_completed += 1
            terminal.cost['active_scene']['source_forward_fragment_calls'] = terminal.forward_completed-completed
            terminal.progress('fragment', index, len(rows), scene, terminal.forward_completed-completed)
        pre = extractor.model.register_forward_pre_hook(pre_hook)
        post = extractor.model.register_forward_hook(post_hook)
        try:
            tick = time.perf_counter(); extracted = extractor.extract_scene(scene, split='val')
            extraction_seconds = time.perf_counter()-tick
        finally:
            pre.remove(); post.remove()
            active_error = sys.exc_info()[0] is not None
            try:
                verify_source(extractor, entry)
                need(full_ref.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed during extraction')
            except BaseException as error:
                terminal.secondary.append('scene post-extraction integrity: '+repr(error))
                if not active_error:
                    raise
        query = full_ref.validate_extraction(extracted, scene, seed, io)
        need(len(query['point_id']) == row['points'], 'query point count differs from plan')
        fragments = terminal.forward_completed-completed
        need(type(extracted['timings']['fragments']) is int and fragments > 0
             and fragments == terminal.forward_attempted-attempted == extracted['timings']['fragments'], 'source fragment hook count')
        tick = time.perf_counter()
        need(full_ref.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed before prediction')
        after_geometry_seconds = time.perf_counter()-tick
        record, cost = save_scene(out, scene, extracted, geometry, selection, models, adapter, core, torch, terminal, common, device)
        verify_source(extractor, entry)
        need(full_ref.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed during prediction')
        cost.update(scene=scene, extraction_wall_seconds=extraction_seconds, extractor_timings=extracted['timings'],
                    geometry_verify_before_seconds=before_geometry_seconds, geometry_verify_after_seconds=after_geometry_seconds,
                    source_forward_fragment_calls=fragments, source_model_state_before=entry['model_state_sha256'],
                    source_model_state_after=entry['model_state_sha256'], scene_wall_seconds=time.perf_counter()-start)
        terminal.cost['scenes'].append(cost); terminal.completed_scenes += 1
        terminal.cost.pop('active_scene', None); records.append(record)
        terminal.progress('scene_predictions', index+1, len(rows), scene)
    return records


def verify_output(out, stage, regis, seed, inputs, scenes, selection_sha, common):
    seal = common.read_json(out/'prediction_seal.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('regis') == regis and seal.get('seed') == seed and seal.get('inputs') == inputs
         and seal.get('branches') == list(BRANCHES) and seal.get('scenes') == scenes
         and seal.get('selection_seal') == selection_sha and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False
         and seal.get('no_full_probability_saved') is True, 'prediction seal identity')
    records, files = seal['scene_predictions'], seal['files']
    expected = {'input_identity.json', 'runtime.json', 'cost.json'}
    need([r['scene'] for r in records] == scenes, 'scene inventory')
    for row in records:
        scene, n, paths = row['scene'], row['points'], row['paths']
        need(type(n) is int and n > 0 and paths == dict(prediction='predictions_'+scene+'.npz',
             sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json'), 'scene path identity')
        expected.update(paths.values())
        need(set(row['sha256']) == set(paths) and all(files.get(v) == row['sha256'][k] for k, v in paths.items()), 'scene hashes')
    need(len(files) == (939 if stage == 'full' else 6) and set(files) == expected
         and {p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == expected, 'sealed member inventory')
    for name, digest in files.items():
        common.bind(common.safe_path(out, name), digest)
    for row in records:
        n = row['points']; m = min(16, n); paths = row['paths']
        pred = common.checked_npz(common.safe_path(out, paths['prediction']), files[paths['prediction']])
        sample = common.checked_npz(common.safe_path(out, paths['sample']), files[paths['sample']])
        need(set(pred) == {'scene', 'point_id', 'pred', 'branches'} and set(sample) == {'scene', 'point_id', 'prob', 'branches'}
             and str(pred['scene']) == str(sample['scene']) == row['scene']
             and tuple(pred['branches']) == tuple(sample['branches']) == BRANCHES
             and pred['point_id'].dtype == sample['point_id'].dtype == np.int64
             and np.array_equal(pred['point_id'], np.arange(n, dtype=np.int64))
             and np.array_equal(sample['point_id'], np.arange(m, dtype=np.int64))
             and pred['pred'].dtype == np.uint8 and pred['pred'].shape == (6, n) and np.all(pred['pred'] < 57)
             and sample['prob'].dtype == np.float32 and sample['prob'].shape == (6, m, 57)
             and np.isfinite(sample['prob']).all() and np.array_equal(sample['prob'].argmax(2), pred['pred'][:, :m]), 'saved prediction axes')
    return seal


class Terminal:
    def __init__(self, out, stage, regis, seed, started, common=None):
        self.out, self.stage, self.regis, self.seed, self.started = out, stage, regis, seed, started
        self.common = common
        self.inner, self.outer = BUDGETS[stage]
        self.expired, self.finished, self.lock = threading.Event(), threading.Event(), threading.RLock()
        self.cost = dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[])
        self.runtime, self.secondary = {}, []
        self.completed_scenes = self.forward_attempted = self.forward_completed = 0

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, fragment_index=None):
        with self.lock:
            self.check()
            if self.common is not None:
                self.common.write_json(self.out/'progress.json', dict(status='running', stage=self.stage, regis=self.regis,
                    seed=self.seed, phase=phase, index=index, total=total, scene=scene, fragment_index=fragment_index,
                    source_forward_fragment_calls=self.forward_completed, query_labels_read=False,
                    elapsed_seconds=time.monotonic()-self.started), replace=True)
            print('[REGISTERED-FULL]', self.regis, self.seed, phase, index, '/', total, scene or '', fragment_index or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            os._exit(2)


def execute(args, terminal, common):
    check, out = terminal.check, terminal.out
    ctx = common.load_context(args, 'full', check)
    entry, paths = ctx['entry'], ctx['paths']
    need(not common.overlaps(out, args.selection_dir), 'output overlaps selection')
    plan, rows = common.load_plan(ctx, check)
    need(not common.overlaps(out, plan['data_root']), 'output overlaps dataset')
    if args.stage == 'smoke':
        need(args.seed == SEEDS[0], 'smoke requires first seed')
        rows = [row for row in rows if row['scene'] == SMOKE_SCENE]
    need(len(rows) == (312 if args.stage == 'full' else 1), 'scene count')
    selection, models, selection_seal = common.load_selection(ctx, args.selection_dir, args.selection_seal_sha256, check)
    select = common.module_at(paths['select'], common.path_sha(ctx, 'select'), '_registered_select')
    select.validate_new_selection(selection, models, ctx)
    inputs = common.prediction_inputs(ctx, args.selection_seal_sha256, selection_seal)
    runtime = common.module_at(paths['runtime'], common.path_sha(ctx, 'runtime'), '_registered_runtime')
    full_ref = common.module_at(paths['full_reference'], common.path_sha(ctx, 'full_reference'), '_registered_full_reference')
    ref = common.module_at(paths['cache_worker'], common.path_sha(ctx, 'cache_worker'), '_registered_cache_reference')
    adapter = common.module_at(paths['adapter'], common.path_sha(ctx, 'adapter'), '_registered_adapter')
    io = common.module_at(paths['extractor'], common.path_sha(ctx, 'extractor'), '_registered_extractor')
    import torch
    with runtime.runtime_scope(torch, terminal, physical_gpu=entry['physical_gpu']):
        core = common.module_at(paths['core'], common.path_sha(ctx, 'core'), '_registered_feature_core')
        common.bind(core.calibration.__file__, CALIBRATION_SHA)
        common.bind(core.calibration._core.__file__, RIDGE_SHA)
        terminal.runtime.update(computation='FP32 frozen source, FP64 scores and fusion', inference_seed=args.seed,
                                source_model_state_sha256=entry['model_state_sha256'], source_model_loaded=False)
        tick = time.perf_counter()
        extractor = io.FrozenExtractor(entry['config_path'], entry['checkpoint_path'], device='cuda:0', seed=args.seed)
        validate_source(extractor, entry, args.seed, plan)
        terminal.runtime['source_model_loaded'] = True
        terminal.cost['model_load_and_hash_seconds'] = time.perf_counter()-tick
        records = scene_loop(out, rows, extractor, io, args.seed, selection, models, adapter, core, torch,
                             terminal, common, full_ref, ref, entry)
        need(terminal.forward_completed > 0 and terminal.forward_attempted == terminal.forward_completed, 'source forward evidence')
        verify_source(extractor, entry)
        common.bind(core.calibration.__file__, CALIBRATION_SHA)
        common.bind(core.calibration._core.__file__, RIDGE_SHA)
    need(not terminal.secondary, 'runtime restoration failed')
    common.rebind_context(ctx, check)
    common.rebind_seal(args.selection_dir, 'selection_seal.json', args.selection_seal_sha256,
                       selection_seal, check, skip=('support_oof.npz',))
    common.write_json(out/'input_identity.json', dict(inputs=inputs, inference_seed=args.seed, regis=args.regis,
        source_model_state_sha256=entry['model_state_sha256'], source_model_saw_support=True,
        support_point_labels_read=False, support_registration_metadata_read=True, query_labels_read=False,
        shared_source_extraction_for_all_branches=True, historical_validation_exposure=True, blind_test=False,
        training_test_rng_bitwise_reproduced=False, physical_gpu=entry['physical_gpu'], source_model_forward_executed=True))
    terminal.runtime.update(source_model_forward_executed=True, source_forward_executed=True)
    common.write_json(out/'runtime.json', terminal.runtime)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started, fit_count=0,
        closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=True, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, batch_size=1024,
        amp=False, tf32=False, full_probability_saved=False,
        historical_selection_cost=common.read_json(common.safe_path(args.selection_dir, 'cost.json')),
        prior_cost_scope='historical support and raw costs excluded from current joint wall time')
    common.write_json(out/'cost.json', terminal.cost)
    files = {p.name: common.sha(p) for p in out.iterdir() if p.is_file() and p.name not in MUTABLE}
    seal = dict(schema_version=1, status='sealed', stage=args.stage, regis=args.regis, seed=args.seed,
        inputs=inputs, files=files, branches=list(BRANCHES), scenes=[row['scene'] for row in rows],
        scene_predictions=records, query_labels_read=False, evaluation_performed=False, formal_eligible=False,
        no_full_probability_saved=True, selection_seal=args.selection_seal_sha256)
    check(); common.write_json(out/'prediction_seal.json', seal)
    verify_output(out, args.stage, args.regis, args.seed, inputs, seal['scenes'], args.selection_seal_sha256, common)
    common.rebind_context(ctx, check)
    common.rebind_seal(args.selection_dir, 'selection_seal.json', args.selection_seal_sha256,
                       selection_seal, check, skip=('support_oof.npz',))
    return common.sha(out/'prediction_seal.json')


def parser(common):
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_arguments(ap)
    ap.add_argument('--stage', required=True, choices=tuple(BUDGETS))
    ap.add_argument('--seed', required=True, type=int, choices=SEEDS)
    ap.add_argument('--selection-dir', required=True)
    ap.add_argument('--selection-seal-sha256', required=True)
    return ap


def main(argv=None):
    # Context verification subsequently binds this very module and common.py to the manifest.
    import importlib.util
    common_path = Path(__file__).resolve().parent/'common.py'
    spec = importlib.util.spec_from_file_location('_registered_common', str(common_path))
    common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
    args = parser(common).parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    need(not common.overlaps(out, args.selection_dir) and not common.overlaps(out, common_path), 'output overlaps input')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, args.regis, args.seed, _ENTRY if argv is None else time.monotonic(), common)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); digest = None; error = None
    try:
        terminal.check(); digest = execute(args, terminal, common); terminal.check()
    except BaseException as problem:
        error = TimeoutError('inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                fit_count=0, temperature_fit_count=0, source_forward_attempted=terminal.forward_attempted,
                source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False)
            common.write_json(out/'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel(); ok = error is None and not terminal.secondary
        summary = dict(status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, engineering_passed=ok, stage=args.stage, regis=args.regis, seed=args.seed,
            physical_gpu=1 if args.regis in (2, 4) else 7, scene_count=terminal.completed_scenes,
            fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
            source_model_forward_executed=terminal.forward_completed > 0,
            source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed,
            query_labels_read=False, evaluation_performed=False, formal_eligible=False, automatic_next_stage=False,
            elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if ok: summary['prediction_seal_sha256'] = digest
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'):
                common.write_json(out/name, summary, replace=True)
        finally:
            terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
