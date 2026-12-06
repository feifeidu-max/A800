#!/usr/bin/env python3
"""Apply the sealed calibration to 24 historically exposed validation rooms."""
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

CALIBRATION_WORKER_SHA = '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
CACHE_WORKER_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
OPERATORS_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
CALIBRATION_SELECTION_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
OLD_SCORE_SELECTION_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
PLAN_SHA = '3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3'
CACHE_SHA = 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'
CACHE_IDENTITY_SHA = '91e231f1f2cf0c771c9cb665403211fb6e7e4afb8014dae81f90f8b14fb254c2'
CACHE_PROTOCOL_SHA = '7098460e25032e0d18956e24083d0a0d51cf09e8d5c7c3d9c80acbb45a16b92e'
PROTOCOL_SHA = '7554f0e1a0a77cdbe257dfe3c823ab573ec2b518c82614262bfd87743c569de2'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
PROJECTION_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
OLD_PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
OLD_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
OLD_WORKER_SHA = '5b5a921a3f0755308dab1935f705344b7db4850e211a36fdb639a42728768e92'
OLD_OPERATOR_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
OLD_PROTOCOL_SHA = 'ef45192e8bd4c90a843cef0f4e5b476dcce170288d47cf228283176ca6e71504'
CALIBRATION_PROTOCOL_SHA = '6fb6ac3ac39ea08a65db84b959ff896da3d47e0c93f8b8c80f562fe349395e20'
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
CALIBRATION_INPUTS = dict(reference_worker=OLD_WORKER_SHA, source_support=SOURCE_SHA,
    bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA, scene_plan=OLD_PLAN_SHA,
    operators=OPERATORS_SHA, protocol=CALIBRATION_PROTOCOL_SHA, worker=CALIBRATION_WORKER_SHA,
    source_cache=OLD_CACHE_SHA, score_selection=OLD_SCORE_SELECTION_SHA)
OLD_SCORE_INPUTS = dict(reference_worker=CACHE_WORKER_SHA, source_support=SOURCE_SHA,
    bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA, scene_plan=OLD_PLAN_SHA,
    operators=OLD_OPERATOR_SHA, protocol=OLD_PROTOCOL_SHA, worker=OLD_WORKER_SHA,
    source_cache=OLD_CACHE_SHA)
SELECTION_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
VARIANTS = ('linear', 'random_linear', 'random_relu')
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
SCENES = ('scene0086_00', 'scene0088_00', 'scene0095_00', 'scene0100_00',
          'scene0131_00', 'scene0139_00', 'scene0144_00', 'scene0146_00',
          'scene0149_00', 'scene0153_00', 'scene0164_00', 'scene0169_00',
          'scene0187_00', 'scene0193_00', 'scene0196_00', 'scene0203_00',
          'scene0207_00', 'scene0208_00', 'scene0217_00', 'scene0221_00',
          'scene0222_00', 'scene0231_00', 'scene0246_00', 'scene0249_00')
INNER, OUTER, BATCH, CLASSES = 2400, 2430, 1024, 57
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}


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
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def module_at(path, expected, name):
    need(sha(path) == expected, 'module SHA mismatch: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load verified module')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(sha(path) == expected, 'module changed during import: ' + str(path))
    return module


def verify_selection_seal(root, expected, expected_inputs, ref, check):
    path = ref.safe_path(root, 'selection_seal.json')
    ref.bind(path, expected)
    seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == 'select' and seal.get('query_labels_read') is False
         and seal.get('inputs') == expected_inputs, 'fixed selection identity mismatch')
    need(set(seal['files']) == SELECTION_FILES, 'selection member inventory mismatch')
    for name, digest in seal['files'].items():
        check()
        ref.bind(ref.safe_path(root, name), digest)
    ref.bind(path, expected)
    return seal


def load_fixed_selection(root, old_root, ref, cal, op, torch, check):
    old = verify_selection_seal(old_root, OLD_SCORE_SELECTION_SHA, OLD_SCORE_INPUTS, ref, check)
    seal = verify_selection_seal(root, CALIBRATION_SELECTION_SHA, CALIBRATION_INPUTS, ref, check)
    summary = read_json(ref.safe_path(root, 'summary.json'))
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('stage') == 'select' and summary.get('selection_seal_sha256') == CALIBRATION_SELECTION_SHA
         and summary.get('query_labels_read') is False, 'calibration selection summary mismatch')
    selection = read_json(ref.safe_path(root, 'selection.json'))
    models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    need(selection.get('query_labels_read') is False and selection.get('any_nonzero') is True
         and selection.get('projection_sha256') == PROJECTION_SHA
         and set(selection['variants']) == set(VARIANTS), 'fixed calibration selection schema')
    need(op.projection_sha256(models['W']) == PROJECTION_SHA, 'fixed projection SHA mismatch')
    cal.model_state(models, 'zero', torch)
    for variant in VARIANTS:
        chosen = selection['variants'][variant]
        alpha, ridge, temp = chosen['alpha'], chosen['lambda_rel'], chosen['temperature']
        need(alpha in (0., .05, .1, .2, .4) and
             ((alpha == 0. and ridge is None and temp is None and not bool(models[variant + '_fitted']))
              or (alpha != 0. and ridge in (.01, .1, 1.) and isinstance(temp, (int, float))
                  and np.isfinite(temp) and 1e-4 <= temp <= 1e4 and bool(models[variant + '_fitted']))),
             'fixed calibration tuple or model flag mismatch')
        if alpha != 0.:
            cal.model_state(models, variant, torch)
    return selection, models, seal, old


def validate_plan(plan):
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('confirmation_role') == 'disjoint_from_selection' and plan.get('split') == 'val'
         and plan.get('source_seed') == 20261106 and plan.get('num_classes') == CLASSES
         and plan.get('num_base') == 12 and plan.get('selection_plan_sha256') == OLD_PLAN_SHA
         and plan.get('bank_manifest_sha256') == BANK_MANIFEST_SHA
         and plan.get('excluded_support_room_count') == 191 and plan.get('labels_read') is False
         and plan.get('selection_used_labels') is False and plan.get('selection_used_predictions') is False,
         '24-room plan identity')
    excluded = set()
    for field, count in (('excluded_support_rooms', 191), ('excluded_locked_rooms', 7), ('excluded_selection_rooms', 12)):
        rooms = plan[field]
        need(isinstance(rooms, list) and len(rooms) == count and len(set(rooms)) == count
             and all(isinstance(x, str) and re.fullmatch(r'scene\d{4}', x) for x in rooms), 'excluded rooms: ' + field)
        excluded.update(rooms)
    rows = plan['scenes']
    need(isinstance(rows, list) and tuple(row['scene'] for row in rows) == SCENES,
         'fixed 24-room scene order')
    need(len({row['physical_room'] for row in rows}) == len(SCENES)
         and all(row['physical_room'] == row['scene'][:9] and row['physical_room'] not in excluded for row in rows),
         '24-room physical axes')
    return rows


def validate_query_cache(root, rows, ref, check):
    path = ref.safe_path(root, 'cache_seal.json')
    ref.bind(path, CACHE_SHA)
    seal = read_json(path)
    names = [row['scene'] for row in rows]
    identity = seal['input_identity']
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('cache_kind') == 'source_val_development' and seal.get('scene_count') == len(SCENES)
         and seal.get('scene_list') == names and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False and identity.get('plan_sha256') == PLAN_SHA
         and identity.get('protocol_sha256') == CACHE_PROTOCOL_SHA and identity.get('source_seed') == 20261106
         and identity.get('model_state_sha256') == MODEL_SHA and identity.get('config_sha256') == CONFIG_SHA
         and identity.get('checkpoint_sha256') == CHECKPOINT_SHA and identity.get('registration_sha256') == REGISTRATION_SHA
         and seal.get('model_state_before') == seal.get('model_state_after') == MODEL_SHA
         and seal.get('input_identity_sha256') == CACHE_IDENTITY_SHA == ref.json_sha(identity), '24-room cache source identity')
    records = seal['scenes']
    need([record['scene'] for record in records] == names, '24-room cache scene order')
    for row, record in zip(rows, records):
        check()
        scene = row['scene']; prefix = 'scenes/' + scene + '/'
        need(type(record['points']) is int and record['points'] > 0
             and seal['files'][prefix + 'query.npz'] == record['query_sha256']
             and seal['files'][prefix + 'commit.json'] == record['commit_sha256'], 'cache scene binding')
        commit_path = ref.safe_path(root, prefix + 'commit.json')
        ref.bind(commit_path, record['commit_sha256'])
        commit = read_json(commit_path)
        need(commit.get('status') == 'committed' and commit.get('scene') == scene
             and commit.get('physical_room') == row['physical_room'] and commit.get('points') == record['points']
             and commit.get('query_sha256') == record['query_sha256'] and commit.get('source_seed') == 20261106
             and commit.get('model_state_sha256') == MODEL_SHA and commit.get('coord_bitwise_equal') is True
             and commit.get('labels_read') is False and commit.get('query_gt_loaded') is False
             and all(commit['geometry_sha256_before'][key] == commit['geometry_sha256_after'][key]
                     == row['geometry'][key]['sha256'] for key in ('coord', 'color', 'normal')), 'cache commit identity')
        ref.bind(commit_path, record['commit_sha256'])
    ref.bind(path, CACHE_SHA)
    return seal


def overlaps(left, right):
    a, b = Path(left).resolve(), Path(right).resolve()
    return a == b or a in b.parents or b in a.parents


def scene_loop(out, rows, cache, cache_root, selection, models, op, cal, ref, torch, terminal, device='cuda:0'):
    records = []
    for index, (row, cached) in enumerate(zip(rows, cache['scenes'])):
        scene = row['scene']
        need(cached['scene'] == scene, 'query scene axis mismatch')
        terminal.progress('scene', index, len(rows), scene=scene)
        query_path = ref.safe_path(cache_root, 'scenes/' + scene + '/query.npz')
        tick = time.perf_counter()
        query = ref.checked_npz(query_path, cached['query_sha256'], ('point_id', 'coord', 'feat', 'prob'), exact=True)
        need(len(query['point_id']) == cached['points'], 'query point count mismatch')
        read_seconds = time.perf_counter() - tick
        record, cost = cal.save_scene(out, scene, query, selection, models, op, torch, terminal, device)
        ref.bind(query_path, cached['query_sha256'])
        cost.update(scene=scene, query_read_seconds=read_seconds)
        records.append(record)
        terminal.cost['scenes'].append(cost)
        terminal.completed_scenes += 1
        terminal.progress('scene_predictions', index + 1, len(rows), scene=scene)
        del query
    return records


def verify_output(out, inputs, ref):
    out = Path(out); seal = read_json(out / 'prediction_seal.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('inputs') == inputs and tuple(seal['branches']) == BRANCHES
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('historical_validation_exposure') is True and seal.get('blind_test') is False,
         'prediction seal identity')
    files = seal['files']; rows = seal['scene_predictions']
    need(tuple(row['scene'] for row in rows) == SCENES
         and {p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(files), 'prediction scene inventory')
    for name, digest in files.items():
        ref.bind(ref.safe_path(out, name), digest)
    for row in rows:
        need(set(row['paths']) == {'prediction', 'probability', 'sample', 'checks'}
             and all(files[path] == row['sha256'][key] for key, path in row['paths'].items()), 'prediction artifact binding')
        with np.load(str(ref.safe_path(out, row['paths']['prediction'])), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
                 and data['pred'].shape == (5, row['points']) and np.all(data['pred'] < CLASSES)
                 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction output axes')
    return seal


class Terminal:
    def __init__(self, out, started=None):
        self.out = Path(out); self.stage = 'full'; self.started = time.monotonic() if started is None else started
        self.inner, self.outer = INNER, OUTER
        self.expired, self.finished, self.lock = threading.Event(), threading.Event(), threading.RLock()
        self.cost = dict(inner_budget_seconds=INNER, outer_budget_seconds=OUTER, scenes=[])
        self.runtime, self.secondary = {}, []
        self.completed_scenes = self.fit_count = self.temperature_fit_count = 0

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= self.inner:
            self.expired.set()
            raise TimeoutError('24-room score confirmation inner budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None):
        with self.lock:
            self.check()
            value = dict(status='running', stage=self.stage, phase=phase, index=index, total=total, scene=scene,
                         branch=branch, elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True)
            write_json(self.out / 'run.json', value, replace=True)
            print('[CONFIRM24]', phase, index, '/', total, scene or '', branch or '', flush=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', stage=self.stage,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally:
                os._exit(2)

    def finish(self, result, error, inputs, ref):
        if error is None:
            try:
                self.check(); verify_output(self.out, inputs, ref)
                need(result.get('scene_count') == len(SCENES), 'incomplete scene predictions')
            except BaseException as problem:
                error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, stage='full', engineering_passed=ok, fit_count=0, closed_form_solve_count=0,
                       temperature_fit_count=0, source_model_update_count=0, source_model_forward_executed=False,
                       scene_count=result.get('scene_count', self.completed_scenes), query_labels_read=False,
                       evaluation_performed=False, formal_eligible=False, method_success=False, automatic_next_stage=False,
                       historical_validation_exposure=True, blind_test=False,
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


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    need(PROTOCOL_SHA is not None, '24-room protocol has not been frozen')
    paths = dict(calibration_worker=Path(args.calibration_worker), cache_worker=Path(args.cache_worker),
                 operators=Path(args.operators), scene_plan=Path(args.query_plan), protocol=Path(args.protocol),
                 worker=Path(__file__))
    inputs = dict(calibration_worker=CALIBRATION_WORKER_SHA, cache_worker=CACHE_WORKER_SHA,
                  operators=OPERATORS_SHA, source_calibration_selection=CALIBRATION_SELECTION_SHA,
                  old_score_selection=OLD_SCORE_SELECTION_SHA, scene_plan=PLAN_SHA, source_cache=CACHE_SHA,
                  protocol=PROTOCOL_SHA, worker=args.worker_sha256)
    for key, path in paths.items():
        check(); need(sha(path) == inputs[key], 'input SHA mismatch: ' + key)
    for path in list(paths.values()) + [args.calibration_selection_dir, args.score_selection_dir, args.source_cache_dir]:
        need(not overlaps(out, path), 'output overlaps immutable input')
    cal = module_at(paths['calibration_worker'], CALIBRATION_WORKER_SHA, '_score_confirmation_calibration')
    ref = module_at(paths['cache_worker'], CACHE_WORKER_SHA, '_score_confirmation_cache')
    plan = read_json(paths['scene_plan']); rows = validate_plan(plan)
    need(not overlaps(out, plan['data_root']), 'output overlaps geometry data')
    cache = validate_query_cache(args.source_cache_dir, rows, ref, check)
    import torch
    terminal.torch = torch
    with ref.runtime_scope(torch, terminal):
        op = module_at(paths['operators'], OPERATORS_SHA, '_score_confirmation_ops')
        selection, models, selection_seal, old_seal = load_fixed_selection(
            args.calibration_selection_dir, args.score_selection_dir, ref, cal, op, torch, check)
        terminal.runtime['computation'] = 'FP64 fixed ridge query scores and calibrated fusion; FP32 source and output'
        write_json(out / 'runtime.json', terminal.runtime)
        write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=20261106,
            source_model_state_sha256=MODEL_SHA, source_model_update_count=0, source_model_forward_executed=False,
            source_model_saw_support=True, support_labels_read=False, query_labels_read=False,
            calibration_selection_inputs=CALIBRATION_INPUTS, old_score_selection_inputs=OLD_SCORE_INPUTS,
            historical_validation_exposure=True, blind_test=False))
        records = scene_loop(out, rows, cache, args.source_cache_dir, selection, models, op, cal, ref, torch, terminal)
    for key, path in paths.items():
        check(); ref.bind(path, inputs[key])
    ref.bind(ref.safe_path(args.source_cache_dir, 'cache_seal.json'), CACHE_SHA)
    for root, expected, seal in ((args.calibration_selection_dir, CALIBRATION_SELECTION_SHA, selection_seal),
                                 (args.score_selection_dir, OLD_SCORE_SELECTION_SHA, old_seal)):
        ref.bind(ref.safe_path(root, 'selection_seal.json'), expected)
        for name, digest in seal['files'].items():
            check(); ref.bind(ref.safe_path(root, name), digest)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=False, query_labels_read=False, batch_size=BATCH, amp=False, tf32=False,
        reused_old_ridge_solves=1720, reused_calibration_ridge_solves=3, reused_calibration_temperature_fits=9,
        source_cache_cost='reused sealed source extraction; historical extraction and selection costs not incurred in this run')
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE)
    check()
    seal = dict(schema_version=1, status='sealed', stage='full', inputs=inputs,
        files={name: sha(out / name) for name in files}, branches=list(BRANCHES), scene_predictions=records,
        query_labels_read=False, evaluation_performed=False, historical_validation_exposure=True,
        blind_test=False, formal_eligible=False)
    write_json(out / 'prediction_seal.json', seal)
    verify_output(out, inputs, ref)
    return dict(scene_count=len(records), selection_seal_sha256=CALIBRATION_SELECTION_SHA,
                old_score_selection_seal_sha256=OLD_SCORE_SELECTION_SHA,
                prediction_seal_sha256=sha(out / 'prediction_seal.json')), inputs, ref


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('full',), default='full')
    for key in ('calibration-worker', 'cache-worker', 'operators', 'calibration-selection-dir',
                'score-selection-dir', 'query-plan', 'source-cache-dir', 'protocol', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error, inputs, ref = {}, None, {}, None
    try:
        terminal.check(); result, inputs, ref = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('24-room score confirmation inner budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                                 fit_count=0, closed_form_solve_count=0, temperature_fit_count=0)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, inputs, ref)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
