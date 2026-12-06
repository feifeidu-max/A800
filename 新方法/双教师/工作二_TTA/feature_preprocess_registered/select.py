"""Support-only selection for the registered feature-preprocessing protocol."""
import argparse
import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

RIDGES = {0.01: 'l0p01', 0.1: 'l0p1', 1.0: 'l1'}
ALPHAS = (0.05, 0.1, 0.2, 0.4)
VARIANTS = ('raw', 'l2', 'cl2')
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def _projection(models):
    w = models['W']
    need(isinstance(w, np.ndarray) and w.dtype == np.float64 and w.shape == (256, 512)
         and np.isfinite(w).all() and hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest() == W_SHA,
         'projection identity')


def _candidate_best(grid):
    base = next(x for x in grid if x['alpha'] == 0.)
    minimum = min(x['nll'] for x in grid)
    if base['nll'] - minimum <= 1e-12:
        return base
    return min((x for x in grid if x['nll'] <= minimum + 1e-12),
               key=lambda x: (x['alpha'], -(x['lambda_rel'] or 0.)))


def _validate_local(row):
    grid = row['grid']
    expected = {(None, 0.)} | {(r, a) for r in RIDGES for a in ALPHAS}
    need(isinstance(grid, list) and len(grid) == 13
         and {(x['lambda_rel'], x['alpha']) for x in grid} == expected, 'local grid inventory')
    temperatures = {}
    for x in grid:
        need(isinstance(x['nll'], (int, float)) and not isinstance(x['nll'], bool)
             and np.isfinite(x['nll']), 'local grid NLL')
        if x['alpha'] == 0:
            need(x['temperature'] is None, 'source temperature')
        else:
            t = x['temperature']
            need(isinstance(t, (int, float)) and not isinstance(t, bool) and np.isfinite(t) and t > 0,
                 'candidate temperature')
            if x['lambda_rel'] in temperatures:
                need(temperatures[x['lambda_rel']] == t, 'temperature differs within ridge')
            temperatures[x['lambda_rel']] = t
    base, best = next(x for x in grid if x['alpha'] == 0), _candidate_best(grid)
    need(all(row[k] == best[k] for k in ('alpha', 'lambda_rel', 'temperature'))
         and abs(row['baseline_nll'] - base['nll']) <= 1e-10
         and abs(row['selected_nll'] - best['nll']) <= 1e-10
         and abs(row['improvement'] - (base['nll'] - best['nll'])) <= 1e-10, 'local winner')


def validate_new_selection(selection, models, ctx):
    """Validate a persisted selection without reading support labels or OOF."""
    entry = ctx['entry']
    need(set(selection['variants']) == set(VARIANTS) and len(selection['grid']) == 37
         and selection.get('regis') == ctx['regis'] and selection['regis'] in (2, 3, 4, 5)
         and selection.get('old_models_sha256') == entry['old_selection_files']['models.npz']
         and selection.get('old_selection_seal_sha256') == entry['old_selection_seal_sha256']
         and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False
         and selection.get('query_labels_read') is False and selection.get('projection_sha256') == W_SHA,
         'selection metadata')
    rooms = selection['physical_room_count']
    need(type(rooms) is int and rooms >= 2 and rooms == entry['rooms']
         and selection['oof_fit_count'] == 6 * rooms
         and selection['final_fit_count'] == sum(selection['variants'][v]['alpha'] != 0 for v in ('l2', 'cl2'))
         and selection['fit_count'] == selection['oof_fit_count'] + selection['final_fit_count']
         and selection['temperature_fit_count'] == 6, 'selection fit counts')
    _projection(models)
    keys = {'W'} | {v + suffix for v in VARIANTS for suffix in ('_B', '_mean', '_fitted', '_lambda_abs', '_residual')}
    need(set(models) == keys, 'model inventory')
    grid = selection['grid']
    expected = {(None, None, 0.)} | {(v, r, a) for v in VARIANTS for r in RIDGES for a in ALPHAS}
    keys = [(x['variant'], x['lambda_rel'], x['alpha']) for x in grid]
    need(len(set(keys)) == 37 and set(keys) == expected and all(np.isfinite(x['nll']) for x in grid), 'global grid')
    base = next(x for x in grid if x['alpha'] == 0.)
    minimum = min(x['nll'] for x in grid)
    best = base if base['nll'] - minimum <= 1e-12 else min(
        (x for x in grid if x['nll'] <= minimum + 1e-12),
        key=lambda x: (x['alpha'], -(x['lambda_rel'] or 0.), VARIANTS.index(x['variant'])))
    need(selection['winner'] == best and abs(selection['baseline_nll'] - base['nll']) <= 1e-12
         and abs(selection['selected_nll'] - best['nll']) <= 1e-12
         and abs(selection['improvement'] - (base['nll'] - best['nll'])) <= 1e-12, 'global winner')
    for variant in VARIANTS:
        row = selection['variants'][variant]
        _validate_local(row)
        for candidate in row['grid']:
            name = None if candidate['alpha'] == 0 else variant
            match = [x for x in grid if x['variant'] == name and x['lambda_rel'] == candidate['lambda_rel']
                     and x['alpha'] == candidate['alpha']]
            need(len(match) == 1 and match[0]['temperature'] == candidate['temperature']
                 and abs(match[0]['nll'] - candidate['nll']) <= 1e-10, 'local/global grid mismatch')
        if best['variant'] == variant:
            need(all(row[k] == best[k] for k in ('alpha', 'lambda_rel', 'temperature')),
                 'global winner differs from fitted variant')
        b, mean, flag, penalty, residual = (models[variant + suffix]
            for suffix in ('_B', '_mean', '_fitted', '_lambda_abs', '_residual'))
        need(flag.dtype == np.bool_ and flag.shape == () and bool(flag) == (row['alpha'] != 0.)
             and all(x.dtype == np.float64 and np.isfinite(x).all() for x in (b, mean, penalty, residual)),
             'model dtype or fitted flag')
        need(selection['model_flags'][variant] == {'B_fitted': bool(flag),
             'mean_fitted': bool(flag) and variant == 'cl2'}, 'selection model flags')
        if bool(flag):
            need(b.shape == (256, 57) and mean.shape == ((256,) if variant == 'cl2' else (0,))
                 and penalty.shape == residual.shape == () and penalty > 0 and 0 <= residual <= 1e-8,
                 'fitted model')
        else:
            need(b.shape == (0, 57) and mean.shape == penalty.shape == residual.shape == (0,), 'empty model')


def _support_identity(source, labels, rooms, old_oof, cal):
    import re
    labels, rooms = np.asarray(labels), np.asarray(rooms)
    n = len(labels)
    need(n > 0 and labels.shape == rooms.shape == (n,) and labels.dtype.kind in 'iu'
         and rooms.dtype.kind == 'U' and np.array_equal(np.unique(labels), np.arange(57)), 'support labels/rooms')
    ids, scenes = source['point_id'], source['scene']
    need(source['row_index'].dtype == np.int64 and np.array_equal(source['row_index'], np.arange(n, dtype=np.int64))
         and ids.dtype == np.int64 and ids.shape == (n,) and np.all(ids >= 0)
         and scenes.dtype.kind == 'U' and scenes.shape == (n,)
         and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes)
         and np.array_equal(rooms, np.asarray([str(s)[:9] for s in scenes]))
         and len(set(zip(scenes.tolist(), ids.tolist()))) == n, 'support row identity')
    weights = np.asarray(cal.training_weights(labels, rooms))
    expected = np.empty(n, np.float64)
    for cls in range(57):
        class_rooms = np.unique(rooms[labels == cls])
        need(len(class_rooms) >= 2, 'class physical room coverage')
        for room in class_rooms:
            mask = (labels == cls) & (rooms == room)
            expected[mask] = 1. / (57 * len(class_rooms) * int(mask.sum()))
    need(weights.dtype == np.float64 and weights.shape == (n,)
         and np.allclose(weights, expected, rtol=0, atol=1e-15), 'support weight')
    p = source['prob']
    need(p.dtype == np.float32 and p.shape == (n, 57) and np.isfinite(p).all()
         and np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1, dtype=np.float64), 1., rtol=0, atol=1e-5)
         and np.all(p[np.arange(n), labels] > 0), 'source probability')
    feat = source['feat']
    need(feat.dtype == np.float32 and feat.shape == (n, 256) and np.isfinite(feat).all()
         and np.all(np.linalg.norm(feat.astype(np.float64), axis=1) > 0), 'support features')
    identity = dict(row_index=source['row_index'], scene=scenes, point_id=ids, label=labels,
                    room=rooms, weight=weights, source_prob=p)
    for key, value in identity.items():
        other = old_oof[key]
        need(other.dtype == value.dtype and other.shape == value.shape and other.tobytes() == value.tobytes(),
             'old OOF identity: ' + key)
    for suffix in RIDGES.values():
        s = old_oof['linear_score_' + suffix]
        need(s.dtype == np.float64 and s.shape == (n, 57) and np.isfinite(s).all(), 'raw OOF score')
    return identity


def run_selection(source, labels, rooms, old_selection, old_models, old_oof, old_seal, core, terminal, ctx):
    """Reuse sealed raw OOF and fit only l2/cl2 using physical-room folds."""
    cal = core.calibration
    identity = _support_identity(source, labels, rooms, old_oof, cal)
    weights, p0, n = identity['weight'], source['prob'], len(labels)
    _projection(old_models)
    need(old_selection.get('projection_sha256') == W_SHA and old_selection.get('query_labels_read') is False
         and old_selection.get('source_model_saw_support') is True
         and old_selection.get('selection_is_unbiased_evaluation') is False, 'old selection metadata')
    raw = old_selection['variants']['linear']
    _validate_local(raw)
    expected_raw = ctx['entry']['raw_selection']
    need(all(raw[k] == expected_raw[k] for k in ('lambda_rel', 'temperature', 'alpha')), 'raw ledger tuple')
    for row in raw['grid']:
        p = p0 if row['alpha'] == 0 else cal.newmix(p0, old_oof['linear_score_' + RIDGES[row['lambda_rel']]],
                                                     row['temperature'], row['alpha'])
        need(abs(float(cal.nll(p, labels, weights)) - row['nll']) <= 1e-10, 'raw grid NLL mismatch')
    flag = old_models['linear_fitted']
    b, penalty, residual = (old_models['linear_' + k] for k in ('B', 'lambda_abs', 'residual'))
    need(flag.dtype == np.bool_ and flag.shape == () and bool(flag) == (raw['alpha'] != 0)
         and b.dtype == penalty.dtype == residual.dtype == np.float64 and np.isfinite(b).all()
         and penalty.shape == residual.shape == () and np.isfinite(penalty) and np.isfinite(residual), 'old raw model')
    if bool(flag):
        need(b.shape == (256, 57) and penalty > 0 and 0 <= residual <= 1e-8, 'old fitted raw model')
    else:
        need(b.shape == (0, 57) and penalty == residual == 0, 'old unfitted raw model')
    oof = {k: v.copy() for k, v in identity.items()}
    for suffix in RIDGES.values():
        oof['raw_score_' + suffix] = old_oof['linear_score_' + suffix].copy()
    oof['raw_prob'] = (p0.copy() if raw['alpha'] == 0 else
        cal.newmix(p0, oof['raw_score_' + RIDGES[raw['lambda_rel']]], raw['temperature'], raw['alpha']))
    models = {'W': old_models['W'].copy(), 'raw_mean': np.empty(0, np.float64), 'raw_B': b.copy(),
              'raw_fitted': flag.copy(), 'raw_lambda_abs': penalty.copy() if bool(flag) else np.empty(0, np.float64),
              'raw_residual': residual.copy() if bool(flag) else np.empty(0, np.float64)}
    variants = {'raw': raw}
    r = len(np.unique(rooms))
    need(r == ctx['entry']['rooms'] and n == ctx['entry']['rows'], 'ledger support counts')
    for variant in ('l2', 'cl2'):
        terminal.progress('oof_' + variant)
        tick = time.perf_counter()
        def solved(*args, **kwargs):
            terminal.fit_count += 1; terminal.oof_fit_count += 1; terminal.check()
        result = core.fit_oof(source['feat'], labels, rooms, variant, device='cpu', on_solve=solved, check=terminal.check)
        terminal.cost.setdefault('oof_seconds', {})[variant] = time.perf_counter() - tick
        scores = result['scores_by_lambda']
        need(result['fit_count'] == 3*r and set(scores) == set(RIDGES), 'OOF solve inventory')
        for ridge, suffix in RIDGES.items():
            a = scores[ridge]
            need(a.dtype == np.float64 and a.shape == (n, 57) and np.isfinite(a).all(), 'OOF score')
            oof[variant + '_score_' + suffix] = a
        for key, dtype, shape in (('fold_rooms', None, (r,)), ('fold_mean', np.float64, (r, 256 if variant == 'cl2' else 0)),
                                  ('fold_train_count', np.int64, (r,)), ('fold_actual_lambda', np.float64, (r, 3)),
                                  ('fold_residual', np.float64, (r, 3))):
            a = result[key]
            need(isinstance(a, np.ndarray) and a.shape == shape and (a.dtype.kind == 'U' if dtype is None else a.dtype == dtype)
                 and (dtype != np.float64 or np.isfinite(a).all()), 'fold schema: ' + key)
            oof[variant + '_' + key] = a
        need(np.array_equal(result['fold_rooms'], np.unique(rooms))
             and np.array_equal(result['fold_train_count'], np.asarray([n-int(np.sum(rooms == room)) for room in np.unique(rooms)], np.int64))
             and np.all(result['fold_actual_lambda'] > 0) and np.all((result['fold_residual'] >= 0) & (result['fold_residual'] <= 1e-8)), 'fold diagnostics')
        def temperature(event):
            terminal.temperature_fit_count += 1
            terminal.cost.setdefault('temperature_events', []).append(dict(variant=variant, **event)); terminal.check()
        tick = time.perf_counter()
        row = cal.calibrate_select(p0, scores, labels, rooms, on_temperature=temperature)
        terminal.cost.setdefault('calibration_seconds', {})[variant] = time.perf_counter() - tick
        prob = row.pop('oof_prob'); oof[variant + '_prob'] = prob; variants[variant] = row
        if row['alpha']:
            terminal.check(); tick = time.perf_counter()
            state = core.fit_final(source['feat'], labels, rooms, variant, row['lambda_rel'], device='cpu')
            terminal.fit_count += 1; terminal.final_fit_count += 1
            terminal.cost.setdefault('final_fit_seconds', {})[variant] = time.perf_counter() - tick
            models[variant + '_B'] = np.asarray(state['B']); models[variant + '_mean'] = np.asarray(state['mean'])
            models[variant + '_fitted'] = np.asarray(True)
            models[variant + '_lambda_abs'] = np.asarray(state['actual_lambda'], np.float64)
            models[variant + '_residual'] = np.asarray(state['relative_residual'], np.float64)
        else:
            models[variant + '_B'] = np.empty((0, 57), np.float64); models[variant + '_mean'] = np.empty(0, np.float64)
            models[variant + '_fitted'] = np.asarray(False); models[variant + '_lambda_abs'] = np.empty(0, np.float64)
            models[variant + '_residual'] = np.empty(0, np.float64)
    need(terminal.oof_fit_count == 6*r and terminal.temperature_fit_count == 6, 'new fit counts')
    result = core.select_global(variants)
    selected = dict(regis=ctx['regis'], variants=variants, winner=result['winner'], grid=result['grid'],
                    baseline_nll=result['baseline_nll'], selected_nll=result['selected_nll'], improvement=result['improvement'],
                    source_model_saw_support=True, selection_is_unbiased_evaluation=False, query_labels_read=False,
                    old_models_sha256=old_seal['files']['models.npz'],
                    old_selection_seal_sha256=ctx['entry']['old_selection_seal_sha256'], projection_sha256=W_SHA,
                    model_flags={v: {'B_fitted': bool(models[v+'_fitted']),
                                     'mean_fitted': v == 'cl2' and bool(models[v+'_fitted'])} for v in VARIANTS},
                    physical_room_count=r,
                    fit_count=terminal.fit_count, oof_fit_count=terminal.oof_fit_count,
                    final_fit_count=terminal.final_fit_count, temperature_fit_count=terminal.temperature_fit_count)
    validate_new_selection(selected, models, ctx)
    return selected, oof, models


def support_arrays(source, bank, manifest, entry):
    """Validate same-pass support and authorized train labels."""
    need(set(source) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}
         and set(bank) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'support inventory')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        a, b = source[key], bank[key]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'support bank identity: ' + key)
    labels, scenes, coord, patch = bank['label'], source['scene'], source['coord'], bank['patch']
    n = len(labels)
    need(n == entry['rows'] and len(np.unique(scenes)) == entry['scans']
         and labels.dtype == np.int32 and labels.shape == (n,)
         and patch.dtype == np.int32 and patch.shape == (n,)
         and coord.dtype == np.float32 and coord.shape == (n, 3) and np.isfinite(coord).all(), 'support axes')
    allowed = manifest['allowed_labels_by_scene']
    need(set(allowed) == set(scenes.tolist()), 'support authorization inventory')
    for scene in np.unique(scenes):
        need(set(map(int, labels[scenes == scene])).issubset(set(allowed[str(scene)])), 'unauthorized support label')
    rooms = np.asarray([str(scene)[:9] for scene in scenes])
    counts = {str(i): int(len(np.unique(rooms[labels == i]))) for i in range(57)}
    need(len(np.unique(rooms)) == entry['rooms'] and min(counts.values()) >= 2
         and manifest.get('physical_room_counts_by_class') == counts, 'support room counts')
    return labels.astype(np.int64, copy=True), rooms


class Terminal:
    def __init__(self, out, regis, common):
        import threading
        self.out, self.regis, self.common = out, regis, common
        self.started = time.monotonic()
        self.expired, self.finished = threading.Event(), threading.Event()
        self.fit_count = self.oof_fit_count = self.final_fit_count = self.temperature_fit_count = 0
        self.cost = dict(inner_budget_seconds=600, outer_budget_seconds=630)
        self.runtime, self.secondary = {}, []

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= 600:
            self.expired.set()
            raise TimeoutError('selection inner budget exhausted')

    def progress(self, phase):
        self.check()
        self.common.write_json(self.out/'progress.json', dict(status='running', stage='select', regis=self.regis,
            phase=phase, elapsed_seconds=time.monotonic()-self.started, fit_count=self.fit_count,
            temperature_fit_count=self.temperature_fit_count, query_labels_read=False), replace=True)
        print('[FEATURE SELECT]', self.regis, phase, flush=True)

    def expire(self):
        import _thread
        import os
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                self.common.write_json(self.out/'timeout.json', dict(status='timeout', stage='select', regis=self.regis,
                                                                      cleanup_incomplete=True))
            finally:
                os._exit(2)


def execute(args, common, terminal):
    ctx = common.load_context(args, 'select', terminal.check)
    entry, out = ctx['entry'], terminal.out
    inputs = common.base_inputs(ctx, 'select')
    terminal.progress('load_support')
    source, bank, manifest, support_seal = common.load_support(ctx, terminal.check)
    labels, rooms = support_arrays(source, bank, manifest, entry)
    old_seal, old_selection, old_models, old_oof = common.load_old_selection(ctx, terminal.check)
    cost_path = common.safe_path(entry['old_selection_dir'], 'cost.json')
    common.bind(cost_path, old_seal['files']['cost.json'])
    terminal.cost['historical_reused_selection_cost'] = common.read_json(cost_path)
    terminal.cost['historical_reuse_note'] = 'Raw OOF, temperatures and support extraction were incurred historically.'
    runtime = common.module_at(ctx['paths']['runtime'], common.path_sha(ctx, 'runtime'), '_registered_runtime')
    import torch
    with runtime.runtime_scope(torch, terminal, physical_gpu=None):
        core = common.module_at(ctx['paths']['core'], common.path_sha(ctx, 'core'), '_registered_feature_core')
        terminal.runtime.update(computation='FP64 ridge, scoring and fusion', source_model_loaded=False,
                                source_model_forward_executed=False, source_model_update_count=0,
                                query_labels_read=False)
        terminal.progress('support_selection')
        selected, oof, models = run_selection(source, labels, rooms, old_selection, old_models, old_oof,
                                               old_seal, core, terminal, ctx)
    need(not terminal.secondary, 'runtime restoration failed')
    terminal.check()
    common.rebind_context(ctx, terminal.check)
    common.rebind_seal(entry['support_dir'], 'support_seal.json', entry['support_seal_sha256'], support_seal, terminal.check)
    common.rebind_seal(entry['old_selection_dir'], 'selection_seal.json', entry['old_selection_seal_sha256'], old_seal, terminal.check)
    common.write_json(out/'selection.json', selected)
    common.write_npz(out/'support_oof.npz', oof)
    common.write_npz(out/'models.npz', models)
    common.write_json(out/'input_identity.json', dict(inputs=inputs, regis=ctx['regis'], source_seed=20261106,
        source_model_state_sha256=entry['model_state_sha256'], source_model_loaded=False,
        source_model_forward_executed=False, source_model_update_count=0,
        support_point_labels_read=True, query_labels_read=False))
    common.write_json(out/'runtime.json', terminal.runtime)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        fit_count=terminal.fit_count, oof_fit_count=terminal.oof_fit_count, final_fit_count=terminal.final_fit_count,
        temperature_fit_count=terminal.temperature_fit_count, source_model_loaded=False,
        source_model_forward_executed=False, source_model_update_count=0, query_labels_read=False, amp=False, tf32=False)
    common.write_json(out/'cost.json', terminal.cost)
    files = {name: common.sha(out/name) for name in common.SELECT_FILES}
    for name, digest in files.items():
        terminal.check(); common.bind(common.safe_path(out, name), digest)
    validate_new_selection(common.read_json(out/'selection.json'), common.checked_npz(out/'models.npz', files['models.npz']), ctx)
    common.rebind_context(ctx, terminal.check)
    common.rebind_seal(entry['support_dir'], 'support_seal.json', entry['support_seal_sha256'], support_seal, terminal.check)
    common.rebind_seal(entry['old_selection_dir'], 'selection_seal.json', entry['old_selection_seal_sha256'], old_seal, terminal.check)
    terminal.check()
    seal = dict(schema_version=1, status='sealed', stage='select', regis=ctx['regis'],
                inputs=inputs, files=files, query_labels_read=False)
    common.write_json(out/'selection_seal.json', seal)
    digest = common.sha(out/'selection_seal.json')
    common.rebind_seal(out, 'selection_seal.json', digest, seal, terminal.check)
    return dict(selection_seal_sha256=digest, winner=selected['winner'])


def main(argv=None):
    import threading
    import traceback
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('_registered_common', str(Path(__file__).with_name('common.py')))
    common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
    parser = common.add_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    need(out.is_absolute() and not out.exists(), 'fresh absolute output directory required')
    # Validate identity and output location before creating anything.
    common.load_context(args, 'select')
    out.mkdir(parents=False, exist_ok=False)
    terminal = Terminal(out, args.regis, common)
    timer = threading.Timer(600, terminal.expire); timer.daemon = True; timer.start()
    result, error = {}, None
    try:
        terminal.progress('initializing')
        result = execute(args, common, terminal)
        terminal.check()
    except BaseException as exc:
        error = TimeoutError('selection inner budget exhausted') if isinstance(exc, KeyboardInterrupt) and terminal.expired.is_set() else exc
        try:
            seal_path = out/'selection_seal.json'
            if seal_path.is_file() and not seal_path.is_symlink():
                seal_path.unlink()
        except BaseException as secondary:
            terminal.secondary.append('remove incomplete seal: '+repr(secondary))
        try:
            common.write_json(out/'failure_cost.json', dict(terminal.cost, partial=True, fit_count=terminal.fit_count,
                oof_fit_count=terminal.oof_fit_count, final_fit_count=terminal.final_fit_count,
                temperature_fit_count=terminal.temperature_fit_count, query_labels_read=False))
        except BaseException as secondary:
            terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel()
        ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, engineering_passed=ok, stage='select', regis=args.regis, scene_count=0,
            fit_count=terminal.fit_count, oof_fit_count=terminal.oof_fit_count, final_fit_count=terminal.final_fit_count,
            temperature_fit_count=terminal.temperature_fit_count, source_model_update_count=0,
            source_model_forward_executed=False, query_labels_read=False, automatic_next_stage=False,
            elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)) )
        try:
            common.write_json(out/'summary.json', summary)
            common.write_json(out/'progress.json', summary, replace=True)
        finally:
            terminal.finished.set()
    return 0 if ok else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
