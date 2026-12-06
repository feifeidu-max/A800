#!/usr/bin/env python3
"""Continuous score-temperature calibration on sealed dual-teacher OOF scores."""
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

REFERENCE_SHA = '5b5a921a3f0755308dab1935f705344b7db4850e211a36fdb639a42728768e92'
CACHE_REFERENCE_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
CACHE_REFERENCE_REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_frozen_cache_20261108/code_v1/run.py')
SCORE_SELECTION_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
OLD_OPERATOR_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
OLD_PROTOCOL_SHA = 'ef45192e8bd4c90a843cef0f4e5b476dcce170288d47cf228283176ca6e71504'
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
QUERY_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
SOURCE_SEAL_SHA = 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018'
PROTOCOL_SHA = '6fb6ac3ac39ea08a65db84b959ff896da3d47e0c93f8b8c80f562fe349395e20'
PROJECTION_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
ROWS, CLASSES, DIM, RANDOM_DIM, BATCH = 7135, 57, 256, 512, 1024
VARIANTS = ('linear', 'random_linear', 'random_relu')
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
LAMBDA_RELS, ALPHAS = (.01, .1, 1.), (0., .05, .1, .2, .4)
BUDGETS = {'select': (300, 330), 'smoke': (600, 630), 'full': (2400, 2430)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'selection_seal.json', 'prediction_seal.json', 'timeout.json'}


def need(value, message):
    if not bool(value): raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): digest.update(block)
    return digest.hexdigest()


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace: os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'object NPZ forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def module_at(path, expected, name):
    need(sha(path) == expected, 'module SHA mismatch')
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import verified module')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    need(sha(path) == expected, 'module changed during import')
    return module


def probability_gate(p, n):
    need(isinstance(p, np.ndarray) and p.shape == (n, CLASSES) and p.dtype in (np.float32, np.float64)
         and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
         and np.allclose(p.sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0), 'invalid probability')


def validate_selection(selection):
    need(set(selection) == set(VARIANTS), 'selection variant inventory')
    for variant in VARIANTS:
        chosen = selection[variant]; alpha, ridge, temp = chosen['alpha'], chosen['lambda_rel'], chosen['temperature']
        need(alpha in ALPHAS and ((alpha == 0. and ridge is None and temp is None)
             or (alpha != 0. and ridge in LAMBDA_RELS and isinstance(temp, (int, float)) and np.isfinite(temp)
                 and 1e-4 <= temp <= 1e4)), 'selected tuple outside fixed domain')
        need(all(np.isfinite(chosen[key]) for key in ('baseline_nll', 'selected_nll', 'improvement'))
             and abs((chosen['baseline_nll']-chosen['selected_nll'])-chosen['improvement']) <= 1e-10, 'selection loss diagnostics')
        grid = chosen['grid']; need(len(grid) == 13, 'selection unique grid needs 13 rows')
        actual = {(row['lambda_rel'], row['alpha']) for row in grid}
        expected = {(None, 0.)} | {(r, a) for r in LAMBDA_RELS for a in ALPHAS if a != 0.}
        need(len(actual) == 13 and actual == expected and all(np.isfinite(row['nll']) for row in grid), 'selection grid mismatch')
        baseline = next(row['nll'] for row in grid if row['alpha'] == 0.)
        need(abs(baseline-chosen['baseline_nll']) <= 1e-12, 'baseline loss mismatch')
        minimum = min(row['nll'] for row in grid)
        if baseline-minimum <= 1e-12:
            best = next(row for row in grid if row['alpha'] == 0.)
        else:
            candidates = [row for row in grid if row['nll'] <= minimum+1e-12]
            best = min(candidates, key=lambda row: (row['alpha'], -(row['lambda_rel'] or 0.)))
        need((alpha, ridge) == (best['alpha'], best['lambda_rel'])
             and abs(chosen['selected_nll']-best['nll']) <= 1e-12, 'selection tie or baseline rule mismatch')
    return any(selection[v]['alpha'] != 0. for v in VARIANTS)


def verify_score_selection(root, expected, ref, check):
    path = ref.safe_path(root, 'selection_seal.json'); ref.bind(path, expected)
    need(expected == SCORE_SELECTION_SHA, 'fixed score selection SHA')
    seal = read_json(path); identity = seal['inputs']
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == 'select'
         and seal['query_labels_read'] is False and identity['reference_worker'] == CACHE_REFERENCE_SHA
         and identity['source_support'] == SOURCE_SHA and identity['bank'] == BANK_SHA
         and identity['bank_manifest'] == BANK_MANIFEST_SHA and identity['scene_plan'] == PLAN_SHA
         and identity['source_cache'] == QUERY_CACHE_SHA and identity['operators'] == OLD_OPERATOR_SHA
         and identity['protocol'] == OLD_PROTOCOL_SHA and identity['worker'] == REFERENCE_SHA, 'old score seal identity')
    need(set(seal['files']) == {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}, 'old score inventory')
    for name, digest in seal['files'].items(): check(); ref.bind(ref.safe_path(root, name), digest)
    old_selection = read_json(ref.safe_path(root, 'selection.json'))
    old_models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    old_oof = ref.checked_npz(ref.safe_path(root, 'support_oof.npz'), seal['files']['support_oof.npz'])
    summary = read_json(ref.safe_path(root, 'summary.json'))
    need(summary['completed'] is True and summary['stage'] == 'select' and summary['engineering_passed'] is True
         and summary['fit_count'] == 1720 and summary['query_labels_read'] is False
         and summary['selection_seal_sha256'] == expected, 'old score summary identity')
    ref.bind(path, expected); return old_selection, old_models, old_oof, sha(ref.safe_path(root, 'summary.json'))


def validate_oof_identity(source, labels, rooms, old_oof, weights):
    expected = dict(row_index=source['row_index'], scene=source['scene'], point_id=source['point_id'], room=rooms,
                    label=labels, weight=weights, source_prob=source['prob'])
    for key, value in expected.items():
        other = old_oof[key]
        need(other.dtype == value.dtype and other.shape == value.shape and other.tobytes() == value.tobytes(), 'old OOF identity mismatch: ' + key)
    for variant in VARIANTS:
        for suffix in ('l0p01', 'l0p1', 'l1'):
            score = old_oof[variant + '_score_' + suffix]
            need(score.dtype == np.float64 and score.shape == (len(labels), CLASSES) and np.isfinite(score).all(), 'old OOF score schema')


def run_selection(source, labels, rooms, old_oof, old_models, op, terminal, device='cuda:0'):
    weights = np.asarray(op.training_weights(labels, rooms))
    validate_oof_identity(source, labels, rooms, old_oof, weights)
    need(op.projection_sha256(old_models['W']) == PROJECTION_SHA, 'old projection mismatch')
    need(old_models['zero_B'].dtype == np.float64 and old_models['zero_B'].shape == (RANDOM_DIM, CLASSES)
         and np.isfinite(old_models['zero_B']).all() and float(old_models['zero_lambda_abs']) > 0
         and 0 <= float(old_models['zero_residual']) <= 1e-8, 'old zero model mismatch')
    selected = {}; oof = {key: old_oof[key].copy() for key in ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob')}
    models = {key: old_models[key].copy() for key in ('W', 'zero_B', 'zero_lambda_abs', 'zero_residual')}
    for index, variant in enumerate(VARIANTS):
        terminal.progress('calibrate', index, len(VARIANTS), branch=variant); terminal.check()
        scores = {ridge: old_oof[variant + '_score_' + suffix] for ridge, suffix in ((.01, 'l0p01'), (.1, 'l0p1'), (1., 'l1'))}
        for ridge, suffix in ((.01, 'l0p01'), (.1, 'l0p1'), (1., 'l1')):
            oof[variant + '_score_' + suffix] = scores[ridge]
        def on_temperature(event):
            terminal.temperature_fit_count += 1
            terminal.cost.setdefault('temperature_events', []).append(dict(variant=variant, **event)); terminal.check()
        tick = time.perf_counter()
        row = op.calibrate_select(source['prob'], scores, labels, rooms, on_temperature=on_temperature)
        terminal.cost.setdefault('calibration_variants', {})[variant] = dict(selection_seconds=time.perf_counter()-tick)
        prob = row.pop('oof_prob')
        if row['alpha'] == 0.:
            need(prob.dtype == source['prob'].dtype and prob.tobytes() == source['prob'].tobytes(), 'alpha-zero OOF changed source')
        probability_gate(prob, len(labels)); oof[variant + '_prob'] = np.asarray(prob, dtype=np.float64)
        need(abs(float(op.nll(prob, labels, weights))-row['selected_nll']) <= 1e-8, 'chosen OOF NLL mismatch')
        selected[variant] = row
    any_nonzero = validate_selection(selected)
    need(terminal.temperature_fit_count == 9, 'temperature fit count mismatch')
    tick = time.perf_counter(); support = op.prepare_support(source['feat'], labels, rooms, old_models['W'])
    terminal.cost['support_prepare_seconds'] = time.perf_counter()-tick
    for variant in VARIANTS:
        chosen = selected[variant]; terminal.check()
        if chosen['alpha'] == 0.:
            models[variant + '_B'] = np.empty((0, CLASSES), dtype=np.float64)
            models[variant + '_fitted'] = np.asarray(False)
            models[variant + '_lambda_abs'] = np.asarray(0., dtype=np.float64)
            models[variant + '_residual'] = np.asarray(0., dtype=np.float64)
        else:
            tick = time.perf_counter(); state = op.fit(support, variant, chosen['lambda_rel'], device=device)
            terminal.fit_count += 1; terminal.cost.setdefault('final_fit_seconds', {})[variant] = time.perf_counter()-tick
            models[variant + '_B'] = state['coefficients'].detach().cpu().numpy().astype(np.float64, copy=True)
            models[variant + '_fitted'] = np.asarray(True)
            models[variant + '_lambda_abs'] = np.asarray(state['lambda'], dtype=np.float64)
            models[variant + '_residual'] = np.asarray(state['residual'], dtype=np.float64)
            need(float(models[variant + '_residual']) <= 1e-8, 'full support fit residual')
    terminal.cost.update(final_model_count=terminal.fit_count, closed_form_solve_count=terminal.fit_count,
                         temperature_fit_count=terminal.temperature_fit_count, reused_old_ridge_solves=1720)
    return dict(variants=selected, any_nonzero=any_nonzero, projection_sha256=PROJECTION_SHA,
                source_model_saw_support=True, selection_is_unbiased_evaluation=False, query_labels_read=False), oof, models


def predict_scene(scene, query, selection, models, op, torch, terminal, device='cuda:0'):
    n = len(query['point_id']); ids, feat, p0 = query['point_id'], query['feat'], query['prob']
    need(set(query) == {'point_id', 'coord', 'feat', 'prob'} and ids.dtype == np.int64
         and np.array_equal(ids, np.arange(n, dtype=np.int64)) and feat.dtype == np.float32 and feat.shape == (n, DIM)
         and query['coord'].dtype == np.float32 and query['coord'].shape == (n, 3) and np.isfinite(query['coord']).all(), 'query cache identity')
    probability_gate(p0, n); need(p0.dtype == np.float32, 'source probability must be float32')
    valid = np.isfinite(feat).all(1); norms = np.zeros(n, dtype=np.float64)
    norms[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1); valid &= np.isfinite(norms) & (norms > 0)
    invalid = np.flatnonzero(~valid); indices = np.flatnonzero(valid)
    probs = np.empty((5, n, CLASSES), dtype=np.float32); probs[0] = p0; probs[1] = p0
    durations, comparisons, reasons, cast_diff = {}, {}, {}, {}
    if len(indices):
        tick = time.perf_counter(); scores = op.predict_scores(feat[indices], model_state(models, 'zero', torch), device=device, batch_size=BATCH)
        need(scores.dtype == np.float64 and scores.shape == (len(indices), CLASSES) and np.isfinite(scores).all(), 'zero control score')
        zero = op.newmix(p0[indices], scores, None, 0.)
        need(zero.dtype == np.float32 and zero.tobytes() == p0[indices].tobytes(), 'zero control probability changed')
        durations['zero_update'] = dict(score_seconds=time.perf_counter()-tick, blocks=(len(indices)+BATCH-1)//BATCH)
    else: durations['zero_update'] = dict(score_seconds=0., blocks=0)
    for branch_idx, variant in enumerate(VARIANTS, 2):
        terminal.check(); chosen = selection['variants'][variant]; probs[branch_idx] = p0
        costs = {'score_seconds': 0., 'mix_seconds': 0., 'blocks': 0}; comparisons[variant] = None; cast_diff[variant] = 0.
        if chosen['alpha'] != 0. and len(indices):
            need(bool(models[variant + '_fitted']), 'selected model missing')
            state = model_state(models, variant, torch); tick = time.perf_counter()
            scores = op.predict_scores(feat[indices], state, device=device, batch_size=BATCH)
            need(scores.dtype == np.float64 and scores.shape == (len(indices), CLASSES) and np.isfinite(scores).all(), 'query score schema')
            costs['score_seconds'] = time.perf_counter()-tick; costs['blocks'] = (len(indices)+BATCH-1)//BATCH
            tick = time.perf_counter(); p64 = op.newmix(p0[indices], scores, chosen['temperature'], chosen['alpha'])
            probability_gate(p64, len(indices)); p32 = p64.astype(np.float32)
            cast_diff[variant] = float(np.max(np.abs(p64-p32.astype(np.float64))))
            probs[branch_idx, indices] = p32; costs['mix_seconds'] = time.perf_counter()-tick
            first = np.flatnonzero(valid[:min(16, n)])
            if len(first):
                gpu = op.predict_scores(feat[first], state, device=device, batch_size=BATCH)
                cpu = op.predict_scores(feat[first], state, device='cpu', batch_size=BATCH)
                comparisons[variant] = float(np.max(np.abs(gpu-cpu)))
                need(comparisons[variant] <= 1e-8, 'CPU/GPU score discrepancy')
        elif chosen['alpha'] == 0.:
            need(probs[branch_idx].tobytes() == p0.tobytes(), 'alpha-zero selected branch changed source')
        reasons[variant] = ('alpha_zero_no_score' if chosen['alpha'] == 0. else
                            'no_valid_first16' if comparisons[variant] is None else None)
        probability_gate(probs[branch_idx], n); durations[variant] = costs
    need(probs[0].tobytes() == probs[1].tobytes(), 'source/zero bytes differ')
    pred = np.stack([p.argmax(1) for p in probs]).astype(np.uint8)
    checks = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
        source_zero_exact=True, source_zero_argmax_equal=np.array_equal(pred[0], pred[1]), point_id_is_raw_row=True,
        invalid_feature_count=len(invalid), invalid_feature_rows=invalid.tolist(), probability_finite_normalized=True,
        selection={v: {key: selection['variants'][v][key] for key in ('alpha', 'lambda_rel', 'temperature')} for v in VARIANTS},
        projection_sha256=selection['projection_sha256'], model_parameters_unchanged=True,
        cpu_gpu_score_max_abs=comparisons, cpu_gpu_score_reason=reasons, fp64_to_fp32_max_abs=cast_diff)
    return probs, pred, checks, durations


def model_state(models, variant, torch):
    B = models['zero_B'] if variant == 'zero' else models[variant + '_B']
    actual = 'random_relu' if variant == 'zero' else variant
    need(B.dtype == np.float64 and B.shape == ((DIM if actual == 'linear' else RANDOM_DIM), CLASSES)
         and np.isfinite(B).all(), 'sealed fitted coefficient schema')
    need(models['W'].dtype == np.float64 and models['W'].shape == (DIM, RANDOM_DIM) and np.isfinite(models['W']).all(), 'sealed projection schema')
    return dict(coefficients=torch.as_tensor(B, dtype=torch.float64), W=torch.as_tensor(models['W'], dtype=torch.float64), variant=actual)


def save_scene(out, scene, query, selection, models, op, torch, terminal, device):
    tick = time.perf_counter(); probs, pred, checks, costs = predict_scene(scene, query, selection, models, op, torch, terminal, device)
    n = len(query['point_id']); ids = query['point_id']
    paths = {key: stem + '_' + scene + suffix for key, stem, suffix in
             (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
              ('sample', 'sample', '.npz'), ('checks', 'checks', '.json'))}
    need(all(np.array_equal(pred[i], probs[i].argmax(1)) for i in range(5)), 'prediction/probability mismatch')
    terminal.check(); save_tick = time.perf_counter()
    write_npz(out / paths['prediction'], dict(scene=np.asarray(scene), point_id=ids.copy(), pred=pred, branches=np.asarray(BRANCHES)))
    write_npz(out / paths['probability'], dict(scene=np.asarray(scene), point_id=ids.copy(), prob=probs, branches=np.asarray(BRANCHES)))
    write_npz(out / paths['sample'], dict(scene=np.asarray(scene), point_id=ids[:16].copy(), prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    write_json(out / paths['checks'], checks); costs['save_seconds'] = time.perf_counter()-save_tick
    costs['scene_wall_seconds'] = time.perf_counter()-tick; terminal.check()
    return dict(scene=scene, points=n, paths=paths, sha256={k: sha(out / p) for k, p in paths.items()},
                invalid_feature_count=checks['invalid_feature_count']), costs


def verify_selection(root, expected, inputs, ref, check):
    path = ref.safe_path(root, 'selection_seal.json'); ref.bind(path, expected); seal = read_json(path)
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == 'select'
         and seal['query_labels_read'] is False and seal['inputs'] == inputs, 'selection identity mismatch')
    need(set(seal['files']) == {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}, 'selection inventory')
    for name, digest in seal['files'].items(): check(); ref.bind(ref.safe_path(root, name), digest)
    selection = read_json(ref.safe_path(root, 'selection.json')); any_nonzero = validate_selection(selection['variants'])
    need(selection['any_nonzero'] == any_nonzero, 'selection stop mismatch')
    models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    ref.bind(path, expected); return selection, models


def verify_output(out, stage, inputs, ref):
    out = Path(out); name = 'selection_seal.json' if stage == 'select' else 'prediction_seal.json'; seal = read_json(out / name)
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == stage
         and seal['query_labels_read'] is False and seal['inputs'] == inputs, 'output seal identity')
    for member, digest in seal['files'].items(): ref.bind(ref.safe_path(out, member), digest)
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(seal['files']), 'unsealed member')
    if stage == 'select':
        need(set(seal['files']) == {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}, 'selection files')
        selection = read_json(out / 'selection.json'); need(selection['any_nonzero'] == validate_selection(selection['variants']), 'selection result')
    else:
        need(tuple(seal['branches']) == BRANCHES and seal['evaluation_performed'] is False, 'prediction branches')
        rows = seal['scene_predictions']; need(len(rows) == (1 if stage == 'smoke' else 12), 'incomplete scenes')
        for row in rows:
            need(all(seal['files'][path] == row['sha256'][key] for key, path in row['paths'].items()), 'scene artifact binding')
            with np.load(str(out / row['paths']['prediction']), allow_pickle=False) as data:
                need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                     and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
                     and data['pred'].shape == (5, row['points']) and np.all(data['pred'] < CLASSES)
                     and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction output schema')
    return seal


class Terminal:
    def __init__(self, out, stage, started=None):
        self.out, self.stage = Path(out), stage; self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[stage]; self.expired, self.finished = threading.Event(), threading.Event()
        self.lock = threading.RLock(); self.cost = dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[])
        self.runtime = {}; self.secondary = []; self.completed_scenes = 0; self.fit_count = 0; self.temperature_fit_count = 0

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('score calibration inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None):
        with self.lock:
            self.check(); value = dict(status='running', stage=self.stage, phase=phase, index=index, total=total,
                scene=scene, branch=branch, elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True); write_json(self.out / 'run.json', value, replace=True)
            print('[TEMP]', phase, index, '/', total, scene or '', branch or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try: write_json(self.out / 'timeout.json', dict(status='timeout', stage=self.stage,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally: os._exit(2)

    def finish(self, result, error, inputs, ref):
        if error is None:
            try:
                self.check(); verify_output(self.out, self.stage, inputs, ref)
                if self.stage != 'select': need(result.get('scene_count') == (1 if self.stage == 'smoke' else 12), 'incomplete scene predictions')
            except BaseException as problem: error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, stage=self.stage, engineering_passed=ok, fit_count=self.fit_count if self.stage == 'select' else 0,
                       closed_form_solve_count=self.fit_count if self.stage == 'select' else 0,
                       temperature_fit_count=self.temperature_fit_count if self.stage == 'select' else 0,
                       final_model_count=self.cost.get('final_model_count', 0),
                       scene_count=result.get('scene_count', self.completed_scenes), query_labels_read=False,
                       source_model_update_count=0, source_model_forward_executed=False, evaluation_performed=False,
                       formal_eligible=False, method_success=False, automatic_next_stage=False,
                       elapsed_seconds=time.monotonic()-self.started, secondary_errors=self.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(self.out / name, summary, replace=True)
        finally: self.finished.set()
        return ok


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    expected = dict(reference_worker=REFERENCE_SHA, score_selection_seal=SCORE_SELECTION_SHA, source_support=SOURCE_SHA,
                    bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA, scene_plan=PLAN_SHA,
                    source_cache_seal=QUERY_CACHE_SHA, protocol=PROTOCOL_SHA)
    need(all(getattr(args, key + '_sha256') == value for key, value in expected.items()), 'fixed input SHA mismatch')
    paths = {key: Path(getattr(args, key)) for key in ('reference_worker', 'source_support', 'bank', 'bank_manifest',
                                                       'scene_plan', 'operators', 'protocol')}
    paths['worker'] = Path(__file__); hashes = {key: getattr(args, key + '_sha256') for key in paths}
    for key, path in paths.items(): check(); need(sha(path) == hashes[key], 'input SHA mismatch: ' + key)
    for path in list(paths.values()) + [Path(args.source_cache_dir), Path(args.score_selection_dir)] + ([Path(args.selection_dir)] if args.selection_dir else []):
        value, target = path.resolve(), out.resolve()
        need(value != target and value not in target.parents and target not in value.parents, 'output overlaps immutable input')
    ridge = module_at(paths['reference_worker'], REFERENCE_SHA, '_score_calibration_ridge_worker')
    cache_ref_path = CACHE_REFERENCE_REMOTE
    ref = module_at(cache_ref_path, CACHE_REFERENCE_SHA, '_score_calibration_cache_worker')
    source, labels, rooms, counts = ref.load_support(args, check)
    rows = ref.validate_plan(read_json(paths['scene_plan'])); plan = read_json(paths['scene_plan']); data_root = Path(plan['data_root']).resolve()
    need(out.resolve() != data_root and out.resolve() not in data_root.parents and data_root not in out.resolve().parents, 'output overlaps geometry data')
    cache = ref.validate_query_cache(args.source_cache_dir, rows, check)
    old_selection, old_models, old_oof, old_summary_sha = verify_score_selection(args.score_selection_dir, args.score_selection_seal_sha256, ref, check)
    inputs = dict(hashes, source_cache=QUERY_CACHE_SHA, score_selection=SCORE_SELECTION_SHA); selection = models = None
    if args.stage != 'select':
        need(args.selection_dir and args.selection_seal_sha256, 'sealed support selection required')
        selection, models = verify_selection(args.selection_dir, args.selection_seal_sha256, inputs, ref, check)
        need(selection['any_nonzero'] is True, 'all selection alphas zero; no query stage')
        inputs = dict(inputs, selection_seal=args.selection_seal_sha256)
    else: need(args.selection_dir is None and args.selection_seal_sha256 is None, 'selection stage does not accept selected state')
    import torch
    terminal.torch = torch
    with ref.runtime_scope(torch, terminal):
        op = module_at(paths['operators'], args.operators_sha256, '_score_calibration_ops')
        need(all(callable(getattr(op, key, None)) for key in ('make_projection', 'projection_sha256', 'prepare_support', 'fit',
                 'predict_scores', 'newmix', 'training_weights', 'nll', 'fit_temperature', 'calibrate_select')), 'calibration operator API')
        terminal.runtime['computation'] = 'NumPy FP64 temperature calibration; FP64 support solve and query GEMM'
        write_json(out / 'runtime.json', terminal.runtime)
        write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=20261106, projection_seed=42,
                   source_model_state_sha256=MODEL_SHA, source_model_update_count=0, source_model_forward_executed=False,
                   support_labels_authorized=True, query_labels_read=False, source_model_saw_support=True,
                   source_support_cache_seal_sha256=SOURCE_SEAL_SHA, old_score_summary_sha256=old_summary_sha,
                   old_score_worker_sha256=REFERENCE_SHA, old_score_operators_sha256=OLD_OPERATOR_SHA))
        weights = op.training_weights(labels, rooms); validate_oof_identity(source, labels, rooms, old_oof, weights)
        if args.stage == 'select':
            terminal.progress('calibrate', 0, len(VARIANTS)); tick = time.perf_counter()
            selection, oof, models = run_selection(source, labels, rooms, old_oof, old_models, op, terminal)
            write_json(out / 'selection.json', selection); write_npz(out / 'support_oof.npz', oof); write_npz(out / 'models.npz', models)
            terminal.cost['selection_and_save_seconds'] = time.perf_counter()-tick
        else:
            need(op.projection_sha256(models['W']) == selection['projection_sha256'] == PROJECTION_SHA, 'projection hash mismatch')
            cache_records = {row['scene']: row for row in cache['scenes']}; records = []
            selected_rows = [row for row in rows if args.stage == 'full' or row['scene'] == 'scene0081_00']
            need(len(selected_rows) == (1 if args.stage == 'smoke' else 12), 'query stage scene count')
            for index, row in enumerate(selected_rows):
                scene = row['scene']; record = cache_records[scene]; terminal.progress('scene', index, len(selected_rows), scene=scene)
                tick = time.perf_counter(); query = ref.checked_npz(ref.safe_path(args.source_cache_dir, 'scenes/' + scene + '/query.npz'), record['query_sha256'])
                read_time = time.perf_counter()-tick
                result, cost = save_scene(out, scene, query, selection, models, op, torch, terminal, device='cuda:0')
                cost.update(scene=scene, query_read_seconds=read_time)
                ref.bind(ref.safe_path(args.source_cache_dir, 'scenes/' + scene + '/query.npz'), record['query_sha256'])
                records.append(result); terminal.cost['scenes'].append(cost); terminal.completed_scenes += 1
                terminal.progress('scene_predictions', index+1, len(selected_rows), scene=scene); del query
    for key, path in paths.items(): check(); ref.bind(path, hashes[key])
    ref.bind(cache_ref_path, CACHE_REFERENCE_SHA)
    ref.bind(ref.safe_path(args.source_cache_dir, 'cache_seal.json'), QUERY_CACHE_SHA)
    ref.bind(ref.safe_path(Path(args.source_support).parent, 'cache_seal.json'), SOURCE_SEAL_SHA)
    ref.bind(ref.safe_path(args.score_selection_dir, 'selection_seal.json'), SCORE_SELECTION_SHA)
    if args.stage != 'select':
        ref.bind(ref.safe_path(args.selection_dir, 'selection_seal.json'), args.selection_seal_sha256)
        selection_seal = read_json(ref.safe_path(args.selection_dir, 'selection_seal.json'))
        ref.bind(ref.safe_path(args.selection_dir, 'models.npz'), selection_seal['files']['models.npz'])
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        source_model_forward_executed=False, source_model_update_count=0, query_labels_read=False,
        source_cache_cost='reused sealed source extraction/support bank; historical costs not zero and not incurred in this run',
        reused_old_ridge_solves=1720, single_method_scope='source cache and fixed calibrated random-relu score/mix', batch_size=BATCH,
        amp=False, tf32=False, closed_form_solve_count=terminal.fit_count if args.stage == 'select' else 0,
        temperature_fit_count=terminal.temperature_fit_count if args.stage == 'select' else 0)
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE); check()
    seal = dict(schema_version=1, status='sealed', stage=args.stage, inputs=inputs,
                files={name: sha(out / name) for name in files}, query_labels_read=False)
    if args.stage == 'select':
        name = 'selection_seal.json'; result = dict(any_nonzero=selection['any_nonzero'], chosen={v: {
            key: selection['variants'][v][key] for key in ('alpha', 'lambda_rel', 'temperature')} for v in VARIANTS},
            old_score_selection_seal_sha256=SCORE_SELECTION_SHA)
    else:
        name = 'prediction_seal.json'; seal.update(branches=list(BRANCHES), scene_predictions=records,
                                                   evaluation_performed=False, formal_eligible=False)
        result = dict(scene_count=len(records), selection_seal_sha256=args.selection_seal_sha256,
                      old_score_selection_seal_sha256=SCORE_SELECTION_SHA)
    write_json(out / name, seal); verify_output(out, args.stage, inputs, ref)
    result['selection_seal_sha256' if args.stage == 'select' else 'prediction_seal_sha256'] = sha(out / name)
    return result, inputs, ref


def parser():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--stage', choices=('select', 'smoke', 'full'), required=True)
    for key in ('reference-worker', 'reference-worker-sha256', 'source-support', 'source-support-sha256', 'bank', 'bank-sha256',
                'bank-manifest', 'bank-manifest-sha256', 'scene-plan', 'scene-plan-sha256', 'source-cache-dir',
                'source-cache-seal-sha256', 'score-selection-dir', 'score-selection-seal-sha256',
                'operators', 'operators-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--selection-dir'); ap.add_argument('--selection-seal-sha256'); return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error, inputs, ref = {}, None, {}, None
    try:
        terminal.check(); result, inputs, ref = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('score calibration inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                                 closed_form_solve_count=terminal.fit_count, temperature_fit_count=terminal.temperature_fit_count)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, inputs, ref)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
