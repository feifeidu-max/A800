#!/usr/bin/env python3
"""Audit saved shared-shrinkage artifacts without accessing query GT or fitting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

BRANCHES = ('source', 'zero_update', 'original_linear', 'shrinkage_lda', 'isotropic_lda', 'support_selected')
VARIANTS = ('raw', 'shrinkage', 'isotropic')
VBRANCH = dict(raw='original_linear', shrinkage='shrinkage_lda', isotropic='isotropic_lda')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
STAGES = ('select', 'smoke', 'dev12', 'evaluate12', 'dev24', 'evaluate24')
SPECS = {'select': ('selection_seal.json', 6), 'smoke': ('prediction_seal.json', 6),
         'dev12': ('prediction_seal.json', 39), 'evaluate12': ('evaluation_seal.json', 5),
         'dev24': ('prediction_seal.json', 75), 'evaluate24': ('evaluation_seal.json', 5)}
HEX = re.compile(r'[0-9a-f]{64}\Z')
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
PROTOCOL_SHA = '48f294df6dcaf0bb51e99c22a9d529e83c793a6906aecdd64a9327f8445c8ce5'
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
WORKER_SHA = 'd14d8ac329615f9385b448e12c16667fd1aa46e1abc9d17c6a9e9d8a0c09cf66'
EVALUATOR_SHA = '34366433d4d9b46764935db5fefac7b63ddc57c4a2268d02e9cc7bf2de323af8'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
RIDGES = {.01: 'l0p01', .1: 'l0p1', 1.: 'l1'}
FIXED_INPUTS = dict(old_selection_seal='0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
    source_support='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    source_support_seal='b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018',
    bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    runtime_worker='72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7', protocol=PROTOCOL_SHA)
CACHE_SHA = {'smoke': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
             'dev12': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
             'dev24': 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def audit_seal(root, stage, expected):
    name, count = SPECS[stage]
    directory = root / (stage + '_attempt1_fetch1') / 'artifacts'
    seal_path = directory / name
    need(not directory.is_symlink() and not seal_path.is_symlink() and sha(seal_path) == expected,
         stage + ': external seal SHA mismatch')
    seal = read(seal_path)
    files = seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and isinstance(files, dict) and len(files) == count, stage + ': seal inventory')
    for member, digest in files.items():
        need(isinstance(member, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', member)
             and member not in ('.', '..') and isinstance(digest, str) and HEX.fullmatch(digest),
             stage + ': invalid sealed member')
        path = directory / member
        need(path.is_file() and not path.is_symlink() and sha(path) == digest,
             stage + ': member SHA mismatch: ' + member)
    need(sha(seal_path) == expected, stage + ': seal changed')
    return directory, seal


def compare(actual, saved, where, maximum):
    if isinstance(actual, dict):
        need(isinstance(saved, dict) and set(actual) == set(saved), where + ': keys')
        for key in actual:
            compare(actual[key], saved[key], where + '.' + key, maximum)
    elif isinstance(actual, list):
        need(isinstance(saved, list) and len(actual) == len(saved), where + ': length')
        for i, value in enumerate(actual):
            compare(value, saved[i], where + '[' + str(i) + ']', maximum)
    elif actual is None or isinstance(actual, (str, bool)):
        need(type(actual) is type(saved) and actual == saved, where + ': value')
    else:
        need(not isinstance(saved, bool) and isinstance(saved, (int, float)) and math.isfinite(saved), where + ': number')
        diff = abs(actual - saved)
        maximum[0] = max(maximum[0], diff)
        need(diff <= 1e-9, where + ': tolerance')


def summarize(cm):
    intersection, target, output = np.diag(cm), cm.sum(1), cm.sum(0)
    union = target + output - intersection
    iou = np.zeros(57, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    present = target > 0
    def present_mean(start, end):
        chosen = present[start:end]
        return float(100 * iou[start:end][chosen].mean()) if chosen.any() else None
    points, correct = int(target.sum()), int(intersection.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0),
                mean_iou=float(100 * iou.mean()), accuracy=float(100 * correct / points) if points else None,
                present_target_base_iou=present_mean(0, 12), present_target_novel_iou=present_mean(12, 57),
                present_target_mean_iou=present_mean(0, 57), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), intersection=intersection.tolist(),
                target=target.tolist(), union=union.tolist(), iou=(100 * iou).tolist(),
                evaluated_points=points, correct_points=correct)


def coverage(cm, total_points):
    present = np.flatnonzero(cm.sum(1) > 0).tolist()
    count, base = int(cm.sum()), sum(i < 12 for i in present)
    return dict(total_points=total_points, evaluated_points=count, ignored_points=total_points - count,
                base_present_count=base, novel_present_count=len(present) - base,
                base_coverage=base / 12, novel_coverage=(len(present) - base) / 45,
                present_class_indices=present)


def delta(a, b):
    return {k: None if a[k] is None or b[k] is None else a[k] - b[k] for k in METRICS}


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def mix(p0, score, temperature, alpha):
    if alpha == 0:
        return p0.astype(np.float64)
    scaled = (score - score.max(axis=1, keepdims=True)) / temperature
    exp = np.exp(scaled)
    prob = exp / exp.sum(axis=1, keepdims=True, dtype=np.float64)
    mixed = (1 - alpha) * p0.astype(np.float64) + alpha * prob
    return mixed / mixed.sum(axis=1, keepdims=True, dtype=np.float64)


def audit_selection(directory, seal):
    need(seal.get('stage') == 'select' and seal.get('query_labels_read') is False
         and set(seal['files']) == {'selection.json', 'support_oof.npz', 'models.npz',
                                    'input_identity.json', 'runtime.json', 'cost.json'}, 'selection inventory')
    selection, cost, identity = (read(directory / n) for n in ('selection.json', 'cost.json', 'input_identity.json'))
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict) and set(inputs) == set(FIXED_INPUTS) | {'core', 'worker', 'old_selection_files', 'old_selection_inputs'}
         and all(inputs.get(k) == v for k, v in FIXED_INPUTS.items())
         and all(isinstance(inputs[k], str) and HEX.fullmatch(inputs[k]) for k in ('core', 'worker'))
         and inputs['worker'] == WORKER_SHA
         and isinstance(inputs['old_selection_files'], dict)
         and set(inputs['old_selection_files']) == set(seal['files'])
         and all(isinstance(x, str) and HEX.fullmatch(x) for x in inputs['old_selection_files'].values())
         and isinstance(inputs['old_selection_inputs'], dict) and bool(inputs['old_selection_inputs']), 'selection inputs')
    need(identity.get('inputs') == inputs and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('source_seed') == 20261106 and identity.get('source_model_loaded') is False
         and identity.get('source_model_forward_executed') is False and identity.get('source_model_update_count') == 0
         and identity.get('query_labels_read') is False and identity.get('support_point_labels_read') is True, 'selection identity')
    variants = selection['variants']
    need(set(variants) == set(VARIANTS) and selection.get('query_labels_read') is False
         and selection.get('source_model_saw_support') is True and selection.get('selection_is_unbiased_evaluation') is False
         and selection.get('old_models_sha256') == inputs['old_selection_files']['models.npz']
         and selection.get('projection_sha256') == W_SHA, 'selection metadata')

    def check_grid(rows, variant):
        parameter = 'lambda_rel' if variant == 'raw' else 'rho'
        allowed = {'raw': (.01, .1, 1.), 'shrinkage': (.01, .1), 'isotropic': (1.,)}
        pairs = [(v, r) for v in (('shrinkage', 'isotropic') if variant is None else (variant,)) for r in allowed[v]]
        need(isinstance(rows, list) and len(rows) == 1 + 4 * len(pairs), 'grid size')
        indexed, temperatures = {}, {}
        for row in rows:
            a, r, t = (row.get(k) for k in ('alpha', parameter, 'temperature'))
            v = row.get('variant') if variant is None else (None if a == 0 else variant)
            need(finite(a) and a in (0, .05, .1, .2, .4) and finite(row.get('nll')), 'grid value')
            if a == 0:
                need(v is None and r is None and t is None, 'source grid')
            else:
                need((v, r) in pairs and finite(t) and .0001 <= t <= 10000, 'grid tuple')
                need((v, r) not in temperatures or temperatures[v, r] == t, 'grid temperature')
                temperatures[v, r] = t
            key = (v, r, a)
            need(key not in indexed, 'duplicate grid tuple')
            indexed[key] = row
        expected = {(None, None, 0)} | {(v, r, a) for v, r in pairs for a in (.05, .1, .2, .4)}
        need(set(indexed) == expected, 'grid inventory')
        base = indexed[(None, None, 0)]
        minimum = min(row['nll'] for row in rows)
        best = base if base['nll'] - minimum <= 1e-12 else min(
            (row for row in rows if row['alpha'] and row['nll'] <= minimum + 1e-12),
            key=lambda row: (row['alpha'], -row[parameter]))
        return indexed, base, best

    merged, base, best = check_grid(selection['grid'], None)
    grids = {}
    for v in VARIANTS:
        rec = variants[v]
        grid, vbase, winner = check_grid(rec['grid'], v)
        grids[v] = grid
        parameter = 'lambda_rel' if v == 'raw' else 'rho'
        for key, row in grid.items():
            if v != 'raw':
                other = merged[key]
                need(row['temperature'] == other['temperature'] and abs(row['nll'] - other['nll']) <= 1e-10, 'local/global grid mismatch')
        need(abs(vbase['nll'] - base['nll']) <= 1e-10
             and all(rec.get(k) == winner[k] for k in ('alpha', parameter, 'temperature'))
             and abs(rec['baseline_nll'] - vbase['nll']) <= 1e-10
             and abs(rec['selected_nll'] - winner['nll']) <= 1e-10
             and abs(rec['improvement'] - (vbase['nll'] - winner['nll'])) <= 1e-10, 'local winner')
    need(variants['raw']['alpha'] in (.05, .1, .2, .4), 'raw inherited positive alpha')
    temperatures = selection['temp_by_rho']
    need(isinstance(temperatures, dict) and set(temperatures) == {'0.01', '0.1', '1.0'}, 'temperature inventory')
    for rho in RIDGES:
        temperature = temperatures[str(rho)]['temperature']
        need(finite(temperature) and all(row['temperature'] == temperature for row in selection['grid']
                                        if row.get('rho') == rho), 'rho temperature mismatch')
    need(selection['winner'] == best and abs(selection['baseline_nll'] - base['nll']) <= 1e-10
         and abs(selection['selected_nll'] - best['nll']) <= 1e-10
         and abs(selection['improvement'] - (base['nll'] - best['nll'])) <= 1e-10, 'global winner')
    if best['alpha']:
        need(all(best[k] == variants[best['variant']][k] for k in ('alpha', 'rho', 'temperature')), 'winner mapping')
    final_count = sum(variants[v]['alpha'] > 0 for v in ('shrinkage', 'isotropic'))
    need(cost.get('oof_fit_count') == 573 and cost.get('final_fit_count') == final_count
         and cost.get('fit_count') == selection.get('fit_count') == 573 + final_count
         and cost.get('temperature_fit_count') == selection.get('temperature_fit_count') == 3
         and cost.get('source_model_forward_executed') is False and cost.get('query_labels_read') is False, 'selection cost')
    with np.load(directory / 'models.npz', allow_pickle=False) as d:
        keys = {'W', 'raw_B', 'raw_fitted', 'raw_lambda_abs', 'raw_residual'} | {
            v + '_' + k for v in ('shrinkage', 'isotropic') for k in ('B', 'bias', 'mu', 'tau', 'rho', 'residual', 'fitted')}
        need(set(d.files) == keys, 'model inventory')
        w = d['W']
        need(w.dtype == np.float64 and w.shape == (256, 512) and np.isfinite(w).all()
             and hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest() == W_SHA, 'projection')
        need(d['raw_fitted'].dtype == np.bool_ and d['raw_fitted'].shape == () and bool(d['raw_fitted'])
             and d['raw_B'].dtype == np.float64 and d['raw_B'].shape == (256, 57) and np.isfinite(d['raw_B']).all(), 'raw model')
        for k in ('lambda_abs', 'residual'):
            a = d['raw_' + k]
            need(a.dtype == np.float64 and a.shape == () and np.isfinite(a), 'raw model scalar')
        need(d['raw_lambda_abs'] > 0 and 0 <= d['raw_residual'] <= 1e-8, 'raw residual')
        for v in ('shrinkage', 'isotropic'):
            flag = d[v + '_fitted']
            need(flag.dtype == np.bool_ and flag.shape == () and bool(flag) == (variants[v]['alpha'] > 0), 'fitted flag')
            for k in ('B', 'bias', 'mu', 'tau', 'rho', 'residual'):
                a = d[v + '_' + k]
                need(a.dtype == np.float64 and np.isfinite(a).all(), 'model numeric')
                need(a.shape == ({'B': (256, 57), 'bias': (57,), 'mu': (57, 256)}.get(k, ()) if bool(flag) else (0,)), 'model shape')
            if bool(flag):
                need(d[v + '_tau'] > 0 and d[v + '_rho'] == variants[v]['rho']
                     and 0 <= d[v + '_residual'] <= 1e-8, 'model diagnostics')
    with np.load(directory / 'support_oof.npz', allow_pickle=False) as d:
        keys = {'row_index', 'point_id', 'scene', 'room', 'label', 'weight', 'source_prob', 'raw_prob',
                'shrinkage_prob', 'isotropic_prob', 'fold_rooms', 'fold_mu', 'fold_train_count', 'fold_tau', 'fold_residual'} | {
                    prefix + suffix for prefix in ('raw_score_', 'rho_score_') for suffix in RIDGES.values()}
        need(set(d.files) == keys, 'OOF inventory')
        n = 7135
        ids, scenes, rooms, labels, weights, p0 = (d[k] for k in ('point_id', 'scene', 'room', 'label', 'weight', 'source_prob'))
        need(d['row_index'].dtype == np.int64 and np.array_equal(d['row_index'], np.arange(n))
             and ids.dtype == np.int64 and ids.shape == (n,) and np.all(ids >= 0)
             and scenes.shape == rooms.shape == (n,) and scenes.dtype.kind == rooms.dtype.kind == 'U'
             and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes)
             and np.array_equal(rooms, np.asarray([str(s)[:9] for s in scenes]))
             and len(set(zip(scenes.tolist(), ids.tolist()))) == n and len(np.unique(scenes)) == 237
             and len(np.unique(rooms)) == 191 and labels.shape == (n,) and labels.dtype.kind in 'iu'
             and np.array_equal(np.unique(labels), np.arange(57)), 'OOF identity')
        need(weights.dtype == np.float64 and weights.shape == (n,) and np.isfinite(weights).all()
             and np.all(weights > 0) and abs(float(weights.sum()) - 1) <= 1e-12, 'OOF weights')
        expected_weights = np.empty(n, dtype=np.float64)
        for cls in range(57):
            unique = np.unique(rooms[labels == cls])
            need(len(unique) >= 2, 'OOF class room coverage')
            for room in unique:
                mask = (labels == cls) & (rooms == room)
                expected_weights[mask] = 1. / (57 * len(unique) * int(mask.sum()))
        need(np.allclose(weights, expected_weights, rtol=0, atol=1e-15), 'OOF weights differ')
        def nll(p, dtype):
            need(p.dtype == dtype and p.shape == (n, 57) and np.isfinite(p).all()
                 and np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1, dtype=np.float64), 1, rtol=0, atol=1e-5), 'OOF probabilities')
            target = p[np.arange(n), labels].astype(np.float64)
            need(np.all(target > 0), 'OOF target probability')
            return float(-np.sum(weights * np.log(target), dtype=np.float64))
        source_nll = nll(p0, np.float32)
        need(abs(source_nll - selection['baseline_nll']) <= 1e-10, 'source OOF NLL')
        for prefix in ('raw_score_', 'rho_score_'):
            for suffix in RIDGES.values():
                score = d[prefix + suffix]
                need(score.dtype == np.float64 and score.shape == (n, 57) and np.isfinite(score).all(), 'OOF score')
        for v in VARIANTS:
            rec = variants[v]
            p = d[v + '_prob']
            need(abs(nll(p, np.float64) - rec['selected_nll']) <= 1e-10, 'selected OOF NLL')
            parameter = 'lambda_rel' if v == 'raw' else 'rho'
            for row in rec['grid']:
                expected_p = p0.astype(np.float64) if row['alpha'] == 0 else mix(
                    p0, d[('raw_score_' if v == 'raw' else 'rho_score_') + RIDGES[row[parameter]]], row['temperature'], row['alpha'])
                need(abs(nll(expected_p, np.float64) - row['nll']) <= 1e-10, 'grid OOF NLL')
                if all(row[k] == rec[k] for k in ('alpha', parameter, 'temperature')):
                    need(np.allclose(p, expected_p, rtol=0, atol=1e-14), 'selected OOF probability')
                    if row['alpha'] == 0:
                        need(np.array_equal(p, p0.astype(np.float64)), 'zero alpha OOF source copy')
        unique = np.unique(rooms)
        folds, mu, counts, tau, residual = (d[k] for k in ('fold_rooms', 'fold_mu', 'fold_train_count', 'fold_tau', 'fold_residual'))
        need(folds.dtype.kind == 'U' and np.array_equal(folds, unique)
             and mu.dtype == np.float64 and mu.shape == (191, 57, 256) and np.isfinite(mu).all()
             and counts.dtype == np.int64 and counts.shape == (191,)
             and np.array_equal(counts, np.array([n - int(np.sum(rooms == r)) for r in unique], dtype=np.int64))
             and tau.dtype == residual.dtype == np.float64 and tau.shape == (191,) and residual.shape == (191, 3)
             and np.isfinite(tau).all() and np.all(tau > 0) and np.isfinite(residual).all()
             and np.all((residual >= 0) & (residual <= 1e-8)), 'OOF fold diagnostics')
    return selection, cost


def audit_predictions(directory, seal, stage, selection, select_sha, selection_inputs):
    scenes, rows = seal.get('scenes'), seal.get('scene_predictions')
    count = {'smoke': 1, 'dev12': 12, 'dev24': 24}[stage]
    need(seal.get('stage') == stage and seal.get('selection_seal') == select_sha
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True
         and isinstance(scenes, list) and len(scenes) == len(set(scenes)) == count
         and isinstance(rows, list) and len(rows) == count, stage + ': prediction identity')
    need(seal.get('inputs') == dict(selection_inputs, selection_seal=select_sha, cache_seal=CACHE_SHA[stage]),
         'prediction input identity')
    identity = read(directory / 'input_identity.json')
    need(identity.get('inputs') == seal['inputs'] and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('source_seed') == 20261106 and identity.get('source_model_loaded') is False
         and identity.get('source_model_forward_executed') is False and identity.get('source_model_update_count') == 0
         and identity.get('support_point_labels_read') is False and identity.get('query_labels_read') is False, 'prediction identity')
    files = {'input_identity.json', 'runtime.json', 'cost.json'}
    winner = selection['winner']
    selected = 'source' if winner['alpha'] == 0 else VBRANCH[winner['variant']]
    selected_index = BRANCHES.index(selected)
    for scene, row in zip(scenes, rows):
        need(isinstance(scene, str) and re.fullmatch(r'scene\d{4}_\d{2}', scene)
             and row.get('scene') == scene and type(row.get('points')) is int and row['points'] > 0, 'scene identity')
        n = row['points']; m = min(16, n)
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        files.update(paths.values())
        need(row.get('paths') == paths and row.get('sha256') == {k: seal['files'].get(v) for k, v in paths.items()}, 'scene paths')
        with np.load(directory / paths['prediction'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction fields')
            ids, pred = d['point_id'], d['pred']
            need(d['scene'].shape == () and d['scene'].dtype.kind == 'U' and str(d['scene']) == scene
                 and d['branches'].dtype.kind == 'U' and d['branches'].shape == (6,) and tuple(d['branches']) == BRANCHES
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n))
                 and pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < 57), 'prediction arrays')
            ids, pred = ids.copy(), pred.copy()
        with np.load(directory / paths['sample'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'prob', 'branches'} and d['scene'].shape == ()
                 and d['scene'].dtype.kind == 'U' and str(d['scene']) == scene
                 and d['branches'].dtype.kind == 'U' and d['branches'].shape == (6,) and tuple(d['branches']) == BRANCHES
                 and d['point_id'].dtype == np.int64 and np.array_equal(d['point_id'], ids[:m]), 'sample identity')
            prob = d['prob']
            need(prob.dtype == np.float32 and prob.shape == (6, m, 57) and np.isfinite(prob).all()
                 and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(2, dtype=np.float64), 1, rtol=0, atol=1e-5)
                 and np.array_equal(prob.argmax(2), pred[:, :m]), 'sample probabilities')
            prob = prob.copy()
        checks = read(directory / paths['checks'])
        need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is False
             and checks.get('source_model_update_count') == 0 and checks.get('model_parameters_unchanged') is True
             and checks.get('source_zero_exact') is True and checks.get('source_zero_argmax_equal') is True
             and checks.get('point_id_is_raw_row') is True and checks.get('full_probability_saved') is False
             and np.array_equal(pred[0], pred[1]) and prob[0].tobytes() == prob[1].tobytes(), 'source zero')
        invalid = checks.get('invalid_feature_rows')
        def valid_rows(value):
            return isinstance(value, list) and all(type(i) is int and 0 <= i < n for i in value) and len(set(value)) == len(value)
        need(valid_rows(invalid) and len(invalid) == checks.get('invalid_feature_count') == row.get('invalid_feature_count'), 'invalid rows')
        by_variant = checks.get('invalid_rows_by_variant')
        need(isinstance(by_variant, dict) and set(by_variant) == set(VARIANTS), 'variant invalid inventory')
        for v in VARIANTS:
            bad = by_variant[v]; idx = BRANCHES.index(VBRANCH[v])
            need(valid_rows(bad) and set(bad) == set(invalid), 'variant invalid rows')
            first = [i for i in bad if i < m]
            need(np.array_equal(pred[idx, bad], pred[0, bad]) and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'variant fallback')
        first = [i for i in invalid if i < m]
        need(np.array_equal(pred[:, invalid], np.broadcast_to(pred[0, invalid], (6, len(invalid))))
             and all(prob[i, first].tobytes() == prob[0, first].tobytes() for i in range(1, 6)), 'invalid source fallback')
        hashes = checks.get('probability_sha256')
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(x, str) and HEX.fullmatch(x) for x in hashes.values())
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57])
             and hashes['source'] == hashes['zero_update'], 'recorded probability hashes')
        need(checks.get('selected_branch') == selected and checks.get('selected_exact') is True
             and hashes['support_selected'] == hashes[selected] and np.array_equal(pred[5], pred[selected_index])
             and prob[5].tobytes() == prob[selected_index].tobytes(), 'selected copy')
        for v in VARIANTS:
            if selection['variants'][v]['alpha'] == 0:
                idx = BRANCHES.index(VBRANCH[v])
                need(hashes[BRANCHES[idx]] == hashes['source'] and np.array_equal(pred[idx], pred[0])
                     and prob[idx].tobytes() == prob[0].tobytes(), 'alpha zero source copy')
        scores = checks.get('cpu_gpu_score_max_abs')
        need(isinstance(scores, dict) and set(scores) == set(VARIANTS), 'score diagnostics')
        for v, value in scores.items():
            no_valid_sample = all(i in set(by_variant[v]) for i in range(m))
            need((value is None and (selection['variants'][v]['alpha'] == 0 or no_valid_sample))
                 or (finite(value) and 0 <= value <= 1e-8), 'score diagnostic')
    need(set(seal['files']) == files, 'prediction inventory')
    cost = read(directory / 'cost.json')
    need(cost.get('fit_count') == 0 and cost.get('temperature_fit_count') == 0
         and cost.get('source_model_forward_executed') is False, 'prediction costs')
    return scenes, cost


def audit_evaluation(directory, seal, stage, select_sha, pred_sha, scenes, selection):
    stage_name = 'shrinkage_discriminant_' + stage
    need(seal.get('stage') == stage_name and seal.get('selection_seal_sha256') == select_sha
         and seal.get('prediction_seal_sha256') == pred_sha
         and set(seal['files']) == {'evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json'}, 'evaluation seal')
    result, summary, identity = (read(directory / x) for x in ('evaluation.json', 'results_summary.json', 'input_identity.json'))
    need(result.get('status') == 'completed' and result.get('stage') == stage_name
         and result.get('prediction_seal_sha256') == identity.get('prediction_seal_sha256') == pred_sha
         and result.get('selection_seal_sha256') == identity.get('selection_seal_sha256') == select_sha
         and result.get('scenes') == scenes and tuple(result.get('branches', ())) == BRANCHES
         and result.get('zero_union_policy') == 'zero_iou_in_all_class_macro'
         and result.get('predictions_fully_sealed_before_target_read') is True
         and result.get('selection') == selection and identity.get('protocol_sha256') == PROTOCOL_SHA
         and identity.get('cache_seal_sha256') == CACHE_SHA[stage]
         and identity.get('prediction_worker_sha256') == WORKER_SHA
         and identity.get('evaluator_sha256') == EVALUATOR_SHA
         and identity.get('reference_evaluator_sha256') == REFERENCE_SHA
         and all(result.get(k) == v for k, v in identity.items()), 'evaluation identity')
    with np.load(directory / 'confusion.npz', allow_pickle=False) as d:
        need(set(d.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'confusion fields')
        cm, total = d['scene_confusion'], d['confusion']
        need(cm.shape == (len(scenes), 6, 57, 57) and total.shape == (6, 57, 57)
             and cm.dtype == total.dtype == np.int64 and np.all(cm >= 0) and np.array_equal(cm.sum(0), total)
             and d['scenes'].dtype.kind == d['branches'].dtype.kind == 'U'
             and d['scenes'].shape == (len(scenes),) and d['branches'].shape == (6,)
             and list(d['scenes']) == scenes and tuple(d['branches']) == BRANCHES, 'confusion arrays')
    need(np.all(cm.sum(3) == cm[:, :1].sum(3)) and np.array_equal(cm[:, 0], cm[:, 1]), 'confusion target/source')
    winner = selection['winner']
    chosen = 0 if winner['alpha'] == 0 else BRANCHES.index(VBRANCH[winner['variant']])
    need(np.array_equal(cm[:, 5], cm[:, chosen]), 'selected confusion')
    for v in VARIANTS:
        if selection['variants'][v]['alpha'] == 0:
            need(np.array_equal(cm[:, BRANCHES.index(VBRANCH[v])], cm[:, 0]), 'zero alpha confusion')
    maximum = [0.0]
    metrics = [summarize(total[i]) for i in range(6)]
    agg = result['aggregate']
    compare(agg, summary['aggregate'], stage + '.summary.aggregate', maximum)
    compare(result['target_coverage'], summary['target_coverage'], stage + '.summary.coverage', maximum)
    need(summary.get('status') == 'completed' and summary.get('stage') == stage_name
         and set(result['per_scene']) == set(result['leave_one_scan']) == set(scenes)
         and set(agg) == set(BRANCHES), 'evaluation inventory')
    transitions, total_points = {}, 0
    for si, scene in enumerate(scenes):
        record = result['per_scene'][scene]; n = record['n_points']; total_points += n
        need(type(n) is int and n >= int(cm[si, 0].sum()) and set(record['branches']) == set(BRANCHES)
             and set(result['leave_one_scan'][scene]) == set(BRANCHES), 'per-scene inventory')
        compare(coverage(cm[si, 0], n), record['target_coverage'], scene + '.coverage', maximum)
        per = [summarize(cm[si, i]) for i in range(6)]
        leave = [summarize(total[i] - cm[si, i]) for i in range(6)]
        for i, branch in enumerate(BRANCHES):
            item = record['branches'][branch]; held = result['leave_one_scan'][scene][branch]
            compare(per[i], item['metrics'], scene + '.' + branch, maximum)
            compare(leave[i], held['metrics'], scene + '.leave.' + branch, maximum)
            compare(delta(leave[i], leave[0]), held['delta_pp_vs_source'], scene + '.leave.delta', maximum)
            need(set(item['comparisons']) == {'vs_source', 'vs_original_linear'}, 'scene comparisons')
            for name, j in (('vs_source', 0), ('vs_original_linear', 2)):
                comp = item['comparisons'][name]; trans = comp['transition']
                need(comp['reference_branch'] == BRANCHES[j], 'comparison reference')
                compare(delta(per[i], per[j]), comp['delta_pp'], scene + '.delta', maximum)
                need(set(trans) == {'total_points', 'evaluated_points', 'changed_all_points', 'changed', 'corrected', 'damaged',
                                    'net_corrected', 'base_to_novel', 'novel_to_base', 'correct_base_to_novel_damage',
                                    'correct_novel_to_base_damage', 'novel_to_correct_base', 'base_to_correct_novel'}
                     and all(type(x) is int and x >= 0 for k, x in trans.items() if k != 'net_corrected')
                     and type(trans.get('net_corrected')) is int and trans['net_corrected'] == trans['corrected'] - trans['damaged']
                     and trans['net_corrected'] == int(np.trace(cm[si, i]) - np.trace(cm[si, j]))
                     and trans['total_points'] == n and trans['evaluated_points'] == int(cm[si, i].sum()), 'saved transition')
                key = (branch, name)
                if key not in transitions:
                    transitions[key] = {k: 0 for k in trans}
                need(set(transitions[key]) == set(trans), 'transition schema')
                for k, value in trans.items():
                    transitions[key][k] += value
    compare(coverage(total[0], total_points), result['target_coverage'], stage + '.coverage', maximum)
    for i, branch in enumerate(BRANCHES):
        item = agg[branch]
        compare(metrics[i], item['metrics'], stage + '.aggregate.' + branch, maximum)
        compare(delta(metrics[i], metrics[2]), item['delta_pp_vs_original_linear'], stage + '.raw.delta', maximum)
        need(set(item['comparisons']) == {'vs_source', 'vs_original_linear'}, 'aggregate comparisons')
        for name, j in (('vs_source', 0), ('vs_original_linear', 2)):
            comp = item['comparisons'][name]
            need(comp['reference_branch'] == BRANCHES[j], 'aggregate comparison reference')
            compare(delta(metrics[i], metrics[j]), comp['delta_pp'], stage + '.aggregate.delta', maximum)
            compare(transitions[(branch, name)], comp['transition'], stage + '.transition', maximum)
            need(comp['transition']['net_corrected'] == int(np.trace(total[i]) - np.trace(total[j])), 'aggregate net')
    need(len(result['class_names']) == len(result['raw_class_ids']) == 57, 'class metadata')
    return result, metrics, maximum[0]


def make_report(selection, cost, predictions, evaluations):
    winner = selection['winner']
    lines = ['# 原始特征共享收缩判别：保存结果复算', '', '## 支持选择',
             '统一赢家：{}；相对源支持 NLL 改善 {:.9g}。'.format(
                 'source' if winner['alpha'] == 0 else winner['variant'], selection['improvement']),
             '| 分支 | λ_rel 或 ρ | T | α | 支持 NLL |', '|---|---:|---:|---:|---:|']
    for v in VARIANTS:
        r = selection['variants'][v]
        lines.append('| {} | {} | {} | {} | {:.9f} |'.format(v, r['lambda_rel' if v == 'raw' else 'rho'], r['temperature'], r['alpha'], r['selected_nll']))
    lines += ['', '## 累计混淆矩阵', '单位为百分点；B/N 为 Base/Novel IoU，H 为 HM，Acc 为点准确率。零并集类按零计入。',
              '| 范围 | 分支 | B | N | H | Acc | ΔH 对 source | ΔH 对 raw |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    transitions = []
    for stage in ('dev12', 'dev24'):
        result, metrics, _ = evaluations[stage]
        for i, label in ((0, 'source'), (2, 'raw'), (3, 'shrinkage'), (4, 'isotropic'), (5, 'selected')):
            m = metrics[i]
            acc = '未定义' if m['accuracy'] is None else '{:.6f}'.format(m['accuracy'])
            lines.append('| {} | {} | {:.6f} | {:.6f} | {:.6f} | {} | {:+.6f} | {:+.6f} |'.format(
                stage, label, m['base_iou'], m['novel_iou'], m['hm'], acc, m['hm'] - metrics[0]['hm'], m['hm'] - metrics[2]['hm']))
        for comparison in ('vs_source', 'vs_original_linear'):
            t = result['aggregate']['support_selected']['comparisons'][comparison]['transition']
            transitions.append('{} selected {}：已保存配对纠正 {}、损伤 {}、净值 {}。'.format(
                stage, comparison, t['corrected'], t['damaged'], t['net_corrected']))
    d12 = evaluations['dev12'][1][5]['hm'] - evaluations['dev12'][1][2]['hm']
    d24 = evaluations['dev24'][1][5]['hm'] - evaluations['dev24'][1][2]['hm']
    passed = d12 > 0 and d24 > 0 and max(d12, d24) >= .1
    lines += [''] + transitions + ['', '## 扩展门与边界',
              '按预注册规则，selected 相对 raw 的 ΔH 分别为 {:+.6f}、{:+.6f} 百分点，{}扩大验证条件；单头成绩不替换支持选择。'.format(
                  d12, d24, '满足' if passed else '不满足'),
              'OOF 为 7135 支持点、237 扫描、191 物理房间；新 OOF solve {} 次、终拟合 {} 次、温度拟合 {} 次。'.format(
                  cost['oof_fit_count'], cost['final_fit_count'], cost['temperature_fit_count']),
              '选择阶段封存前耗时 {:.3f}s；原 raw 的支持提取、OOF 和温度等历史工作被复用，不是零成本。'.format(cost['elapsed_before_seal_seconds'])]
    for stage in ('smoke', 'dev12', 'dev24'):
        c = predictions[stage][1]
        lines.append('{}：封存前 {:.3f}s，预测场景墙钟时间之和 {:.3f}s；本阶段新拟合和源 forward 均为零。'.format(
            stage, c['elapsed_before_seal_seconds'], sum(x.get('prediction_wall_seconds', 0) for x in c['scenes'])))
    lines += ['', '源 checkpoint 是第一工作完整双教师系统的最终学生，HOP3D 仅为代码/架构来源；本轮复用缓存，不加载源模型、不 forward、不更新源参数。',
              '12/24 验证扫描已有验证集曝光，并非盲测；历史五注册两随机种子构成的 10 个配对结果不是 10 次独立训练。支持曾被源训练看见，OOF 选择不是无偏泛化评估。',
              '已逐成员核验外部 seal 及 SHA，并由已保存混淆矩阵复算统计；纠正/损伤引用已保存配对统计，仅核对净值与对角线之差，未重建配对纠损。',
              '完整 query 概率未保存：即时完整概率 SHA 只核格式和已记录等式，实际概率仅核保存样本；不能声称后置独立复核全部概率或重算其哈希。']
    return ('\n'.join(lines) + '\n').encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seals-json', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root, out, seals_path = args.root.resolve(), args.out_dir.resolve(), args.seals_json.resolve()
    need(not out.exists() and out != root and out not in root.parents
         and out != seals_path and out not in seals_path.parents, 'fresh output must not overlap input')
    for stage in STAGES:
        artifact_root = root / (stage + '_attempt1_fetch1')
        need(out != artifact_root and out not in artifact_root.parents and artifact_root not in out.parents,
             'output must not overlap archived artifacts')
    expected = read(seals_path)
    need(isinstance(expected, dict) and set(expected) == set(STAGES)
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in expected.values()), 'six external SHA values required')
    audited = {stage: audit_seal(root, stage, expected[stage]) for stage in STAGES}
    selection, cost = audit_selection(*audited['select'])
    predictions = {stage: audit_predictions(*audited[stage], stage, selection, expected['select'], audited['select'][1]['inputs'])
                   for stage in ('smoke', 'dev12', 'dev24')}
    evaluations = {stage: audit_evaluation(*audited['evaluate' + stage[3:]], stage, expected['select'],
                    expected[stage], predictions[stage][0], selection) for stage in ('dev12', 'dev24')}
    for stage in STAGES:
        audit_seal(root, stage, expected[stage])
    counts = {stage: len(audited[stage][1]['files']) for stage in STAGES}
    need(sum(counts.values()) == 136, 'sealed member count')
    report = make_report(selection, cost, predictions, evaluations)
    need(len(report) < 240000 and report.startswith(b'# ') and report.endswith(b'\n'), 'report size')
    audit = dict(schema_version=1, sealed_member_count=136, members_by_stage=counts,
                 external_seal_sha256=expected, member_sha256_passed=True,
                 metrics_max_abs_diff={stage: evaluations[stage][2] for stage in ('dev12', 'dev24')},
                 full_probability_independently_rechecked=False, query_gt_read=False,
                 checkpoint_loaded=False, forward_executed=False, refit_performed=False)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'report.md').open('xb') as stream:
        stream.write(report)
    with (out / 'saved_audit.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(report=str(out / 'report.md'), audit=str(out / 'saved_audit.json'),
                          report_bytes=len(report), **audit), ensure_ascii=False))


if __name__ == '__main__':
    main()
