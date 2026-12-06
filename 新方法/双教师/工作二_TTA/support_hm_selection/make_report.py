#!/usr/bin/env python3
"""Audit saved support-IoU-HM selection and evaluation artifacts without fitting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

BRANCHES = ('source', 'zero_update', 'original_linear', 'nll_selected', 'hm_selected')
VARIANTS = ('raw', 'l2', 'cl2')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
STAGES = ('select', 'smoke', 'dev12', 'evaluate12', 'dev24', 'evaluate24')
SPECS = {'select': ('selection_seal.json', 6), 'smoke': ('prediction_seal.json', 6),
         'dev12': ('prediction_seal.json', 39), 'evaluate12': ('evaluation_seal.json', 5),
         'dev24': ('prediction_seal.json', 75), 'evaluate24': ('evaluation_seal.json', 5)}
HEX = re.compile(r'[0-9a-f]{64}\Z')
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
PROTOCOL_SHA = '8e2fef41a6a9139e906a2e3310a57b2b088492c99f44140c5a6f769db2c44bd7'
CORE_SHA = 'ee6e899968658d77fb06849027935960515f591fd987537b233fb45b2fc3ff8c'
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
WORKER_SHA = 'a21a7e46eccbbf38e4d2e1ba8c5fd66bb4b7d199b575f6dc5a4cd8ef1bafc885'
EVALUATOR_SHA = '120408e5a2d0e28534d7317de6666680fdea27d33ef3b5ca26fc56a9776e1875'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
RIDGES = {.01: 'l0p01', .1: 'l0p1', 1.: 'l1'}
FIXED_INPUTS = dict(old_selection_seal='9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa',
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


def tuple_of(row, variant=None):
    return dict(variant=row.get('variant', variant) if row['alpha'] else None,
                lambda_rel=row['lambda_rel'], temperature=row['temperature'], alpha=row['alpha'])


def support_metrics(cm):
    metrics = summarize(cm)
    return {key: metrics[key] for key in ('base_iou', 'novel_iou', 'hm', 'accuracy')}


def audit_selection(directory, seal):
    names = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
    need(seal.get('stage') == 'select' and seal.get('query_labels_read') is False and set(seal['files']) == names,
         'selection inventory')
    selection, cost, identity = (read(directory / x) for x in ('selection.json', 'cost.json', 'input_identity.json'))
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict) and set(inputs) == set(FIXED_INPUTS) | {'core', 'worker', 'old_selection_files', 'old_selection_inputs'}
         and all(inputs[k] == v for k, v in FIXED_INPUTS.items()) and inputs['core'] == CORE_SHA
         and inputs['worker'] == WORKER_SHA, 'selection input identity')
    old_files, old_inputs = inputs['old_selection_files'], inputs['old_selection_inputs']
    need(isinstance(old_files, dict) and set(old_files) == names
         and old_files['selection.json'] == '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
         and old_files['models.npz'] == 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
         and all(isinstance(x, str) and HEX.fullmatch(x) for x in old_files.values())
         and isinstance(old_inputs, dict)
         and old_inputs.get('worker') == '38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea'
         and old_inputs.get('core') == '19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39'
         and old_inputs.get('protocol') == '16ffc5d7c8ee25fc07fc333ddbdd413d51c40d2f6880026f8e65f715f0306521', 'old provenance')
    need(identity.get('inputs') == inputs and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('source_seed') == 20261106 and identity.get('source_model_loaded') is False
         and identity.get('source_model_forward_executed') is False and identity.get('source_model_update_count') == 0
         and identity.get('query_labels_read') is False and identity.get('support_point_labels_read') is True, 'selection identity')
    need(selection.get('old_selection_seal') == FIXED_INPUTS['old_selection_seal']
         and selection.get('old_selection_files') == old_files and selection.get('projection_sha256') == W_SHA
         and selection.get('query_labels_read') is False and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False, 'selection metadata')
    variants, grid = selection['variants'], selection['grid']
    need(set(variants) == set(VARIANTS) and isinstance(grid, list) and len(grid) == 37, 'grid inventory')
    keys, temperatures = set(), {}
    for row in grid:
        v, lam, t, a = (row.get(k) for k in ('variant', 'lambda_rel', 'temperature', 'alpha'))
        need(finite(a) and a in (0, .05, .1, .2, .4) and finite(row.get('nll')), 'grid numeric')
        if a == 0:
            need(v is None and lam is None and t is None, 'source tuple')
        else:
            need(v in VARIANTS and lam in RIDGES and finite(t) and .0001 <= t <= 10000, 'grid tuple')
            need((v, lam) not in temperatures or temperatures[v, lam] == t, 'temperature identity')
            temperatures[v, lam] = t
        key = (v, lam, a)
        need(key not in keys, 'duplicate grid tuple')
        keys.add(key)
    need(keys == {(None, None, 0)} | {(v, lam, a) for v in VARIANTS for lam in RIDGES for a in (.05, .1, .2, .4)}, 'grid members')
    source = next(row for row in grid if row['alpha'] == 0)
    for v in VARIANTS:
        rec = variants[v]; local = rec['grid']
        need(isinstance(local, list) and len(local) == 13, 'local grid size')
        seen = set()
        for row in local:
            key = (None if row['alpha'] == 0 else v, row['lambda_rel'], row['alpha'])
            matches = [x for x in grid if (x['variant'], x['lambda_rel'], x['alpha']) == key]
            need(key not in seen and len(matches) == 1 and row['temperature'] == matches[0]['temperature']
                 and abs(row['nll'] - matches[0]['nll']) <= 1e-10, 'local candidate')
            seen.add(key)
        minimum = min(x['nll'] for x in local)
        base = next(x for x in local if x['alpha'] == 0)
        best = base if base['nll'] - minimum <= 1e-12 else min(
            (x for x in local if x['nll'] <= minimum + 1e-12), key=lambda x: (x['alpha'], -(x['lambda_rel'] or 0)))
        need(all(rec[k] == best[k] for k in ('alpha', 'lambda_rel', 'temperature'))
             and abs(rec['baseline_nll'] - base['nll']) <= 1e-10
             and abs(rec['selected_nll'] - best['nll']) <= 1e-10
             and abs(rec['improvement'] - (base['nll'] - best['nll'])) <= 1e-10, 'local NLL winner')
    minimum = min(row['nll'] for row in grid)
    nll_best = source if source['nll'] - minimum <= 1e-12 else min(
        (x for x in grid if x['nll'] <= minimum + 1e-12),
        key=lambda x: (x['alpha'], -(x['lambda_rel'] or 0), VARIANTS.index(x['variant']) if x['alpha'] else 0))
    need(selection['raw_tuple'] == tuple_of(variants['raw'], 'raw') and selection['nll_winner'] == tuple_of(nll_best), 'control tuples')
    hashes = selection['candidate_prediction_sha256']
    need(isinstance(hashes, list) and len(hashes) == 37 and all(isinstance(h, str) and HEX.fullmatch(h) for h in hashes), 'candidate hashes')
    n = 7135
    with np.load(directory / 'support_oof.npz', allow_pickle=False) as d:
        expected_keys = {'row_index', 'scene', 'point_id', 'label', 'room', 'weight', 'source_prob',
                         'candidate_confusion', 'hm_prob'} | {v + '_prob' for v in VARIANTS} | {
                             v + '_score_' + suffix for v in VARIANTS for suffix in RIDGES.values()} | {
                             v + '_' + k for v in ('l2', 'cl2') for k in
                             ('fold_rooms', 'fold_mean', 'fold_train_count', 'fold_actual_lambda', 'fold_residual')}
        need(set(d.files) == expected_keys, 'OOF inventory')
        ids, scenes, rooms, labels, weights, p0 = (d[k] for k in ('point_id', 'scene', 'room', 'label', 'weight', 'source_prob'))
        need(d['row_index'].dtype == np.int64 and np.array_equal(d['row_index'], np.arange(n))
             and ids.dtype == np.int64 and ids.shape == (n,) and np.all(ids >= 0)
             and scenes.dtype.kind == rooms.dtype.kind == 'U' and scenes.shape == rooms.shape == (n,)
             and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes)
             and np.array_equal(rooms, np.asarray([str(s)[:9] for s in scenes]))
             and len(set(zip(scenes.tolist(), ids.tolist()))) == n and len(np.unique(scenes)) == 237
             and len(np.unique(rooms)) == 191 and labels.dtype.kind in 'iu' and labels.shape == (n,)
             and np.array_equal(np.unique(labels), np.arange(57)), 'OOF identity')
        expected_weights = np.empty(n, dtype=np.float64)
        for cls in range(57):
            rs = np.unique(rooms[labels == cls]); need(len(rs) >= 2, 'class room coverage')
            for room in rs:
                mask = (labels == cls) & (rooms == room)
                expected_weights[mask] = 1. / (57 * len(rs) * int(mask.sum()))
        need(weights.dtype == np.float64 and weights.shape == (n,) and np.isfinite(weights).all()
             and np.all(weights > 0) and abs(float(weights.sum()) - 1) <= 1e-12
             and np.allclose(weights, expected_weights, rtol=0, atol=1e-15), 'OOF weights')
        need(p0.dtype == np.float32 and p0.shape == (n, 57) and np.isfinite(p0).all()
             and np.all((p0 >= 0) & (p0 <= 1)) and np.allclose(p0.sum(1, dtype=np.float64), 1, rtol=0, atol=1e-5), 'source probability')
        cm = d['candidate_confusion']; chosen_prob = d['hm_prob']
        need(cm.dtype == np.int64 and cm.shape == (37, 57, 57) and np.all(cm >= 0)
             and chosen_prob.dtype == np.float32 and chosen_prob.shape == (n, 57), 'candidate saved arrays')
        for v in VARIANTS:
            for suffix in RIDGES.values():
                score = d[v + '_score_' + suffix]
                need(score.dtype == np.float64 and score.shape == (n, 57) and np.isfinite(score).all(), 'OOF scores')
        unique_rooms = np.unique(rooms)
        for v in ('l2', 'cl2'):
            fold_rooms, mean, counts, penalty, residual = (d[v + '_' + k] for k in
                ('fold_rooms', 'fold_mean', 'fold_train_count', 'fold_actual_lambda', 'fold_residual'))
            need(fold_rooms.dtype.kind == 'U' and np.array_equal(fold_rooms, unique_rooms)
                 and mean.dtype == np.float64 and mean.shape == (191, 256 if v == 'cl2' else 0)
                 and np.isfinite(mean).all() and counts.dtype == np.int64 and counts.shape == (191,)
                 and np.array_equal(counts, np.array([n - int(np.sum(rooms == r)) for r in unique_rooms], dtype=np.int64))
                 and penalty.dtype == residual.dtype == np.float64 and penalty.shape == residual.shape == (191, 3)
                 and np.isfinite(penalty).all() and np.all(penalty > 0)
                 and np.isfinite(residual).all() and np.all((residual >= 0) & (residual <= 1e-8)), 'fold diagnostics')
        for v in VARIANTS:
            rec = variants[v]
            prob = d[v + '_prob']
            expected_prob = p0.astype(np.float64) if rec['alpha'] == 0 else mix(
                p0, d[v + '_score_' + RIDGES[rec['lambda_rel']]], rec['temperature'], rec['alpha'])
            need(prob.dtype == np.float64 and prob.shape == (n, 57) and np.isfinite(prob).all()
                 and np.allclose(prob, expected_prob, rtol=0, atol=1e-14), 'old local probability')
        for i, row in enumerate(grid):
            p = p0 if row['alpha'] == 0 else mix(p0, d[row['variant'] + '_score_' + RIDGES[row['lambda_rel']]], row['temperature'], row['alpha'])
            target = p[np.arange(n), labels].astype(np.float64)
            need(np.all(target > 0), 'nonpositive target probability')
            nll = float(np.sum(-np.log(target) * weights, dtype=np.float64))
            need(abs(nll - row['nll']) <= 1e-10, 'candidate NLL')
            pred = p.astype(np.float32, copy=False).argmax(1).astype(np.uint8)
            expected_cm = np.bincount(labels.astype(np.int64) * 57 + pred.astype(np.int64), minlength=57*57).reshape(57, 57)
            need(np.array_equal(expected_cm, cm[i]) and hashlib.sha256(pred.tobytes()).hexdigest() == hashes[i], 'candidate confusion/hash')
            compare(support_metrics(expected_cm), row['support_metrics'], 'support metrics', [0.])
            if row == selection['winner']:
                need(np.array_equal(chosen_prob, p.astype(np.float32, copy=False)), 'selected probability')
    maximum = max(x['support_metrics']['hm'] for x in grid)
    best = source if maximum - source['support_metrics']['hm'] <= 1e-12 else min(
        (x for x in grid if x['alpha'] and x['support_metrics']['hm'] >= maximum - 1e-12),
        key=lambda x: (VARIANTS.index(x['variant']), x['alpha'], -x['lambda_rel']))
    need(selection['winner'] == best and selection['source_metrics'] == source['support_metrics']
         and selection['selected_metrics'] == best['support_metrics']
         and abs(selection['improvement_hm'] - (best['support_metrics']['hm'] - source['support_metrics']['hm'])) <= 1e-12, 'HM winner')
    duplicate = next((name for name, candidate in (('source', tuple_of(source)), ('original_linear', selection['raw_tuple']),
                     ('nll_selected', selection['nll_winner'])) if tuple_of(best) == candidate), None)
    need(selection['duplicate_of'] == duplicate, 'duplicate tuple')
    reuse = selection['model_reused']
    expected_reuse = best['variant'] if best['alpha'] and variants[best['variant']]['alpha'] and variants[best['variant']]['lambda_rel'] == best['lambda_rel'] else None
    fits = int(bool(best['alpha']) and expected_reuse is None)
    need(reuse == expected_reuse and all(type(selection.get(k)) is int and selection[k] == value for k, value in
         (('fit_count', fits), ('final_fit_count', fits), ('oof_fit_count', 0), ('temperature_fit_count', 0)))
         and all(cost.get(k) == selection[k] for k in ('fit_count', 'final_fit_count', 'oof_fit_count', 'temperature_fit_count'))
         and cost.get('query_labels_read') is False and cost.get('source_model_forward_executed') is False, 'fit counts')
    with np.load(directory / 'models.npz', allow_pickle=False) as d:
        need(set(d.files) == {'W'} | {v + '_' + k for v in VARIANTS + ('hm',)
             for k in ('B', 'mean', 'fitted', 'lambda_abs', 'residual')}, 'model inventory')
        need(d['W'].dtype == np.float64 and d['W'].shape == (256, 512) and np.isfinite(d['W']).all()
             and hashlib.sha256(np.ascontiguousarray(d['W']).tobytes()).hexdigest() == W_SHA, 'projection')
        for v in VARIANTS + ('hm',):
            flag = d[v + '_fitted']; b, mean, penalty, residual = (d[v + '_' + k] for k in ('B', 'mean', 'lambda_abs', 'residual'))
            active = bool(best['alpha']) if v == 'hm' else bool(variants[v]['alpha'])
            representation = best['variant'] if v == 'hm' else v
            need(flag.dtype == np.bool_ and flag.shape == () and bool(flag) == active
                 and all(x.dtype == np.float64 and np.isfinite(x).all() for x in (b, mean, penalty, residual)), 'model fields')
            if active:
                need(b.shape == (256, 57) and mean.shape == ((256,) if representation == 'cl2' else (0,))
                     and penalty.shape == residual.shape == () and penalty > 0 and 0 <= residual <= 1e-8, 'model diagnostics')
            else:
                need(all(x.size == 0 for x in (b, mean, penalty, residual)), 'unfitted model')
        if reuse is not None:
            need(all(d['hm_' + k].dtype == d[reuse + '_' + k].dtype
                     and d['hm_' + k].shape == d[reuse + '_' + k].shape
                     and d['hm_' + k].tobytes() == d[reuse + '_' + k].tobytes()
                     for k in ('B', 'mean', 'lambda_abs', 'residual', 'fitted')), 'reused model mismatch')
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
    tuples = {'original_linear': selection['raw_tuple'], 'nll_selected': selection['nll_winner'],
              'hm_selected': selection['winner']}
    duplicate = selection['duplicate_of']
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
                 and d['branches'].dtype.kind == 'U' and d['branches'].shape == (5,) and tuple(d['branches']) == BRANCHES
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n))
                 and pred.dtype == np.uint8 and pred.shape == (5, n) and np.all(pred < 57), 'prediction arrays')
            ids, pred = ids.copy(), pred.copy()
        with np.load(directory / paths['sample'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'prob', 'branches'} and d['scene'].shape == ()
                 and d['scene'].dtype.kind == 'U' and str(d['scene']) == scene
                 and d['branches'].dtype.kind == 'U' and d['branches'].shape == (5,) and tuple(d['branches']) == BRANCHES
                 and d['point_id'].dtype == np.int64 and np.array_equal(d['point_id'], ids[:m]), 'sample identity')
            prob = d['prob']
            need(prob.dtype == np.float32 and prob.shape == (5, m, 57) and np.isfinite(prob).all()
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
        need(isinstance(by_variant, dict) and set(by_variant) == set(tuples), 'branch invalid inventory')
        for v in tuples:
            bad = by_variant[v]; idx = BRANCHES.index(v)
            need(valid_rows(bad) and set(invalid).issubset(bad)
                 and (tuples[v]['variant'] != 'raw' or set(bad) == set(invalid)), 'branch invalid rows')
            first = [i for i in bad if i < m]
            need(np.array_equal(pred[idx, bad], pred[0, bad]) and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'variant fallback')
        first = [i for i in invalid if i < m]
        need(np.array_equal(pred[:, invalid], np.broadcast_to(pred[0, invalid], (5, len(invalid))))
             and all(prob[i, first].tobytes() == prob[0, first].tobytes() for i in range(1, 5)), 'invalid source fallback')
        hashes = checks.get('probability_sha256')
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(x, str) and HEX.fullmatch(x) for x in hashes.values())
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57])
             and hashes['source'] == hashes['zero_update'], 'recorded probability hashes')
        need(checks.get('selected_branch') == 'hm_selected' and checks.get('selected_exact') is True
             and checks.get('duplicate_of') == duplicate, 'selected identity')
        if duplicate is not None:
            idx = BRANCHES.index(duplicate)
            need(hashes['hm_selected'] == hashes[duplicate] and np.array_equal(pred[4], pred[idx])
                 and prob[4].tobytes() == prob[idx].tobytes(), 'duplicate copy')
        scores = checks.get('cpu_gpu_score_max_abs')
        need(isinstance(scores, dict) and set(scores) == set(tuples), 'score diagnostics')
        for v, value in scores.items():
            idx = BRANCHES.index(v)
            if tuples[v]['alpha'] == 0:
                need(hashes[v] == hashes['source'] and np.array_equal(pred[idx], pred[0])
                     and prob[idx].tobytes() == prob[0].tobytes(), 'alpha zero source copy')
            need((value is None and (tuples[v]['alpha'] == 0 or len(by_variant[v]) == n))
                 or (finite(value) and 0 <= value <= 1e-8), 'score diagnostic')
    need(set(seal['files']) == files, 'prediction inventory')
    cost = read(directory / 'cost.json')
    need(cost.get('fit_count') == 0 and cost.get('temperature_fit_count') == 0
         and cost.get('source_model_forward_executed') is False, 'prediction costs')
    return scenes, cost


def audit_evaluation(directory, seal, stage, select_sha, pred_sha, scenes, selection):
    stage_name = 'support_hm_selection_' + stage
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
         and identity.get('prediction_inputs', {}).get('worker') == WORKER_SHA
         and identity.get('evaluator_sha256') == EVALUATOR_SHA
         and identity.get('reference_evaluator_sha256') == REFERENCE_SHA
         and all(result.get(k) == v for k, v in identity.items()), 'evaluation identity')
    with np.load(directory / 'confusion.npz', allow_pickle=False) as d:
        need(set(d.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'confusion fields')
        cm, total = d['scene_confusion'], d['confusion']
        need(cm.shape == (len(scenes), 5, 57, 57) and total.shape == (5, 57, 57)
             and cm.dtype == total.dtype == np.int64 and np.all(cm >= 0) and np.array_equal(cm.sum(0), total)
             and d['scenes'].dtype.kind == d['branches'].dtype.kind == 'U'
             and d['scenes'].shape == (len(scenes),) and d['branches'].shape == (5,)
             and list(d['scenes']) == scenes and tuple(d['branches']) == BRANCHES, 'confusion arrays')
    need(np.all(cm.sum(3) == cm[:, :1].sum(3)) and np.array_equal(cm[:, 0], cm[:, 1]), 'confusion target/source')
    for branch, item in (('original_linear', selection['raw_tuple']), ('nll_selected', selection['nll_winner']),
                         ('hm_selected', selection['winner'])):
        if item['alpha'] == 0:
            need(np.array_equal(cm[:, BRANCHES.index(branch)], cm[:, 0]), 'zero alpha confusion')
    if selection['duplicate_of'] is not None:
        need(np.array_equal(cm[:, 4], cm[:, BRANCHES.index(selection['duplicate_of'])]), 'duplicate confusion')
    maximum = [0.0]
    metrics = [summarize(total[i]) for i in range(5)]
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
        per = [summarize(cm[si, i]) for i in range(5)]
        leave = [summarize(total[i] - cm[si, i]) for i in range(5)]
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
    lines = ['# 支持 IoU-HM 选择规则：保存结果复算', '', '## 支持选择',
             '赢家：{}，λ_rel={}，T={}，α={}；支持 HM {:.6f}，相对源 {:+.6f} 百分点。'.format(
                 winner['variant'] or 'source', winner['lambda_rel'], winner['temperature'], winner['alpha'],
                 selection['selected_metrics']['hm'], selection['improvement_hm']),
             '原 NLL 赢家：{}；成熟 raw 元组：{}；完整元组重复：{}；模型复用：{}。'.format(
                 selection['nll_winner'], selection['raw_tuple'], selection['duplicate_of'], selection['model_reused']),
             '37 个候选支持混淆矩阵与预测哈希逐项复算；支持统计不按房间或类别加权。', '',
             '## 累计混淆矩阵',
             '单位为百分点；B/N 为 Base/Novel IoU，H 为 HM，Acc 为点准确率。零并集类按零计入。',
             '| 范围 | 分支 | B | N | H | Acc | ΔH 对 source | ΔH 对 raw |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    transitions = []
    for stage in ('dev12', 'dev24'):
        result, metrics, _ = evaluations[stage]
        for i, branch in enumerate(BRANCHES):
            m = metrics[i]
            acc = '未定义' if m['accuracy'] is None else '{:.6f}'.format(m['accuracy'])
            lines.append('| {} | {} | {:.6f} | {:.6f} | {:.6f} | {} | {:+.6f} | {:+.6f} |'.format(
                stage, branch, m['base_iou'], m['novel_iou'], m['hm'], acc,
                m['hm'] - metrics[0]['hm'], m['hm'] - metrics[2]['hm']))
        for comparison in ('vs_source', 'vs_original_linear'):
            t = result['aggregate']['hm_selected']['comparisons'][comparison]['transition']
            transitions.append('{} HM 选择 {}：已保存配对纠正 {}、损伤 {}、净值 {}。'.format(
                stage, comparison, t['corrected'], t['damaged'], t['net_corrected']))
    d12 = evaluations['dev12'][1][4]['hm'] - evaluations['dev12'][1][2]['hm']
    d24 = evaluations['dev24'][1][4]['hm'] - evaluations['dev24'][1][2]['hm']
    passed = d12 > 0 and d24 > 0 and max(d12, d24) >= .1
    lines += [''] + transitions + ['', '## 扩展门与边界',
              '相对 raw 的 ΔH 分别为 {:+.6f}、{:+.6f} 百分点，{}扩大验证条件。'.format(d12, d24, '满足' if passed else '不满足'),
              '7135 支持点、237 扫描、191 房间；新增 OOF 拟合 {} 次、最终拟合 {} 次、温度拟合 {} 次。'.format(
                  cost['oof_fit_count'], cost['final_fit_count'], cost['temperature_fit_count']),
              '源特征提取、旧 OOF 与温度拟合为历史复用成本，并非零成本。',
              '支持曾被源训练看见；同一批支持用于温度和选择，并非严格嵌套 OOF。12/24 均有历史开发曝光，不是盲测。',
              '查询统计由已保存混淆矩阵复算；纠正与损伤沿用已保存的配对记录，只校验逐扫描和累计净值，不能由边际混淆矩阵重建配对。',
              '完整查询概率未保存，其即时 SHA 仅核验格式和记录等式；可逐元素核查的仅为保存样本。']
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
