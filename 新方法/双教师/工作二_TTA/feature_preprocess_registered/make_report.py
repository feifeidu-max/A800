#!/usr/bin/env python3
"""Audit saved full-validation artifacts only, without reading query GT or fitting."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
VARIANTS = ('raw', 'l2', 'cl2')
VBRANCH = dict(raw='original_linear', l2='l2_linear', cl2='cl2_linear')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
STAGE = 'feature_preprocess_registered_rng2'
PROTOCOL_SHA = 'bee39dff1942105462abc2fb1b6d83e036cd549d0a99948a0139fa52a39d72c8'
LEDGER_SHA = 'e9f60a8d4f35e779b790a1ffb531c6c4873f6185aa7936495a1075f5c66096d0'
MANIFEST_SHA = '9897cdfbbd0b9288bfab06234ace4405e77e617a1935cd65dae09b1854b64d5a'
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
SPECS = {'select': ('select_attempt1_fetch1', 'selection_seal.json', 6),
         'smoke': ('smoke_seed20261106_attempt1_fetch1', 'prediction_seal.json', 6),
         'full_seed20261106': ('full_seed20261106_attempt1_fetch1', 'prediction_seal.json', 939),
         'full_seed20261107': ('full_seed20261107_attempt1_fetch1', 'prediction_seal.json', 939),
         'evaluate': ('evaluate_attempt1_fetch1', 'evaluation_seal.json', 5)}
FIXED = dict(core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    reference_evaluator='9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db')
HEX = re.compile(r'[0-9a-f]{64}\Z')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def sealed_file(path, expected):
    need(not path.is_symlink() and path.is_file() and sha(path) == expected, 'SHA mismatch: ' + str(path))


def audit_seal(root, stage, expected, regis):
    dirname, name, count = SPECS[stage]
    directory = root / ('regis{}_'.format(regis) + dirname) / 'artifacts'
    path = directory / name
    need(not directory.is_symlink(), 'symlink artifact directory')
    sealed_file(path, expected)
    seal = read(path)
    files = seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and isinstance(files, dict) and len(files) == count, stage + ': inventory')
    for name, digest in files.items():
        need(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', name)
             and name not in ('.', '..') and isinstance(digest, str) and HEX.fullmatch(digest), 'invalid member')
        sealed_file(directory / name, digest)
    sealed_file(path, expected)
    return directory, seal


def base_inputs(regis, entry, manifest, role):
    worker = {'select': 'select_worker_sha256', 'full': 'full_worker_sha256', 'evaluate': 'evaluator_sha256'}[role]
    return dict(regis=regis, manifest=MANIFEST_SHA, ledger=LEDGER_SHA, protocol=PROTOCOL_SHA,
        common=manifest['common_sha256'], worker=manifest[worker], runtime_worker=manifest['runtime_sha256'],
        **FIXED, config=entry['config_sha256'], checkpoint=entry['checkpoint_sha256'],
        model_state=entry['model_state_sha256'], registration=entry['registration_sha256'], plan=entry['plan_sha256'],
        source_support_seal=entry['support_seal_sha256'], support_files=entry['support_files'],
        old_selection_seal=entry['old_selection_seal_sha256'], old_selection_files=entry['old_selection_files'])


def grid_winner(rows, variant=None):
    need(isinstance(rows, list) and len(rows) == (37 if variant is None else 13), 'grid size')
    keys = set()
    temps = {}
    for row in rows:
        a, r, t, loss = (row.get(k) for k in ('alpha', 'lambda_rel', 'temperature', 'nll'))
        v = row.get('variant') if variant is None else (variant if a else None)
        need(type(a) in (int, float) and a in (0, .05, .1, .2, .4)
             and type(loss) in (int, float) and math.isfinite(loss), 'grid values')
        if a == 0:
            need(v is None and r is None and t is None, 'grid source')
        else:
            need(v in VARIANTS and r in (.01, .1, 1.) and type(t) in (int, float)
                 and math.isfinite(t) and .0001 <= t <= 10000, 'grid candidate')
            key = (v, r)
            need(key not in temps or temps[key] == t, 'temperature mismatch')
            temps[key] = t
        key = (v, r, a)
        need(key not in keys, 'duplicate grid item')
        keys.add(key)
    need(keys == {(None, None, 0)} | {(v, r, a) for v in (VARIANTS if variant is None else (variant,))
         for r in (.01, .1, 1.) for a in (.05, .1, .2, .4)}, 'grid inventory')
    source = next(x for x in rows if x['alpha'] == 0)
    minimum = min(x['nll'] for x in rows)
    best = source if source['nll'] - minimum <= 1e-12 else min(
        (x for x in rows if x['nll'] <= minimum + 1e-12),
        key=lambda x: (x['alpha'], -(x['lambda_rel'] or 0),
                       VARIANTS.index(x['variant']) if variant is None and x['alpha'] else 0))
    return source, best


def audit_selection(directory, seal, regis, entry, inputs):
    need(seal.get('stage') == 'select' and seal.get('regis') == regis
         and seal.get('query_labels_read') is False and seal.get('inputs') == inputs
         and set(seal['files']) == {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}, 'selection seal')
    selection, cost, identity = (read(directory / x) for x in ('selection.json', 'cost.json', 'input_identity.json'))
    variants = selection['variants']; rooms = entry['rooms']; n = entry['rows']
    need(selection.get('regis') == regis and set(variants) == set(VARIANTS)
         and selection.get('old_models_sha256') == entry['old_selection_files']['models.npz']
         and selection.get('old_selection_seal_sha256') == entry['old_selection_seal_sha256']
         and selection.get('source_model_saw_support') is True and selection.get('selection_is_unbiased_evaluation') is False
         and selection.get('query_labels_read') is False and selection.get('projection_sha256') == W_SHA
         and selection.get('physical_room_count') == rooms, 'selection identity')
    base, best = grid_winner(selection['grid'])
    need(selection['winner'] == best and abs(selection['baseline_nll'] - base['nll']) <= 1e-10
         and abs(selection['selected_nll'] - best['nll']) <= 1e-10
         and abs(selection['improvement'] - (base['nll'] - best['nll'])) <= 1e-10, 'global winner')
    need(all(variants['raw'][k] == v for k, v in entry['raw_selection'].items()), 'old raw tuple identity')
    for v in VARIANTS:
        row = variants[v]; source, local = grid_winner(row['grid'], v)
        need(all(row[k] == local[k] for k in ('alpha', 'lambda_rel', 'temperature'))
             and abs(row['baseline_nll'] - source['nll']) <= 1e-10
             and abs(row['selected_nll'] - local['nll']) <= 1e-10
             and abs(row['improvement'] - (source['nll'] - local['nll'])) <= 1e-10, 'local winner')
        for candidate in row['grid']:
            matching = [x for x in selection['grid'] if x['variant'] == (v if candidate['alpha'] else None)
                        and x['lambda_rel'] == candidate['lambda_rel'] and x['alpha'] == candidate['alpha']]
            need(len(matching) == 1 and matching[0]['temperature'] == candidate['temperature']
                 and abs(matching[0]['nll'] - candidate['nll']) <= 1e-10, 'grid mapping')
        if best['variant'] == v:
            need(all(best[k] == row[k] for k in ('alpha', 'lambda_rel', 'temperature')), 'winner mapping')
    final_count = sum(variants[v]['alpha'] != 0 for v in ('l2', 'cl2'))
    for key, value in dict(oof_fit_count=6*rooms, final_fit_count=final_count,
                           fit_count=6*rooms+final_count, temperature_fit_count=6).items():
        need(selection.get(key) == cost.get(key) == value, 'fit count ' + key)
    need(identity.get('inputs') == inputs and identity.get('regis') == regis
         and identity.get('source_model_state_sha256') == entry['model_state_sha256']
         and identity.get('source_model_loaded') is False and identity.get('source_model_forward_executed') is False
         and identity.get('source_model_update_count') == 0 and cost.get('source_model_forward_executed') is False
         and cost.get('query_labels_read') is False
         and identity.get('query_labels_read') is False and identity.get('support_point_labels_read') is True, 'selection identity file')
    with np.load(directory / 'models.npz', allow_pickle=False) as d:
        need(set(d.files) == {'W'} | {v+s for v in VARIANTS for s in ('_B', '_mean', '_fitted', '_lambda_abs', '_residual')}, 'model inventory')
        w = d['W']; need(w.dtype == np.float64 and w.shape == (256, 512) and np.isfinite(w).all()
                         and hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest() == W_SHA, 'projection identity')
        for v in VARIANTS:
            b, mean, flag, penalty, residual = (d[v+s] for s in ('_B', '_mean', '_fitted', '_lambda_abs', '_residual'))
            need(flag.dtype == np.bool_ and flag.shape == () and bool(flag) == (variants[v]['alpha'] != 0)
                 and all(x.dtype == np.float64 and np.isfinite(x).all() for x in (b, mean, penalty, residual))
                 and selection['model_flags'][v] == {'B_fitted': bool(flag), 'mean_fitted': v == 'cl2' and bool(flag)}, 'model flags')
            if flag:
                need(b.shape == (256, 57) and mean.shape == ((256,) if v == 'cl2' else (0,))
                     and penalty.shape == residual.shape == () and penalty > 0 and 0 <= residual <= 1e-8, 'model fitted')
            else:
                need(b.shape == (0, 57) and mean.shape == penalty.shape == residual.shape == (0,), 'model empty')
    with np.load(directory / 'support_oof.npz', allow_pickle=False) as d:
        ids, scenes, room, labels, weights, p0 = (d[k] for k in ('point_id','scene','room','label','weight','source_prob'))
        need(d['row_index'].dtype == np.int64 and np.array_equal(d['row_index'], np.arange(n))
             and ids.dtype == np.int64 and ids.shape == (n,) and np.all(ids >= 0)
             and scenes.dtype.kind == room.dtype.kind == 'U' and scenes.shape == room.shape == (n,)
             and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes)
             and np.array_equal(room, np.asarray([str(s)[:9] for s in scenes]))
             and len(set(zip(scenes.tolist(), ids.tolist()))) == n and len(np.unique(scenes)) == entry['scans']
             and len(np.unique(room)) == rooms and labels.shape == (n,) and labels.dtype.kind in 'iu'
             and np.array_equal(np.unique(labels), np.arange(57)) and weights.dtype == np.float64
             and weights.shape == (n,) and np.isfinite(weights).all(), 'OOF identity')
        expected = np.empty(n, np.float64)
        for cls in range(57):
            unique = np.unique(room[labels == cls]); need(len(unique) >= 2, 'OOF room coverage')
            for r in unique:
                mask = (labels == cls) & (room == r); expected[mask] = 1. / (57*len(unique)*int(mask.sum()))
        need(np.allclose(weights, expected, rtol=0, atol=1e-15), 'OOF weights')
        def nll(p):
            need(p.shape == (n, 57) and p.dtype.kind == 'f' and np.isfinite(p).all()
                 and np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1, dtype=np.float64), 1, atol=1e-5, rtol=0), 'OOF probability')
            target = p[np.arange(n), labels].astype(np.float64); need(np.all(target > 0), 'OOF target')
            return float(np.sum(-np.log(target)*weights, dtype=np.float64))
        need(p0.dtype == np.float32 and abs(nll(p0)-selection['baseline_nll']) <= 1e-10, 'OOF source NLL')
        for v in VARIANTS:
            p = d[v+'_prob']; need(abs(nll(p)-variants[v]['selected_nll']) <= 1e-10, 'OOF selected NLL')
            if variants[v]['alpha'] == 0:
                need(np.array_equal(p, p0), 'OOF source fallback')
            for suffix in ('l0p01','l0p1','l1'):
                score = d[v+'_score_'+suffix]
                need(score.dtype == np.float64 and score.shape == (n, 57) and np.isfinite(score).all(), 'OOF scores')
        for row in selection['grid']:
            if row['alpha'] == 0:
                measured = nll(p0)
            else:
                suffix = {0.01: 'l0p01', 0.1: 'l0p1', 1.0: 'l1'}[row['lambda_rel']]
                scores = d[row['variant']+'_score_'+suffix]
                centered = scores - scores.max(axis=1, keepdims=True)
                exponent = np.exp(centered / row['temperature'])
                distribution = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
                mixed = (1-row['alpha'])*p0.astype(np.float64) + row['alpha']*distribution
                mixed /= mixed.sum(axis=1, keepdims=True, dtype=np.float64)
                measured = nll(mixed)
            need(abs(measured-row['nll']) <= 1e-10, 'OOF candidate NLL')
        for v in ('l2','cl2'):
            names, mean, counts, penalty, residual = (d[v+'_'+k] for k in
                ('fold_rooms','fold_mean','fold_train_count','fold_actual_lambda','fold_residual'))
            unique = np.unique(room)
            need(names.dtype.kind == 'U' and np.array_equal(names, unique)
                 and mean.dtype == np.float64 and mean.shape == (rooms, 256 if v == 'cl2' else 0) and np.isfinite(mean).all()
                 and counts.dtype == np.int64 and np.array_equal(counts, np.asarray([n-int(np.sum(room == r)) for r in unique], np.int64))
                 and penalty.dtype == residual.dtype == np.float64 and penalty.shape == residual.shape == (rooms, 3)
                 and np.isfinite(penalty).all() and np.all(penalty > 0) and np.isfinite(residual).all()
                 and np.all((residual >= 0) & (residual <= 1e-8)), 'OOF folds')
    return selection, cost


def compare(actual, saved, where, maximum):
    if isinstance(actual, dict):
        need(isinstance(saved, dict) and set(actual) == set(saved), where + ': keys')
        for k in actual:
            compare(actual[k], saved[k], where + '.' + k, maximum)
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


def prediction(directory, seal, stage, seed, regis, entry, selection, select_sha, inputs):
    scenes, rows = seal.get('scenes'), seal.get('scene_predictions')
    count = 1 if stage == 'smoke' else 312
    need(seal.get('stage') == stage and seal.get('seed') == seed and seal.get('regis') == regis
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('selection_seal') == select_sha
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('no_full_probability_saved') is True and seal.get('formal_eligible') is False
         and isinstance(scenes, list) and len(scenes) == count and scenes == sorted(set(scenes))
         and isinstance(rows, list) and len(rows) == count, 'prediction seal identity')
    need(seal.get('inputs') == inputs, 'prediction input binding')
    identity, cost, runtime = (read(directory / x) for x in ('input_identity.json', 'cost.json', 'runtime.json'))
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == seed and identity.get('regis') == regis
         and identity.get('source_model_state_sha256') == entry['model_state_sha256'] and identity.get('physical_gpu') == entry['physical_gpu']
         and identity.get('source_model_saw_support') is True
         and identity.get('support_point_labels_read') is False and identity.get('support_registration_metadata_read') is True
         and identity.get('query_labels_read') is False and identity.get('shared_source_extraction_for_all_branches') is True
         and identity.get('historical_validation_exposure') is True and identity.get('blind_test') is False, 'prediction identity')
    need(runtime.get('source_model_forward_executed') is True and cost.get('source_model_forward_executed') is True
         and cost.get('query_labels_read') is False and cost.get('fit_count') == cost.get('temperature_fit_count')
         == cost.get('source_model_update_count') == 0, 'prediction cost')
    costs = cost.get('scenes')
    need(isinstance(costs, list) and len(costs) == count and [x.get('scene') for x in costs] == scenes
         and type(cost.get('source_forward_fragment_calls')) is int
         and cost.get('source_forward_attempted') == cost['source_forward_fragment_calls']
         and all(type(x.get('source_forward_fragment_calls')) is int and x['source_forward_fragment_calls'] > 0
                 and x.get('source_model_state_before') == x.get('source_model_state_after') == entry['model_state_sha256']
                 and x.get('extractor_timings', {}).get('fragments') == x['source_forward_fragment_calls'] for x in costs)
         and sum(x['source_forward_fragment_calls'] for x in costs) == cost['source_forward_fragment_calls'], 'source forward evidence')
    expected = {'input_identity.json', 'runtime.json', 'cost.json'}
    points, geometry = {}, {}
    for scene, row in zip(scenes, rows):
        need(isinstance(scene, str) and re.fullmatch(r'scene\d{4}_\d{2}', scene)
             and row.get('scene') == scene and type(row.get('points')) is int and row['points'] > 0, 'scene identity')
        n = row['points']; m = min(16, n); points[scene] = n
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        expected.update(paths.values())
        need(row.get('paths') == paths and row.get('sha256') == {k: seal['files'].get(v) for k, v in paths.items()}, 'scene file binding')
        with np.load(directory / paths['prediction'], allow_pickle=False) as d:
            need(len(d.files) == 4 and set(d.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction fields')
            pred, ids = d['pred'], d['point_id']
            need(d['scene'].shape == () and d['scene'].dtype.kind == 'U' and str(d['scene']) == scene
                 and d['branches'].dtype.kind == 'U' and d['branches'].shape == (6,) and tuple(d['branches']) == BRANCHES
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n))
                 and pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < 57), 'prediction axes')
            pred = pred.copy()
        with np.load(directory / paths['sample'], allow_pickle=False) as d:
            need(len(d.files) == 4 and set(d.files) == {'scene', 'point_id', 'prob', 'branches'}
                 and d['scene'].shape == () and d['scene'].dtype.kind == 'U' and str(d['scene']) == scene
                 and d['branches'].dtype.kind == 'U' and d['branches'].shape == (6,) and tuple(d['branches']) == BRANCHES
                 and d['point_id'].dtype == np.int64 and d['point_id'].shape == (m,)
                 and np.array_equal(d['point_id'], np.arange(m)), 'sample identity')
            prob = d['prob']
            need(prob.dtype == np.float32 and prob.shape == (6, m, 57) and np.isfinite(prob).all()
                 and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(2, dtype=np.float64), 1, rtol=0, atol=1e-5)
                 and np.array_equal(prob.argmax(2), pred[:, :m]), 'sample probabilities')
            prob = prob.copy()
        checks = read(directory / paths['checks'])
        adapter, extraction = checks.get('adapter_checks', {}), checks.get('source_extraction', {})
        scene_seed = int(hashlib.sha256(json.dumps([seed, 'val', scene], sort_keys=True, ensure_ascii=False,
            separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()[:8], 16)
        need(checks.get('source_model_forward_executed') is True and checks.get('query_labels_read') is False
             and checks.get('full_probability_saved') is False and adapter.get('source_model_forward_executed') is False
             and adapter.get('query_labels_read') is False and adapter.get('source_model_update_count') == 0
             and adapter.get('model_parameters_unchanged') is True and adapter.get('source_zero_exact') is True
             and adapter.get('source_zero_argmax_equal') is True and adapter.get('point_id_is_raw_row') is True
             and extraction.get('query_gt_loaded') is False and extraction.get('same_forward') is True
             and extraction.get('amp') is False and extraction.get('scene_seed') == scene_seed
             and type(extraction.get('min_point_visits')) is int and extraction['min_point_visits'] >= 1
             and type(extraction.get('max_point_visits')) is int
             and extraction['max_point_visits'] >= extraction['min_point_visits']
             and extraction.get('point_id_is_raw_row') is True and extraction.get('raw_points') == n
             and extraction.get('original_mapping') in ('identity', 'inverse'), 'source and adapter checks')
        geom = checks.get('geometry_sha256')
        need(isinstance(geom, dict) and set(geom) == {'coord', 'color', 'normal'}
             and all(isinstance(v, str) and HEX.fullmatch(v) for v in geom.values()), 'geometry digests')
        geometry[scene] = geom
        invalid, by_variant = adapter.get('invalid_feature_rows'), adapter.get('invalid_rows_by_variant')
        def valid_rows(value):
            return isinstance(value, list) and all(type(i) is int and 0 <= i < n for i in value) and len(set(value)) == len(value)
        need(valid_rows(invalid) and len(invalid) == adapter.get('invalid_feature_count') == row.get('invalid_feature_count')
             and isinstance(by_variant, dict) and set(by_variant) == set(VARIANTS), 'invalid inventory')
        bad_base = set(invalid)
        first = [i for i in invalid if i < m]
        need(np.array_equal(pred[:, invalid], np.broadcast_to(pred[0, invalid], (6, len(invalid))))
             and all(prob[i, first].tobytes() == prob[0, first].tobytes() for i in range(1, 6)), 'invalid fallback')
        scores = adapter.get('cpu_gpu_score_max_abs')
        need(isinstance(scores, dict) and set(scores) == set(VARIANTS), 'score diagnostics')
        for v in VARIANTS:
            bad = by_variant[v]; idx = BRANCHES.index(VBRANCH[v])
            need(valid_rows(bad) and bad_base.issubset(bad) and (v != 'raw' or set(bad) == bad_base), 'variant invalid')
            first = [i for i in bad if i < m]
            need(np.array_equal(pred[idx, bad], pred[0, bad]) and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'variant fallback')
            score = scores[v]
            need((score is None and (selection['variants'][v]['alpha'] == 0 or set(range(m)).issubset(bad)))
                 or (type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1e-8), 'CPU GPU score')
            if selection['variants'][v]['alpha'] == 0:
                need(np.array_equal(pred[idx], pred[0]) and prob[idx].tobytes() == prob[0].tobytes(), 'zero alpha source fallback')
        hashes = checks.get('probability_sha256')
        winner = selection['winner']
        selected = 'source' if winner['alpha'] == 0 else VBRANCH[winner['variant']]
        index = BRANCHES.index(selected)
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(v, str) and HEX.fullmatch(v) for v in hashes.values())
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57])
             and hashes['source'] == hashes['zero_update'] and hashes['support_selected'] == hashes[selected]
             and all(selection['variants'][v]['alpha'] != 0 or hashes[VBRANCH[v]] == hashes['source'] for v in VARIANTS)
             and adapter.get('selected_branch') == selected and adapter.get('selected_exact') is True
             and np.array_equal(pred[0], pred[1]) and np.array_equal(pred[index], pred[5])
             and prob[0].tobytes() == prob[1].tobytes() and prob[index].tobytes() == prob[5].tobytes(), 'branch equality')
    need(set(seal['files']) == expected, 'prediction inventory')
    if stage == 'smoke':
        need(scenes == ['scene0081_00'], 'smoke scene')
    else:
        need(sum(points.values()) == 49540568, 'full raw point count')
    return scenes, points, geometry, cost, inputs


def evaluation(directory, seal, expected, pred, selection, regis, eval_inputs):
    s1, s2 = (expected['full_seed' + str(seed)] for seed in SEEDS)
    need(seal.get('stage') == STAGE and seal.get('regis') == regis and seal.get('inputs') == eval_inputs
         and seal.get('selection_seal_sha256') == expected['select']
         and seal.get('first_prediction_seal_sha256') == s1 and seal.get('second_prediction_seal_sha256') == s2
         and set(seal['files']) == {'evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json'}, 'evaluation seal')
    result, identity, cost, summary = (read(directory / x) for x in ('evaluation.json', 'input_identity.json', 'cost.json', 'results_summary.json'))
    scenes = pred[0][0]
    need(result.get('schema_version') == 1 and result.get('status') == 'completed' and result.get('stage') == STAGE
         and result.get('scenes') == scenes and tuple(result.get('branches', ())) == BRANCHES
         and result.get('inference_rng_seeds') == list(SEEDS) and result.get('training_model_count') == 1
         and result.get('support_registration_count') == 1 and result.get('historical_validation_exposure') is True
         and result.get('blind') is False and result.get('predictions_fully_sealed_before_target_read') is True
         and result.get('zero_union_policy') == 'zero_iou_in_all_class_macro'
         and result.get('full_probability_saved') is False and result.get('full_probability_independently_verifiable') is False
         and result.get('fit_count') == result.get('temperature_fit_count') == result.get('model_forward_count') == 0
         and result.get('device') == 'cpu', 'evaluation identity')
    need(result.get('regis') == regis and result.get('selection') == selection
         and result.get('source_train') == 'regis' + str(regis), 'evaluation selection identity')
    need(identity.get('stage') == STAGE and identity.get('regis') == regis and identity.get('inputs') == eval_inputs
         and identity.get('selection_seal_sha256') == expected['select']
         and identity.get('first_prediction_seal_sha256') == s1 and identity.get('second_prediction_seal_sha256') == s2
         and identity.get('prediction_inputs') == pred[0][4] == pred[1][4]
         and cost.get('regis') == regis and cost.get('device') == 'cpu'
         and cost.get('fit_count') == cost.get('temperature_fit_count') == cost.get('model_forward_count') == 0,
         'evaluation binding and cost')
    with np.load(directory / 'confusion.npz', allow_pickle=False) as d:
        need(set(d.files) == {'scene_confusion', 'confusion', 'seeds', 'scenes', 'branches'}, 'confusion fields')
        cm, total = d['scene_confusion'], d['confusion']
        need(cm.dtype == total.dtype == np.int64 and cm.shape == (2, 312, 6, 57, 57)
             and total.shape == (2, 6, 57, 57) and np.all(cm >= 0) and np.array_equal(cm.sum(1), total)
             and d['seeds'].dtype == np.int64 and d['seeds'].shape == (2,) and tuple(d['seeds']) == SEEDS
             and d['scenes'].dtype.kind == d['branches'].dtype.kind == 'U' and d['scenes'].shape == (312,)
             and d['branches'].shape == (6,) and list(d['scenes']) == scenes and tuple(d['branches']) == BRANCHES,
             'confusion axes')
    winner = selection['winner']
    selected = 'source' if winner['alpha'] == 0 else VBRANCH[winner['variant']]
    need(np.array_equal(cm[:, :, 0], cm[:, :, 1])
         and np.array_equal(cm[:, :, BRANCHES.index(selected)], cm[:, :, 5])
         and all(selection['variants'][v]['alpha'] != 0 or np.array_equal(cm[:, :, BRANCHES.index(VBRANCH[v])], cm[:, :, 0]) for v in VARIANTS)
         and np.all(cm.sum(4) == cm[:, :, :1].sum(4))
         and np.array_equal(cm[0, :, 0].sum(2), cm[1, :, 0].sum(2)), 'confusion identities')
    maximum = [0.0]; all_metrics = {}
    need(set(result['by_seed']) == {str(s) for s in SEEDS} and summary.get('stage') == STAGE
         and summary.get('regis') == regis and summary.get('status') == 'completed', 'evaluation inventory')
    for ri, seed in enumerate(SEEDS):
        key = str(seed); run = result['by_seed'][key]; agg = run['aggregate']
        metrics = [summarize(total[ri, i]) for i in range(6)]; all_metrics[key] = metrics
        need(set(agg) == set(BRANCHES) and set(run['per_scene']) == set(run['leave_one_scan']) == set(scenes), 'run inventory')
        compare(agg, summary['by_seed'][key]['aggregate'], key + '.summary.aggregate', maximum)
        compare(run['target_coverage'], summary['by_seed'][key]['target_coverage'], key + '.summary.coverage', maximum)
        compare(coverage(total[ri, 0], sum(pred[ri][1].values())), run['target_coverage'], key + '.coverage', maximum)
        transitions = {}
        for si, scene in enumerate(scenes):
            record = run['per_scene'][scene]; n = pred[ri][1][scene]
            need(record['n_points'] == n and set(record['branches']) == set(run['leave_one_scan'][scene]) == set(BRANCHES), 'scene inventory')
            compare(coverage(cm[ri, si, 0], n), record['target_coverage'], key + scene + '.coverage', maximum)
            per = [summarize(cm[ri, si, i]) for i in range(6)]
            leave = [summarize(total[ri, i] - cm[ri, si, i]) for i in range(6)]
            for i, branch in enumerate(BRANCHES):
                item = record['branches'][branch]; held = run['leave_one_scan'][scene][branch]
                compare(per[i], item['metrics'], key + scene + branch, maximum)
                compare(leave[i], held['metrics'], key + scene + branch + '.leave', maximum)
                compare(delta(leave[i], leave[0]), held['delta_pp_vs_source'], key + scene + branch + '.leave.delta', maximum)
                need(set(item['comparisons']) == {'vs_source', 'vs_original_linear'}, 'scene comparisons')
                for name, j in (('vs_source', 0), ('vs_original_linear', 2)):
                    c = item['comparisons'][name]; t = c['transition']
                    need(c['reference_branch'] == BRANCHES[j], 'scene reference')
                    compare(delta(per[i], per[j]), c['delta_pp'], key + scene + branch + name, maximum)
                    need(all(type(v) is int and v >= 0 for k, v in t.items() if k != 'net_corrected')
                         and type(t.get('net_corrected')) is int and t['net_corrected'] == t['corrected'] - t['damaged']
                         and t['net_corrected'] == int(np.trace(cm[ri, si, i]) - np.trace(cm[ri, si, j]))
                         and t['total_points'] == n and t['evaluated_points'] == int(cm[ri, si, i].sum()), 'saved transition')
                    group = transitions.setdefault((branch, name), {k: 0 for k in t})
                    need(set(group) == set(t), 'transition fields')
                    for k, value in t.items():
                        group[k] += value
        for i, branch in enumerate(BRANCHES):
            item = agg[branch]
            compare(metrics[i], item['metrics'], key + branch + '.aggregate', maximum)
            compare(delta(metrics[i], metrics[2]), item['delta_pp_vs_original_linear'], key + branch + '.raw', maximum)
            need(set(item['comparisons']) == {'vs_source', 'vs_original_linear'}, 'aggregate comparisons')
            for name, j in (('vs_source', 0), ('vs_original_linear', 2)):
                c = item['comparisons'][name]
                need(c['reference_branch'] == BRANCHES[j], 'aggregate reference')
                compare(delta(metrics[i], metrics[j]), c['delta_pp'], key + branch + name, maximum)
                compare(transitions[(branch, name)], c['transition'], key + branch + name + '.transition', maximum)
                need(c['transition']['net_corrected'] == int(np.trace(total[ri, i]) - np.trace(total[ri, j])), 'aggregate net')
    means = {b: {k: (sum(all_metrics[str(s)][i][k] for s in SEEDS) / 2
                     if all(all_metrics[str(s)][i][k] is not None for s in SEEDS) else None)
                 for k in METRICS} for i, b in enumerate(BRANCHES)}
    compare(means, result['mean_metrics'], 'mean metrics', maximum)
    for name, ref in (('mean_delta_pp_vs_source', 'source'), ('mean_delta_pp_vs_raw', 'original_linear')):
        computed = {b: delta(means[b], means[ref]) for b in BRANCHES}
        compare(computed, result[name], name, maximum)
        compare(computed, summary[name], 'summary.' + name, maximum)
    compare(means, summary['mean_metrics'], 'summary means', maximum)
    need(len(result['class_names']) == len(result['raw_class_ids']) == 57, 'class metadata')
    return result, all_metrics, means, maximum[0]


def report(result, metrics, means, predictions, eval_dir, out, selection, select_cost):
    detail = os.path.relpath(eval_dir / 'evaluation.json', out).replace(os.sep, '/')
    winner = selection['winner']
    lines = ['# 注册 {} 固定特征预处理保存复算'.format(result['regis']), '',
             '支持赢家：{}，支持 NLL 改善 {:.9g}；OOF 房间 {}，新增解 {}（其中终拟合 {}），温度拟合 {}。'.format(
                 winner['variant'] or 'source', selection['improvement'], selection['physical_room_count'],
                 select_cost['fit_count'], select_cost['final_fit_count'], select_cost['temperature_fit_count']),
             '', '| 表示 | λ_rel | T | α |', '|---|---:|---:|---:|']
    for v in VARIANTS:
        row = selection['variants'][v]
        lines.append('| {} | {} | {} | {} |'.format(v, row['lambda_rel'], row['temperature'], row['alpha']))
    lines += ['', '312 扫描，两个推理 RNG；B/N 为 Base/Novel IoU，H 为累计混淆矩阵 HM，Acc 为点准确率，单位为百分点。',
              '| RNG | 分支 | B | N | H | Acc | ΔH 对源 | ΔH 对 raw |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        values = metrics[str(seed)]
        for i, label in ((0, 'source'), (2, 'raw'), (3, 'l2'), (4, 'cl2'), (5, 'selected')):
            m = values[i]
            lines.append('| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} | {:+.6f} |'.format(
                seed, label, m['base_iou'], m['novel_iou'], m['hm'], m['accuracy'], m['hm']-values[0]['hm'], m['hm']-values[2]['hm']))
    lines += ['', '| 两 RNG 均值 | B | N | H | Acc | ΔH 对源 | ΔH 对 raw |', '|---|---:|---:|---:|---:|---:|---:|']
    for i, label in ((0, 'source'), (2, 'raw'), (3, 'l2'), (4, 'cl2'), (5, 'selected')):
        m = means[BRANCHES[i]]
        lines.append('| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} | {:+.6f} |'.format(
            label, m['base_iou'], m['novel_iou'], m['hm'], m['accuracy'], m['hm']-means['source']['hm'], m['hm']-means['original_linear']['hm']))
    lines += ['', '各指标增量按 B/N/H/Acc 顺序，单位为百分点。',
              '| RNG | 分支 | 对 source ΔB/N/H/Acc | 对 raw ΔB/N/H/Acc |', '|---|---|---|---|']
    def fmt_delta(a, b):
        return ' / '.join('{:+.6f}'.format(a[k] - b[k]) for k in ('base_iou', 'novel_iou', 'hm', 'accuracy'))
    for group in (str(SEEDS[0]), str(SEEDS[1]), 'mean'):
        values = [means[b] for b in BRANCHES] if group == 'mean' else metrics[group]
        for i, label in ((0, 'source'), (2, 'raw'), (3, 'l2'), (4, 'cl2'), (5, 'selected')):
            lines.append('| {} | {} | {} | {} |'.format(group, label, fmt_delta(values[i], values[0]), fmt_delta(values[i], values[2])))
    for seed in SEEDS:
        for name in ('vs_source', 'vs_original_linear'):
            t = result['by_seed'][str(seed)]['aggregate']['support_selected']['comparisons'][name]['transition']
            lines.append('RNG {} selected {}：保存的纠正 {}、损伤 {}、净正确变化 {}。'.format(seed, name, t['corrected'], t['damaged'], t['net_corrected']))
    for seed, p in zip(SEEDS, predictions):
        c = p[3]
        lines.append('RNG {} 六臂共享提取：封存前 {:.3f} 秒，真实 fragment 前向 {} 次。'.format(seed, c['elapsed_before_seal_seconds'], c['source_forward_fragment_calls']))
    lines += ['', '均值是两次累计指标算术均值，不合并混淆矩阵，也不依据查询成绩重选分支。完整 ΔBase/Novel/HM/准确率见[封存评价]({})。'.format(detail.replace(' ', '%20')),
              '源为第一工作本注册完整双教师最终学生，两个 RNG 非独立训练；验证集已有开发曝光，非盲测，七个历史锁定房间未纳入。',
              '完整概率未保存，即时 SHA 仅核记录格式和等式，后置只可复核样本及全标签；不能独立恢复全概率。配对纠损引用原评价，只以对角线差核净正确变化。',
              '旧 raw OOF、温度、支持提取为历史成本；本次共享六臂费用不能相减冒充单臂费用。GPU7 原费用八点失配仍失败，不由此报告更改。',
              '本次保存复算不读查询 GT、不加载 checkpoint、不 forward、不拟合；原预测确有共享源 forward，原评价读取过 GT。']
    return ('\n'.join(lines) + '\n').encode('utf-8')


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regis', type=int, choices=(2, 3, 4, 5), required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--seals-json', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--ledger', type=Path, default=Path(__file__).resolve().parent / 'source_ledger.json')
    args = p.parse_args()
    root, out, seals_path, ledger_path = (x.resolve() for x in (args.root, args.out_dir, args.seals_json, args.ledger))
    manifest_path = Path(__file__).resolve().parent / 'code_manifest_v1.json'
    need(not out.exists() and out != root and out not in root.parents and not overlaps(out, seals_path)
         and not overlaps(out, ledger_path) and not overlaps(out, manifest_path), 'fresh output path')
    for dirname, _, _ in SPECS.values():
        need(not overlaps(out, (root / ('regis{}_'.format(args.regis) + dirname)).resolve()), 'output overlaps input archive')
    sealed_file(ledger_path, LEDGER_SHA); sealed_file(manifest_path, MANIFEST_SHA)
    ledger, manifest = read(ledger_path), read(manifest_path)
    need(ledger.get('schema_version') == 1 and set(ledger.get('entries', {})) == {'2','3','4','5'}
         and manifest.get('schema_version') == 1 and manifest.get('protocol_sha256') == PROTOCOL_SHA
         and manifest.get('ledger_sha256') == LEDGER_SHA, 'ledger/manifest identity')
    entry = ledger['entries'][str(args.regis)]
    need(entry.get('regis') == args.regis and entry.get('physical_gpu') == (1 if args.regis in (2, 4) else 7), 'registration ledger')
    seals = read(seals_path)
    need(isinstance(seals, dict) and set(seals) == set(SPECS)
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in seals.values()), 'five external seal SHAs required')
    audited = {stage: audit_seal(root, stage, seals[stage], args.regis) for stage in SPECS}
    selection, select_cost = audit_selection(*audited['select'], args.regis, entry, base_inputs(args.regis, entry, manifest, 'select'))
    inputs = base_inputs(args.regis, entry, manifest, 'full')
    inputs.update(selection_seal=seals['select'], selection_files=audited['select'][1]['files'], selection_inputs=audited['select'][1]['inputs'])
    smoke = prediction(*audited['smoke'], 'smoke', SEEDS[0], args.regis, entry, selection, seals['select'], inputs)
    predictions = [prediction(*audited['full_seed' + str(seed)], 'full', seed, args.regis, entry, selection, seals['select'], inputs) for seed in SEEDS]
    need(predictions[0][:3] == predictions[1][:3] and smoke[1]['scene0081_00'] == predictions[0][1]['scene0081_00']
         and smoke[2]['scene0081_00'] == predictions[0][2]['scene0081_00'], 'seed and smoke scene/geometry identity')
    result, metrics, means, maximum = evaluation(*audited['evaluate'], seals, predictions, selection, args.regis,
                                                base_inputs(args.regis, entry, manifest, 'evaluate'))
    for stage in SPECS:
        audit_seal(root, stage, seals[stage], args.regis)
    sealed_file(ledger_path, LEDGER_SHA); sealed_file(manifest_path, MANIFEST_SHA)
    counts = {stage: len(audited[stage][1]['files']) for stage in SPECS}
    need(sum(counts.values()) == 1895, 'sealed member count')
    body = report(result, metrics, means, predictions, audited['evaluate'][0], out, selection, select_cost)
    need(len(body) < 240000 and body.startswith(b'# ') and body.endswith(b'\n'), 'report size')
    saved = dict(schema_version=1, regis=args.regis, sealed_member_count=1895, members_by_stage=counts,
                 external_seal_sha256=seals, ledger_sha256=LEDGER_SHA, manifest_sha256=MANIFEST_SHA,
                 member_sha256_passed=True, metrics_max_abs_diff=maximum,
                 full_probability_independently_rechecked=False, query_gt_read=False,
                 checkpoint_loaded=False, forward_executed=False, refit_performed=False)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'report.md').open('xb') as f:
        f.write(body)
    with (out / 'saved_audit.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(saved, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(report=str(out / 'report.md'), audit=str(out / 'saved_audit.json'),
                          report_bytes=len(body), **saved), ensure_ascii=False))


if __name__ == '__main__':
    main()
