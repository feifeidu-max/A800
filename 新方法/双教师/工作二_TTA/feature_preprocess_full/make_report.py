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
STAGE = 'feature_preprocess_full_inference_rng2'
SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
SELECTION_JSON_SHA = '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
MODELS_SHA = 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
PROTOCOL_SHA = '39f19d777e1dd8da2797193c56196e26e1683cacf1216510e87f41d110330be2'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
PARAMS = {'raw': (.01, .06221638386260307, .4), 'l2': (.01, .06341495690692206, .4),
          'cl2': (.01, .06721418799008673, .4)}
SPECS = {'smoke': ('smoke_seed20261106_attempt1_fetch1', 'prediction_seal.json', 6),
         'full_seed20261106': ('full_seed20261106_attempt1_fetch1', 'prediction_seal.json', 939),
         'full_seed20261107': ('full_seed20261107_attempt1_fetch1', 'prediction_seal.json', 939),
         'evaluate': ('evaluate_attempt1_fetch1', 'evaluation_seal.json', 5)}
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


def audit_seal(root, stage, expected):
    dirname, name, count = SPECS[stage]
    directory = root / dirname / 'artifacts'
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


def audit_optional_selection(directory):
    if directory is None:
        return False
    directory = directory.resolve()
    p = directory / 'selection_seal.json'
    sealed_file(p, SELECTION_SHA)
    seal = read(p)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('files', {}).get('selection.json') == SELECTION_JSON_SHA
         and seal.get('files', {}).get('models.npz') == MODELS_SHA, 'selection seal identity')
    sealed_file(directory / 'selection.json', SELECTION_JSON_SHA)
    sealed_file(directory / 'models.npz', MODELS_SHA)
    selection = read(directory / 'selection.json')
    check_selection(selection)
    sealed_file(p, SELECTION_SHA)
    sealed_file(directory / 'selection.json', SELECTION_JSON_SHA)
    sealed_file(directory / 'models.npz', MODELS_SHA)
    return True


def check_selection(selection):
    need(selection.get('winner', {}).get('variant') == 'cl2' and all(
        tuple(selection['variants'][v][k] for k in ('lambda_rel', 'temperature', 'alpha')) == PARAMS[v]
        for v in VARIANTS), 'fixed support selection')
    need(all(selection['winner'][k] == selection['variants']['cl2'][k]
             for k in ('lambda_rel', 'temperature', 'alpha')), 'selected CL2 tuple')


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


def prediction(directory, seal, stage, seed):
    scenes, rows = seal.get('scenes'), seal.get('scene_predictions')
    count = 1 if stage == 'smoke' else 312
    need(seal.get('stage') == stage and seal.get('seed') == seed
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('selection_seal') == SELECTION_SHA
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('no_full_probability_saved') is True and seal.get('formal_eligible') is False
         and isinstance(scenes, list) and len(scenes) == count and scenes == sorted(set(scenes))
         and isinstance(rows, list) and len(rows) == count, 'prediction seal identity')
    inputs = seal.get('inputs', {})
    need(inputs.get('selection_seal') == SELECTION_SHA and inputs.get('plan') == PLAN_SHA
         and inputs.get('protocol') == PROTOCOL_SHA
         and inputs.get('selection_files', {}).get('selection.json') == SELECTION_JSON_SHA
         and inputs.get('selection_files', {}).get('models.npz') == MODELS_SHA, 'prediction input binding')
    identity, cost = (read(directory / x) for x in ('input_identity.json', 'cost.json'))
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == seed
         and identity.get('source_model_state_sha256') == MODEL_SHA and identity.get('source_model_saw_support') is True
         and identity.get('support_point_labels_read') is False and identity.get('support_registration_metadata_read') is True
         and identity.get('query_labels_read') is False and identity.get('shared_source_extraction_for_all_branches') is True
         and identity.get('historical_validation_exposure') is True and identity.get('blind_test') is False, 'prediction identity')
    need(cost.get('source_model_forward_executed') is True and cost.get('query_labels_read') is False
         and cost.get('fit_count') == cost.get('temperature_fit_count') == cost.get('source_model_update_count') == 0,
         'prediction cost')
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
             and extraction.get('point_id_is_raw_row') is True and extraction.get('raw_points') == n, 'source and adapter checks')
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
            need((score is None and set(range(m)).issubset(bad))
                 or (type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1e-8), 'CPU GPU score')
        hashes = checks.get('probability_sha256')
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(v, str) and HEX.fullmatch(v) for v in hashes.values())
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57])
             and hashes['source'] == hashes['zero_update'] and hashes['cl2_linear'] == hashes['support_selected']
             and adapter.get('selected_branch') == 'cl2_linear' and adapter.get('selected_exact') is True
             and np.array_equal(pred[0], pred[1]) and np.array_equal(pred[4], pred[5])
             and prob[0].tobytes() == prob[1].tobytes() and prob[4].tobytes() == prob[5].tobytes(), 'branch equality')
    need(set(seal['files']) == expected, 'prediction inventory')
    if stage == 'smoke':
        need(scenes == ['scene0081_00'], 'smoke scene')
    else:
        need(sum(points.values()) == 49540568, 'full raw point count')
    return scenes, points, geometry, cost, inputs


def evaluation(directory, seal, expected, pred, selection):
    s1, s2 = (expected['full_seed' + str(seed)] for seed in SEEDS)
    need(seal.get('stage') == STAGE and seal.get('selection_seal_sha256') == SELECTION_SHA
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
    check_selection(result['selection'])
    need(identity.get('stage') == STAGE and identity.get('selection_seal_sha256') == SELECTION_SHA
         and identity.get('first_prediction_seal_sha256') == s1 and identity.get('second_prediction_seal_sha256') == s2
         and identity.get('prediction_inputs') == pred[0][4] == pred[1][4]
         and identity.get('plan_sha256') == PLAN_SHA and identity.get('protocol_sha256') == PROTOCOL_SHA
         and cost.get('device') == 'cpu' and cost.get('fit_count') == cost.get('temperature_fit_count') == cost.get('model_forward_count') == 0,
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
    need(np.array_equal(cm[:, :, 0], cm[:, :, 1]) and np.array_equal(cm[:, :, 4], cm[:, :, 5])
         and np.all(cm.sum(4) == cm[:, :, :1].sum(4))
         and np.array_equal(cm[0, :, 0].sum(2), cm[1, :, 0].sum(2)), 'confusion identities')
    maximum = [0.0]; all_metrics = {}
    need(set(result['by_seed']) == {str(s) for s in SEEDS} and summary.get('stage') == STAGE
         and summary.get('status') == 'completed', 'evaluation inventory')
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


def report(result, metrics, means, predictions, eval_dir, out, optional_selection):
    detail = os.path.relpath(eval_dir / 'evaluation.json', out).replace(os.sep, '/')
    matrix = os.path.relpath(eval_dir / 'confusion.npz', out).replace(os.sep, '/')
    lines = ['# 固定特征预处理：完整验证保存复算', '', '## 范围与指标',
             '312 个验证扫描、两个推理 RNG；B/N 为 Base/Novel IoU，H 为累计混淆矩阵 HM，Acc 为点准确率，单位为百分点。', '',
             '| 推理 RNG | 分支 | B | N | H | Acc | ΔH 对源 | ΔH 对 raw |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        values = metrics[str(seed)]
        for i, label in ((0, 'source'), (2, 'raw'), (3, 'l2'), (4, 'cl2'), (5, 'selected')):
            m = values[i]
            acc = '未定义' if m['accuracy'] is None else '{:.6f}'.format(m['accuracy'])
            lines.append('| {} | {} | {:.6f} | {:.6f} | {:.6f} | {} | {:+.6f} | {:+.6f} |'.format(
                seed, label, m['base_iou'], m['novel_iou'], m['hm'], acc, m['hm'] - values[0]['hm'], m['hm'] - values[2]['hm']))
    lines += ['', '| 两 RNG 算术均值 | HM | ΔHM 对源 | ΔHM 对 raw |', '|---|---:|---:|---:|']
    for i, label in ((0, 'source'), (2, 'raw'), (3, 'l2'), (4, 'cl2'), (5, 'selected')):
        m = means[BRANCHES[i]]
        lines.append('| {} | {:.6f} | {:+.6f} | {:+.6f} |'.format(label, m['hm'], m['hm'] - means['source']['hm'], m['hm'] - means['original_linear']['hm']))
    ds = [metrics[str(s)][5]['hm'] - metrics[str(s)][2]['hm'] for s in SEEDS]
    dm = means['support_selected']['hm'] - means['original_linear']['hm']
    passed = all(x > 0 for x in ds) and dm > 0
    lines += ['', '支持选择固定为 CL2；两个 RNG 相对 raw 的 ΔHM 为 {:+.6f}、{:+.6f}，均值 {:+.6f}，{}协议的继续扩展条件。'.format(
        ds[0], ds[1], dm, '满足' if passed else '不满足'),
        '两 RNG 分别累计后计算指标再等权平均，并未合并混淆矩阵，也未依查询结果更换主分支。',
        '', '## 成本与边界']
    for seed, p in zip(SEEDS, predictions):
        cost = p[3]
        lines.append('RNG {}：六分支共享源提取，封存前墙钟 {:.3f}s，真实源 fragment 前向 {} 次；新拟合、温度拟合与源更新均为零。'.format(
            seed, cost['elapsed_before_seal_seconds'], cost['source_forward_fragment_calls']))
    for seed in SEEDS:
        for name in ('vs_source', 'vs_original_linear'):
            t = result['by_seed'][str(seed)]['aggregate']['support_selected']['comparisons'][name]['transition']
            lines.append('RNG {} selected {}：已保存配对纠正 {}、损伤 {}、净正确变化 {}。'.format(
                seed, name, t['corrected'], t['damaged'], t['net_corrected']))
    lines += ['历史支持选择与建模、源训练成本不含在本轮墙钟中；共享六臂总时长不是任何单臂独立端到端成本。',
              '源为第一工作完整双教师最终学生，HOP3D 仅为代码/架构来源；两个 RNG 是同一训练模型、同一支持注册的推理随机性，并非两次独立训练。',
              '验证集已有开发曝光，不是盲测；原七个锁定物理房间不在本次官方验证范围，不能据此声称已验证。',
              '本复算未读 query GT、加载 checkpoint、执行模型或拟合；原推理确实执行共享源 forward，原评价已读取 GT。',
              '完整概率未保存，即时概率 SHA 仅检查格式与记录等式，样本才可复读；不能独立重算全概率或从摘要恢复。',
              '纠正和损伤来自封存评价原配对记录，仅以混淆矩阵对角线差核净值，不能从边际混淆矩阵重建配对纠损。',
              '支持选择 seal 已按协议绑定；{}。'.format('另核本地选择 seal、selection.json 和 models.npz 身份' if optional_selection else '本次未提供本地选择文件，未重审其成员'),
              '', '逐扫描及留一扫描明细见[封存评价]({})；混淆矩阵见[封存数组]({})。'.format(detail.replace(' ', '%20'), matrix.replace(' ', '%20'))]
    return ('\n'.join(lines) + '\n').encode('utf-8')


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--seals-json', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--selection-dir', type=Path)
    args = p.parse_args()
    root, out, seals_path = args.root.resolve(), args.out_dir.resolve(), args.seals_json.resolve()
    need(not out.exists() and out != root and out not in root.parents and not overlaps(out, seals_path), 'fresh output path')
    for dirname, _, _ in SPECS.values():
        need(not overlaps(out, (root / dirname).resolve()), 'output overlaps input archive')
    if args.selection_dir is not None:
        need(not overlaps(out, args.selection_dir.resolve()), 'output overlaps selection archive')
    seals = read(seals_path)
    need(isinstance(seals, dict) and set(seals) == set(SPECS)
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in seals.values()), 'four external seal SHAs required')
    audited = {stage: audit_seal(root, stage, seals[stage]) for stage in SPECS}
    optional_selection = audit_optional_selection(args.selection_dir)
    smoke = prediction(*audited['smoke'], 'smoke', SEEDS[0])
    predictions = [prediction(*audited['full_seed' + str(seed)], 'full', seed) for seed in SEEDS]
    need(predictions[0][:3] == predictions[1][:3] and smoke[1]['scene0081_00'] == predictions[0][1]['scene0081_00']
         and smoke[2]['scene0081_00'] == predictions[0][2]['scene0081_00']
         and smoke[4] == predictions[0][4], 'seed and smoke scene/geometry identity')
    result, metrics, means, maximum = evaluation(*audited['evaluate'], seals, predictions, optional_selection)
    for stage in SPECS:
        audit_seal(root, stage, seals[stage])
    if args.selection_dir is not None:
        audit_optional_selection(args.selection_dir)
    counts = {stage: len(audited[stage][1]['files']) for stage in SPECS}
    need(sum(counts.values()) == 1889, 'sealed member count')
    body = report(result, metrics, means, predictions, audited['evaluate'][0], out, optional_selection)
    need(len(body) < 240000 and body.startswith(b'# ') and body.endswith(b'\n'), 'report size')
    saved = dict(schema_version=1, sealed_member_count=1889, members_by_stage=counts,
                 external_seal_sha256=seals, member_sha256_passed=True, metrics_max_abs_diff=maximum,
                 optional_selection_three_files_verified=optional_selection,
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
