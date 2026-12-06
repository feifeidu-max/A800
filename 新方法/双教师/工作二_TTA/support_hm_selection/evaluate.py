#!/usr/bin/env python3
"""Independent CPU evaluation of sealed support-IoU-HM predictions."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback

START = time.monotonic()
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'
import numpy as np

BRANCHES = ('source', 'zero_update', 'original_linear', 'nll_selected', 'hm_selected')
VARIANTS = ('raw', 'l2', 'cl2')
PROTOCOL_SHA = '8e2fef41a6a9139e906a2e3310a57b2b088492c99f44140c5a6f769db2c44bd7'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
CORE_SHA = 'ee6e899968658d77fb06849027935960515f591fd987537b233fb45b2fc3ff8c'
WORKER_SHA = 'a21a7e46eccbbf38e4d2e1ba8c5fd66bb4b7d199b575f6dc5a4cd8ef1bafc885'
OLD_SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
OLD_SELECTION_JSON_SHA = '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
OLD_MODELS_SHA = 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
OLD_WORKER_SHA = '38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea'
OLD_CORE_SHA = '19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39'
OLD_PROTOCOL_SHA = '16ffc5d7c8ee25fc07fc333ddbdd413d51c40d2f6880026f8e65f715f0306521'
PROJECTION_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
OLD_FILES = {'selection.json': OLD_SELECTION_JSON_SHA, 'models.npz': OLD_MODELS_SHA,
             'support_oof.npz': '56e30aab4ac1052819c7caa5c96652317bdb8919af164707254becbdaf0c8c55',
             'input_identity.json': '67c58ad61e2f91150d944359dcceb511f917d6db58d0f04ea276ce59858d4409',
             'runtime.json': 'ce95eb52fc763dff445ff864f2372e8afb5b4456d3aba448f9be44ae4e92f035',
             'cost.json': 'e90a0b718d107c681ce875565bac0a97368f785b14d459ec944fd437f16d119e'}
FIXED_INPUTS = dict(
    old_selection_seal=OLD_SELECTION_SHA,
    source_support='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    source_support_seal='b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018',
    bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    runtime_worker='72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7')
CACHE_SHA = {'dev12': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
             'dev24': 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'}
DATA_ROOT = '/datasets/public/ScanNet200'
INNER, OUTER = 300, 330
SELECTION_MEMBERS = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json',
                     'runtime.json', 'cost.json'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None, 'invalid SHA-256')
    need(sha(path) == expected, 'SHA mismatch: ' + str(path))


def load_reference(path):
    bind(path, REFERENCE_SHA)
    source = Path(path).read_bytes()
    need(hashlib.sha256(source).hexdigest() == REFERENCE_SHA, 'reference changed during read')
    spec = importlib.util.spec_from_file_location('_frozen_pure_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    need(module.CLASSES == 57 and module.BASE == 12 and len(module.RAW_CLASS_IDS) == 57, 'reference identity')
    return module


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def finite(value):
    return type(value) in (int, float) and np.isfinite(value)


def validate_grid(rows):
    need(isinstance(rows, list) and len(rows) == 37, 'selection grid size')
    seen, temperatures = set(), {}
    for row in rows:
        need(isinstance(row, dict) and finite(row.get('nll')), 'invalid candidate NLL')
        v, r, a, t = (row.get(k) for k in ('variant', 'lambda_rel', 'alpha', 'temperature'))
        need(finite(a) and a in (0, .05, .1, .2, .4), 'invalid alpha')
        if a == 0:
            need(v is None and r is None and t is None, 'invalid source candidate')
        else:
            need(v in VARIANTS and r in (.01, .1, 1.) and finite(t) and .0001 <= t <= 10000,
                 'invalid candidate')
            if (v, r) in temperatures:
                need(temperatures[v, r] == t, 'inconsistent candidate temperature')
            temperatures[v, r] = t
        key = (v, r, a)
        need(key not in seen, 'duplicate candidate')
        seen.add(key)
        metrics = row.get('support_metrics')
        need(isinstance(metrics, dict) and set(metrics) == {'base_iou', 'novel_iou', 'hm', 'accuracy'}
             and all(finite(x) and 0 <= x <= 100 for x in metrics.values()), 'invalid support metrics')
        b, n, h = (metrics[k] for k in ('base_iou', 'novel_iou', 'hm'))
        need(abs(h - (2 * b * n / (b + n) if b + n else 0)) <= 1e-10, 'inconsistent support HM')
    need(all((v, r, a) in seen for v in VARIANTS for r in (.01, .1, 1.) for a in (.05, .1, .2, .4)),
         'incomplete candidate grid')
    source = next(row for row in rows if row['alpha'] == 0)
    maximum = max(row['support_metrics']['hm'] for row in rows)
    if maximum - source['support_metrics']['hm'] <= 1e-12:
        return source
    return min((row for row in rows if maximum - row['support_metrics']['hm'] <= 1e-12),
               key=lambda row: (VARIANTS.index(row['variant']), row['alpha'], -row['lambda_rel']))


def verify_files(ref, root, name, seal, expected):
    bind(ref.sealed_path(root, name), expected)
    need(isinstance(seal.get('files'), dict), 'invalid seal file inventory')
    for member, digest in seal['files'].items():
        bind(ref.sealed_path(root, member), digest)
    bind(ref.sealed_path(root, name), expected)


def verify_selection(ref, root, expected, protocol_sha, worker_sha):
    path = ref.sealed_path(root, 'selection_seal.json')
    bind(path, expected)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('query_labels_read') is False and set(seal.get('files', {})) == SELECTION_MEMBERS,
         'selection seal identity')
    verify_files(ref, root, 'selection_seal.json', seal, expected)
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict) and set(inputs) == {'core', 'protocol', 'worker', 'cache_worker', 'runtime_worker',
         'old_selection_seal', 'old_selection_files', 'old_selection_inputs', 'source_support',
         'source_support_seal', 'bank', 'bank_manifest'}, 'selection input inventory')
    need(inputs['protocol'] == protocol_sha and inputs['worker'] == worker_sha
         and all(inputs.get(k) == v for k, v in FIXED_INPUTS.items())
         and inputs['core'] == CORE_SHA,
         'selection input identity')
    old_files, old_inputs = inputs['old_selection_files'], inputs['old_selection_inputs']
    need(old_files == OLD_FILES and isinstance(old_inputs, dict) and old_inputs.get('worker') == OLD_WORKER_SHA
         and old_inputs.get('core') == OLD_CORE_SHA and old_inputs.get('protocol') == OLD_PROTOCOL_SHA,
         'old selection provenance')
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == 20261106
         and identity.get('source_model_state_sha256') == ref.MODEL_SHA
         and identity.get('source_model_loaded') is False and identity.get('source_model_forward_executed') is False
         and identity.get('source_model_update_count') == 0 and identity.get('query_labels_read') is False
         and identity.get('support_point_labels_read') is True, 'selection identity')
    selection = ref.read_json(ref.sealed_path(root, 'selection.json'))
    winner = validate_grid(selection.get('grid'))
    need(selection.get('winner') == winner, 'HM selection winner mismatch')
    source = next(row for row in selection['grid'] if row['alpha'] == 0)
    need(selection.get('source_metrics') == source['support_metrics']
         and selection.get('selected_metrics') == winner['support_metrics']
         and finite(selection.get('improvement_hm'))
         and abs(selection['improvement_hm'] - (winner['support_metrics']['hm'] - source['support_metrics']['hm'])) <= 1e-12,
         'HM selection metrics mismatch')
    def candidate_tuple(row, variant=None):
        return dict(variant=row.get('variant', variant) if row['alpha'] else None,
                    lambda_rel=row['lambda_rel'], temperature=row['temperature'], alpha=row['alpha'])
    variants = selection.get('variants')
    need(isinstance(variants, dict) and set(variants) == set(VARIANTS), 'old variants missing')
    for variant in VARIANTS:
        record = variants[variant]
        need(isinstance(record, dict) and isinstance(record.get('grid'), list) and len(record['grid']) == 13,
             'old variant grid')
        for old in record['grid']:
            key = (None if old['alpha'] == 0 else variant, old['lambda_rel'], old['alpha'])
            matches = [row for row in selection['grid'] if (row['variant'], row['lambda_rel'], row['alpha']) == key]
            need(len(matches) == 1 and old['temperature'] == matches[0]['temperature']
                 and finite(old['nll']) and abs(old['nll'] - matches[0]['nll']) <= 1e-10,
                 'old variant candidate mismatch')
    minimum = min(row['nll'] for row in selection['grid'])
    if source['nll'] - minimum <= 1e-12:
        nll_best = source
    else:
        nll_best = min((row for row in selection['grid'] if row['nll'] <= minimum + 1e-12),
                       key=lambda row: (row['alpha'], -(row['lambda_rel'] or 0),
                                        VARIANTS.index(row['variant']) if row['alpha'] else 0))
    raw, nll = selection.get('raw_tuple'), selection.get('nll_winner')
    need(isinstance(raw, dict) and isinstance(nll, dict)
         and raw == candidate_tuple(variants['raw'], 'raw')
         and nll == candidate_tuple(nll_best), 'old control tuples')
    expected_duplicate = next((name for name, item in (('source', candidate_tuple(source)),
                              ('original_linear', raw), ('nll_selected', nll))
                               if candidate_tuple(winner) == item), None)
    need(selection.get('duplicate_of') == expected_duplicate, 'duplicate tuple mismatch')
    hashes = selection.get('candidate_prediction_sha256')
    need(isinstance(hashes, list) and len(hashes) == 37
         and all(isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x) for x in hashes), 'candidate hashes')
    need(selection.get('query_labels_read') is False and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False
         and selection.get('old_selection_seal') == OLD_SELECTION_SHA
         and selection.get('old_selection_files') == old_files and selection.get('projection_sha256') == PROJECTION_SHA
         and type(selection.get('oof_fit_count')) is int and selection['oof_fit_count'] == 0
         and type(selection.get('temperature_fit_count')) is int and selection['temperature_fit_count'] == 0
         and type(selection.get('final_fit_count')) is int and selection['final_fit_count'] in (0, 1)
         and type(selection.get('fit_count')) is int and selection['fit_count'] == selection['final_fit_count']
         and selection.get('model_reused') in (None, 'raw', 'l2', 'cl2')
         and (winner['alpha'] != 0 or (selection['final_fit_count'] == 0 and selection['model_reused'] is None))
         and (winner['alpha'] == 0 or selection['final_fit_count'] == int(selection['model_reused'] is None))
         and (selection['model_reused'] is None or selection['model_reused'] == winner['variant']),
         'selection claims mismatch')
    return seal, selection


def verify_predictions(ref, args, selection_seal, selection):
    root = args.prediction_dir
    path = ref.sealed_path(root, 'prediction_seal.json')
    bind(path, args.prediction_seal_sha256)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == args.stage and tuple(seal.get('branches', ())) == BRANCHES
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('no_full_probability_saved') is True
         and seal.get('selection_seal') == args.selection_seal_sha256, 'prediction seal identity')
    inputs = dict(selection_seal['inputs'], selection_seal=args.selection_seal_sha256, cache_seal=CACHE_SHA[args.stage])
    need(seal.get('inputs') == inputs, 'prediction input identity')
    scenes, rows, files = seal.get('scenes'), seal.get('scene_predictions'), seal.get('files')
    nscenes = 12 if args.stage == 'dev12' else 24
    need(isinstance(scenes, list) and len(scenes) == nscenes and len(set(scenes)) == nscenes
         and all(isinstance(s, str) and re.fullmatch(r'scene\d{4}_\d{2}', s) for s in scenes)
         and isinstance(rows, list) and len(rows) == nscenes and all(isinstance(x, dict) for x in rows)
         and [x.get('scene') for x in rows] == scenes and isinstance(files, dict), 'scene inventory')
    expected = {'input_identity.json', 'runtime.json', 'cost.json'}
    for scene in scenes:
        expected.update({'predictions_' + scene + '.npz', 'sample_' + scene + '.npz', 'checks_' + scene + '.json'})
    need(set(files) == expected, 'prediction member inventory')
    verify_files(ref, root, 'prediction_seal.json', seal, args.prediction_seal_sha256)
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == 20261106
         and identity.get('source_model_state_sha256') == ref.MODEL_SHA
         and identity.get('source_model_loaded') is False and identity.get('source_model_forward_executed') is False
         and identity.get('source_model_update_count') == 0 and identity.get('query_labels_read') is False
         and identity.get('support_point_labels_read') is False, 'prediction identity')
    summary_path = ref.sealed_path(root, 'summary.json')
    summary_sha = sha(summary_path)
    summary = ref.read_json(summary_path)
    bind(summary_path, summary_sha)
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == args.stage
         and summary.get('scene_count') == nscenes and summary.get('query_labels_read') is False
         and summary.get('source_model_forward_executed') is False and summary.get('automatic_next_stage') is False
         and summary.get('prediction_seal_sha256') == args.prediction_seal_sha256
         and summary.get('selection_seal_sha256') == args.selection_seal_sha256, 'prediction summary')
    predictions, diagnostics = [], {}
    for scene, row in zip(scenes, rows):
        n = row.get('points')
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        need(type(n) is int and n > 0 and row.get('paths') == paths
             and isinstance(row.get('sha256'), dict) and set(row['sha256']) == set(paths)
             and all(row['sha256'][key] == files[name] for key, name in paths.items()), 'scene identity')
        with np.load(ref.sealed_path(root, paths['prediction']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction fields')
            name, ids, pred, branches = (data[k] for k in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n))
                 and pred.dtype == np.uint8 and pred.shape == (5, n) and np.all(pred < 57)
                 and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES,
                 'prediction array identity')
            ids, pred = ids.copy(), pred.copy()
        with np.load(ref.sealed_path(root, paths['sample']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'prob', 'branches'}, 'sample fields')
            name, sample_ids, prob, branches = (data[k] for k in ('scene', 'point_id', 'prob', 'branches'))
            m = min(16, n)
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and sample_ids.dtype == np.int64 and np.array_equal(sample_ids, ids[:m])
                 and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
                 and prob.dtype == np.float32 and prob.shape == (5, m, 57) and np.isfinite(prob).all()
                 and np.all((prob >= 0) & (prob <= 1))
                 and np.allclose(prob.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-5)
                 and np.array_equal(prob.argmax(axis=2), pred[:, :m]) and prob[0].tobytes() == prob[1].tobytes(),
                 'sample identity')
            prob = prob.copy()
        checks = ref.read_json(ref.sealed_path(root, paths['checks']))
        need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is False
             and checks.get('source_model_update_count') == 0 and checks.get('model_parameters_unchanged') is True
             and checks.get('source_zero_exact') is True and checks.get('source_zero_argmax_equal') is True
             and checks.get('point_id_is_raw_row') is True and checks.get('full_probability_saved') is False
             and np.array_equal(pred[0], pred[1]), 'source and no-label checks')
        invalid = checks.get('invalid_feature_rows')
        need(isinstance(invalid, list) and all(type(i) is int and 0 <= i < n for i in invalid)
             and len(set(invalid)) == len(invalid) == checks.get('invalid_feature_count')
             and len(invalid) == row.get('invalid_feature_count'), 'invalid feature rows')
        hashes = checks.get('probability_sha256')
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x) for x in hashes.values())
             and hashes['source'] == hashes['zero_update']
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32',
                 byte_order='little', order='C', shape=[n, 57]), 'probability digest identity')
        by_branch, scores = checks.get('invalid_rows_by_variant'), checks.get('cpu_gpu_score_max_abs')
        active = BRANCHES[2:]
        need(isinstance(by_branch, dict) and set(by_branch) == set(active)
             and isinstance(scores, dict) and set(scores) == set(active), 'branch diagnostics inventory')
        for branch in active:
            bad, value = by_branch[branch], scores[branch]
            need(isinstance(bad, list) and all(type(i) is int and 0 <= i < n for i in bad)
                 and len(set(bad)) == len(bad) and set(invalid).issubset(bad), 'invalid rows')
            idx = BRANCHES.index(branch)
            first = [i for i in bad if i < m]
            need(np.array_equal(pred[idx, bad], pred[0, bad])
                 and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'invalid feature fallback')
            branch_tuple = {'original_linear': selection['raw_tuple'], 'nll_selected': selection['nll_winner'],
                            'hm_selected': selection['winner']}[branch]
            if branch_tuple['alpha'] == 0:
                need(hashes[branch] == hashes['source'] and np.array_equal(pred[idx], pred[0])
                     and prob[idx].tobytes() == prob[0].tobytes(), 'source branch mismatch')
            need((value is None and (branch_tuple['alpha'] == 0 or len(bad) == n))
                 or (finite(value) and 0 <= value <= 1e-8), 'CPU GPU score mismatch')
        duplicate = checks.get('duplicate_of')
        need(checks.get('selected_branch') == 'hm_selected' and checks.get('selected_exact') is True
             and duplicate == selection['duplicate_of'], 'selected evidence')
        if duplicate is not None:
            idx = BRANCHES.index(duplicate)
            need(hashes['hm_selected'] == hashes[duplicate] and np.array_equal(pred[4], pred[idx])
                 and prob[4].tobytes() == prob[idx].tobytes(), 'duplicate branch mismatch')
        diagnostics[scene] = checks
        predictions.append((ids, pred))
    return seal, predictions, summary_sha, diagnostics


def comparison(ref, metrics, reference, transition, index):
    return dict(reference_branch=BRANCHES[index], delta_pp={
        key: None if metrics[key] is None or reference[key] is None else metrics[key] - reference[key]
        for key in ref.METRICS}, transition=transition)


def evaluate(ref, scenes, predictions, stage, mark_target):
    need(len(scenes) == len(predictions), 'prediction scene count mismatch')
    scene_cm = np.zeros((len(scenes), len(BRANCHES), 57, 57), dtype=np.int64)
    totals = [{name: None for name in ('vs_source', 'vs_original_linear')} for _ in BRANCHES]
    records, target_identity = {}, {}
    for si, (scene, (ids, pred)) in enumerate(zip(scenes, predictions)):
        mark_target()
        target, target_identity[scene] = ref.read_target(DATA_ROOT, scene, ids)
        need(target.shape == ids.shape and target.dtype.kind in 'iu' and np.all((target >= -1) & (target < 57)),
             'invalid mapped target')
        cms = [ref.confusion(pred[i], target) for i in range(len(BRANCHES))]
        scene_cm[si] = cms
        metrics = [ref.summarize(cm) for cm in cms]
        arms = {}
        for i, branch in enumerate(BRANCHES):
            changes = {}
            for name, j in (('vs_source', 0), ('vs_original_linear', 2)):
                transition = ref.transition(pred[i], pred[j], target)
                changes[name] = comparison(ref, metrics[i], metrics[j], transition, j)
                if totals[i][name] is None:
                    totals[i][name] = transition.copy()
                else:
                    for key, value in transition.items():
                        totals[i][name][key] += value
            arms[branch] = dict(metrics=metrics[i], comparisons=changes)
        records[scene] = dict(n_points=len(ids), target_coverage=ref.coverage(cms[0], len(ids)), branches=arms)
    total = scene_cm.sum(axis=0)
    need(total[0].sum() > 0 and all(int(cm.sum()) == int(total[0].sum()) for cm in total), 'empty evaluation')
    metrics = [ref.summarize(cm) for cm in total]
    aggregate = {branch: dict(metrics=metrics[i], comparisons={
        name: comparison(ref, metrics[i], metrics[j], totals[i][name], j)
        for name, j in (('vs_source', 0), ('vs_original_linear', 2))},
        delta_pp_vs_original_linear={key: None if metrics[i][key] is None or metrics[2][key] is None
                                    else metrics[i][key] - metrics[2][key] for key in ref.METRICS})
        for i, branch in enumerate(BRANCHES)}
    leave_one = {}
    for si, scene in enumerate(scenes):
        leave_metrics = [ref.summarize(total[i] - scene_cm[si, i]) for i in range(len(BRANCHES))]
        leave_one[scene] = {branch: dict(metrics=leave_metrics[i], delta_pp_vs_source={
            key: None if leave_metrics[i][key] is None or leave_metrics[0][key] is None
            else leave_metrics[i][key] - leave_metrics[0][key] for key in ref.METRICS})
            for i, branch in enumerate(BRANCHES)}
    result = dict(schema_version=1, status='completed', stage='support_hm_selection_' + stage,
                  scenes=list(scenes), branches=list(BRANCHES), aggregate=aggregate, per_scene=records,
                  leave_one_scan=leave_one, target_identity=target_identity,
                  target_coverage=ref.coverage(total[0], sum(len(ids) for ids, _ in predictions)),
                  class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                  raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                  zero_union_policy='zero_iou_in_all_class_macro', primary_metric='cumulative_confusion_hm',
                  base_hard_veto=False, source_train='regis1', inference_seed='06', source_seed=ref.SEED,
                  labels_only='eval', query_labels_read=True, predictions_fully_sealed_before_target_read=True,
                  historical_validation_exposure=True, blind=False, formal_eligible=False,
                  auto_select_branch=False, fit_count=0, temperature_fit_count=0, model_forward_count=0, device='cpu')
    return result, scene_cm, total


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=('dev12', 'dev24'))
    for key in ('prediction-dir', 'prediction-seal-sha256', 'selection-dir', 'selection-seal-sha256',
                'prediction-worker', 'prediction-worker-sha256', 'protocol', 'protocol-sha256',
                'reference-evaluator', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def overlap(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def run(args, out, ref, labels_read):
    need(args.protocol_sha256 == PROTOCOL_SHA and args.prediction_worker_sha256 == WORKER_SHA,
         'protocol or prediction worker identity mismatch')
    sources = ((args.protocol, PROTOCOL_SHA), (args.prediction_worker, args.prediction_worker_sha256),
               (args.reference_evaluator, REFERENCE_SHA), (__file__, args.worker_sha256))
    for path, digest in sources:
        bind(path, digest)
    selection_seal, selection = verify_selection(ref, args.selection_dir, args.selection_seal_sha256,
                                                  args.protocol_sha256, args.prediction_worker_sha256)
    prediction_seal, predictions, summary_sha, diagnostics = verify_predictions(ref, args, selection_seal, selection)
    scenes = prediction_seal['scenes']
    def recheck():
        verify_files(ref, args.selection_dir, 'selection_seal.json', selection_seal, args.selection_seal_sha256)
        verify_files(ref, args.prediction_dir, 'prediction_seal.json', prediction_seal, args.prediction_seal_sha256)
        bind(ref.sealed_path(args.prediction_dir, 'summary.json'), summary_sha)
        for path, digest in sources:
            bind(path, digest)
    recheck()
    def mark():
        labels_read[0] = True
    result, scene_cm, total_cm = evaluate(ref, scenes, predictions, args.stage, mark)
    recheck()
    for target in result['target_identity'].values():
        bind(target['path'], target['sha256_after'])
    identity = dict(schema_version=1, stage='support_hm_selection_' + args.stage,
                    prediction_seal_sha256=args.prediction_seal_sha256, selection_seal_sha256=args.selection_seal_sha256,
                    prediction_summary_sha256=summary_sha, prediction_inputs=prediction_seal['inputs'],
                    cache_seal_sha256=CACHE_SHA[args.stage], protocol_sha256=PROTOCOL_SHA,
                    prediction_worker_sha256=args.prediction_worker_sha256, evaluator_sha256=args.worker_sha256,
                    reference_evaluator_sha256=REFERENCE_SHA)
    result.update(identity, selection=selection, prediction_diagnostics=diagnostics,
                  prediction_cost=ref.read_json(ref.sealed_path(args.prediction_dir, 'cost.json')),
                  selection_cost=ref.read_json(ref.sealed_path(args.selection_dir, 'cost.json')))
    write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                 scenes=np.asarray(scenes), branches=np.asarray(BRANCHES))
        stream.flush()
        os.fsync(stream.fileno())
    write_json(out / 'input_identity.json', identity)
    write_json(out / 'cost.json', dict(schema_version=1, stage=identity['stage'], elapsed_seconds=time.monotonic()-START,
        inner_budget_seconds=INNER, outer_budget_seconds=OUTER, cpu_threads=4, device='cpu', fit_count=0,
        temperature_fit_count=0, model_forward_count=0, query_labels_read=labels_read[0],
        selection_cost=result['selection_cost'], prediction_cost=result['prediction_cost']))
    write_json(out / 'results_summary.json', dict(schema_version=1, stage=identity['stage'], status='completed',
        primary_metric='cumulative_confusion_hm', aggregate=result['aggregate'], target_coverage=result['target_coverage'],
        historical_validation_exposure=True, blind=False))
    recheck()
    need(time.monotonic() - START < INNER, 'evaluation inner budget exceeded')
    names = ('evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json')
    write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage=identity['stage'],
        prediction_seal_sha256=args.prediction_seal_sha256, selection_seal_sha256=args.selection_seal_sha256,
        files={name: sha(out / name) for name in names}))


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required')
    for path in (args.prediction_dir, args.selection_dir, args.prediction_worker, args.protocol,
                 args.reference_evaluator, __file__, DATA_ROOT):
        need(not overlap(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error = [False], None
    expired = threading.Event()
    def expire():
        expired.set()
        import _thread
        _thread.interrupt_main()
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - START)), expire)
    timer.daemon = True
    timer.start()
    try:
        if hasattr(os, 'sched_getaffinity'):
            available = sorted(os.sched_getaffinity(0))
            need(len(available) >= 4, 'four CPU cores required')
            os.sched_setaffinity(0, set(available[:4]))
        ref = load_reference(args.reference_evaluator)
        run(args, out, ref, labels_read)
        if expired.is_set() or time.monotonic() - START >= INNER:
            raise TimeoutError('evaluation inner budget exceeded')
    except BaseException as problem:
        error = TimeoutError('evaluation inner budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    elapsed = time.monotonic() - START
    status = 'completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed'
    if error is not None:
        failure_cost = out / ('failure_cost.json' if (out / 'cost.json').exists() else 'cost.json')
        write_json(failure_cost, dict(schema_version=1, stage='support_hm_selection_' + args.stage,
            status=status, elapsed_seconds=elapsed, inner_budget_seconds=INNER, outer_budget_seconds=OUTER,
            cpu_threads=4, device='cpu', fit_count=0, temperature_fit_count=0, model_forward_count=0,
            query_labels_read=labels_read[0]))
    summary = dict(schema_version=1, status=status, stage='support_hm_selection_' + args.stage,
                   completed=error is None, engineering_passed=error is None, evaluation_performed=error is None,
                   query_labels_read=labels_read[0], elapsed_seconds=elapsed, automatic_next_stage=False)
    if error is None:
        summary['evaluation_seal_sha256'] = sha(out / 'evaluation_seal.json')
    else:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
            traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
