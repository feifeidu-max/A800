#!/usr/bin/env python3
"""Independent CPU-only evaluation of sealed shrinkage-discriminant predictions."""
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

BRANCHES = ('source', 'zero_update', 'original_linear', 'shrinkage_lda', 'isotropic_lda', 'support_selected')
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
CORE_SHA = '0dcd9c3563314d26a33aeeae2383bbeeb31fdd82f1adc33163d96f3f9d5475e6'
PROTOCOL_SHA = '48f294df6dcaf0bb51e99c22a9d529e83c793a6906aecdd64a9327f8445c8ce5'
CACHE_SHA = {'dev12': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
             'dev24': 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'}
DATA_ROOT = '/datasets/public/ScanNet200'
INNER, OUTER = 300, 330


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None,
         'invalid SHA-256')
    need(sha(path) == expected, 'SHA mismatch: ' + str(path))


def load_reference(path):
    bind(path, REFERENCE_SHA)
    source = Path(path).read_bytes()
    need(hashlib.sha256(source).hexdigest() == REFERENCE_SHA, 'reference changed during read')
    spec = importlib.util.spec_from_file_location('_frozen_pure_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def comparisons(index):
    return {'vs_source': 0, 'vs_original_linear': 2}


def comparison(ref, metrics, reference, transition, index):
    return dict(reference_branch=BRANCHES[index],
                delta_pp={key: None if metrics[key] is None or reference[key] is None
                          else metrics[key] - reference[key] for key in ref.METRICS},
                transition=transition)


def evaluate(ref, scenes, predictions, stage, mark_target):
    need(len(scenes) == len(predictions), 'prediction scene count mismatch')
    scene_cm = np.zeros((len(scenes), len(BRANCHES), 57, 57), dtype=np.int64)
    totals = [{name: None for name in comparisons(i)} for i in range(len(BRANCHES))]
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
            for name, j in comparisons(i).items():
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
    need(total[0].sum() > 0 and all(int(cm.sum()) == int(total[0].sum()) for cm in total),
         'empty or inconsistent evaluation')
    metrics = [ref.summarize(cm) for cm in total]
    aggregate = {branch: dict(metrics=metrics[i], comparisons={
        name: comparison(ref, metrics[i], metrics[j], totals[i][name], j)
        for name, j in comparisons(i).items()},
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
    result = dict(schema_version=1, status='completed', stage='shrinkage_discriminant_' + stage,
                  scenes=list(scenes), branches=list(BRANCHES), aggregate=aggregate, per_scene=records,
                  leave_one_scan=leave_one, target_identity=target_identity,
                  target_coverage=ref.coverage(total[0], sum(len(ids) for ids, _ in predictions)),
                  class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                  raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                  zero_union_policy='zero_iou_in_all_class_macro', primary_metric='cumulative_confusion_hm',
                  base_hard_veto=False, source_train='regis1', inference_seed='06', source_seed=ref.SEED,
                  labels_only='eval', query_labels_read=True, predictions_fully_sealed_before_target_read=True,
                  historical_validation_exposure=True, blind=False, formal_eligible=False,
                  auto_select_branch=False, fit_count=0, temperature_fit_count=0, model_forward_count=0,
                  device='cpu')
    return result, scene_cm, total


def verify_files(ref, root, name, seal, expected):
    bind(ref.sealed_path(root, name), expected)
    need(isinstance(seal.get('files'), dict), 'invalid seal file inventory')
    for member, digest in seal['files'].items():
        bind(ref.sealed_path(root, member), digest)
    bind(ref.sealed_path(root, name), expected)


VARIANTS = ('raw', 'shrinkage', 'isotropic')
VARIANT_BRANCH = dict(raw='original_linear', shrinkage='shrinkage_lda', isotropic='isotropic_lda')
FIXED_INPUTS = dict(
    old_selection_seal='0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
    source_support='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    source_support_seal='b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018',
    bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    runtime_worker='72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7')


def finite_number(value):
    return type(value) in (int, float) and np.isfinite(value)


def validate_selection(selection):
    variants = selection.get('variants')
    need(isinstance(variants, dict) and set(variants) == set(VARIANTS), 'selection variants')

    def check_grid(rows, variant):
        parameter = 'lambda_rel' if variant == 'raw' else 'rho'
        allowed = {'raw': (.01, .1, 1.), 'shrinkage': (.01, .1), 'isotropic': (1.,)}
        pairs = ([(v, r) for v in ('shrinkage', 'isotropic') for r in allowed[v]]
                 if variant is None else [(variant, r) for r in allowed[variant]])
        need(isinstance(rows, list) and len(rows) == 1 + 4 * len(pairs), 'selection grid size')
        keys, temperatures = set(), {}
        for row in rows:
            need(isinstance(row, dict) and finite_number(row.get('nll')), 'invalid grid NLL')
            a, r, t = (row.get(k) for k in ('alpha', parameter, 'temperature'))
            v = row.get('variant') if variant is None else (None if a == 0 else variant)
            need(finite_number(a) and a in (0, .05, .1, .2, .4), 'invalid alpha')
            if a == 0:
                need(v is None and r is None and t is None, 'invalid source grid entry')
            else:
                need((v, r) in pairs and finite_number(t) and .0001 <= t <= 10000,
                     'invalid positive grid entry')
                if (v, r) in temperatures:
                    need(temperatures[v, r] == t, 'inconsistent temperature')
                temperatures[v, r] = t
            key = (v, r, a)
            need(key not in keys, 'duplicate grid entry')
            keys.add(key)
        need(all((v, r, a) in keys for v, r in pairs for a in (.05, .1, .2, .4)),
             'incomplete grid')
        baseline = next(row for row in rows if row['alpha'] == 0)
        minimum = min(row['nll'] for row in rows)
        if baseline['nll'] - minimum <= 1e-12:
            best = baseline
        else:
            best = min((row for row in rows if row['nll'] <= minimum + 1e-12),
                       key=lambda row: (row['alpha'], -(row.get(parameter) or 0)))
            if variant == 'raw' and baseline['nll'] - best['nll'] <= 1e-12:
                best = baseline
        return baseline, best

    merged = selection.get('grid')
    base, best = check_grid(merged, None)
    for v in VARIANTS:
        record = variants[v]
        need(isinstance(record, dict), 'variant selection')
        vbase, vbest = check_grid(record.get('grid'), v)
        parameter = 'lambda_rel' if v == 'raw' else 'rho'
        if v != 'raw':
            for row in record['grid']:
                counterpart = next(x for x in merged if x.get('variant') == (None if row['alpha'] == 0 else v)
                                   and x['rho'] == row['rho'] and x['alpha'] == row['alpha'])
                need(row['temperature'] == counterpart['temperature'] and abs(row['nll'] - counterpart['nll']) <= 1e-10,
                     'variant grid mismatch')
        else:
            need(abs(vbase['nll'] - base['nll']) <= 1e-10, 'raw baseline mismatch')
        need(all(record.get(k) == vbest[k] for k in ('alpha', parameter, 'temperature')),
             'variant winner mismatch')
        need(all(finite_number(record.get(k)) for k in ('baseline_nll', 'selected_nll', 'improvement'))
             and abs(record['baseline_nll'] - vbase['nll']) <= 1e-10
             and abs(record['selected_nll'] - vbest['nll']) <= 1e-10
             and abs(record['improvement'] - (vbase['nll'] - vbest['nll'])) <= 1e-10,
             'variant NLL mismatch')
    winner = selection.get('winner')
    need(isinstance(winner, dict) and set(winner) == {'variant', 'rho', 'temperature', 'alpha', 'nll'}
         and all(winner.get(k) == best.get(k) for k in winner), 'winner mismatch')
    if winner['alpha'] > 0:
        chosen = variants[winner['variant']]
        need(all(winner[k] == chosen[k] for k in ('alpha', 'rho', 'temperature'))
             and winner['nll'] == chosen['selected_nll'],
             'global and variant winner mismatch')
    need(all(finite_number(selection.get(k)) for k in ('baseline_nll', 'selected_nll', 'improvement'))
         and abs(selection['baseline_nll'] - base['nll']) <= 1e-10
         and abs(selection['selected_nll'] - best['nll']) <= 1e-10
         and abs(selection['improvement'] - (base['nll'] - best['nll'])) <= 1e-10, 'selection NLL mismatch')
    need(selection.get('query_labels_read') is False and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False
         and type(selection.get('fit_count')) is int
         and selection['fit_count'] == 573 + sum(variants[v]['alpha'] > 0 for v in ('shrinkage', 'isotropic'))
         and type(selection.get('temperature_fit_count')) is int and selection['temperature_fit_count'] == 3,
         'selection claims mismatch')
    return winner


def verify_selection(ref, root, expected, protocol_sha, worker_sha):
    path = ref.sealed_path(root, 'selection_seal.json')
    bind(path, expected)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == 'select' and seal.get('query_labels_read') is False, 'selection seal identity')
    need(set(seal.get('files', {})) == {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json',
                                         'runtime.json', 'cost.json'}, 'selection members mismatch')
    verify_files(ref, root, 'selection_seal.json', seal, expected)
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict) and set(inputs) == {'core', 'protocol', 'worker', 'cache_worker', 'runtime_worker',
         'old_selection_seal', 'old_selection_files', 'old_selection_inputs', 'source_support',
         'source_support_seal', 'bank', 'bank_manifest'}, 'selection input inventory')
    need(inputs['protocol'] == protocol_sha and inputs['worker'] == worker_sha
         and all(inputs[k] == v for k, v in FIXED_INPUTS.items())
         and inputs['core'] == CORE_SHA,
         'selection input identity')
    need(isinstance(inputs['old_selection_files'], dict) and len(inputs['old_selection_files']) == 6
         and isinstance(inputs['old_selection_inputs'], dict) and inputs['old_selection_inputs'],
         'old producer identity missing')
    need('models.npz' in inputs['old_selection_files'] and
         all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)
             for v in inputs['old_selection_files'].values()), 'old model identity')
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == 20261106
         and identity.get('source_model_state_sha256') == ref.MODEL_SHA
         and identity.get('source_model_loaded') is False and identity.get('source_model_forward_executed') is False
         and identity.get('source_model_update_count') == 0 and identity.get('query_labels_read') is False
         and identity.get('support_point_labels_read') is True, 'selection input identity')
    selection = ref.read_json(ref.sealed_path(root, 'selection.json'))
    validate_selection(selection)
    need(selection.get('old_models_sha256') == inputs['old_selection_files']['models.npz']
         and selection.get('projection_sha256') == 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777',
         'old raw model identity mismatch')
    return seal, selection


def verify_predictions(ref, args, selection_seal, selection):
    root = args.prediction_dir
    seal_path = ref.sealed_path(root, 'prediction_seal.json')
    bind(seal_path, args.prediction_seal_sha256)
    seal = ref.read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == args.stage and tuple(seal.get('branches', ())) == BRANCHES
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('no_full_probability_saved') is True
         and seal.get('selection_seal') == args.selection_seal_sha256, 'prediction seal identity')
    inputs = dict(selection_seal['inputs'], selection_seal=args.selection_seal_sha256,
                  cache_seal=CACHE_SHA[args.stage])
    need(seal.get('inputs') == inputs, 'prediction and selection input mismatch')
    scenes, rows, files = seal.get('scenes'), seal.get('scene_predictions'), seal.get('files')
    nscenes = 12 if args.stage == 'dev12' else 24
    need(isinstance(scenes, list) and len(scenes) == nscenes and len(set(scenes)) == nscenes
         and all(isinstance(s, str) and re.fullmatch(r'scene\d{4}_\d{2}', s) for s in scenes)
         and isinstance(rows, list) and len(rows) == nscenes
         and all(isinstance(row, dict) for row in rows)
         and [row.get('scene') for row in rows] == scenes and isinstance(files, dict), 'scene inventory')
    expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
    for scene in scenes:
        expected_files.update({'predictions_' + scene + '.npz', 'sample_' + scene + '.npz',
                               'checks_' + scene + '.json'})
    need(set(files) == expected_files, 'prediction file inventory')
    verify_files(ref, root, 'prediction_seal.json', seal, args.prediction_seal_sha256)
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == 20261106
         and identity.get('source_model_state_sha256') == ref.MODEL_SHA
         and identity.get('source_model_loaded') is False and identity.get('source_model_forward_executed') is False
         and identity.get('source_model_update_count') == 0 and identity.get('query_labels_read') is False
         and identity.get('support_point_labels_read') is False, 'prediction input identity')
    summary_path = ref.sealed_path(root, 'summary.json')
    summary_sha = sha(summary_path)
    summary = ref.read_json(summary_path)
    bind(summary_path, summary_sha)
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == args.stage
         and summary.get('scene_count') == nscenes and summary.get('query_labels_read') is False
         and summary.get('source_model_forward_executed') is False
         and summary.get('automatic_next_stage') is False
         and summary.get('prediction_seal_sha256') == args.prediction_seal_sha256
         and summary.get('selection_seal_sha256') == args.selection_seal_sha256, 'prediction summary')
    predictions, diagnostics = [], {}
    for scene, row in zip(scenes, rows):
        n = row.get('points')
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        need(type(n) is int and n > 0 and row.get('paths') == paths
             and isinstance(row.get('sha256'), dict) and set(row['sha256']) == set(paths)
             and all(row['sha256'][key] == files[name] for key, name in paths.items()), 'scene member identity')
        with np.load(ref.sealed_path(root, paths['prediction']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'},
                 'prediction fields')
            name, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n))
                 and pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < 57)
                 and branches.dtype.kind == 'U' and branches.shape == (6,) and tuple(branches) == BRANCHES,
                 'prediction array identity')
            ids, pred = ids.copy(), pred.copy()
        with np.load(ref.sealed_path(root, paths['sample']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'prob', 'branches'},
                 'sample fields')
            name, sample_ids, prob, branches = (data[key] for key in ('scene', 'point_id', 'prob', 'branches'))
            m = min(16, n)
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and sample_ids.dtype == np.int64 and np.array_equal(sample_ids, ids[:m])
                 and branches.dtype.kind == 'U' and branches.shape == (6,) and tuple(branches) == BRANCHES
                 and prob.dtype == np.float32 and prob.shape == (6, m, 57)
                 and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
                 and np.allclose(prob.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-5)
                 and np.array_equal(prob.argmax(axis=2), pred[:, :m])
                 and prob[0].tobytes() == prob[1].tobytes(), 'sample identity or source zero mismatch')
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
             and len(invalid) == row.get('invalid_feature_count'), 'invalid feature identity')
        if invalid:
            need(np.array_equal(pred[:, invalid], np.broadcast_to(pred[0, invalid], (6, len(invalid)))),
                 'invalid feature label fallback')
            first = [i for i in invalid if i < m]
            need(all(prob[i, first].tobytes() == prob[0, first].tobytes() for i in range(1, 6)),
                 'invalid feature probability fallback')
        hashes = checks.get('probability_sha256')
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) for v in hashes.values())
             and hashes['source'] == hashes['zero_update']
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32',
                 byte_order='little', order='C', shape=[n, 57]), 'probability digest identity')
        by_variant = checks.get('invalid_rows_by_variant')
        need(isinstance(by_variant, dict) and set(by_variant) == set(VARIANTS), 'variant invalid inventory')
        for variant, branch in VARIANT_BRANCH.items():
            rows = by_variant[variant]
            need(isinstance(rows, list) and all(type(i) is int and 0 <= i < n for i in rows)
                 and len(set(rows)) == len(rows) and set(invalid).issubset(rows)
                 and (variant != 'raw' or set(rows) == set(invalid)), 'variant invalid rows')
            idx = BRANCHES.index(branch)
            first = [i for i in rows if i < m]
            need(np.array_equal(pred[idx, rows], pred[0, rows])
                 and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'variant invalid fallback')
        scores = checks.get('cpu_gpu_score_max_abs')
        need(isinstance(scores, dict) and set(scores) == set(VARIANTS), 'score comparison inventory')
        for variant in VARIANTS:
            value = scores[variant]
            need((value is None and (selection['variants'][variant]['alpha'] == 0
                                     or set(range(m)).issubset(by_variant[variant])))
                 or (finite_number(value) and 0 <= value <= 1e-8), 'CPU GPU score mismatch')
        selected = 'source' if selection['winner']['alpha'] == 0 else VARIANT_BRANCH[selection['winner']['variant']]
        selected_index = BRANCHES.index(selected)
        need(checks.get('selected_branch') == selected and checks.get('selected_exact') is True
             and hashes['support_selected'] == hashes[selected]
             and np.array_equal(pred[5], pred[selected_index])
             and prob[5].tobytes() == prob[selected_index].tobytes(), 'selected branch mismatch')
        for variant, branch in VARIANT_BRANCH.items():
            if selection['variants'][variant]['alpha'] == 0:
                idx = BRANCHES.index(branch)
                need(hashes[branch] == hashes['source'] and np.array_equal(pred[idx], pred[0])
                     and prob[idx].tobytes() == prob[0].tobytes(), 'zero alpha branch mismatch')
        diagnostics[scene] = checks
        predictions.append((ids, pred))
    return seal, predictions, summary_sha, diagnostics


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
    need(args.protocol_sha256 == PROTOCOL_SHA, 'protocol identity mismatch')
    for path, digest in ((args.protocol, PROTOCOL_SHA), (args.prediction_worker, args.prediction_worker_sha256),
                         (args.reference_evaluator, REFERENCE_SHA), (__file__, args.worker_sha256)):
        bind(path, digest)
    selection_seal, selection = verify_selection(ref, args.selection_dir, args.selection_seal_sha256,
                                                  args.protocol_sha256, args.prediction_worker_sha256)
    prediction_seal, predictions, summary_sha, diagnostics = verify_predictions(ref, args, selection_seal, selection)
    scenes = prediction_seal['scenes']
    def recheck():
        verify_files(ref, args.selection_dir, 'selection_seal.json', selection_seal, args.selection_seal_sha256)
        verify_files(ref, args.prediction_dir, 'prediction_seal.json', prediction_seal, args.prediction_seal_sha256)
        bind(ref.sealed_path(args.prediction_dir, 'summary.json'), summary_sha)
        for path, digest in ((args.protocol, PROTOCOL_SHA), (args.prediction_worker, args.prediction_worker_sha256),
                             (args.reference_evaluator, REFERENCE_SHA), (__file__, args.worker_sha256)):
            bind(path, digest)
    recheck()
    def mark():
        labels_read[0] = True
    result, scene_cm, total_cm = evaluate(ref, scenes, predictions, args.stage, mark)
    recheck()
    for identity in result['target_identity'].values():
        bind(identity['path'], identity['sha256_after'])
    identity = dict(schema_version=1, stage='shrinkage_discriminant_' + args.stage,
                    prediction_seal_sha256=args.prediction_seal_sha256,
                    selection_seal_sha256=args.selection_seal_sha256,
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
    cost = dict(schema_version=1, stage=identity['stage'], elapsed_seconds=time.monotonic() - START,
                inner_budget_seconds=INNER, outer_budget_seconds=OUTER, cpu_threads=4, device='cpu',
                fit_count=0, temperature_fit_count=0, model_forward_count=0,
                query_labels_read=labels_read[0], selection_cost=result['selection_cost'],
                prediction_cost=result['prediction_cost'])
    write_json(out / 'cost.json', cost)
    report = dict(schema_version=1, stage=identity['stage'], status='completed',
                  primary_metric='cumulative_confusion_hm', aggregate=result['aggregate'],
                  target_coverage=result['target_coverage'], historical_validation_exposure=True, blind=False)
    write_json(out / 'results_summary.json', report)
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
    timer = threading.Timer(max(0.001, INNER - (time.monotonic() - START)), expire)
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
        write_json(failure_cost, dict(schema_version=1, stage='shrinkage_discriminant_' + args.stage,
                   status=status, elapsed_seconds=elapsed, inner_budget_seconds=INNER, outer_budget_seconds=OUTER,
                   cpu_threads=4, device='cpu', fit_count=0, temperature_fit_count=0, model_forward_count=0,
                   query_labels_read=labels_read[0]))
    summary = dict(schema_version=1, status=status, stage='shrinkage_discriminant_' + args.stage,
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
