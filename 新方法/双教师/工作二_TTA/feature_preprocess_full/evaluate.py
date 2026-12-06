#!/usr/bin/env python3
"""CPU evaluation of two fully sealed fixed feature-preprocessing runs."""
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

BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
VARIANTS = ('raw', 'l2', 'cl2')
VARIANT_BRANCH = dict(raw='original_linear', l2='l2_linear', cl2='cl2_linear')
SEEDS = (20261106, 20261107)
SCENE_COUNT = 312
CLASSES = 57
DATA_ROOT = '/datasets/public/ScanNet200'
STAGE = 'feature_preprocess_full_inference_rng2'
INNER, OUTER = 600, 630
PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
PROTOCOL_SHA = '39f19d777e1dd8da2797193c56196e26e1683cacf1216510e87f41d110330be2'
SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
FULL_REFERENCE_SHA = 'dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9'
CACHE_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
RUNTIME_SHA = '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'
ADAPTER_SHA = '38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea'
CORE_SHA = '19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39'
DEV_PROTOCOL_SHA = '16ffc5d7c8ee25fc07fc333ddbdd413d51c40d2f6880026f8e65f715f0306521'
SELECTION_JSON_SHA = '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
MODELS_SHA = 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
CHOSEN = {'raw': (.01, .06221638386260307, .4), 'l2': (.01, .06341495690692206, .4),
          'cl2': (.01, .06721418799008673, .4)}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, digest):
    need(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest), 'invalid SHA-256')
    need(sha(path) == digest, 'SHA mismatch: ' + str(path))


def load_reference(path):
    bind(path, REFERENCE_SHA)
    source = Path(path).read_bytes()
    need(hashlib.sha256(source).hexdigest() == REFERENCE_SHA, 'reference changed during read')
    spec = importlib.util.spec_from_file_location('_pure_reference', str(path))
    need(spec is not None and spec.loader is not None, 'invalid reference module')
    ref = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), ref.__dict__)
    need(ref.CLASSES == 57 and ref.BASE == 12 and ref.MODEL_SHA == MODEL_SHA
         and len(ref.CLASS_NAMES) == len(ref.RAW_CLASS_IDS) == 57, 'reference identity')
    return ref


def verify_files(ref, root, name, seal, digest):
    bind(ref.sealed_path(root, name), digest)
    need(isinstance(seal.get('files'), dict), 'invalid file inventory')
    for member, value in seal['files'].items():
        bind(ref.sealed_path(root, member), value)
    bind(ref.sealed_path(root, name), digest)


# validate_selection copied from feature_preprocess/evaluate.py SHA-256
# 78d75da1cff0cef121a50517016ee754017ab26462c2d6de5e52a4347cd971c4.
def finite_number(value):
    return type(value) in (int, float) and np.isfinite(value)


def validate_selection(selection):
    variants = selection.get('variants')
    need(isinstance(variants, dict) and set(variants) == set(VARIANTS), 'selection variants')
    def check_grid(rows, variant):
        need(isinstance(rows, list) and len(rows) == (37 if variant is None else 13), 'selection grid size')
        keys = set()
        for row in rows:
            need(isinstance(row, dict) and finite_number(row.get('nll')), 'invalid grid NLL')
            a, r, t = (row.get(k) for k in ('alpha', 'lambda_rel', 'temperature'))
            v = row.get('variant') if variant is None else (None if a == 0 else variant)
            need(finite_number(a) and a in (0, .05, .1, .2, .4), 'invalid alpha')
            if a == 0:
                need(v is None and r is None and t is None, 'invalid source grid entry')
            else:
                need(v in VARIANTS and r in (.01, .1, 1.) and finite_number(t) and 0.0001 <= t <= 10000,
                     'invalid positive grid entry')
            key = (v, r, a)
            need(key not in keys, 'duplicate grid entry')
            keys.add(key)
        allowed = VARIANTS if variant is None else (variant,)
        need(all((v, r, a) in keys for v in allowed for r in (.01, .1, 1.) for a in (.05, .1, .2, .4)),
             'incomplete grid')
        baseline = next(row for row in rows if row['alpha'] == 0)
        minimum = min(row['nll'] for row in rows)
        if baseline['nll'] - minimum <= 1e-12:
            best = baseline
        else:
            best = min((row for row in rows if row['nll'] <= minimum + 1e-12),
                       key=lambda row: (row['alpha'], -(row['lambda_rel'] or 0),
                                        VARIANTS.index(row['variant']) if variant is None and row['alpha'] else 0))
        return baseline, best
    merged = selection.get('grid')
    base, best = check_grid(merged, None)
    for v in VARIANTS:
        record = variants[v]
        need(isinstance(record, dict), 'variant selection')
        vbase, vbest = check_grid(record.get('grid'), v)
        for row in record['grid']:
            counterpart = next(x for x in merged if x.get('variant') == (None if row['alpha'] == 0 else v)
                               and x['lambda_rel'] == row['lambda_rel'] and x['alpha'] == row['alpha'])
            need(row['temperature'] == counterpart['temperature'] and abs(row['nll'] - counterpart['nll']) <= 1e-10,
                 'variant grid mismatch')
        need(all(record.get(k) == vbest[k] for k in ('alpha', 'lambda_rel', 'temperature')),
             'variant winner mismatch')
        need(all(finite_number(record.get(k)) for k in ('baseline_nll', 'selected_nll', 'improvement'))
             and abs(record['baseline_nll'] - vbase['nll']) <= 1e-10
             and abs(record['selected_nll'] - vbest['nll']) <= 1e-10
             and abs(record['improvement'] - (vbase['nll'] - vbest['nll'])) <= 1e-10,
             'variant NLL mismatch')
    winner = selection.get('winner')
    need(isinstance(winner, dict) and set(winner) == {'variant', 'lambda_rel', 'temperature', 'alpha', 'nll'}
         and all(winner.get(k) == best.get(k) for k in winner), 'winner mismatch')
    if winner['alpha'] > 0:
        chosen = variants[winner['variant']]
        need(all(winner[k] == chosen[k] for k in ('alpha', 'lambda_rel', 'temperature')),
             'global and variant winner mismatch')
    need(all(finite_number(selection.get(k)) for k in ('baseline_nll', 'selected_nll', 'improvement'))
         and abs(selection['baseline_nll'] - base['nll']) <= 1e-10
         and abs(selection['selected_nll'] - best['nll']) <= 1e-10
         and abs(selection['improvement'] - (base['nll'] - best['nll'])) <= 1e-10, 'selection NLL mismatch')
    need(selection.get('query_labels_read') is False and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False
         and type(selection.get('fit_count')) is int
         and selection['fit_count'] == 1146 + sum(variants[v]['alpha'] > 0 for v in ('l2', 'cl2'))
         and type(selection.get('temperature_fit_count')) is int and selection['temperature_fit_count'] == 6,
         'selection claims mismatch')
    return winner


def validate_plan(ref, path):
    bind(path, PLAN_SHA)
    plan = ref.read_json(path)
    rows = plan.get('scenes')
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'full_validation_fixed'
         and plan.get('split') == 'val' and plan.get('source_seeds') == list(SEEDS)
         and plan.get('num_classes') == 57 and plan.get('num_base') == 12
         and plan.get('official_scene_count') == SCENE_COUNT
         and plan.get('official_index_sha256') == 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
         and plan.get('model_state_sha256') == MODEL_SHA and plan.get('checkpoint_sha256') == ref.CHECKPOINT_SHA
         and plan.get('config_sha256') == ref.CONFIG_SHA and plan.get('extractor_sha256') == ref.EXTRACTOR_SHA
         and plan.get('registration_sha256') == ref.REGISTRATION_SHA
         and plan.get('model_training_seed_count') == 1 and plan.get('inference_rng_seed_count') == 2
         and plan.get('support_registration_count') == 1 and plan.get('historical_validation_exposure') is True
         and plan.get('blind_test') is False and plan.get('labels_read') is False
         and plan.get('selection_used_labels') is False and plan.get('selection_used_predictions') is False
         and Path(plan.get('data_root', '')).resolve() == Path(DATA_ROOT).resolve(), 'plan identity')
    need(isinstance(rows, list) and len(rows) == SCENE_COUNT and all(isinstance(r, dict) for r in rows), 'plan scenes')
    names = [r.get('scene') for r in rows]
    need(all(isinstance(s, str) and re.fullmatch(r'scene\d{4}_\d{2}', s) for s in names)
         and names == sorted(set(names)), 'plan scene order')
    for row, name in zip(rows, names):
        need(row.get('physical_room') == name[:9] and type(row.get('points')) is int and row['points'] > 0
             and isinstance(row.get('geometry'), dict) and all(
                 isinstance(row['geometry'].get(k), dict) and re.fullmatch(r'[0-9a-f]{64}',
                 row['geometry'][k].get('sha256', '')) for k in ('coord', 'color', 'normal')), 'plan scene geometry')
    need(plan.get('support_physical_room_overlap') == [] and plan.get('historically_locked_rooms_in_full') == [],
         'plan room disclosure')
    bind(path, PLAN_SHA)
    return plan


def verify_selection(ref, root):
    path = ref.sealed_path(root, 'selection_seal.json')
    bind(path, SELECTION_SHA)
    seal = ref.read_json(path)
    files = seal.get('files', {})
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and set(files) == {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json',
                            'runtime.json', 'cost.json'}
         and files['selection.json'] == SELECTION_JSON_SHA and files['models.npz'] == MODELS_SHA,
         'selection seal identity')
    verify_files(ref, root, 'selection_seal.json', seal, SELECTION_SHA)
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict) and set(inputs) == {'core', 'protocol', 'worker', 'cache_worker', 'runtime_worker',
         'old_selection_seal', 'old_selection_files', 'old_selection_inputs', 'source_support',
         'source_support_seal', 'bank', 'bank_manifest'} and inputs['core'] == CORE_SHA
         and inputs['protocol'] == DEV_PROTOCOL_SHA and inputs['worker'] == ADAPTER_SHA
         and inputs['cache_worker'] == CACHE_SHA and inputs['runtime_worker'] == RUNTIME_SHA,
         'selection producer identity')
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == SEEDS[0]
         and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('source_model_loaded') is False and identity.get('source_model_forward_executed') is False
         and identity.get('source_model_update_count') == 0 and identity.get('query_labels_read') is False
         and identity.get('support_point_labels_read') is True, 'selection identity')
    selection = ref.read_json(ref.sealed_path(root, 'selection.json'))
    winner = validate_selection(selection)
    need(winner['variant'] == 'cl2' and all(
        tuple(selection['variants'][v][k] for k in ('lambda_rel', 'temperature', 'alpha')) == CHOSEN[v]
        for v in VARIANTS), 'fixed selection parameters')
    return seal, selection


def prediction_inputs(ref, worker_sha, selection):
    return dict(plan=PLAN_SHA, protocol=PROTOCOL_SHA, worker=worker_sha, extractor=ref.EXTRACTOR_SHA,
                config=ref.CONFIG_SHA, checkpoint=ref.CHECKPOINT_SHA, full_reference=FULL_REFERENCE_SHA,
                cache_worker=CACHE_SHA, runtime_worker=RUNTIME_SHA, adapter_worker=ADAPTER_SHA, core=CORE_SHA,
                selection_seal=SELECTION_SHA, selection_files=selection['files'], selection_inputs=selection['inputs'])


def verify_prediction_seal(ref, root, digest, plan, inputs, seed):
    path = ref.sealed_path(root, 'prediction_seal.json')
    bind(path, digest)
    seal = ref.read_json(path)
    names = [row['scene'] for row in plan['scenes']]
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == seed and seal.get('branches') == list(BRANCHES) and seal.get('scenes') == names
         and seal.get('inputs') == inputs and seal.get('selection_seal') == SELECTION_SHA
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True
         and isinstance(rows, list) and len(rows) == SCENE_COUNT and all(isinstance(r, dict) for r in rows)
         and [r.get('scene') for r in rows] == names and isinstance(files, dict), 'prediction seal identity')
    expected = {'runtime.json', 'input_identity.json', 'cost.json'}
    for row, planned in zip(rows, plan['scenes']):
        scene = planned['scene']
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        expected.update(paths.values())
        need(row.get('points') == planned['points'] and type(row.get('points')) is int
             and row.get('paths') == paths and isinstance(row.get('sha256'), dict)
             and set(row['sha256']) == set(paths) and all(row['sha256'][k] == files.get(v) for k, v in paths.items()),
             'prediction member identity: ' + scene)
    need(set(files) == expected and len(files) == 3 * SCENE_COUNT + 3, 'prediction member inventory')
    verify_files(ref, root, 'prediction_seal.json', seal, digest)
    return seal


def load_predictions(ref, root, seal, plan, inputs, seed, selection):
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    cost = ref.read_json(ref.sealed_path(root, 'cost.json'))
    runtime = ref.read_json(ref.sealed_path(root, 'runtime.json'))
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == seed
         and identity.get('source_model_state_sha256') == MODEL_SHA and identity.get('source_model_saw_support') is True
         and identity.get('support_point_labels_read') is False and identity.get('support_registration_metadata_read') is True
         and identity.get('query_labels_read') is False and identity.get('shared_source_extraction_for_all_branches') is True
         and identity.get('historical_validation_exposure') is True and identity.get('blind_test') is False
         and identity.get('training_test_rng_bitwise_reproduced') is False and identity.get('physical_gpu') == 1,
         'prediction input identity')
    need(runtime.get('source_model_forward_executed') is True and cost.get('source_model_forward_executed') is True
         and cost.get('query_labels_read') is False
         and cost.get('source_model_update_count') == 0 and cost.get('fit_count') == 0
         and cost.get('temperature_fit_count') == 0, 'prediction cost identity')
    costs = cost.get('scenes')
    need(isinstance(costs, list) and len(costs) == len(plan['scenes'])
         and [x.get('scene') for x in costs] == [x['scene'] for x in plan['scenes']]
         and type(cost.get('source_forward_fragment_calls')) is int
         and cost.get('source_forward_attempted') == cost['source_forward_fragment_calls']
         and all(type(x.get('source_forward_fragment_calls')) is int and x['source_forward_fragment_calls'] > 0
                 and x.get('source_model_state_before') == x.get('source_model_state_after') == MODEL_SHA
                 and x.get('extractor_timings', {}).get('fragments') == x['source_forward_fragment_calls'] for x in costs)
         and sum(x['source_forward_fragment_calls'] for x in costs) == cost['source_forward_fragment_calls'],
         'source forward fragment evidence')
    predictions, diagnostics = [], {}
    for row, planned in zip(seal['scene_predictions'], plan['scenes']):
        scene, n, paths = row['scene'], row['points'], row['paths']
        with np.load(ref.sealed_path(root, paths['prediction']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and len(data.files) == 4, 'prediction fields')
            name, ids, pred, branches = (data[k] for k in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64))
                 and branches.dtype.kind == 'U' and branches.shape == (6,) and tuple(branches) == BRANCHES
                 and pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < CLASSES)
                 and np.array_equal(pred[0], pred[1]), 'prediction axis: ' + scene)
            ids, pred = ids.copy(), pred.copy()
        with np.load(ref.sealed_path(root, paths['sample']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'prob', 'branches'} and len(data.files) == 4, 'sample fields')
            name, sample_ids, prob, branches = (data[k] for k in ('scene', 'point_id', 'prob', 'branches'))
            m = min(16, n)
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and sample_ids.dtype == np.int64 and sample_ids.shape == (m,) and np.array_equal(sample_ids, ids[:m])
                 and branches.dtype.kind == 'U' and branches.shape == (6,) and tuple(branches) == BRANCHES
                 and prob.dtype == np.float32 and prob.shape == (6, m, CLASSES) and np.isfinite(prob).all()
                 and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-5)
                 and np.array_equal(prob.argmax(axis=2), pred[:, :m]) and prob[0].tobytes() == prob[1].tobytes(),
                 'sample identity: ' + scene)
            prob = prob.copy()
        checks = ref.read_json(ref.sealed_path(root, paths['checks']))
        adapter, extraction = checks.get('adapter_checks', {}), checks.get('source_extraction', {})
        expected_seed = int(hashlib.sha256(json.dumps([seed, 'val', scene], ensure_ascii=False,
                            sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()[:8], 16)
        need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is True
             and checks.get('full_probability_saved') is False and adapter.get('query_labels_read') is False
             and adapter.get('source_model_forward_executed') is False and adapter.get('source_model_update_count') == 0
             and adapter.get('model_parameters_unchanged') is True and adapter.get('source_zero_exact') is True
             and adapter.get('source_zero_argmax_equal') is True and adapter.get('point_id_is_raw_row') is True
             and extraction.get('query_gt_loaded') is False and extraction.get('same_forward') is True
             and extraction.get('point_id_is_raw_row') is True and extraction.get('raw_points') == n
             and extraction.get('amp') is False and extraction.get('scene_seed') == expected_seed
             and type(extraction.get('min_point_visits')) is int and extraction['min_point_visits'] >= 1
             and type(extraction.get('max_point_visits')) is int
             and extraction['max_point_visits'] >= extraction['min_point_visits']
             and extraction.get('original_mapping') in ('identity', 'inverse')
             and checks.get('geometry_sha256') == {k: planned['geometry'][k]['sha256'] for k in ('coord', 'color', 'normal')},
             'source/adapter checks: ' + scene)
        invalid = adapter.get('invalid_feature_rows'); by_variant = adapter.get('invalid_rows_by_variant')
        need(isinstance(invalid, list) and all(type(i) is int and 0 <= i < n for i in invalid)
             and invalid == sorted(set(invalid)) and adapter.get('invalid_feature_count') == row.get('invalid_feature_count') == len(invalid)
             and isinstance(by_variant, dict) and set(by_variant) == set(VARIANTS), 'invalid feature inventory')
        hashes = checks.get('probability_sha256')
        need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) for v in hashes.values())
             and hashes['source'] == hashes['zero_update']
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32',
                 byte_order='little', order='C', shape=[n, CLASSES]), 'probability hash identity')
        scores = adapter.get('cpu_gpu_score_max_abs')
        need(isinstance(scores, dict) and set(scores) == set(VARIANTS), 'score comparison inventory')
        for variant, branch in VARIANT_BRANCH.items():
            rows = by_variant[variant]
            need(isinstance(rows, list) and all(type(i) is int and 0 <= i < n for i in rows)
                 and len(set(rows)) == len(rows) and set(invalid).issubset(rows)
                 and (variant != 'raw' or set(rows) == set(invalid)), 'variant invalid rows')
            idx, first = BRANCHES.index(branch), [i for i in rows if i < m]
            need(np.array_equal(pred[idx, rows], pred[0, rows])
                 and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'variant invalid fallback')
            value = scores[variant]
            need((value is None and (selection['variants'][variant]['alpha'] == 0
                                     or set(range(m)).issubset(rows)))
                 or (finite_number(value) and 0 <= value <= 1e-8), 'CPU GPU score mismatch')
            if selection['variants'][variant]['alpha'] == 0:
                need(hashes[branch] == hashes['source'] and np.array_equal(pred[idx], pred[0])
                     and prob[idx].tobytes() == prob[0].tobytes(), 'zero alpha branch')
        selected = 'source' if selection['winner']['alpha'] == 0 else VARIANT_BRANCH[selection['winner']['variant']]
        idx = BRANCHES.index(selected)
        need(adapter.get('selected_branch') == selected and adapter.get('selected_exact') is True
             and hashes['support_selected'] == hashes[selected] and np.array_equal(pred[5], pred[idx])
             and prob[5].tobytes() == prob[idx].tobytes(), 'selected branch mismatch')
        predictions.append((ids, pred)); diagnostics[scene] = checks
    return predictions, diagnostics, cost


def comparison(ref, metrics, reference, transition, index):
    return dict(reference_branch=BRANCHES[index], delta_pp={
        k: None if metrics[k] is None or reference[k] is None else metrics[k] - reference[k]
        for k in ref.METRICS}, transition=transition)


def evaluate(ref, plan, predictions, mark_target):
    rows = plan['scenes']
    need(len(rows) == SCENE_COUNT and len(predictions) == 2 and all(len(p) == SCENE_COUNT for p in predictions),
         'two full prediction inventories required')
    for si, row in enumerate(rows):
        n = row['points']
        for run in predictions:
            ids, pred = run[si]
            need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64))
                 and pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < CLASSES), 'evaluation axis')
    scene_cm = np.zeros((2, SCENE_COUNT, 6, CLASSES, CLASSES), dtype=np.int64)
    records, identities = [{}, {}], {}
    totals = [[{'vs_source': None, 'vs_original_linear': None} for _ in BRANCHES] for _ in SEEDS]
    for si, row in enumerate(rows):
        scene, n = row['scene'], row['points']
        ids = predictions[0][si][0]
        need(np.array_equal(ids, predictions[1][si][0]), 'inference point axes differ')
        mark_target()
        target, identities[scene] = ref.read_target(plan['data_root'], scene, ids)
        need(target.shape == ids.shape and target.dtype.kind in 'iu' and np.all((target >= -1) & (target < CLASSES)),
             'invalid mapped target')
        for ri, run in enumerate(predictions):
            pred = run[si][1]
            cms = [ref.confusion(pred[i], target) for i in range(6)]
            scene_cm[ri, si] = cms
            metrics = [ref.summarize(cm) for cm in cms]
            arms = {}
            for i, branch in enumerate(BRANCHES):
                changes = {}
                for key, j in (('vs_source', 0), ('vs_original_linear', 2)):
                    trans = ref.transition(pred[i], pred[j], target)
                    changes[key] = comparison(ref, metrics[i], metrics[j], trans, j)
                    if totals[ri][i][key] is None:
                        totals[ri][i][key] = trans.copy()
                    else:
                        for field, value in trans.items():
                            totals[ri][i][key][field] += value
                arms[branch] = dict(metrics=metrics[i], comparisons=changes)
            records[ri][scene] = dict(n_points=n, target_coverage=ref.coverage(cms[0], n), branches=arms)
    total = scene_cm.sum(axis=1)
    runs = {}
    for ri, seed in enumerate(SEEDS):
        need(total[ri, 0].sum() > 0 and all(int(c.sum()) == int(total[ri, 0].sum()) for c in total[ri]),
             'empty or inconsistent evaluation')
        metrics = [ref.summarize(cm) for cm in total[ri]]
        aggregate = {branch: dict(metrics=metrics[i], comparisons={
            key: comparison(ref, metrics[i], metrics[j], totals[ri][i][key], j)
            for key, j in (('vs_source', 0), ('vs_original_linear', 2))},
            delta_pp_vs_original_linear={k: None if metrics[i][k] is None or metrics[2][k] is None
                                         else metrics[i][k] - metrics[2][k] for k in ref.METRICS})
            for i, branch in enumerate(BRANCHES)}
        leave = {}
        for si, row in enumerate(rows):
            lm = [ref.summarize(total[ri, i] - scene_cm[ri, si, i]) for i in range(6)]
            leave[row['scene']] = {branch: dict(metrics=lm[i], delta_pp_vs_source={
                k: None if lm[i][k] is None or lm[0][k] is None else lm[i][k] - lm[0][k]
                for k in ref.METRICS}) for i, branch in enumerate(BRANCHES)}
        runs[str(seed)] = dict(aggregate=aggregate, per_scene=records[ri], leave_one_scan=leave,
                               target_coverage=ref.coverage(total[ri, 0], sum(r['points'] for r in rows)))
    means = {b: {k: (sum(runs[str(seed)]['aggregate'][b]['metrics'][k] for seed in SEEDS) / 2
                         if all(runs[str(seed)]['aggregate'][b]['metrics'][k] is not None for seed in SEEDS)
                         else None) for k in ref.METRICS} for b in BRANCHES}
    def delta(index):
        return {b: {k: None if means[b][k] is None or means[BRANCHES[index]][k] is None
                    else means[b][k] - means[BRANCHES[index]][k] for k in ref.METRICS} for b in BRANCHES}
    result = dict(schema_version=1, status='completed', stage=STAGE, scenes=[r['scene'] for r in rows],
                  branches=list(BRANCHES), by_seed=runs, mean_metrics=means, mean_delta_pp_vs_source=delta(0),
                  mean_delta_pp_vs_raw=delta(2), target_identity=identities, class_names=list(ref.CLASS_NAMES),
                  raw_class_ids=list(ref.RAW_CLASS_IDS), zero_union_policy='zero_iou_in_all_class_macro',
                  primary_metric='cumulative_confusion_hm', base_hard_veto=False, source_train='regis1',
                  training_model_count=1, support_registration_count=1, inference_rng_seeds=list(SEEDS),
                  labels_only='eval', query_labels_read=True, predictions_fully_sealed_before_target_read=True,
                  historical_validation_exposure=True, blind=False, formal_eligible=False, auto_select_branch=False,
                  fit_count=0, temperature_fit_count=0, model_forward_count=0, device='cpu',
                  full_probability_saved=False, full_probability_independently_verifiable=False)
    return result, scene_cm, total


def overlap(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('first-dir', 'first-seal-sha256', 'second-dir', 'second-seal-sha256', 'selection-dir', 'plan',
                'protocol', 'prediction-worker', 'prediction-worker-sha256', 'reference-evaluator', 'worker-sha256',
                'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def run(args, out, ref, labels_read):
    immutable = ((args.plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                 (args.prediction_worker, args.prediction_worker_sha256),
                 (args.reference_evaluator, REFERENCE_SHA), (__file__, args.worker_sha256))
    for path, digest in immutable:
        bind(path, digest)
    plan = validate_plan(ref, args.plan)
    selection_seal, selection = verify_selection(ref, args.selection_dir)
    inputs = prediction_inputs(ref, args.prediction_worker_sha256, selection_seal)
    dirs = (args.first_dir, args.second_dir)
    digests = (args.first_seal_sha256, args.second_seal_sha256)
    # No prediction arrays are opened until both complete inventories have been hashed.
    seals = [verify_prediction_seal(ref, root, digest, plan, inputs, seed)
             for root, digest, seed in zip(dirs, digests, SEEDS)]
    loaded = [load_predictions(ref, root, seal, plan, inputs, seed, selection)
              for root, seal, seed in zip(dirs, seals, SEEDS)]
    def recheck():
        verify_files(ref, args.selection_dir, 'selection_seal.json', selection_seal, SELECTION_SHA)
        for root, seal, digest in zip(dirs, seals, digests):
            verify_files(ref, root, 'prediction_seal.json', seal, digest)
        for path, digest in immutable:
            bind(path, digest)
    recheck()
    def mark():
        labels_read[0] = True
    result, scene_cm, total = evaluate(ref, plan, [x[0] for x in loaded], mark)
    recheck()
    for target in result['target_identity'].values():
        bind(target['path'], target['sha256_after'])
    identity = dict(schema_version=1, stage=STAGE, protocol_sha256=PROTOCOL_SHA, plan_sha256=PLAN_SHA,
                    selection_seal_sha256=SELECTION_SHA, first_prediction_seal_sha256=digests[0],
                    second_prediction_seal_sha256=digests[1], prediction_worker_sha256=args.prediction_worker_sha256,
                    evaluator_sha256=args.worker_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                    prediction_inputs=inputs)
    result.update(selection=selection, prediction_diagnostics={str(seed): x[1] for seed, x in zip(SEEDS, loaded)})
    ref.write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total, seeds=np.asarray(SEEDS, dtype=np.int64),
                 scenes=np.asarray(result['scenes']), branches=np.asarray(BRANCHES))
        stream.flush(); os.fsync(stream.fileno())
    ref.write_json(out / 'input_identity.json', identity)
    ref.write_json(out / 'cost.json', dict(schema_version=1, stage=STAGE, elapsed_seconds=time.monotonic() - START,
                   inner_budget_seconds=INNER, outer_budget_seconds=OUTER, cpu_threads=4, device='cpu',
                   fit_count=0, temperature_fit_count=0, model_forward_count=0, query_labels_read=labels_read[0],
                   prediction_cost={str(seed): x[2] for seed, x in zip(SEEDS, loaded)}))
    ref.write_json(out / 'results_summary.json', dict(schema_version=1, stage=STAGE, status='completed',
                   by_seed={k: dict(aggregate=v['aggregate'], target_coverage=v['target_coverage'])
                            for k, v in result['by_seed'].items()}, mean_metrics=result['mean_metrics'],
                   mean_delta_pp_vs_source=result['mean_delta_pp_vs_source'], mean_delta_pp_vs_raw=result['mean_delta_pp_vs_raw'],
                   historical_validation_exposure=True, base_hard_veto=False))
    recheck()
    need(time.monotonic() - START < INNER, 'evaluation inner budget exceeded')
    names = ('evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json')
    ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage=STAGE,
                   first_prediction_seal_sha256=digests[0], second_prediction_seal_sha256=digests[1],
                   selection_seal_sha256=SELECTION_SHA, files={name: sha(out / name) for name in names}))


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required')
    need(not overlap(args.first_dir, args.second_dir), 'prediction directories overlap')
    for path in (args.first_dir, args.second_dir, args.selection_dir, args.plan, args.protocol,
                 args.prediction_worker, args.reference_evaluator, __file__, DATA_ROOT):
        need(not overlap(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error, expired = [False], None, threading.Event()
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
    status = 'completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed'
    summary = dict(schema_version=1, stage=STAGE, status=status, completed=error is None,
                   engineering_passed=error is None, evaluation_performed=error is None,
                   query_labels_read=labels_read[0], elapsed_seconds=time.monotonic() - START, automatic_next_stage=False)
    if error is None:
        summary['evaluation_seal_sha256'] = sha(out / 'evaluation_seal.json')
    else:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    with (out / 'summary.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())


