#!/usr/bin/env python3
"""Evaluate two sealed inference RNG runs over the full fixed validation plan on CPU."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time
import os
import traceback

sys.dont_write_bytecode = True
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'
import numpy as np

REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
CLASSES = 57
BASE = 12
SCENE_COUNT = 312
SEEDS = (20261106, 20261107)
EXPECTED_WORKER_SHA = 'dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9'
PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
OFFICIAL_INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
CONFIRMATION_WORKER_SHA = 'b1e446626554b47a0d205abd088b0e2a5376aa5d847b613399308b40bc53319a'
LOCKED_ROOMS = ('scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533')
SELECTION_PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
DATA_ROOT = '/datasets/public/ScanNet200'
PROTOCOL_SHA = 'd732faffad11ebbdd11bb7fdd2732685446d6e93b49e19caea9f28d87cdd16f3'
CALIBRATION_SELECTION_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
CALIBRATION_MODELS_SHA = '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077'
SCORE_SELECTION_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
PROJECTION_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
CALIBRATION_WORKER_SHA = '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
CALIBRATION_CORE_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RANDOM_WORKER_SHA = '5b5a921a3f0755308dab1935f705344b7db4850e211a36fdb639a42728768e92'
RANDOM_CORE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
CACHE_WORKER_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
CALIBRATION_PROTOCOL_SHA = '6fb6ac3ac39ea08a65db84b959ff896da3d47e0c93f8b8c80f562fe349395e20'
RANDOM_PROTOCOL_SHA = 'ef45192e8bd4c90a843cef0f4e5b476dcce170288d47cf228283176ca6e71504'
OLD_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
SOURCE_SUPPORT_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
CHOSEN = {'linear': dict(alpha=.4, lambda_rel=.01, temperature=.06221638386260307),
          'random_linear': dict(alpha=.4, lambda_rel=.01, temperature=.06385877547138814),
          'random_relu': dict(alpha=.2, lambda_rel=.01, temperature=.07846672632080011)}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_reference(path):
    need(sha(path) == REFERENCE_SHA, 'reference evaluator SHA mismatch')
    spec = importlib.util.spec_from_file_location('_confirmation_pure_metrics', str(path))
    need(spec is not None and spec.loader is not None, 'cannot load reference evaluator')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    need(sha(path) == REFERENCE_SHA and ref.CLASSES == CLASSES and ref.BASE == BASE
         and ref.MODEL_SHA == MODEL_SHA and len(ref.RAW_CLASS_IDS) == len(ref.CLASS_NAMES) == CLASSES,
         'reference metrics identity mismatch')
    return ref


def bind(path, digest):
    need(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None, 'invalid SHA-256')
    need(sha(path) == digest, 'SHA mismatch: ' + str(path))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def validate_plan(ref, path):
    bind(path, PLAN_SHA)
    plan = ref.read_json(path)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'full_validation_fixed'
         and plan.get('split') == 'val' and plan.get('source_seeds') == list(SEEDS)
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == BASE
         and plan.get('official_scene_count') == SCENE_COUNT and plan.get('official_index_sha256') == OFFICIAL_INDEX_SHA
         and plan.get('model_state_sha256') == MODEL_SHA and plan.get('checkpoint_sha256') == ref.CHECKPOINT_SHA
         and plan.get('config_sha256') == ref.CONFIG_SHA and plan.get('extractor_sha256') == ref.EXTRACTOR_SHA
         and plan.get('registration_sha256') == ref.REGISTRATION_SHA
         and plan.get('calibration_selection_seal_sha256') == CALIBRATION_SELECTION_SHA
         and plan.get('score_selection_seal_sha256') == SCORE_SELECTION_SHA
         and plan.get('model_training_seed_count') == 1 and plan.get('inference_rng_seed_count') == 2
         and plan.get('support_registration_count') == 1 and plan.get('historical_validation_exposure') is True
         and plan.get('blind_test') is False and plan.get('labels_read') is False
         and plan.get('selection_used_labels') is False and plan.get('selection_used_predictions') is False
         and Path(plan.get('data_root', '')).resolve() == Path(DATA_ROOT).resolve(), 'full validation plan identity')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and len(rows) == SCENE_COUNT and all(isinstance(row, dict) for row in rows),
         'full validation scene count')
    names = [row.get('scene') for row in rows]
    need(all(isinstance(name, str) and re.fullmatch(r'scene\d{4}_\d{2}', name) for name in names)
         and names == sorted(names) and len(set(names)) == SCENE_COUNT, 'full validation scene inventory')
    for row, name in zip(rows, names):
        need(row.get('physical_room') == name[:9] and type(row.get('points')) is int and row['points'] > 0,
             'plan scene axes: ' + name)
    rooms = {name[:9] for name in names}
    need(tuple(plan.get('historically_locked_physical_rooms', ())) == LOCKED_ROOMS
         and plan.get('historically_locked_rooms_in_full') == sorted(rooms & set(LOCKED_ROOMS)) == []
         and plan.get('support_physical_room_overlap') == [], 'historically locked room disclosure')
    bind(path, PLAN_SHA)
    return plan


def calibration_inputs():
    return dict(reference_worker=RANDOM_WORKER_SHA, source_support=SOURCE_SUPPORT_SHA, bank=BANK_SHA,
                bank_manifest=BANK_MANIFEST_SHA, scene_plan=SELECTION_PLAN_SHA, source_cache=OLD_CACHE_SHA,
                operators=CALIBRATION_CORE_SHA, protocol=CALIBRATION_PROTOCOL_SHA,
                worker=CALIBRATION_WORKER_SHA, score_selection=SCORE_SELECTION_SHA)


def old_score_inputs():
    return dict(reference_worker=CACHE_WORKER_SHA, source_support=SOURCE_SUPPORT_SHA, bank=BANK_SHA,
                bank_manifest=BANK_MANIFEST_SHA, scene_plan=SELECTION_PLAN_SHA, source_cache=OLD_CACHE_SHA,
                operators=RANDOM_CORE_SHA, protocol=RANDOM_PROTOCOL_SHA, worker=RANDOM_WORKER_SHA)


def prediction_inputs(worker_sha, ref):
    return dict(plan=PLAN_SHA, protocol=PROTOCOL_SHA, worker=worker_sha, extractor=ref.EXTRACTOR_SHA,
                config=ref.CONFIG_SHA, checkpoint=ref.CHECKPOINT_SHA, confirmation_worker=CONFIRMATION_WORKER_SHA,
                calibration_worker=CALIBRATION_WORKER_SHA, cache_worker=CACHE_WORKER_SHA, operators=CALIBRATION_CORE_SHA,
                source_calibration_selection=CALIBRATION_SELECTION_SHA, old_score_selection=SCORE_SELECTION_SHA)


def verify_files(ref, root, name, seal, seal_sha):
    bind(ref.sealed_path(root, name), seal_sha)
    for member, digest in seal['files'].items():
        bind(ref.sealed_path(root, member), digest)
    bind(ref.sealed_path(root, name), seal_sha)


def verify_old_score(ref, root):
    path = ref.sealed_path(root, 'selection_seal.json')
    bind(path, SCORE_SELECTION_SHA)
    seal = ref.read_json(path)
    inputs = old_score_inputs()
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and seal.get('inputs') == inputs
         and isinstance(seal.get('files'), dict) and set(seal['files']) ==
         {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'},
         'old score seal identity')
    verify_files(ref, root, 'selection_seal.json', seal, SCORE_SELECTION_SHA)
    return seal


def verify_calibration(ref, root, score_root):
    path = ref.sealed_path(root, 'selection_seal.json')
    bind(path, CALIBRATION_SELECTION_SHA)
    seal = ref.read_json(path)
    inputs = calibration_inputs()
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and seal.get('inputs') == inputs
         and isinstance(seal.get('files'), dict) and set(seal['files']) ==
         {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
         and seal['files'].get('models.npz') == CALIBRATION_MODELS_SHA, 'calibration selection identity')
    verify_files(ref, root, 'selection_seal.json', seal, CALIBRATION_SELECTION_SHA)
    selection = ref.read_json(ref.sealed_path(root, 'selection.json'))
    variants = selection.get('variants')
    need(isinstance(variants, dict) and set(variants) == set(VARIANTS)
         and all({key: variants[v].get(key) for key in ('alpha', 'lambda_rel', 'temperature')} == CHOSEN[v]
                 for v in VARIANTS)
         and selection.get('projection_sha256') == PROJECTION_SHA and selection.get('any_nonzero') is True
         and selection.get('query_labels_read') is False, 'fixed calibration parameters')
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('source_seed') == ref.SEED and identity.get('projection_seed') == 42
         and identity.get('source_model_update_count') == 0 and identity.get('source_model_forward_executed') is False
         and identity.get('query_labels_read') is False, 'calibration input identity')
    with np.load(ref.sealed_path(root, 'models.npz'), allow_pickle=False) as models, \
         np.load(ref.sealed_path(score_root, 'models.npz'), allow_pickle=False) as old:
        w = models['W']
        need(w.dtype == np.float64 and w.shape == (256, 512) and np.isfinite(w).all()
             and hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest() == PROJECTION_SHA,
             'fixed projection identity')
        for key in ('W', 'zero_B', 'zero_lambda_abs', 'zero_residual'):
            a, b = models[key], old[key]
            need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'reused model: ' + key)
        for variant, dim in (('linear', 256), ('random_linear', 512), ('random_relu', 512), ('zero', 512)):
            matrix = models[variant + '_B']; lam = models[variant + '_lambda_abs']; residual = models[variant + '_residual']
            need(matrix.dtype == np.float64 and matrix.shape == (dim, CLASSES) and np.isfinite(matrix).all()
                 and lam.dtype == residual.dtype == np.float64 and lam.shape == residual.shape == ()
                 and np.isfinite(lam) and float(lam) > 0 and np.isfinite(residual) and 0 <= float(residual) <= 1e-8,
                 'fixed ridge model: ' + variant)
            if variant != 'zero':
                fitted = models[variant + '_fitted']
                need(fitted.dtype == np.bool_ and fitted.shape == () and bool(fitted), 'fixed fitted flag: ' + variant)
    summary_path = ref.sealed_path(root, 'summary.json')
    summary_sha = sha(summary_path); summary = ref.read_json(summary_path); bind(summary_path, summary_sha)
    need(summary.get('stage') == 'select' and summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('selection_seal_sha256') == CALIBRATION_SELECTION_SHA
         and summary.get('old_score_selection_seal_sha256') == SCORE_SELECTION_SHA and summary.get('chosen') == CHOSEN
         and summary.get('fit_count') == summary.get('closed_form_solve_count') == 3
         and summary.get('temperature_fit_count') == 9 and summary.get('final_model_count') == 3
         and summary.get('query_labels_read') is False and summary.get('source_model_update_count') == 0
         and summary.get('source_model_forward_executed') is False, 'calibration summary identity')
    return seal, selection, summary, summary_sha


def scene_predictions(ref, root, row, plan_row):
    scene, n = row['scene'], row['points']
    need(n == plan_row['points'], 'prediction/plan point count: ' + scene)
    with np.load(ref.sealed_path(root, row['paths']['prediction']), allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'},
             'prediction fields: ' + scene)
        name, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
        need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
             and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64))
             and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
             and pred.dtype == np.uint8 and pred.shape == (5, n) and np.all(pred < CLASSES)
             and np.array_equal(pred[0], pred[1]), 'prediction scene/point or source/zero schema: ' + scene)
        ids, pred = ids.copy(), pred.copy()
    checks = ref.read_json(ref.sealed_path(root, row['paths']['checks']))
    adapter, extraction = checks.get('adapter_checks', {}), checks.get('source_extraction', {})
    need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is True
         and checks.get('full_probability_saved') is False
         and adapter.get('query_labels_read') is False and adapter.get('source_model_forward_executed') is False
         and adapter.get('source_model_update_count') == 0 and adapter.get('projection_sha256') == PROJECTION_SHA
         and adapter.get('model_parameters_unchanged') is True and adapter.get('source_zero_exact') is True
         and adapter.get('source_zero_argmax_equal') is True and adapter.get('point_id_is_raw_row') is True
         and adapter.get('probability_finite_normalized') is True and adapter.get('selection') == CHOSEN
         and extraction.get('query_gt_loaded') is False and extraction.get('same_forward') is True
         and extraction.get('point_id_is_raw_row') is True and extraction.get('raw_points') == n
         and checks.get('geometry_sha256') == {key: plan_row['geometry'][key]['sha256']
                                               for key in ('coord', 'color', 'normal')},
         'streaming prediction checks: ' + scene)
    invalid = adapter.get('invalid_feature_rows'); count = adapter.get('invalid_feature_count')
    need(isinstance(invalid, list) and type(count) is int and count == row.get('invalid_feature_count') == len(invalid)
         and all(type(i) is int and 0 <= i < n for i in invalid) and invalid == sorted(set(invalid)),
         'invalid feature rows: ' + scene)
    if invalid:
        need(all(np.array_equal(pred[index, invalid], pred[0, invalid]) for index in range(1, 5)),
             'invalid feature prediction fallback: ' + scene)
    hashes, fmt = checks.get('probability_sha256'), checks.get('probability_hash_format')
    need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
         and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) for v in hashes.values())
         and hashes['source'] == hashes['zero_update'] and isinstance(fmt, dict)
         and fmt.get('algorithm') == 'sha256' and fmt.get('dtype') == 'float32'
         and fmt.get('byte_order') == 'little' and fmt.get('order') == 'C'
         and fmt.get('shape') == [n, CLASSES] and fmt.get('branches') == list(BRANCHES),
         'saved probability hash metadata: ' + scene)
    comparisons, reasons, casts = (adapter.get(k) for k in ('cpu_gpu_score_max_abs', 'cpu_gpu_score_reason',
                                                           'fp64_to_fp32_max_abs'))
    need(all(isinstance(x, dict) and set(x) == set(VARIANTS) for x in (comparisons, reasons, casts)),
         'score diagnostics: ' + scene)
    first_invalid = set(invalid[:16])
    first_valid = any(i not in first_invalid for i in range(min(16, n)))
    for variant in VARIANTS:
        diff, reason, cast = comparisons[variant], reasons[variant], casts[variant]
        need(type(cast) in (int, float) and math.isfinite(cast) and cast >= 0, 'cast diagnostic: ' + scene)
        if CHOSEN[variant]['alpha'] == 0:
            need(diff is None and reason == 'alpha_zero_no_score', 'alpha zero score: ' + scene)
        elif not first_valid:
            need(diff is None and reason == 'no_valid_first16', 'empty first-16 score: ' + scene)
        else:
            need(type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-8 and reason is None,
                 'CPU/GPU score: ' + scene)
    with np.load(ref.sealed_path(root, row['paths']['sample']), allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'prob', 'branches'},
             'sample fields: ' + scene)
        name, point_id, prob, branches = (data[key] for key in ('scene', 'point_id', 'prob', 'branches'))
        m = min(16, n)
        need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
             and point_id.dtype == np.int64 and point_id.shape == (m,) and np.array_equal(point_id, ids[:m])
             and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
             and prob.dtype == np.float32 and prob.shape == (5, m, CLASSES)
             and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
             and np.allclose(prob.sum(axis=2, dtype=np.float64), 1., atol=1e-5, rtol=0)
             and np.array_equal(prob.argmax(axis=2), pred[:, :m])
             and prob[0].tobytes() == prob[1].tobytes(), 'sample probability/prediction mismatch: ' + scene)
        sample_invalid = [i for i in invalid if i < m]
        for index, variant in enumerate(VARIANTS, 2):
            if CHOSEN[variant]['alpha'] == 0:
                need(prob[index].tobytes() == prob[0].tobytes(), 'alpha zero sample: ' + scene)
            need(np.array_equal(prob[index, sample_invalid].view(np.uint32), prob[0, sample_invalid].view(np.uint32)),
                 'sample invalid fallback: ' + scene)
    return pred, checks


def verify_summary(ref, root, seal_sha, seed):
    path = ref.sealed_path(root, 'summary.json')
    digest = sha(path); value = ref.read_json(path); bind(path, digest)
    need(value.get('status') == 'completed' and value.get('completed') is True
         and value.get('engineering_passed') is True and value.get('stage') == 'full' and value.get('seed') == seed
         and type(value.get('scene_count')) is int and value['scene_count'] == SCENE_COUNT
         and type(value.get('fit_count')) is int and value['fit_count'] == 0
         and value.get('closed_form_solve_count') == 0 and value.get('temperature_fit_count') == 0
         and value.get('source_model_update_count') == 0 and value.get('source_model_forward_executed') is True
         and type(value.get('source_forward_fragment_calls')) is int and value['source_forward_fragment_calls'] >= SCENE_COUNT
         and value.get('source_forward_attempted') == value['source_forward_fragment_calls']
         and value.get('query_labels_read') is False and value.get('evaluation_performed') is False
         and value.get('formal_eligible') is False and value.get('automatic_next_stage') is False
         and value.get('secondary_errors') == [] and value.get('prediction_seal_sha256') == seal_sha
         and value.get('selection_seal_sha256') == CALIBRATION_SELECTION_SHA, 'prediction summary identity')
    return value, digest


def verify_predictions(ref, root, seal_sha, plan, expected_inputs, seed):
    path = ref.sealed_path(root, 'prediction_seal.json')
    bind(path, seal_sha)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == seed and tuple(seal.get('branches', ())) == BRANCHES
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True
         and seal.get('inputs') == expected_inputs, 'prediction seal identity')
    rows, files = seal.get('scene_predictions'), seal.get('files')
    names = [row['scene'] for row in plan['scenes']]
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
         and [row.get('scene') for row in rows] == names and isinstance(files, dict), 'prediction scene inventory')
    expected_files = {'runtime.json', 'input_identity.json', 'cost.json'}
    for scene in names:
        expected_files.update(prefix + scene + suffix for prefix, suffix in
                              (('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json')))
    mutable = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}
    need(set(files) == expected_files and {p.name for p in Path(root).iterdir() if p.name not in mutable} == expected_files,
         'prediction file inventory')
    verify_files(ref, root, 'prediction_seal.json', seal, seal_sha)
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == expected_inputs and identity.get('inference_seed') == seed
         and identity.get('source_model_state_sha256') == MODEL_SHA and identity.get('support_point_labels_read') is False
         and identity.get('support_registration_metadata_read') is True and identity.get('query_labels_read') is False
         and identity.get('source_model_saw_support') is True and identity.get('shared_source_extraction_for_all_branches') is True
         and identity.get('historical_validation_exposure') is True and identity.get('blind_test') is False
         and identity.get('training_test_rng_bitwise_reproduced') is False, 'prediction input identity')
    predictions, diagnostics = [], {}
    for row, plan_row in zip(rows, plan['scenes']):
        scene = plan_row['scene']
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        digests, n = row.get('sha256'), row.get('points')
        need(type(n) is int and n > 0 and row.get('paths') == paths and isinstance(digests, dict)
             and set(digests) == set(paths) and all(digests[k] == files.get(v) for k, v in paths.items()),
             'prediction scene member identity: ' + scene)
        pred, checks = scene_predictions(ref, root, row, plan_row)
        predictions.append(pred); diagnostics[scene] = checks
    return seal, predictions, diagnostics


def compare_indices(index):
    if index == 4:
        return {'vs_source': 0, 'vs_zero_update': 1, 'vs_linear': 2, 'vs_random_linear': 3}
    return {'vs_source': 0}


def comparison(ref, current, previous, changes, reference_index):
    return dict(reference_branch=BRANCHES[reference_index],
                delta_pp={metric: None if current[metric] is None or previous[metric] is None
                          else current[metric] - previous[metric] for metric in ref.METRICS}, transition=changes)


def evaluate(ref, plan, predictions, mark_target):
    """Read each target once, only after both full prediction sets are rechecked."""
    rows = plan['scenes']
    need(isinstance(rows, list) and len(rows) == SCENE_COUNT and len(predictions) == len(SEEDS)
         and all(len(run) == SCENE_COUNT for run in predictions), 'two full prediction inventories required')
    scene_cm = np.zeros((len(SEEDS), SCENE_COUNT, len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    records = [{} for _ in SEEDS]; identities = {}
    totals = [[{key: None for key in compare_indices(index)} for index in range(len(BRANCHES))] for _ in SEEDS]
    for index, row in enumerate(rows):
        n = row['points']; scene = row['scene']
        need(all(run[index].dtype == np.uint8 and run[index].shape == (len(BRANCHES), n)
                 and np.all(run[index] < CLASSES) for run in predictions), 'prediction axes: ' + scene)
    for scene_index, row in enumerate(rows):
        tick = time.monotonic(); scene = row['scene']; n = row['points']
        ids = np.arange(n, dtype=np.int64)
        mark_target()
        target, identities[scene] = ref.read_target(plan['data_root'], scene, ids)
        for seed_index, run in enumerate(predictions):
            pred = run[scene_index]
            cms = [ref.confusion(pred[index], target) for index in range(len(BRANCHES))]
            scene_cm[seed_index, scene_index] = cms
            metrics = [ref.summarize(cm) for cm in cms]; arms = {}
            for index, branch in enumerate(BRANCHES):
                comparisons = {}
                for key, ref_index in compare_indices(index).items():
                    changes = ref.transition(pred[index], pred[ref_index], target)
                    comparisons[key] = comparison(ref, metrics[index], metrics[ref_index], changes, ref_index)
                    if totals[seed_index][index][key] is None:
                        totals[seed_index][index][key] = changes.copy()
                    else:
                        for field, value in changes.items():
                            totals[seed_index][index][key][field] += value
                arms[branch] = dict(metrics=metrics[index], comparisons=comparisons)
            records[seed_index][scene] = dict(n_points=n, target_present=ref.coverage(cms[0], n), branches=arms,
                                               elapsed_seconds=time.monotonic() - tick)
    total_cm = scene_cm.sum(axis=1); runs = {}
    for seed_index, seed in enumerate(SEEDS):
        need(total_cm[seed_index, 0].sum() > 0 and all(int(cm.sum()) == int(total_cm[seed_index, 0].sum())
             for cm in total_cm[seed_index]), 'empty or inconsistent evaluation')
        metrics = [ref.summarize(cm) for cm in total_cm[seed_index]]
        aggregate = {branch: dict(metrics=metrics[index], comparisons={
            key: comparison(ref, metrics[index], metrics[ref_index], totals[seed_index][index][key], ref_index)
            for key, ref_index in compare_indices(index).items()}) for index, branch in enumerate(BRANCHES)}
        leave_one = {}
        for index, row in enumerate(rows):
            remaining = [ref.summarize(cm) for cm in (total_cm[seed_index] - scene_cm[seed_index, index])]
            leave_one[row['scene']] = {branch: {
                'metrics': {metric: remaining[b][metric] for metric in ref.METRICS},
                'delta_pp_vs_source': {metric: None if remaining[b][metric] is None or remaining[0][metric] is None
                                       else remaining[b][metric] - remaining[0][metric] for metric in ref.METRICS}}
                for b, branch in enumerate(BRANCHES)}
        runs[str(seed)] = dict(aggregate=aggregate, per_scene=records[seed_index], leave_one_scene=leave_one,
                               target_present=ref.coverage(total_cm[seed_index, 0], sum(row['points'] for row in rows)))
    means = {branch: {metric: (sum(runs[str(seed)]['aggregate'][branch]['metrics'][metric] for seed in SEEDS) / len(SEEDS)
                              if all(runs[str(seed)]['aggregate'][branch]['metrics'][metric] is not None for seed in SEEDS)
                              else None) for metric in ref.METRICS} for branch in BRANCHES}
    return dict(schema_version=1, stage='score_full_inference_rng2', scenes=[row['scene'] for row in rows],
                branches=list(BRANCHES), runs=runs, mean_across_inference_rng_seeds=means, target_identity=identities,
                class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                zero_union_policy='zero_iou_in_all_class_macro',
                predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                training_model_count=1, support_registration_count=1, inference_rng_seeds=list(SEEDS),
                historical_validation_exposure=True, blind_test=False, historically_locked_rooms_in_full=[],
                historical_training_test_rng_bitwise_reproduced=False, auto_select_branch=False,
                full_probability_saved=False, full_probability_independently_verifiable=False,
                probability_hash_scope='recorded raw bytes hash only; full probability arrays cannot be reconstructed or audited',
                contribution_policy='report fixed linear and random-linear controls separately; extra ReLU value requires its own comparison',
                query_fit_count=0, evaluation_fit_count=0, device='cpu'), scene_cm, total_cm


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=('full',))
    for key in ('prediction-dir-a', 'prediction-seal-sha256-a', 'prediction-dir-b', 'prediction-seal-sha256-b',
                'calibration-selection-dir', 'score-selection-dir', 'plan', 'protocol', 'worker', 'worker-sha256',
                'confirmation-worker', 'calibration-worker', 'cache-worker', 'operators', 'reference-evaluator', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    started = time.monotonic()
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required')
    def overlaps(a, b):
        a, b = Path(a).resolve(), Path(b).resolve()
        return a == b or a in b.parents or b in a.parents
    need(not overlaps(args.prediction_dir_a, args.prediction_dir_b), 'two distinct prediction directories required')
    for path in (args.prediction_dir_a, args.prediction_dir_b, args.calibration_selection_dir, args.score_selection_dir,
                 args.plan, args.protocol, args.worker, args.confirmation_worker, args.calibration_worker,
                 args.cache_worker, args.operators, args.reference_evaluator, __file__, DATA_ROOT):
        need(not overlaps(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error = [False], None
    try:
        evaluator_sha = sha(__file__)
        need(args.worker_sha256 == EXPECTED_WORKER_SHA, 'fixed full worker SHA mismatch')
        immutable = ((args.plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA), (args.worker, args.worker_sha256),
                     (args.confirmation_worker, CONFIRMATION_WORKER_SHA),
                     (args.calibration_worker, CALIBRATION_WORKER_SHA), (args.cache_worker, CACHE_WORKER_SHA),
                     (args.operators, CALIBRATION_CORE_SHA), (args.reference_evaluator, REFERENCE_SHA),
                     (__file__, evaluator_sha))
        for path, digest in immutable:
            bind(path, digest)
        ref = load_reference(args.reference_evaluator)
        plan = validate_plan(ref, args.plan)
        old_seal = verify_old_score(ref, args.score_selection_dir)
        calibration_seal, selection, calibration_summary, calibration_summary_sha = verify_calibration(
            ref, args.calibration_selection_dir, args.score_selection_dir)
        inputs = prediction_inputs(args.worker_sha256, ref)
        dirs = (args.prediction_dir_a, args.prediction_dir_b)
        seal_shas = (args.prediction_seal_sha256_a, args.prediction_seal_sha256_b)
        summaries, summary_shas, seals, predictions, diagnostics = [], [], [], [], []
        for root, seal_sha, seed in zip(dirs, seal_shas, SEEDS):
            summary, summary_sha = verify_summary(ref, root, seal_sha, seed)
            seal, prediction, checks = verify_predictions(ref, root, seal_sha, plan, inputs, seed)
            summaries.append(summary); summary_shas.append(summary_sha); seals.append(seal)
            predictions.append(prediction); diagnostics.append(checks)
        def recheck():
            for root, seal, seal_sha, summary_sha in zip(dirs, seals, seal_shas, summary_shas):
                verify_files(ref, root, 'prediction_seal.json', seal, seal_sha)
                bind(ref.sealed_path(root, 'summary.json'), summary_sha)
            verify_files(ref, args.calibration_selection_dir, 'selection_seal.json', calibration_seal, CALIBRATION_SELECTION_SHA)
            verify_files(ref, args.score_selection_dir, 'selection_seal.json', old_seal, SCORE_SELECTION_SHA)
            bind(ref.sealed_path(args.calibration_selection_dir, 'summary.json'), calibration_summary_sha)
            for path, digest in immutable:
                bind(path, digest)
        recheck()
        def mark_target():
            labels_read[0] = True
        result, scene_cm, total_cm = evaluate(ref, plan, predictions, mark_target)
        for index, seed in enumerate(SEEDS):
            for scene in (row['scene'] for row in plan['scenes']):
                result['runs'][str(seed)]['per_scene'][scene]['prediction_diagnostics'] = diagnostics[index][scene]
        recheck()
        for identity in result['target_identity'].values():
            bind(identity['path'], identity['sha256_after'])
        result.update(prediction_seal_sha256=dict(zip(map(str, SEEDS), seal_shas)),
                      prediction_summary_sha256=dict(zip(map(str, SEEDS), summary_shas)),
                      prediction_inputs=inputs, selection_seal_sha256=CALIBRATION_SELECTION_SHA,
                      score_selection_seal_sha256=SCORE_SELECTION_SHA, selection_summary_sha256=calibration_summary_sha,
                      selection=selection,
                      prediction_cost={str(seed): ref.read_json(ref.sealed_path(root, 'cost.json')) for seed, root in zip(SEEDS, dirs)},
                      selection_cost=ref.read_json(ref.sealed_path(args.calibration_selection_dir, 'cost.json')),
                      selection_fit_count=calibration_summary['fit_count'],
                      selection_temperature_fit_count=calibration_summary['temperature_fit_count'],
                      reused_old_ridge_solve_count=1720, source_model_update_count=0,
                      prediction_elapsed_seconds={str(seed): summary.get('elapsed_seconds') for seed, summary in zip(SEEDS, summaries)},
                      worker_sha256=args.worker_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                      evaluator_sha256=evaluator_sha, elapsed_seconds=time.monotonic() - started)
        ref.write_json(out / 'evaluation.json', result)
        with (out / 'confusion.npz').open('xb') as stream:
            np.savez(stream, scene_confusion=scene_cm, confusion=total_cm, seeds=np.asarray(SEEDS, dtype=np.int64),
                     scenes=np.asarray([row['scene'] for row in plan['scenes']]), branches=np.asarray(BRANCHES))
            stream.flush(); os.fsync(stream.fileno())
        ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage='score_full_inference_rng2',
                       prediction_seal_sha256=dict(zip(map(str, SEEDS), seal_shas)),
                       prediction_summary_sha256=dict(zip(map(str, SEEDS), summary_shas)),
                       selection_seal_sha256=CALIBRATION_SELECTION_SHA, score_selection_seal_sha256=SCORE_SELECTION_SHA,
                       prediction_inputs=inputs, evaluator_sha256=evaluator_sha, reference_evaluator_sha256=REFERENCE_SHA,
                       files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    except Exception as problem:
        error = problem
    record = dict(status='completed' if error is None else 'failed', completed=error is None,
                  query_labels_read=labels_read[0], evaluation_performed=error is None,
                  formal_eligible=False, elapsed_seconds=time.monotonic() - started,
                  prediction_seal_sha256=dict(zip(map(str, SEEDS), (args.prediction_seal_sha256_a, args.prediction_seal_sha256_b))),
                  selection_seal_sha256=CALIBRATION_SELECTION_SHA)
    if error is None:
        record.update(scene_count=SCENE_COUNT, evaluation_seal_sha256=sha(out / 'evaluation_seal.json'))
    else:
        record['error'] = dict(type=type(error).__name__, message=str(error),
                               traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    with (out / 'summary.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
    return 0 if error is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
