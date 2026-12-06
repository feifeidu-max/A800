#!/usr/bin/env python3
"""Independently evaluate two externally bound regis3/4/5 prediction seals on CPU."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'
import numpy as np

REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
BUILDER_SHA = '6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37'
CACHE_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
RANDOM_CORE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
CALIBRATION_CORE_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
CALIBRATION_WORKER_SHA = '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
PROJECTION_SEAL_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
PROJECTION_MODELS_SHA = '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077'
PROJECTION_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
GEOMETRY_REFERENCE_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
DATA_ROOT = '/datasets/public/ScanNet200'
SOURCE_ROOT = '/duqifei/duqifei/fewshot/HOP3D'
SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
CLASSES, BASE, SCENE_COUNT, ROOM_COUNT, TRAIN_ROOM_COUNT = 57, 12, 312, 142, 565
LOCKED = ('scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533')
SUPPORT_FILES = {'control_memory.npz', 'source_support.npz', 'manifest.json', 'input_identity.json', 'runtime.json', 'cost.json'}
SELECTION_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'timeout.json', 'failure_cost.json'}
INNER_SECONDS, OUTER_SECONDS = 600, 630


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def bind(path, expected):
    need(valid_sha(expected), 'invalid external SHA-256')
    need(sha(path) == expected, 'SHA mismatch: ' + str(path))


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid number: ' + x)))


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def overlaps(left, right):
    left, right = Path(left).resolve(), Path(right).resolve()
    return left == right or left in right.parents or right in left.parents


def load_reference(path):
    bind(path, REFERENCE_SHA)
    spec = importlib.util.spec_from_file_location('_regis345_pure_metrics', str(path))
    need(spec is not None and spec.loader is not None, 'reference import failed')
    ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    bind(path, REFERENCE_SHA)
    need(ref.CLASSES == CLASSES and ref.BASE == BASE and len(ref.RAW_CLASS_IDS) == CLASSES
         and len(set(ref.RAW_CLASS_IDS)) == CLASSES and len(ref.CLASS_NAMES) == CLASSES, 'metric mapping mismatch')
    return ref


def load_source_ledger(path, expected, regis):
    bind(path, expected); ledger = read_json(path)
    need(ledger.get('schema_version') == 1 and ledger.get('dataset') == 'ScanNet200'
         and ledger.get('data_root') == DATA_ROOT and ledger.get('source_root') == SOURCE_ROOT
         and valid_sha(ledger.get('protocol_sha256')) and regis in (3, 4, 5)
         and isinstance(ledger.get('registrations'), dict) and set(ledger['registrations']) == {'3', '4', '5'},
         'source ledger top-level identity')
    for number in (3, 4, 5):
        entry = ledger['registrations'][str(number)]
        need(isinstance(entry, dict) and type(entry.get('regis')) is int and entry['regis'] == number
             and entry.get('shot') == 5 and entry.get('registration_seed') == number * 10
             and all(valid_sha(entry.get(k)) for k in ('config_sha256', 'checkpoint_sha256',
                 'model_state_sha256', 'registration_sha256'))
             and type(entry.get('model_state_tensor_count')) is int and entry['model_state_tensor_count'] > 0
             and all(isinstance(entry.get(k), str) and entry[k].startswith('/') and
                     not any(part == '..' for part in entry[k].split('/'))
                     for k in ('config_path', 'original_config_path', 'checkpoint_path', 'registration_path')),
             'source ledger registration identity: ' + str(number))
    bind(path, expected)
    return dict(ledger['registrations'][str(regis)], protocol_sha256=ledger['protocol_sha256'],
                source_ledger_sha256=expected)


def validate_plan(path, expected, source):
    bind(path, expected); plan = read_json(path)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'full_validation_fixed'
         and plan.get('split') == 'val' and plan.get('source_seeds') == list(SEEDS)
         and plan.get('official_index_sha256') == INDEX_SHA and plan.get('official_scene_count') == SCENE_COUNT
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == BASE
         and plan.get('checkpoint_sha256') == source['checkpoint_sha256'] and plan.get('config_sha256') == source['config_sha256']
         and plan.get('model_state_sha256') == source['model_state_sha256']
         and plan.get('model_state_tensor_count') == source['model_state_tensor_count']
         and plan.get('registration_sha256') == source['registration_sha256']
         and plan.get('regis') == plan.get('registration') == source['regis'] and plan.get('shot') == 5
         and plan.get('main_candidate') == 'linear'
         and plan.get('source_ledger_sha256') == source['source_ledger_sha256']
         and plan.get('protocol_sha256') == source['protocol_sha256']
         and plan.get('extractor_sha256') == EXTRACTOR_SHA and plan.get('geometry_reference_plan_sha256') == GEOMETRY_REFERENCE_SHA
         and plan.get('model_training_seed_count') == 1 and plan.get('inference_rng_seed_count') == 2
         and plan.get('support_registration_count') == 1 and plan.get('historical_validation_exposure') is True
         and plan.get('blind_test') is False and plan.get('labels_read') is False
         and plan.get('selection_used_labels') is False and plan.get('selection_used_predictions') is False
         and Path(plan.get('data_root', '')).resolve() == Path(DATA_ROOT).resolve(), 'registered plan identity')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and len(rows) == SCENE_COUNT and all(isinstance(r, dict) for r in rows), 'plan count')
    names = [r.get('scene') for r in rows]
    need(all(isinstance(n, str) and re.fullmatch(r'scene\d{4}_\d{2}', n) for n in names)
         and names == sorted(set(names)), 'plan scene inventory')
    rooms = {n[:9] for n in names}; train = plan.get('train_physical_rooms')
    need(len(rooms) == ROOM_COUNT and isinstance(train, list) and len(train) == TRAIN_ROOM_COUNT
         and train == sorted(set(train)) and not rooms.intersection(train)
         and plan.get('allowed_support_split') == 'train'
         and plan.get('train_validation_physical_room_overlap') == plan.get('support_physical_room_overlap') == []
         and tuple(plan.get('historically_locked_physical_rooms', ())) == LOCKED
         and plan.get('historically_locked_rooms_in_full') == [] and not rooms.intersection(LOCKED), 'plan isolation')
    for row in rows:
        scene, n = row['scene'], row.get('points')
        need(row.get('physical_room') == scene[:9] and type(n) is int and n > 0
             and isinstance(row.get('geometry'), dict) and set(row['geometry']) == {'coord', 'color', 'normal'}, 'plan axes')
        for key, entry in row['geometry'].items():
            need(entry.get('path') == str(Path(DATA_ROOT) / 'val' / scene / (key + '.npy'))
                 and entry.get('shape') == [n, 3] and entry.get('dtype') in ('float32', 'float64', 'uint8')
                 and type(entry.get('bytes')) is int and entry['bytes'] > 0
                 and isinstance(entry.get('sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', entry['sha256']), 'geometry identity')
    bind(path, expected)
    return plan


def selection_inputs(worker_sha, support_sha, plan_sha, source):
    return dict(plan=plan_sha, protocol=source['protocol_sha256'], worker=worker_sha, extractor=EXTRACTOR_SHA,
                config=source['config_sha256'], checkpoint=source['checkpoint_sha256'], calibration_worker=CALIBRATION_WORKER_SHA,
                cache_worker=CACHE_SHA, random_core=RANDOM_CORE_SHA, calibration_core=CALIBRATION_CORE_SHA,
                support_seal=support_sha, projection_reference_seal=PROJECTION_SEAL_SHA,
                projection_reference_models=PROJECTION_MODELS_SHA, source_model_state=source['model_state_sha256'],
                registration=source['registration_sha256'], source_ledger=source['source_ledger_sha256'], regis=source['regis'])


def verify_files(ref, root, name, seal, expected, check):
    bind(ref.sealed_path(root, name), expected)
    for member, digest in seal['files'].items():
        check(); bind(ref.sealed_path(root, member), digest)
    bind(ref.sealed_path(root, name), expected)


def check_inventory(root, seal_name, files):
    need(not Path(root).is_symlink() and Path(root).is_dir(), 'sealed root must be a real directory')
    need({p.name for p in Path(root).iterdir() if p.name not in MUTABLE | {seal_name}} == set(files),
         'sealed member inventory mismatch: ' + str(root))


def checked_summary(ref, root, stage, seal_key, seal_sha):
    path = ref.sealed_path(root, 'summary.json'); digest = sha(path); value = read_json(path); bind(path, digest)
    need(value.get('status') == 'completed' and value.get('completed') is True
         and value.get('engineering_passed') is True and value.get('stage') == stage
         and value.get(seal_key) == seal_sha and value.get('query_labels_read') is False
         and value.get('source_model_update_count') == 0 and value.get('secondary_errors') == [],
         'stage summary mismatch: ' + str(root))
    return value, digest


def verify_support(ref, root, expected, plan, source, support_worker_sha, check):
    path = ref.sealed_path(root, 'support_seal.json'); bind(path, expected); seal = read_json(path)
    inputs = seal.get('inputs', {}); files = seal.get('files', {})
    fixed = dict(config=source['config_sha256'], checkpoint=source['checkpoint_sha256'],
                 registration=source['registration_sha256'], extractor=EXTRACTOR_SHA,
                 builder=BUILDER_SHA, cache_worker=CACHE_SHA, protocol=source['protocol_sha256'],
                 reference_plan=GEOMETRY_REFERENCE_SHA, worker=support_worker_sha,
                 source_ledger=source['source_ledger_sha256'], regis=source['regis'])
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('query_labels_read') is False and seal.get('same_pass') is True
         and set(files) == SUPPORT_FILES and set(inputs) == set(fixed)
         and all(inputs[k] == v for k, v in fixed.items()), 'support seal identity')
    check_inventory(root, 'support_seal.json', files); verify_files(ref, root, 'support_seal.json', seal, expected, check)
    summary, summary_sha = checked_summary(ref, root, 'full', 'support_seal_sha256', expected)
    need(summary.get('regis') == source['regis'], 'support summary registration')
    manifest = read_json(ref.sealed_path(root, 'manifest.json'))
    identity = read_json(ref.sealed_path(root, 'input_identity.json'))
    need(manifest.get('status') == 'completed' and manifest.get('stage') == 'full'
         and manifest.get('regis') == source['regis'] and manifest.get('shot') == 5 and manifest.get('seed') == SEEDS[0]
         and manifest.get('num_classes') == CLASSES and manifest.get('num_base') == BASE
         and manifest.get('source_config_sha256') == source['config_sha256'] and manifest.get('source_checkpoint_sha256') == source['checkpoint_sha256']
         and manifest.get('registration_sha256') == source['registration_sha256'] and manifest.get('source_model_state_sha256') == source['model_state_sha256']
         and manifest.get('same_pass') is True and manifest.get('query_gt_used') is False
         and manifest.get('train_validation_physical_room_overlap') == []
         and manifest.get('support_validation_physical_room_overlap') == []
         and identity.get('inputs') == inputs and identity.get('model_state_sha256') == source['model_state_sha256']
         and identity.get('regis') == source['regis'] and identity.get('shot') == 5 and identity.get('seed') == SEEDS[0]
         and identity.get('support_labels_authorized') is True and identity.get('query_labels_read') is False
         and identity.get('same_pass') is True and identity.get('source_model_update_count') == 0, 'support manifest identity')
    with np.load(ref.sealed_path(root, 'control_memory.npz'), allow_pickle=False) as z:
        need(len(z.files) == 6 and set(z.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'support bank fields')
        bank = {k: z[k].copy() for k in z.files}
    with np.load(ref.sealed_path(root, 'source_support.npz'), allow_pickle=False) as z:
        need(len(z.files) == 6 and set(z.files) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'support source fields')
        source = {k: z[k].copy() for k in z.files}
    ids, scenes, labels = bank['point_id'], bank['scene'], bank['label']; n = len(ids)
    need(n > 0 and ids.dtype == np.int64 and ids.shape == (n,) and np.all(ids >= 0)
         and scenes.dtype.kind == 'U' and scenes.shape == (n,)
         and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes)
         and len(set(zip(scenes.tolist(), ids.tolist()))) == n
         and labels.dtype == np.int32 and labels.shape == (n,) and np.array_equal(np.unique(labels), np.arange(CLASSES))
         and bank['patch'].dtype == np.int32 and bank['patch'].shape == (n,)
         and source['row_index'].dtype == np.int64 and np.array_equal(source['row_index'], np.arange(n, dtype=np.int64)), 'support axes')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        a, b = bank[key], source[key]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'support same-pass rows: ' + key)
    need(bank['coord'].dtype == bank['feat'].dtype == source['prob'].dtype == np.float32
         and bank['coord'].shape == (n, 3) and bank['feat'].shape == (n, 256) and source['prob'].shape == (n, CLASSES)
         and np.isfinite(bank['coord']).all() and np.isfinite(bank['feat']).all()
         and np.all(np.linalg.norm(bank['feat'].astype(np.float64), axis=1) > 0)
         and np.isfinite(source['prob']).all() and np.all((source['prob'] >= 0) & (source['prob'] <= 1))
         and np.allclose(source['prob'].sum(axis=1, dtype=np.float64), 1., atol=1e-5, rtol=0)
         and np.all(source['prob'][np.arange(n), labels] > 0), 'support array values')
    rooms = np.asarray([str(s)[:9] for s in scenes]); coverage = {str(c): len(set(rooms[labels == c])) for c in range(CLASSES)}
    allowed = manifest.get('allowed_labels_by_scene', {})
    need(set(allowed) == set(scenes.tolist()) == set(manifest.get('memory_scenes', ()))
         and all(set(map(int, labels[scenes == s])).issubset(set(allowed[s])) for s in allowed)
         and all(v >= 2 for v in coverage.values()) and coverage == manifest.get('physical_room_counts_by_class')
         and manifest.get('control_nodes') == n and set(rooms).issubset(set(plan['train_physical_rooms']))
         and not set(rooms).intersection(r['physical_room'] for r in plan['scenes']), 'support authorization/isolation')
    return seal, summary, summary_sha, source, labels, rooms


def validate_selection(selection, models):
    need(selection.get('projection_sha256') == PROJECTION_SHA and selection.get('query_labels_read') is False
         and selection.get('source_model_saw_support') is True and selection.get('selection_is_unbiased_evaluation') is False
         and set(selection.get('variants', {})) == set(VARIANTS), 'selection metadata')
    chosen = {}
    for name in VARIANTS:
        item = selection['variants'][name]; alpha, ridge, temp = (item.get(k) for k in ('alpha', 'lambda_rel', 'temperature'))
        need(type(alpha) in (float, int) and alpha in (0., .05, .1, .2, .4)
             and ((alpha == 0. and ridge is None and temp is None)
                  or (alpha != 0. and ridge in (.01, .1, 1.) and type(temp) in (float, int)
                      and math.isfinite(temp) and 1e-4 <= temp <= 1e4)), 'selected tuple')
        grid = item.get('grid')
        need(isinstance(grid, list) and len(grid) == 13
             and {(r.get('lambda_rel'), r.get('alpha')) for r in grid} ==
                 {(None, 0.)} | {(r, a) for r in (.01, .1, 1.) for a in (.05, .1, .2, .4)}
             and all(type(r.get('nll')) in (int, float) and math.isfinite(r['nll']) for r in grid), 'selection grid')
        baseline = next(r['nll'] for r in grid if r['alpha'] == 0.)
        saved = next(r for r in grid if (r['alpha'], r['lambda_rel']) == (alpha, ridge))
        need(all(type(item.get(k)) in (int, float) and math.isfinite(item[k])
                 for k in ('baseline_nll', 'selected_nll', 'improvement'))
             and abs(item['baseline_nll'] - baseline) <= 1e-12
             and abs(item['baseline_nll'] - item['selected_nll'] - item['improvement']) <= 1e-10
             and abs(item['selected_nll'] - saved['nll']) <= 1e-12, 'saved selection diagnostics')
        chosen[name] = dict(alpha=alpha, lambda_rel=ridge, temperature=temp)
    need(selection.get('any_nonzero') == any(chosen[v]['alpha'] != 0 for v in VARIANTS), 'selection decision')
    keys = {'W', 'zero_B', 'zero_lambda_abs', 'zero_residual'}
    for variant in VARIANTS:
        keys.update(variant + suffix for suffix in ('_B', '_fitted', '_lambda_abs', '_residual'))
    need(set(models) == keys, 'model fields')
    W = models['W']
    need(W.dtype == np.float64 and W.shape == (256, 512) and np.isfinite(W).all()
         and hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest() == PROJECTION_SHA, 'projection identity')
    for name in ('zero',) + VARIANTS:
        fitted = name == 'zero' or chosen[name]['alpha'] != 0
        width = 256 if name == 'linear' else 512
        if name != 'zero':
            flag = models[name + '_fitted']
            need(flag.shape == () and flag.dtype == np.bool_ and bool(flag) == fitted, 'model fitted flag')
        matrix, penalty, residual = (models[name + suffix] for suffix in ('_B', '_lambda_abs', '_residual'))
        need(matrix.dtype == np.float64 and matrix.shape == (width if fitted else 0, CLASSES) and np.isfinite(matrix).all()
             and penalty.shape == residual.shape == () and penalty.dtype == residual.dtype == np.float64
             and np.isfinite(penalty) and np.isfinite(residual)
             and ((float(penalty) > 0 and 0 <= float(residual) <= 1e-8) if fitted
                  else (float(penalty) == 0 and float(residual) == 0)), 'model coefficients')
    return chosen


def verify_selection(ref, root, expected, expected_inputs, support, source_identity, check):
    path = ref.sealed_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    files = seal.get('files', {})
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('seed') == SEEDS[0] and seal.get('query_labels_read') is False
         and seal.get('inputs') == expected_inputs and set(files) == SELECTION_FILES, 'selection seal identity')
    check_inventory(root, 'selection_seal.json', files); verify_files(ref, root, 'selection_seal.json', seal, expected, check)
    summary, summary_sha = checked_summary(ref, root, 'select', 'selection_seal_sha256', expected)
    source, labels, rooms = support
    identity = read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == expected_inputs and identity.get('source_model_state_sha256') == source_identity['model_state_sha256']
         and identity.get('regis') == source_identity['regis'] and identity.get('shot') == 5 and identity.get('seed') == SEEDS[0]
         and identity.get('support_labels_authorized') is True and identity.get('query_labels_read') is False
         and identity.get('source_model_saw_support') is True and identity.get('source_model_update_count') == 0
         and identity.get('support_nodes') == len(labels) and identity.get('physical_rooms') == len(set(rooms))
         and identity.get('support_query_room_overlap') == 0
         and identity.get('support_room_counts_by_class') == [len(set(rooms[labels == c])) for c in range(CLASSES)],
         'selection input identity')
    selection = read_json(ref.sealed_path(root, 'selection.json'))
    with np.load(ref.sealed_path(root, 'models.npz'), allow_pickle=False) as z:
        need(len(z.files) == len(set(z.files)), 'duplicate model fields'); models = {k: z[k].copy() for k in z.files}
    chosen = validate_selection(selection, models)
    expected_fit = 9 * len(set(rooms)) + 1 + sum(chosen[v]['alpha'] != 0 for v in VARIANTS)
    need(summary.get('regis') == source_identity['regis']
         and summary.get('source_ledger_sha256') == source_identity['source_ledger_sha256']
         and summary.get('plan_sha256') == expected_inputs['plan']
         and summary.get('support_seal_sha256') == expected_inputs['support_seal']
         and summary.get('fit_count') == summary.get('closed_form_solve_count') == expected_fit
         and summary.get('temperature_fit_count') == 9 and summary.get('source_model_forward_executed') is False,
         'selection fit counts')
    with np.load(ref.sealed_path(root, 'support_oof.npz'), allow_pickle=False) as z:
        expected_keys = {'row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob'}
        expected_keys |= {v + '_score_' + suffix for v in VARIANTS for suffix in ('l0p01', 'l0p1', 'l1')}
        expected_keys |= {v + '_prob' for v in VARIANTS}
        need(len(z.files) == len(expected_keys) and set(z.files) == expected_keys, 'OOF fields')
        for key, value in dict(row_index=source['row_index'], scene=source['scene'], point_id=source['point_id'],
                               room=rooms, label=labels.astype(np.int64), source_prob=source['prob']).items():
            actual = z[key]
            need(actual.dtype == value.dtype and actual.shape == value.shape and actual.tobytes() == value.tobytes(), 'OOF row identity: ' + key)
        weight = z['weight']; n = len(labels)
        need(weight.dtype == np.float64 and weight.shape == (n,) and np.isfinite(weight).all()
             and np.all(weight > 0) and abs(float(weight.sum()) - 1.) <= 1e-12, 'OOF weights')
        for variant in VARIANTS:
            for suffix in ('l0p01', 'l0p1', 'l1'):
                value = z[variant + '_score_' + suffix]
                need(value.dtype == np.float64 and value.shape == (n, CLASSES) and np.isfinite(value).all(), 'OOF scores')
            prob = z[variant + '_prob']
            need(prob.dtype == np.float64 and prob.shape == (n, CLASSES) and np.isfinite(prob).all()
                 and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1., atol=1e-5, rtol=0), 'OOF probability')
    return seal, summary, summary_sha, selection, chosen


def stable_seed(seed, scene):
    value = json.dumps([int(seed), 'val', str(scene)], sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False).encode('utf-8')
    return int(hashlib.sha256(value).hexdigest()[:8], 16)


def scene_predictions(ref, root, row, plan_row, seed, chosen):
    scene, n = row['scene'], row['points']
    need(n == plan_row['points'], 'point count: ' + scene)
    with np.load(ref.sealed_path(root, row['paths']['prediction']), allow_pickle=False) as z:
        need(len(z.files) == 4 and set(z.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction fields')
        name, ids, pred, branches = (z[k] for k in ('scene', 'point_id', 'pred', 'branches'))
        need(name.dtype.kind == 'U' and name.shape == () and str(name) == scene
             and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64))
             and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
             and pred.dtype == np.uint8 and pred.shape == (5, n) and np.all(pred < CLASSES)
             and np.array_equal(pred[0], pred[1]), 'prediction axes/source-zero: ' + scene)
        pred = pred.copy()
    checks = read_json(ref.sealed_path(root, row['paths']['checks']))
    adapter, extraction = checks.get('adapter_checks', {}), checks.get('source_extraction', {})
    need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is True
         and checks.get('source_forward_scope') == 'source extraction pipeline'
         and checks.get('adapter_forward_scope') == 'fixed adapter only; no source model forward'
         and checks.get('full_probability_saved') is False and adapter.get('query_labels_read') is False
         and adapter.get('source_model_forward_executed') is False and adapter.get('source_model_update_count') == 0
         and adapter.get('projection_sha256') == PROJECTION_SHA and adapter.get('model_parameters_unchanged') is True
         and adapter.get('source_zero_exact') is True and adapter.get('source_zero_argmax_equal') is True
         and adapter.get('point_id_is_raw_row') is True and adapter.get('probability_finite_normalized') is True
         and adapter.get('selection') == chosen and extraction.get('query_gt_loaded') is False
         and extraction.get('same_forward') is True and extraction.get('amp') is False
         and extraction.get('point_id_is_raw_row') is True and extraction.get('raw_points') == n
         and extraction.get('scene_seed') == stable_seed(seed, scene)
         and type(extraction.get('min_point_visits')) is int and extraction['min_point_visits'] >= 1
         and type(extraction.get('max_point_visits')) is int and extraction['max_point_visits'] >= extraction['min_point_visits']
         and extraction.get('original_mapping') in ('identity', 'inverse')
         and checks.get('geometry_sha256') == {k: plan_row['geometry'][k]['sha256'] for k in ('coord', 'color', 'normal')},
         'scene streaming evidence: ' + scene)
    invalid, count = adapter.get('invalid_feature_rows'), adapter.get('invalid_feature_count')
    need(isinstance(invalid, list) and type(count) is int and count == row.get('invalid_feature_count') == len(invalid)
         and all(type(i) is int and 0 <= i < n for i in invalid) and invalid == sorted(set(invalid)), 'invalid feature rows')
    if invalid:
        need(all(np.array_equal(pred[i, invalid], pred[0, invalid]) for i in range(1, 5)), 'invalid fallback labels')
    hashes, fmt = checks.get('probability_sha256'), checks.get('probability_hash_format')
    need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
         and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) for v in hashes.values())
         and hashes['source'] == hashes['zero_update'] and isinstance(fmt, dict)
         and fmt.get('algorithm') == 'sha256' and fmt.get('dtype') == 'float32' and fmt.get('byte_order') == 'little'
         and fmt.get('order') == 'C' and fmt.get('shape') == [n, CLASSES] and fmt.get('branches') == list(BRANCHES)
         and fmt.get('scope') == 'each branch raw probability bytes', 'probability hash metadata')
    differences, reasons, casts = (adapter.get(k) for k in ('cpu_gpu_score_max_abs', 'cpu_gpu_score_reason', 'fp64_to_fp32_max_abs'))
    need(all(isinstance(v, dict) and set(v) == set(VARIANTS) for v in (differences, reasons, casts)), 'score diagnostics')
    first_valid = any(i not in set(invalid[:16]) for i in range(min(16, n)))
    for index, variant in enumerate(VARIANTS, 2):
        delta, reason, cast = differences[variant], reasons[variant], casts[variant]
        need(type(cast) in (int, float) and math.isfinite(cast) and cast >= 0, 'score cast diagnostic')
        if chosen[variant]['alpha'] == 0:
            need(delta is None and reason == 'alpha_zero_no_score' and np.array_equal(pred[index], pred[0])
                 and hashes[variant] == hashes['source'], 'alpha zero source identity')
        elif not first_valid:
            need(delta is None and reason == 'no_valid_first16', 'no valid sample diagnostic')
        else:
            need(type(delta) in (int, float) and math.isfinite(delta) and 0 <= delta <= 1e-8 and reason is None, 'CPU/GPU diagnostic')
    with np.load(ref.sealed_path(root, row['paths']['sample']), allow_pickle=False) as z:
        need(len(z.files) == 4 and set(z.files) == {'scene', 'point_id', 'prob', 'branches'}, 'sample fields')
        name, ids, prob, branches = (z[k] for k in ('scene', 'point_id', 'prob', 'branches')); m = min(16, n)
        need(name.dtype.kind == 'U' and name.shape == () and str(name) == scene
             and ids.dtype == np.int64 and ids.shape == (m,) and np.array_equal(ids, np.arange(m, dtype=np.int64))
             and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
             and prob.dtype == np.float32 and prob.shape == (5, m, CLASSES) and np.isfinite(prob).all()
             and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(2, dtype=np.float64), 1., atol=1e-5, rtol=0)
             and np.array_equal(prob.argmax(2), pred[:, :m]) and prob[0].tobytes() == prob[1].tobytes(),
             'saved sample/final argmax mismatch: ' + scene)
        for index, variant in enumerate(VARIANTS, 2):
            if chosen[variant]['alpha'] == 0:
                need(prob[index].tobytes() == prob[0].tobytes(), 'alpha zero probability sample')
            sample_invalid = [i for i in invalid if i < m]
            need(np.array_equal(prob[index, sample_invalid].view(np.uint32), prob[0, sample_invalid].view(np.uint32)),
                 'invalid probability fallback')
        if n <= 16:
            need(sys.byteorder == 'little' and all(hashlib.sha256(np.ascontiguousarray(prob[i]).tobytes()).hexdigest()
                 == hashes[branch] for i, branch in enumerate(BRANCHES)), 'complete small-scene probability hash')
    for variant in VARIANTS:
        hashes = checks.get('probability_sha256', {})
        if chosen[variant]['alpha'] == 0:
            need(np.array_equal(pred[BRANCHES.index(variant)], pred[0])
                 and hashes.get(variant) == hashes.get('source'), 'alpha zero source identity')
    return pred, dict(invalid_feature_count=count, probability_sha256=hashes,
                      independently_rechecked_sample_points=min(16, n), full_probability_saved=False)


def verify_predictions(ref, root, expected, plan, inputs, seed, chosen, source_identity, check):
    path = ref.sealed_path(root, 'prediction_seal.json'); bind(path, expected); seal = read_json(path)
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == seed and tuple(seal.get('branches', ())) == BRANCHES
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True
         and seal.get('inputs') == inputs and isinstance(rows, list) and isinstance(files, dict)
         and all(isinstance(r, dict) for r in rows)
         and [r.get('scene') for r in rows] == [r['scene'] for r in plan['scenes']], 'prediction seal identity')
    expected_files = {'runtime.json', 'input_identity.json', 'cost.json'}
    for row, plan_row in zip(rows, plan['scenes']):
        scene = plan_row['scene']; paths = dict(prediction='predictions_' + scene + '.npz',
            sample='sample_' + scene + '.npz', checks='checks_' + scene + '.json')
        need(type(row.get('points')) is int and row['points'] == plan_row['points'] and row.get('paths') == paths
             and isinstance(row.get('sha256'), dict) and set(row['sha256']) == set(paths)
             and all(row['sha256'][k] == files.get(v) for k, v in paths.items()), 'prediction file binding: ' + scene)
        expected_files.update(paths.values())
    need(set(files) == expected_files, 'prediction members'); check_inventory(root, 'prediction_seal.json', files)
    verify_files(ref, root, 'prediction_seal.json', seal, expected, check)
    summary, summary_sha = checked_summary(ref, root, 'full', 'prediction_seal_sha256', expected)
    need(summary.get('seed') == seed and summary.get('scene_count') == SCENE_COUNT
         and summary.get('regis') == source_identity['regis']
         and summary.get('source_ledger_sha256') == source_identity['source_ledger_sha256']
         and summary.get('plan_sha256') == inputs['plan']
         and summary.get('support_seal_sha256') == inputs['support_seal']
         and summary.get('selection_seal_sha256') == inputs['selection_seal']
         and summary.get('fit_count') == summary.get('closed_form_solve_count') == summary.get('temperature_fit_count') == 0
         and summary.get('source_model_forward_executed') is True and type(summary.get('source_forward_fragment_calls')) is int
         and summary['source_forward_fragment_calls'] >= SCENE_COUNT
         and summary.get('source_forward_attempted') == summary['source_forward_fragment_calls']
         and summary.get('evaluation_performed') is False and summary.get('formal_eligible') is False
         and summary.get('automatic_next_stage') is False, 'prediction summary')
    identity = read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == seed
         and identity.get('source_model_state_sha256') == source_identity['model_state_sha256']
         and identity.get('regis') == source_identity['regis'] and identity.get('shot') == 5
         and identity.get('source_model_saw_support') is True and identity.get('support_point_labels_read') is False
         and identity.get('support_registration_metadata_read') is True and identity.get('query_labels_read') is False
         and identity.get('shared_source_extraction_for_all_branches') is True
         and identity.get('historical_validation_exposure') is True and identity.get('blind_test') is False, 'prediction input identity')
    cost = read_json(ref.sealed_path(root, 'cost.json')); runtime = read_json(ref.sealed_path(root, 'runtime.json'))
    need(cost.get('query_labels_read') is False and cost.get('source_model_update_count') == 0
         and cost.get('fit_count') == cost.get('closed_form_solve_count') == cost.get('temperature_fit_count') == 0
         and cost.get('amp') is False and cost.get('tf32') is False and cost.get('full_probability_saved') is False
         and cost.get('source_forward_fragment_calls') == summary['source_forward_fragment_calls']
         and runtime.get('inference_seed') == seed and runtime.get('source_model_forward_executed') is True
         and runtime.get('cpu_threads') == 4 and runtime.get('amp') is False and runtime.get('tf32') is False,
         'prediction runtime/cost identity')
    cost_rows = cost.get('scenes')
    need(isinstance(cost_rows, list) and len(cost_rows) == SCENE_COUNT
         and all(c.get('scene') == r['scene'] and c.get('source_model_state_before') == source_identity['model_state_sha256']
                 and c.get('source_model_state_after') == source_identity['model_state_sha256'] and type(c.get('source_forward_fragment_calls')) is int
                 and c['source_forward_fragment_calls'] > 0 for c, r in zip(cost_rows, rows))
         and sum(c['source_forward_fragment_calls'] for c in cost_rows) == summary['source_forward_fragment_calls'], 'per-scene model identity')
    predictions, diagnostics = [], {}
    for row, plan_row in zip(rows, plan['scenes']):
        check(); pred, diagnostic = scene_predictions(ref, root, row, plan_row, seed, chosen)
        predictions.append(pred); diagnostics[row['scene']] = diagnostic
    return seal, summary, summary_sha, predictions, diagnostics, cost


def comparisons(index):
    if index == 4:
        return {'vs_source': 0, 'vs_zero_update': 1, 'vs_linear': 2, 'vs_random_linear': 3}
    return {'vs_source': 0}


def comparison(ref, current, previous, changes, reference):
    return dict(reference_branch=BRANCHES[reference], delta_pp={key: None if current[key] is None or previous[key] is None
                else current[key] - previous[key] for key in ref.METRICS}, transition=changes)


def evaluate(ref, plan, predictions, source_identity, mark_target, check):
    rows = plan['scenes']
    need(len(rows) == SCENE_COUNT and len(predictions) == len(SEEDS)
         and all(len(run) == SCENE_COUNT for run in predictions), 'two complete prediction sets required')
    for index, row in enumerate(rows):
        need(all(p[index].dtype == np.uint8 and p[index].shape == (5, row['points'])
                 and np.all(p[index] < CLASSES) for p in predictions), 'resident prediction axes')
    scene_cm = np.zeros((len(SEEDS), SCENE_COUNT, len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    records, identities = [{} for _ in SEEDS], {}
    totals = [[{key: None for key in comparisons(i)} for i in range(5)] for _ in SEEDS]
    for scene_index, row in enumerate(rows):
        check(); scene, n = row['scene'], row['points']; tick = time.monotonic()
        mark_target(); target, identities[scene] = ref.read_target(plan['data_root'], scene, np.arange(n, dtype=np.int64))
        for seed_index, run in enumerate(predictions):
            pred = run[scene_index]; cms = [ref.confusion(pred[i], target) for i in range(5)]
            scene_cm[seed_index, scene_index] = cms; metrics = [ref.summarize(cm) for cm in cms]; arms = {}
            for index, branch in enumerate(BRANCHES):
                compare = {}
                for key, previous in comparisons(index).items():
                    changes = ref.transition(pred[index], pred[previous], target)
                    compare[key] = comparison(ref, metrics[index], metrics[previous], changes, previous)
                    if totals[seed_index][index][key] is None:
                        totals[seed_index][index][key] = changes.copy()
                    else:
                        for field, value in changes.items(): totals[seed_index][index][key][field] += value
                arms[branch] = dict(metrics=metrics[index], comparisons=compare)
            records[seed_index][scene] = dict(n_points=n, target_present=ref.coverage(cms[0], n), branches=arms,
                                               elapsed_seconds=time.monotonic() - tick)
    total_cm = scene_cm.sum(axis=1); runs = {}
    for seed_index, seed in enumerate(SEEDS):
        need(total_cm[seed_index, 0].sum() > 0 and all(int(cm.sum()) == int(total_cm[seed_index, 0].sum())
             for cm in total_cm[seed_index]), 'empty or inconsistent target counts')
        metrics = [ref.summarize(cm) for cm in total_cm[seed_index]]
        aggregate = {branch: dict(metrics=metrics[index], comparisons={
            key: comparison(ref, metrics[index], metrics[previous], totals[seed_index][index][key], previous)
            for key, previous in comparisons(index).items()}) for index, branch in enumerate(BRANCHES)}
        leave_one = {}
        for index, row in enumerate(rows):
            check(); remaining = [ref.summarize(cm) for cm in total_cm[seed_index] - scene_cm[seed_index, index]]
            leave_one[row['scene']] = {branch: dict(metrics={key: remaining[i][key] for key in ref.METRICS},
                delta_pp_vs_source={key: None if remaining[i][key] is None or remaining[0][key] is None
                                    else remaining[i][key] - remaining[0][key] for key in ref.METRICS})
                                    for i, branch in enumerate(BRANCHES)}
        linear = max(('linear', 'random_linear'), key=lambda name: aggregate[name]['metrics']['hm'])
        strongest_hm = aggregate[linear]['metrics']['hm']
        gates = {}
        for branch in VARIANTS:
            m = aggregate[branch]['metrics']; source = aggregate['source']['metrics']
            gates[branch] = dict(hm_delta_pp=m['hm'] - source['hm'], base_delta_pp=m['base_iou'] - source['base_iou'],
                hm_pass=m['hm'] >= source['hm'] + .5, base_pass=m['base_iou'] >= source['base_iou'] - .3,
                overall_pass=m['hm'] >= source['hm'] + .5 and m['base_iou'] >= source['base_iou'] - .3)
        gates['primary_candidate'] = dict(branch='linear', overall_pass=gates['linear']['overall_pass'])
        relu_delta = aggregate['random_relu']['metrics']['hm'] - strongest_hm
        gates['random_relu_extra'] = dict(strongest_linear_branch=linear, strongest_linear_hm=strongest_hm,
            hm_delta_pp=relu_delta, extra_pass=relu_delta >= .3,
            overall_and_extra_pass=gates['random_relu']['overall_pass'] and relu_delta >= .3)
        runs[str(seed)] = dict(aggregate=aggregate, per_scene=records[seed_index], leave_one_scene=leave_one, gates=gates,
                               target_present=ref.coverage(total_cm[seed_index, 0], sum(r['points'] for r in rows)))
    means = {branch: {key: sum(runs[str(seed)]['aggregate'][branch]['metrics'][key] for seed in SEEDS) / len(SEEDS)
                     if all(runs[str(seed)]['aggregate'][branch]['metrics'][key] is not None for seed in SEEDS) else None
                     for key in ref.METRICS} for branch in BRANCHES}
    result = dict(schema_version=1, stage='regis{}_full_inference_rng2'.format(source_identity['regis']),
        regis=source_identity['regis'], source_ledger_sha256=source_identity['source_ledger_sha256'],
        primary_candidate='linear', controls=['random_linear', 'random_relu'], scenes=[r['scene'] for r in rows],
        branches=list(BRANCHES), runs=runs, mean_across_inference_rng_seeds=means, target_identity=identities,
        class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
        raw_class_id_semantics='segment200 contiguous index, not NYU ID', zero_union_policy='zero_iou_in_all_class_macro',
        main_metric_policy='sum 57x57 scene confusion matrices before fixed 12/45 macro IoU and HM; never average scene HM',
        leave_one_scope='one scan, not one physical room', predictions_fully_sealed_before_target_read=True,
        labels_used_only_for_evaluation=True, training_model_count=1, support_registration=source_identity['regis'],
        protocol_context='new protocol after historical regis1/regis2 result exposure; no query tuning',
        inference_rng_seeds=list(SEEDS), historical_validation_exposure=True, blind_test=False,
        source_model_update_count=0, evaluation_fit_count=0, query_fit_count=0, evaluation_model_forward_count=0,
        auto_select_branch=False, full_probability_saved=False, full_probability_independently_verifiable=False,
        probability_hash_scope='recorded streaming full-array digests only; saved samples are independently checked',
        gate_policy='primary raw linear per seed: HM >= source + 0.5 pp and Base >= source - 0.3 pp; ReLU extra HM >= max(linear, random_linear) + 0.3 pp',
        device='cpu')
    return result, scene_cm, total_cm


class Terminal:
    def __init__(self, out, started):
        self.out = out; self.started = started; self.expired = threading.Event(); self.finished = threading.Event()
        self.labels_read = False; self.target_scenes = 0; self.verified_prediction_scenes = 0

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= INNER_SECONDS:
            self.expired.set(); raise TimeoutError('regis345 CPU evaluation inner budget exhausted')

    def mark_target(self):
        self.check(); self.labels_read = True; self.target_scenes += 1

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', query_labels_read=self.labels_read,
                    target_scenes_attempted=self.target_scenes, elapsed_seconds=time.monotonic()-self.started,
                    cleanup_incomplete=True))
            finally:
                os._exit(2)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--regis', required=True, type=int, choices=(3, 4, 5))
    for key in ('source-ledger', 'source-ledger-sha256', 'plan-sha256', 'support-worker-sha256',
                'seed06-dir', 'seed07-dir', 'seed06-seal-sha256', 'seed07-seal-sha256', 'support-dir',
                'support-seal-sha256', 'selection-dir', 'selection-seal-sha256', 'prediction-worker',
                'prediction-worker-sha256', 'plan', 'protocol', 'reference-evaluator', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def execute(args, terminal):
    out, check = terminal.out, terminal.check
    need(valid_sha(args.support_worker_sha256), 'invalid support worker SHA-256')
    source_identity = load_source_ledger(args.source_ledger, args.source_ledger_sha256, args.regis)
    paths = ((args.plan, args.plan_sha256), (args.protocol, source_identity['protocol_sha256']),
             (args.source_ledger, args.source_ledger_sha256), (args.reference_evaluator, REFERENCE_SHA),
             (args.prediction_worker, args.prediction_worker_sha256), (__file__, args.worker_sha256))
    dirs = (args.seed06_dir, args.seed07_dir); seal_shas = (args.seed06_seal_sha256, args.seed07_seal_sha256)
    need(not overlaps(*dirs), 'prediction directories must be distinct')
    for path in list(dirs) + [args.support_dir, args.selection_dir, DATA_ROOT] + [p for p, _ in paths]:
        need(not overlaps(out, path), 'output overlaps input: ' + str(path))
    for path, digest in paths: check(); bind(path, digest)
    ref = load_reference(args.reference_evaluator); plan = validate_plan(args.plan, args.plan_sha256, source_identity)
    support, support_summary, support_summary_sha, source, labels, rooms = verify_support(
        ref, args.support_dir, args.support_seal_sha256, plan, source_identity, args.support_worker_sha256, check)
    select_inputs = selection_inputs(args.prediction_worker_sha256, args.support_seal_sha256, args.plan_sha256, source_identity)
    selection, select_summary, select_summary_sha, selection_data, chosen = verify_selection(
        ref, args.selection_dir, args.selection_seal_sha256, select_inputs, (source, labels, rooms), source_identity, check)
    del source, labels, rooms
    prediction_inputs = dict(select_inputs, selection_seal=args.selection_seal_sha256)
    seals, summaries, summary_shas, predictions, diagnostics, pred_costs = [], [], [], [], [], []
    for root, expected, seed in zip(dirs, seal_shas, SEEDS):
        seal, summary, summary_sha, pred, diag, cost = verify_predictions(
            ref, root, expected, plan, prediction_inputs, seed, chosen, source_identity, check)
        seals.append(seal); summaries.append(summary); summary_shas.append(summary_sha)
        predictions.append(pred); diagnostics.append(diag); pred_costs.append(cost)
        terminal.verified_prediction_scenes += len(pred)
    def recheck():
        for root, seal, expected, summary_sha in zip(dirs, seals, seal_shas, summary_shas):
            verify_files(ref, root, 'prediction_seal.json', seal, expected, check)
            bind(ref.sealed_path(root, 'summary.json'), summary_sha)
        for root, name, seal, expected, summary_sha in (
                (args.support_dir, 'support_seal.json', support, args.support_seal_sha256, support_summary_sha),
                (args.selection_dir, 'selection_seal.json', selection, args.selection_seal_sha256, select_summary_sha)):
            verify_files(ref, root, name, seal, expected, check); bind(ref.sealed_path(root, 'summary.json'), summary_sha)
        for path, digest in paths: check(); bind(path, digest)
    recheck()
    result, scene_cm, total_cm = evaluate(ref, plan, predictions, source_identity, terminal.mark_target, check)
    recheck()
    for identity in result['target_identity'].values(): check(); bind(identity['path'], identity['sha256_after'])
    for index, seed in enumerate(SEEDS):
        for scene, diagnostic in diagnostics[index].items():
            result['runs'][str(seed)]['per_scene'][scene]['prediction_diagnostics'] = diagnostic
    result.update(prediction_seal_sha256=dict(zip(map(str, SEEDS), seal_shas)),
                  prediction_summary_sha256=dict(zip(map(str, SEEDS), summary_shas)), prediction_inputs=prediction_inputs,
                  support_seal_sha256=args.support_seal_sha256, support_summary_sha256=support_summary_sha,
                  selection_seal_sha256=args.selection_seal_sha256, selection_summary_sha256=select_summary_sha,
                  selection=selection_data, prediction_cost=dict(zip(map(str, SEEDS), pred_costs)),
                  support_cost=read_json(ref.sealed_path(args.support_dir, 'cost.json')),
                  selection_cost=read_json(ref.sealed_path(args.selection_dir, 'cost.json')),
                  support_fit_count=support_summary['fit_count'], selection_fit_count=select_summary['fit_count'],
                  selection_temperature_fit_count=select_summary['temperature_fit_count'],
                  prediction_worker_sha256=args.prediction_worker_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                  evaluator_sha256=args.worker_sha256, elapsed_seconds=time.monotonic()-terminal.started)
    write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm, seeds=np.asarray(SEEDS, dtype=np.int64),
                 scenes=np.asarray([r['scene'] for r in plan['scenes']]), branches=np.asarray(BRANCHES))
        stream.flush(); os.fsync(stream.fileno())
    identity = dict(regis=args.regis, source_ledger_sha256=args.source_ledger_sha256,
        source_ledger_entry=source_identity, plan_sha256=args.plan_sha256, protocol_sha256=source_identity['protocol_sha256'],
        model_state_sha256=source_identity['model_state_sha256'], checkpoint_sha256=source_identity['checkpoint_sha256'],
        config_sha256=source_identity['config_sha256'], registration_sha256=source_identity['registration_sha256'],
        support_worker_sha256=args.support_worker_sha256,
        support_seal_sha256=args.support_seal_sha256, selection_seal_sha256=args.selection_seal_sha256,
        prediction_seal_sha256=dict(zip(map(str, SEEDS), seal_shas)), prediction_summary_sha256=dict(zip(map(str, SEEDS), summary_shas)),
        support_summary_sha256=support_summary_sha, selection_summary_sha256=select_summary_sha,
        prediction_worker_sha256=args.prediction_worker_sha256, evaluator_sha256=args.worker_sha256,
        reference_evaluator_sha256=REFERENCE_SHA, prediction_inputs=prediction_inputs)
    write_json(out / 'input_identity.json', identity)
    cost = dict(device='cpu', cpu_threads=4, inner_budget_seconds=INNER_SECONDS, outer_budget_seconds=OUTER_SECONDS,
        elapsed_before_seal_seconds=time.monotonic()-terminal.started, verified_prediction_scenes=terminal.verified_prediction_scenes,
        target_scenes_attempted=terminal.target_scenes, query_labels_read=terminal.labels_read,
        evaluation_fit_count=0, query_fit_count=0, evaluation_model_forward_count=0, source_model_update_count=0,
        support_fit_count=support_summary['fit_count'], selection_fit_count=select_summary['fit_count'],
        selection_temperature_fit_count=select_summary['temperature_fit_count'])
    write_json(out / 'cost.json', cost)
    summary = dict(status='completed', completed=True, engineering_passed=True, evaluation_performed=True,
        stage='regis{}_full_inference_rng2'.format(args.regis), regis=args.regis,
        source_ledger_sha256=args.source_ledger_sha256, primary_candidate='linear',
        scene_count=SCENE_COUNT, inference_rng_seeds=list(SEEDS),
        verified_prediction_scenes=terminal.verified_prediction_scenes, target_scenes_attempted=terminal.target_scenes,
        query_labels_read=True, historical_validation_exposure=True, blind_test=False, training_model_count=1,
        evaluation_fit_count=0, evaluation_model_forward_count=0, source_model_update_count=0,
        aggregate={str(seed): result['runs'][str(seed)]['aggregate'] for seed in SEEDS},
        gates={str(seed): result['runs'][str(seed)]['gates'] for seed in SEEDS},
        mean_across_inference_rng_seeds=result['mean_across_inference_rng_seeds'],
        prediction_seal_sha256=identity['prediction_seal_sha256'], support_seal_sha256=args.support_seal_sha256,
        selection_seal_sha256=args.selection_seal_sha256, elapsed_seconds=time.monotonic()-terminal.started)
    write_json(out / 'results_summary.json', summary)
    check(); names = ('evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json')
    seal = dict(schema_version=1, status='sealed', stage='regis{}_full_inference_rng2'.format(args.regis),
                regis=args.regis, source_ledger_sha256=args.source_ledger_sha256, inputs=identity,
                files={name: sha(out / name) for name in names}, query_labels_read=True)
    write_json(out / 'evaluation_seal.json', seal)
    for name, digest in seal['files'].items(): check(); bind(out / name, digest)
    seal_sha = sha(out / 'evaluation_seal.json')
    write_json(out / 'summary.json', dict(summary, evaluation_seal_sha256=seal_sha))
    return seal_sha


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required')
    for path in (args.seed06_dir, args.seed07_dir, args.support_dir, args.selection_dir, args.plan, args.protocol,
                 args.source_ledger, args.prediction_worker, args.reference_evaluator, __file__, DATA_ROOT):
        need(not overlaps(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, _ENTRY if argv is None else time.monotonic())
    timer = threading.Timer(max(.001, INNER_SECONDS-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); error = None; result_sha = None
    try:
        terminal.check(); result_sha = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('regis345 CPU evaluation inner budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        failure = dict(status='timeout' if isinstance(error, TimeoutError) else 'failed', completed=False,
            engineering_passed=False, evaluation_performed=False, query_labels_read=terminal.labels_read,
            regis=args.regis, source_ledger_sha256=args.source_ledger_sha256,
            verified_prediction_scenes=terminal.verified_prediction_scenes, target_scenes_attempted=terminal.target_scenes,
            elapsed_seconds=time.monotonic()-terminal.started, evaluation_fit_count=0, evaluation_model_forward_count=0,
            error=dict(type=type(error).__name__, message=str(error),
                       traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__))))
        write_json(out / 'failure_cost.json', failure)
        write_json(out / 'summary.json', failure, replace=(out / 'summary.json').exists())
    finally:
        timer.cancel(); terminal.finished.set()
    if error is None:
        print(json.dumps(dict(status='completed', evaluation_seal_sha256=result_sha, output=str(out))), flush=True)
        return 0
    return 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
