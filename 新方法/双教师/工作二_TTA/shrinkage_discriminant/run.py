#!/usr/bin/env python3
"""Fixed support-only shared-shrinkage selection and cache inference."""
import time
_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

OLD_SEAL = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
CACHE_WORKER = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
PROTOCOL = '48f294df6dcaf0bb51e99c22a9d529e83c793a6906aecdd64a9327f8445c8ce5'
RUNTIME_WORKER = '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
SOURCE_SEAL_SHA = 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
CALIBRATION_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RIDGE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
MODEL = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
CHECKPOINT = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
CONFIG = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
REGISTRATION = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
EXTRACTOR = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CACHES = {'smoke': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
          'dev12': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
          'dev24': 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'}
BRANCHES = ('source', 'zero_update', 'original_linear', 'shrinkage_lda', 'isotropic_lda', 'support_selected')
OLD_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
SELECT_FILES = OLD_FILES.copy()
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'selection_seal.json', 'prediction_seal.json', 'timeout.json', 'failure_cost.json'}
BUDGETS = {'select': (600, 630), 'smoke': (120, 150), 'dev12': (600, 630), 'dev24': (1200, 1230)}
RIDGES = {0.01: 'l0p01', 0.1: 'l0p1', 1.: 'l1'}


def need(value, message):
    if not bool(value): raise ValueError(message)


def sha(path):
    d = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): d.update(block)
    return d.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), 'invalid SHA')
    need(sha(path) == expected, 'SHA mismatch: ' + str(path))


def read_json(path):
    with Path(path).open(encoding='utf-8') as f: return json.load(f)


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    if replace: os.replace(target, path)


def write_npz(path, values):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in values.values()), 'unsafe NPZ')
    with Path(path).open('xb') as f: np.savez(f, **values); f.flush(); os.fsync(f.fileno())


def module_at(path, expected, name):
    bind(path, expected); spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'module import specification')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); bind(path, expected)
    return module


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def probabilities(p, n):
    need(p.dtype == np.float32 and p.shape == (n, 57) and np.isfinite(p).all()
         and np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0), 'probability schema')


def validate_models(selection, models):
    need(selection.get('projection_sha256') == W_SHA and selection.get('query_labels_read') is False
         and selection.get('source_model_saw_support') is True and selection.get('selection_is_unbiased_evaluation') is False,
         'old selection metadata')
    w = models['W']
    need(w.dtype == np.float64 and w.shape == (256, 512) and np.isfinite(w).all()
         and hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest() == W_SHA, 'projection identity')
    for variant, dim in (('linear', 256), ('random_relu', 512)):
        item = selection['variants'][variant]; b = models[variant + '_B']
        need(item['alpha'] in (0.05, 0.1, 0.2, 0.4) and item['lambda_rel'] in RIDGES
             and isinstance(item['temperature'], (int, float)) and np.isfinite(item['temperature']) and item['temperature'] > 0,
             'old chosen alpha/lambda/temperature')
        flag = models[variant + '_fitted']; penalty = models[variant + '_lambda_abs']; residual = models[variant + '_residual']
        need(flag.shape == () and flag.dtype == np.bool_ and bool(flag)
             and b.dtype == np.float64 and b.shape == (dim, 57) and np.isfinite(b).all()
             and penalty.shape == residual.shape == () and penalty.dtype == residual.dtype == np.float64
             and np.isfinite(penalty) and float(penalty) > 0 and np.isfinite(residual) and 0 <= float(residual) <= 1e-8,
             'old fitted model identity')


def verify_old(root, expected, ref, check, read_oof):
    need(expected == OLD_SEAL, 'old selection external root mismatch')
    path = ref.safe_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and set(seal['files']) == OLD_FILES, 'old selection seal')
    inputs = seal['inputs']
    need(inputs.get('reference_worker') == '5b5a921a3f0755308dab1935f705344b7db4850e211a36fdb639a42728768e92'
         and inputs.get('worker') == '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
         and inputs.get('protocol') == '6fb6ac3ac39ea08a65db84b959ff896da3d47e0c93f8b8c80f562fe349395e20'
         and inputs.get('source_cache') == CACHES['dev12'], 'old producer identity')
    if not read_oof:
        bind(path, expected)
        return seal, None, None, None
    for name in OLD_FILES:
        check(); bind(ref.safe_path(root, name), seal['files'][name])
    selected = read_json(ref.safe_path(root, 'selection.json'))
    models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    validate_models(selected, models)
    oof = ref.checked_npz(ref.safe_path(root, 'support_oof.npz'), seal['files']['support_oof.npz'])
    bind(path, expected); return seal, selected, models, oof


def validate_oof(oof):
    n = len(oof['row_index']); ids, scenes, rooms, labels, weights = (oof[k] for k in ('point_id', 'scene', 'room', 'label', 'weight'))
    need(n == 7135 and oof['row_index'].dtype == np.int64 and np.array_equal(oof['row_index'], np.arange(n, dtype=np.int64))
         and ids.dtype == np.int64 and ids.shape == (n,) and np.all(ids >= 0)
         and scenes.dtype.kind == rooms.dtype.kind == 'U' and scenes.shape == rooms.shape == (n,)
         and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes)
         and np.array_equal(rooms, np.asarray([str(s)[:9] for s in scenes]))
         and len(set(zip(scenes.tolist(), ids.tolist()))) == n, 'support OOF row identity')
    need(labels.shape == (n,) and labels.dtype.kind in 'iu' and np.array_equal(np.unique(labels), np.arange(57))
         and weights.dtype == np.float64 and weights.shape == (n,) and np.isfinite(weights).all() and np.all(weights > 0), 'OOF labels/weights')
    expected = np.empty(n, dtype=np.float64)
    for cls in range(57):
        rs = np.unique(rooms[labels == cls]); need(len(rs) >= 2, 'support physical room coverage')
        for room in rs:
            mask = (labels == cls) & (rooms == room); expected[mask] = 1. / (57 * len(rs) * int(mask.sum()))
    need(np.allclose(weights, expected, rtol=0, atol=1e-15) and abs(float(weights.sum()) - 1) <= 1e-12, 'OOF weighting')
    probabilities(oof['source_prob'], n)
    need(np.all(oof['source_prob'][np.arange(n), labels] > 0), 'support target probability')
    for variant in ('linear', 'random_linear', 'random_relu'):
        for suffix in RIDGES.values():
            s = oof[variant + '_score_' + suffix]
            need(s.dtype == np.float64 and s.shape == (n, 57) and np.isfinite(s).all(), 'OOF score schema')


def selection_inputs(args, old):
    return dict(core=args.core_sha256, protocol=args.protocol_sha256, worker=args.worker_sha256,
                cache_worker=CACHE_WORKER, runtime_worker=RUNTIME_WORKER, old_selection_seal=OLD_SEAL,
                old_selection_files=old['files'], old_selection_inputs=old['inputs'], source_support=SOURCE_SHA,
                source_support_seal=SOURCE_SEAL_SHA, bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA)


def validate_new_selection(selection, models, inputs):
    variants = selection['variants']
    need(set(variants) == {'raw', 'shrinkage', 'isotropic'}
         and selection.get('old_models_sha256') == inputs['old_selection_files']['models.npz']
         and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False
         and selection.get('query_labels_read') is False and selection.get('projection_sha256') == W_SHA
         and selection.get('fit_count') == 573 + sum(variants[v]['alpha'] > 0 for v in ('shrinkage', 'isotropic'))
         and selection.get('temperature_fit_count') == 3, 'selection metadata')
    grid = selection['grid']
    expected = {(None, None, 0.)} | {(('isotropic' if r == 1. else 'shrinkage'), r, a)
                                       for r in RIDGES for a in (.05, .1, .2, .4)}
    keys = [(x['variant'], x['rho'], x['alpha']) for x in grid]
    need(len(grid) == 13 and len(set(keys)) == 13 and set(keys) == expected
         and all(np.isfinite(x['nll']) for x in grid), 'global grid')
    base = next(x for x in grid if x['alpha'] == 0.)
    need(base['temperature'] is None, 'source temperature')
    minimum = min(x['nll'] for x in grid)
    best = base if base['nll'] - minimum <= 1e-12 else min(
        (x for x in grid if x['nll'] <= minimum + 1e-12), key=lambda x: (x['alpha'], -(x['rho'] or 0.)))
    need(selection['winner'] == best and abs(selection['baseline_nll']-base['nll']) <= 1e-10
         and abs(selection['selected_nll']-best['nll']) <= 1e-10
         and abs(selection['improvement']-(base['nll']-best['nll'])) <= 1e-10, 'global selection')
    if best['alpha']:
        need(all(variants[best['variant']][k] == best[k] for k in ('rho', 'temperature', 'alpha')),
             'global winner differs from local')
    w = models['W']
    need(w.dtype == np.float64 and w.shape == (256, 512) and np.isfinite(w).all()
         and hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest() == W_SHA, 'projection identity')
    raw = variants['raw']; rb = models['raw_B']; rf = models['raw_fitted']
    need(raw['alpha'] in (.05, .1, .2, .4) and raw['lambda_rel'] in RIDGES
         and np.isfinite(raw['temperature']) and raw['temperature'] > 0
         and rb.dtype == np.float64 and rb.shape == (256, 57) and np.isfinite(rb).all()
         and rf.dtype == np.bool_ and rf.shape == () and bool(rf), 'raw model')
    for key in ('raw_lambda_abs', 'raw_residual'):
        a = models[key]; need(a.dtype == np.float64 and a.shape == () and np.isfinite(a), 'raw scalar')
    need(models['raw_lambda_abs'] > 0 and 0 <= models['raw_residual'] <= 1e-8, 'raw residual')
    for variant, rhos in (('shrinkage', (.01, .1)), ('isotropic', (1.,))):
        row = variants[variant]; local_grid = row['grid']
        expected_local = {(None, 0.)} | {(r, a) for r in rhos for a in (.05, .1, .2, .4)}
        keys = [(x['rho'], x['alpha']) for x in local_grid]
        need(len(keys) == len(expected_local) and len(set(keys)) == len(keys) and set(keys) == expected_local,
             'local grid inventory')
        for candidate in local_grid:
            matches = [x for x in grid if x['variant'] == (None if candidate['alpha'] == 0 else variant)
                       and x['rho'] == candidate['rho'] and x['alpha'] == candidate['alpha']]
            need(len(matches) == 1 and candidate['temperature'] == matches[0]['temperature']
                 and abs(candidate['nll']-matches[0]['nll']) <= 1e-10, 'local grid mismatch')
        local_base = next(x for x in local_grid if x['alpha'] == 0.)
        local_min = min(x['nll'] for x in local_grid)
        local_best = local_base if local_base['nll']-local_min <= 1e-12 else min(
            (x for x in local_grid if x['nll'] <= local_min+1e-12), key=lambda x: (x['alpha'], -(x['rho'] or 0.)))
        need(all(row[k] == local_best[k] for k in ('alpha', 'rho', 'temperature'))
             and abs(row['baseline_nll']-local_base['nll']) <= 1e-10
             and abs(row['selected_nll']-local_best['nll']) <= 1e-10
             and abs(row['improvement']-(local_base['nll']-local_best['nll'])) <= 1e-10, 'local selection')
        fitted = models[variant+'_fitted']
        need(fitted.dtype == np.bool_ and fitted.shape == () and bool(fitted) == (row['alpha'] != 0.), 'fitted flag')
        for key in ('B', 'bias', 'mu', 'tau', 'rho', 'residual'):
            value = models[variant+'_'+key]
            need(value.dtype == np.float64 and np.isfinite(value).all(), 'model array')
            if not bool(fitted): need(value.size == 0, 'unfitted model must be empty')
        if bool(fitted):
            need(models[variant+'_B'].shape == (256, 57) and models[variant+'_bias'].shape == (57,)
                 and models[variant+'_mu'].shape == (57, 256)
                 and all(models[variant+'_'+k].shape == () for k in ('tau', 'rho', 'residual'))
                 and models[variant+'_tau'] > 0 and models[variant+'_rho'] == row['rho']
                 and 0 <= models[variant+'_residual'] <= 1e-8, 'fitted model')


def verify_selection(root, expected, inputs, ref, check):
    path = ref.safe_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and seal.get('inputs') == inputs
         and set(seal['files']) == SELECT_FILES, 'new selection seal identity')
    for name, digest in seal['files'].items():
        if name != 'support_oof.npz': check(); bind(ref.safe_path(root, name), digest)
    selection = read_json(ref.safe_path(root, 'selection.json'))
    models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    validate_new_selection(selection, models, inputs)
    bind(path, expected); return selection, models, seal


def verify_cache(root, expected, stage, ref, check):
    need(expected == CACHES[stage], 'fixed cache external root mismatch')
    path = ref.safe_path(root, 'cache_seal.json'); bind(path, expected); seal = read_json(path)
    count = 24 if stage == 'dev24' else 12; names = seal['scene_list']; records = seal['scenes']; identity = seal['input_identity']
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('cache_kind') == 'source_val_development' and seal.get('scene_count') == count
         and len(names) == len(set(names)) == count and names == sorted(names)
         and all(re.fullmatch(r'scene\d{4}_\d{2}', x) for x in names)
         and (stage == 'dev24' or 'scene0081_00' in names)
         and [r['scene'] for r in records] == names and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False and seal.get('formal_eligible') is False, 'cache inventory')
    fixed = dict(extractor_sha256=EXTRACTOR, config_sha256=CONFIG, checkpoint_sha256=CHECKPOINT,
                 registration_sha256=REGISTRATION, model_state_sha256=MODEL, source_seed=20261106, split='val')
    need(all(identity.get(k) == v for k, v in fixed.items()) and seal.get('input_identity_sha256') == ref.json_sha(identity)
         and seal.get('model_state_before') == seal.get('model_state_after') == MODEL
         and seal.get('rng_backend_before') is not None and seal.get('rng_backend_before') == seal.get('rng_backend_after'), 'cache source identity')
    files = seal['files']; inventory = {'runtime.json'} | {'scenes/'+s+'/'+f for s in names for f in ('query.npz', 'commit.json')}
    need(set(files) == inventory, 'cache member inventory')
    runtime_path = ref.safe_path(root, 'runtime.json'); bind(runtime_path, files['runtime.json']); runtime = read_json(runtime_path)
    need(runtime.get('model_state_sha256') == MODEL and runtime.get('source_seed') == 20261106
         and runtime.get('labels_read') is False and runtime.get('initial') == seal['rng_backend_before'], 'cache runtime identity')
    for row in records:
        check(); scene = row['scene']; prefix = 'scenes/'+scene+'/'; n = row['points']
        need(type(n) is int and n > 0 and files[prefix+'query.npz'] == row['query_sha256']
             and files[prefix+'commit.json'] == row['commit_sha256'], 'cache record')
        q = ref.safe_path(root, prefix+'query.npz'); c = ref.safe_path(root, prefix+'commit.json')
        need(q.stat().st_size == row['query_bytes'], 'cache query size'); bind(q, row['query_sha256']); bind(c, row['commit_sha256'])
        commit = read_json(c); checks = commit['extractor_checks']
        need(commit.get('status') == 'committed' and commit.get('scene') == scene and commit.get('physical_room') == scene[:9]
             and commit.get('split') == 'val' and commit.get('points') == n and commit.get('query_bytes') == row['query_bytes']
             and commit.get('query_sha256') == row['query_sha256'] and commit.get('source_seed') == 20261106
             and commit.get('seed') == int(ref.json_sha([20261106, 'val', scene])[:8], 16)
             and commit.get('model_state_sha256') == MODEL and commit.get('labels_read') is False
             and commit.get('query_gt_loaded') is False and commit.get('coord_bitwise_equal') is True
             and checks.get('same_forward') is True and checks.get('query_gt_loaded') is False
             and checks.get('point_id_is_raw_row') is True and checks.get('amp') is False
             and checks.get('scene_seed') == commit['seed'] and checks.get('raw_points') == n
             and checks.get('min_point_visits', 0) >= 1 and checks.get('max_point_visits', 0) >= checks['min_point_visits']
             and commit.get('rng_backend_before') is not None and commit.get('rng_backend_before') == commit.get('rng_backend_after')
             and commit.get('geometry_sha256_before') == commit.get('geometry_sha256_after'), 'cache commit identity')
        bind(c, row['commit_sha256'])
    bind(runtime_path, files['runtime.json']); bind(path, expected); return seal


def run_selection(source, labels, rooms, old_selection, old_models, old_oof, old_seal, core, terminal):
    cal = core.calibration; weights = np.asarray(cal.training_weights(labels, rooms))
    validate_oof(old_oof)
    identity = dict(row_index=source['row_index'], scene=source['scene'], point_id=source['point_id'],
                    label=labels, room=rooms, weight=weights, source_prob=source['prob'])
    for key, value in identity.items():
        other = old_oof[key]
        need(other.dtype == value.dtype and other.shape == value.shape and other.tobytes() == value.tobytes(), 'old OOF identity: '+key)
    raw = old_selection['variants']['linear']; p0 = source['prob']; n = len(labels)
    for row in raw['grid']:
        p = p0 if row['alpha'] == 0 else cal.newmix(p0, old_oof['linear_score_'+RIDGES[row['lambda_rel']]], row['temperature'], row['alpha'])
        need(abs(float(cal.nll(p, labels, weights))-row['nll']) <= 1e-10, 'raw grid NLL mismatch')
    grid = raw['grid']; base = next(r for r in grid if r['alpha'] == 0.)
    need(len(grid) == 13 and {(r['lambda_rel'], r['alpha']) for r in grid} == {(None, 0.)} | {(l, a) for l in RIDGES for a in (.05, .1, .2, .4)}, 'raw grid inventory')
    minimum = min(r['nll'] for r in grid)
    best = base if base['nll'] - minimum <= 1e-12 else min((r for r in grid if r['nll'] <= minimum+1e-12), key=lambda r: (r['alpha'], -(r['lambda_rel'] or 0.)))
    need(all(raw[k] == best[k] for k in ('lambda_rel', 'temperature', 'alpha')) and abs(raw['selected_nll']-best['nll']) <= 1e-10, 'raw tuple mismatch')
    oof = {k: v.copy() for k, v in identity.items()}
    for ridge, suffix in RIDGES.items(): oof['raw_score_'+suffix] = old_oof['linear_score_'+suffix].copy()
    oof['raw_prob'] = np.asarray(cal.newmix(p0, oof['raw_score_'+RIDGES[raw['lambda_rel']]], raw['temperature'], raw['alpha']), dtype=np.float64)
    models = {'W': old_models['W'].copy()}
    for suffix in ('B', 'fitted', 'lambda_abs', 'residual'): models['raw_'+suffix] = old_models['linear_'+suffix].copy()
    terminal.progress('oof_shrinkage'); tick = time.perf_counter()
    def solved(event):
        terminal.fit_count += 1; terminal.oof_fit_count += 1
        terminal.cost.setdefault('oof_solve_events', []).append(event); terminal.check()
    result = core.fit_oof(source['feat'], labels, rooms, device='cpu', on_solve=solved, check=terminal.check)
    terminal.cost['oof_seconds'] = time.perf_counter()-tick
    scores = result['scores_by_rho']; r = len(np.unique(rooms))
    need(r == 191 and result['fit_count'] == 3*r and terminal.oof_fit_count == 3*r
         and set(scores) == set(RIDGES), 'OOF solve inventory')
    for rho, suffix in RIDGES.items():
        a = scores[rho]; need(a.dtype == np.float64 and a.shape == (n, 57) and np.isfinite(a).all(), 'OOF score')
        oof['rho_score_'+suffix] = a
    for key, dtype, shape in (('fold_rooms', None, (r,)), ('fold_mu', np.float64, (r, 57, 256)),
                              ('fold_train_count', np.int64, (r,)), ('fold_tau', np.float64, (r,)),
                              ('fold_residual', np.float64, (r, 3))):
        a = result[key]; need(isinstance(a, np.ndarray) and a.shape == shape and
            (a.dtype.kind == 'U' if dtype is None else a.dtype == dtype), 'fold schema: '+key)
        if dtype == np.float64: need(np.isfinite(a).all(), 'fold finite')
        oof[key] = a
    need(np.array_equal(oof['fold_rooms'], np.unique(rooms)) and
         np.array_equal(oof['fold_train_count'], np.asarray([n-int(np.sum(rooms == room)) for room in np.unique(rooms)], np.int64))
         and np.all(oof['fold_tau'] > 0) and np.all((oof['fold_residual'] >= 0) & (oof['fold_residual'] <= 1e-8)), 'fold diagnostics')
    def temperature(event):
        terminal.temperature_fit_count += 1; terminal.cost.setdefault('temperature_events', []).append(event); terminal.check()
    tick = time.perf_counter(); chosen = core.select_support(p0, scores, labels, rooms, on_temperature=temperature)
    terminal.cost['calibration_seconds'] = time.perf_counter()-tick
    need(terminal.temperature_fit_count == 3 and chosen['temperature_fit_count'] == 3, 'temperature count')
    variants = {'raw': raw}
    for variant in ('shrinkage', 'isotropic'):
        row = dict(chosen['variants'][variant]); prob = np.asarray(row.pop('oof_prob'), dtype=np.float64)
        need(isinstance(prob, np.ndarray) and prob.dtype == np.float64 and prob.shape == (n, 57)
             and np.isfinite(prob).all(), 'OOF probability')
        oof[variant+'_prob'] = prob; variants[variant] = row
        if row['alpha']:
            tick = time.perf_counter(); state = core.fit_final(source['feat'], labels, rooms, row['rho'], device='cpu')
            terminal.fit_count += 1; terminal.final_fit_count += 1
            terminal.cost.setdefault('final_fit_seconds', {})[variant] = time.perf_counter()-tick
            for key in ('B', 'bias', 'mu', 'tau', 'rho', 'residual'):
                models[variant+'_'+key] = np.asarray(state[key], dtype=np.float64)
            models[variant+'_fitted'] = np.asarray(state['fitted'], dtype=np.bool_)
        else:
            for key in ('B', 'bias', 'mu', 'tau', 'rho', 'residual'):
                models[variant+'_'+key] = np.empty(0, np.float64)
            models[variant+'_fitted'] = np.asarray(False)
    selected = dict(variants=variants, winner=chosen['winner'], grid=chosen['grid'],
                    baseline_nll=chosen['baseline_nll'], selected_nll=chosen['selected_nll'], improvement=chosen['improvement'],
                    temp_by_rho=chosen['temp_by_rho'], source_model_saw_support=True,
                    selection_is_unbiased_evaluation=False, query_labels_read=False,
                    old_models_sha256=old_seal['files']['models.npz'], projection_sha256=W_SHA,
                    fit_count=terminal.fit_count, temperature_fit_count=terminal.temperature_fit_count)
    validate_new_selection(selected, models, {'old_selection_files': old_seal['files']})
    return selected, oof, models


def query_gate(query, n):
    need(set(query) == {'point_id', 'coord', 'feat', 'prob'}, 'query field inventory')
    need(query['point_id'].dtype == np.int64 and np.array_equal(query['point_id'], np.arange(n, dtype=np.int64)), 'query point order')
    for key, shape in (('coord', (n, 3)), ('feat', (n, 256))):
        a = query[key]; need(a.dtype == np.float32 and a.shape == shape and (key == 'feat' or np.isfinite(a).all()), 'query '+key)
    probabilities(query['prob'], n)


def predict_scene(query, selection, models, core, torch, check, device='cuda:0'):
    n = len(query['point_id']); query_gate(query, n); p0, feat = query['prob'], query['feat']
    raw_valid = np.isfinite(feat).all(axis=1); norms = np.zeros(n, np.float64)
    norms[raw_valid] = np.linalg.norm(feat[raw_valid].astype(np.float64), axis=1)
    raw_valid &= np.isfinite(norms) & (norms > 0)
    model_hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for key, value in models.items()}
    probs = np.repeat(p0[None, :, :], 6, axis=0); comparisons = {}; invalid = {}; cost = {}
    for index, name in enumerate(('raw', 'shrinkage', 'isotropic'), 2):
        check(); chosen = selection['variants'][name]; tick = time.perf_counter()
        valid = raw_valid.copy() if name == 'raw' else np.asarray(core.query_valid(feat))
        need(valid.dtype == np.bool_ and valid.shape == (n,) and np.array_equal(valid, raw_valid), 'query validity schema')
        invalid[name] = np.flatnonzero(~valid).tolist(); cost[name+'_validity_seconds'] = time.perf_counter()-tick
        comparisons[name] = None; idx = np.flatnonzero(valid)
        if chosen['alpha'] and len(idx):
            if name == 'raw':
                state = dict(variant='linear', coefficients=torch.as_tensor(models['raw_B'], dtype=torch.float64),
                             W=torch.as_tensor(models['W'], dtype=torch.float64))
                predict = core.calibration.predict_scores
            else:
                state = {k: models[name+'_'+k] for k in ('B', 'bias', 'mu', 'tau', 'rho', 'residual')}
                state['fitted'] = bool(models[name+'_fitted']); predict = core.predict_scores
            tick = time.perf_counter(); scores = predict(feat[idx], state, device=device, batch_size=1024)
            cost[name+'_score_seconds'] = time.perf_counter()-tick
            need(isinstance(scores, np.ndarray) and scores.dtype == np.float64 and scores.shape == (len(idx), 57)
                 and np.isfinite(scores).all(), 'score finite')
            first = np.flatnonzero(valid[:min(16, n)])
            if len(first):
                cpu = predict(feat[first], state, device='cpu', batch_size=1024)
                comparisons[name] = float(np.max(np.abs(cpu-scores[np.searchsorted(idx, first)])))
                need(comparisons[name] <= 1e-8, 'CPU/GPU sample score discrepancy')
            tick = time.perf_counter()
            mixed = core.calibration.newmix(p0[idx], scores, chosen['temperature'], chosen['alpha'])
            need(mixed.dtype == np.float64 and np.isfinite(mixed).all(), 'mixed probability')
            probs[index, idx] = mixed.astype(np.float32); cost[name+'_mix_seconds'] = time.perf_counter()-tick
        probabilities(probs[index], n)
    winner = selection['winner']; chosen_branch = 'source' if winner['alpha'] == 0 else {'shrinkage':'shrinkage_lda', 'isotropic':'isotropic_lda'}[winner['variant']]
    branch_index = BRANCHES.index(chosen_branch); probs[5] = probs[branch_index]
    need(probs[0].tobytes() == probs[1].tobytes() and probs[5].tobytes() == probs[branch_index].tobytes(), 'branch copy')
    need(all(hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() == model_hashes[key]
             for key, value in models.items()), 'model parameters changed')
    pred = probs.argmax(axis=2).astype(np.uint8)
    checks = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
                  model_parameters_unchanged=True, source_zero_exact=True, source_zero_argmax_equal=bool(np.array_equal(pred[0], pred[1])),
                  point_id_is_raw_row=True, invalid_feature_count=int((~raw_valid).sum()), invalid_feature_rows=np.flatnonzero(~raw_valid).tolist(),
                  invalid_rows_by_variant=invalid, cpu_gpu_score_max_abs=comparisons, selected_branch=chosen_branch,
                  selected_exact=bool(np.array_equal(probs[5], probs[branch_index]) and np.array_equal(pred[5], pred[branch_index])))
    return probs, pred, checks, cost


def save_scene(out, scene, query, selection, models, core, torch, terminal):
    start = time.perf_counter(); probs, pred, checks, cost = predict_scene(query, selection, models, core, torch, terminal.check)
    need(sys.byteorder == 'little' and probs.flags.c_contiguous, 'probability byte order')
    checks.update(probability_sha256={name: hashlib.sha256(memoryview(probs[i]).cast('B')).hexdigest() for i, name in enumerate(BRANCHES)},
                  probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C',
                                               shape=[len(query['point_id']), 57]), full_probability_saved=False)
    paths = dict(prediction='predictions_'+scene+'.npz', sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json')
    tick = time.perf_counter()
    write_npz(out/paths['prediction'], dict(scene=np.asarray(scene), point_id=query['point_id'], pred=pred, branches=np.asarray(BRANCHES)))
    write_npz(out/paths['sample'], dict(scene=np.asarray(scene), point_id=query['point_id'][:16].copy(),
                                        prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    write_json(out/paths['checks'], checks); cost['save_seconds'] = time.perf_counter()-tick
    cost['prediction_wall_seconds'] = time.perf_counter()-start
    return dict(scene=scene, points=len(query['point_id']), paths=paths,
                sha256={k: sha(out/v) for k, v in paths.items()}, invalid_feature_count=checks['invalid_feature_count']), cost


class Terminal:
    def __init__(self, out, stage, started):
        self.out, self.stage, self.started = out, stage, started
        self.inner, self.outer = BUDGETS[stage]; self.expired = threading.Event(); self.finished = threading.Event()
        self.secondary = []; self.runtime = {}; self.cost = dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[])
        self.completed_scenes = 0; self.fit_count = 0; self.oof_fit_count = 0; self.final_fit_count = 0; self.temperature_fit_count = 0

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('inner wall budget exhausted')

    def progress(self, phase, index=0, total=0, scene=None):
        self.check(); value = dict(status='running', stage=self.stage, phase=phase, index=index, total=total, scene=scene,
                                   elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
        for name in ('progress.json', 'run.json'): write_json(self.out/name, value, replace=True)
        print('[DUAL]', self.stage, phase, index, '/', total, scene or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try: write_json(self.out/'timeout.json', dict(status='timeout', stage=self.stage, cleanup_incomplete=True))
            finally: os._exit(2)


def execute(args, terminal):
    out, check = terminal.out, terminal.check
    need(args.protocol_sha256 == PROTOCOL and args.old_selection_seal_sha256 == OLD_SEAL, 'fixed external identity')
    paths = dict(core=(args.core, args.core_sha256), protocol=(args.protocol, args.protocol_sha256),
                 worker=(__file__, args.worker_sha256), cache_worker=(args.cache_worker, CACHE_WORKER),
                 runtime_worker=(args.runtime_worker, RUNTIME_WORKER))
    if args.stage == 'select':
        need(all((args.source_support, args.bank, args.bank_manifest)), 'support inputs required')
        paths.update(source_support=(args.source_support, SOURCE_SHA), bank=(args.bank, BANK_SHA), bank_manifest=(args.bank_manifest, BANK_MANIFEST_SHA))
    else: need(not any((args.source_support, args.bank, args.bank_manifest)), 'query must not take support inputs')
    for path, digest in paths.values(): check(); bind(path, digest); need(not overlaps(out, path), 'output overlaps input')
    for path in (args.old_selection_dir, args.selection_dir, args.cache_root):
        if path: need(not overlaps(out, path), 'output overlaps input directory')
    ref = module_at(args.cache_worker, CACHE_WORKER, '_feature_cache_reference')
    runtime_ref = module_at(args.runtime_worker, RUNTIME_WORKER, '_feature_gpu1_runtime')
    old, old_selection, old_models, oof = verify_old(args.old_selection_dir, args.old_selection_seal_sha256, ref, check, args.stage == 'select')
    inputs = selection_inputs(args, old)
    import torch
    old_backend = dict(interop=torch.get_num_interop_threads(), dtype=torch.get_default_dtype(),
        precision=torch.get_float32_matmul_precision(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, enabled=torch.backends.cudnn.enabled,
        benchmark=torch.backends.cudnn.benchmark, deterministic=torch.backends.cudnn.deterministic,
        algorithms=torch.are_deterministic_algorithms_enabled(), warn=torch.is_deterministic_algorithms_warn_only_enabled())
    device = 'cpu' if args.stage == 'select' else 'cuda:0'
    if device == 'cpu': need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'select requires empty CUDA_VISIBLE_DEVICES')
    else: need(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES') == '1', 'GPU1 device identity')
    try:
        with runtime_ref.runtime_scope(torch, terminal, device=device):
            core = module_at(args.core, args.core_sha256, '_feature_operators')
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
            terminal.runtime.update(device=device, computation='FP64 shrinkage solve and scoring; FP64 probability fusion',
                                    source_model_forward_executed=False, source_forward_executed=False,
                                    source_model_loaded=False, query_labels_read=False)
            if args.stage == 'select':
                need(args.selection_dir is None and args.selection_seal_sha256 is None and args.cache_root is None
                     and args.cache_seal_sha256 is None, 'select takes no query inputs')
                terminal.progress('support_selection')
                tick = time.perf_counter(); source, labels, rooms, _ = ref.load_support(args, check)
                terminal.cost['support_load_seconds'] = time.perf_counter()-tick
                selected, new_oof, models = run_selection(source, labels, rooms, old_selection, old_models, oof, old, core, terminal)
                tick = time.perf_counter()
                write_json(out/'selection.json', selected); write_npz(out/'support_oof.npz', new_oof); write_npz(out/'models.npz', models)
                terminal.cost['save_seconds'] = time.perf_counter()-tick
                terminal.cost['historical_reused_selection_cost'] = read_json(ref.safe_path(args.old_selection_dir, 'cost.json'))
                terminal.cost['historical_reuse_note'] = 'Existing support extraction, raw OOF solves and temperature costs are historical, not free.'
                records = []; result = dict(scene_count=0, winner=selected['winner'])
            else:
                need(all((args.selection_dir, args.selection_seal_sha256, args.cache_root, args.cache_seal_sha256)), 'query inputs required')
                selection, models, selection_seal = verify_selection(args.selection_dir, args.selection_seal_sha256, inputs, ref, check)
                cache = verify_cache(args.cache_root, args.cache_seal_sha256, args.stage, ref, check)
                inputs = dict(inputs, selection_seal=args.selection_seal_sha256, cache_seal=args.cache_seal_sha256)
                rows = [r for r in cache['scenes'] if args.stage != 'smoke' or r['scene'] == 'scene0081_00']
                need(len(rows) == (1 if args.stage == 'smoke' else 12 if args.stage == 'dev12' else 24), 'scene count')
                records = []
                for index, row in enumerate(rows):
                    scene = row['scene']; terminal.progress('scene', index, len(rows), scene)
                    path = ref.safe_path(args.cache_root, 'scenes/'+scene+'/query.npz'); tick = time.perf_counter()
                    query = ref.checked_npz(path, row['query_sha256']); read_seconds = time.perf_counter()-tick
                    need(len(query['point_id']) == row['points'], 'query point count')
                    record, cost = save_scene(out, scene, query, selection, models, core, torch, terminal)
                    bind(path, row['query_sha256']); cost.update(scene=scene, query_read_seconds=read_seconds)
                    terminal.cost['scenes'].append(cost); records.append(record); terminal.completed_scenes += 1
                    terminal.progress('scene_predictions', index+1, len(rows), scene)
                terminal.cost['historical_reuse_note'] = 'Source cache was produced by source forward passes; this stage reuses it without forward.'
                result = dict(scene_count=len(records), selection_seal_sha256=args.selection_seal_sha256)
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    finally:
        active_exception = sys.exc_info()[0] is not None
        try:
            torch.set_float32_matmul_precision(old_backend['precision'])
            torch.backends.cuda.matmul.allow_tf32 = old_backend['matmul_tf32']
            torch.backends.cudnn.allow_tf32 = old_backend['cudnn_tf32']
            torch.backends.cudnn.enabled = old_backend['enabled']
            torch.backends.cudnn.benchmark = old_backend['benchmark']; torch.backends.cudnn.deterministic = old_backend['deterministic']
            torch.use_deterministic_algorithms(old_backend['algorithms'], warn_only=old_backend['warn'])
            if torch.get_default_dtype() != old_backend['dtype']: torch.set_default_dtype(old_backend['dtype'])
            need(torch.get_num_interop_threads() == old_backend['interop'], 'interop thread restoration')
        except BaseException as error:
            terminal.secondary.append('backend restoration: '+repr(error))
            if not active_exception: raise
    need(not terminal.secondary, 'runtime restoration failed')
    need(not overlaps(out, core.calibration.__file__) and not overlaps(out, core.calibration._core.__file__), 'output overlaps dependency')
    bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    for path, digest in paths.values(): check(); bind(path, digest)
    bind(ref.safe_path(args.old_selection_dir, 'selection_seal.json'), OLD_SEAL)
    if args.stage == 'select':
        bind(ref.safe_path(Path(args.source_support).parent, 'cache_seal.json'), SOURCE_SEAL_SHA)
        for member, digest in old['files'].items(): check(); bind(ref.safe_path(args.old_selection_dir, member), digest)
    if args.stage != 'select':
        bind(ref.safe_path(args.selection_dir, 'selection_seal.json'), args.selection_seal_sha256)
        bind(ref.safe_path(args.cache_root, 'cache_seal.json'), args.cache_seal_sha256)
    write_json(out/'input_identity.json', dict(inputs=inputs, source_seed=20261106, source_model_state_sha256=MODEL,
        source_model_loaded=False, source_model_forward_executed=False, source_model_update_count=0,
        support_point_labels_read=args.stage == 'select', query_labels_read=False))
    write_json(out/'runtime.json', terminal.runtime)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started, fit_count=terminal.fit_count,
        oof_fit_count=terminal.oof_fit_count, final_fit_count=terminal.final_fit_count, temperature_fit_count=terminal.temperature_fit_count,
        source_model_loaded=False, source_model_forward_executed=False, source_model_update_count=0,
        query_labels_read=False, amp=False, tf32=False, full_probability_saved=False)
    write_json(out/'cost.json', terminal.cost)
    files = {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name not in MUTABLE}
    expected = SELECT_FILES if args.stage == 'select' else {'input_identity.json', 'runtime.json', 'cost.json'} | {p for r in records for p in r['paths'].values()}
    need(set(files) == expected, 'output member inventory'); check()
    seal = dict(schema_version=1, status='sealed', stage=args.stage, inputs=inputs, files=files, query_labels_read=False)
    name = 'selection_seal.json' if args.stage == 'select' else 'prediction_seal.json'
    if args.stage != 'select': seal.update(branches=list(BRANCHES), scenes=[r['scene'] for r in records], scene_predictions=records,
        selection_seal=args.selection_seal_sha256, no_full_probability_saved=True, evaluation_performed=False, formal_eligible=False)
    write_json(out/name, seal)
    for member, digest in files.items(): check(); bind(ref.safe_path(out, member), digest)
    if args.stage == 'select':
        persisted = read_json(ref.safe_path(out, 'selection.json'))
        saved_models = ref.checked_npz(ref.safe_path(out, 'models.npz'), files['models.npz'])
        validate_new_selection(persisted, saved_models, inputs)
    else:
        for row in records:
            pred = ref.checked_npz(ref.safe_path(out, row['paths']['prediction']), row['sha256']['prediction'])
            sample = ref.checked_npz(ref.safe_path(out, row['paths']['sample']), row['sha256']['sample'])
            n = row['points']; m = min(n, 16)
            need(set(pred) == {'scene', 'point_id', 'pred', 'branches'} and set(sample) == {'scene', 'point_id', 'prob', 'branches'}
                 and str(pred['scene']) == str(sample['scene']) == row['scene']
                 and tuple(pred['branches']) == tuple(sample['branches']) == BRANCHES
                 and pred['point_id'].dtype == sample['point_id'].dtype == np.int64
                 and np.array_equal(pred['point_id'], np.arange(n)) and np.array_equal(sample['point_id'], np.arange(m))
                 and pred['pred'].dtype == np.uint8 and pred['pred'].shape == (6, n) and np.all(pred['pred'] < 57)
                 and sample['prob'].dtype == np.float32 and sample['prob'].shape == (6, m, 57)
                 and np.array_equal(sample['prob'].argmax(axis=2), pred['pred'][:, :m]), 'saved prediction schema')
    bind(ref.safe_path(args.old_selection_dir, 'selection_seal.json'), OLD_SEAL)
    if args.stage == 'select':
        bind(ref.safe_path(Path(args.source_support).parent, 'cache_seal.json'), SOURCE_SEAL_SHA)
        for member, digest in old['files'].items(): check(); bind(ref.safe_path(args.old_selection_dir, member), digest)
    else:
        bind(ref.safe_path(args.selection_dir, 'selection_seal.json'), args.selection_seal_sha256)
        for member, digest in selection_seal['files'].items():
            if member != 'support_oof.npz': check(); bind(ref.safe_path(args.selection_dir, member), digest)
        bind(ref.safe_path(args.cache_root, 'cache_seal.json'), args.cache_seal_sha256)
    if args.stage != 'select':
        bind(ref.safe_path(args.cache_root, 'cache_seal.json'), args.cache_seal_sha256)
        for row in rows:
            check(); bind(ref.safe_path(args.cache_root, 'scenes/'+row['scene']+'/query.npz'), row['query_sha256'])
            bind(ref.safe_path(args.cache_root, 'scenes/'+row['scene']+'/commit.json'), row['commit_sha256'])
    result['selection_seal_sha256' if args.stage == 'select' else 'prediction_seal_sha256'] = sha(out/name)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--stage', choices=tuple(BUDGETS), required=True)
    for key in ('core', 'core-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'old-selection-dir',
                'old-selection-seal-sha256', 'cache-worker', 'runtime-worker', 'out-dir'): ap.add_argument('--'+key, required=True)
    for key in ('source-support', 'bank', 'bank-manifest', 'selection-dir', 'selection-seal-sha256', 'cache-root', 'cache-seal-sha256'): ap.add_argument('--'+key)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, _ENTRY if argv is None else time.monotonic())
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire); timer.daemon = True; timer.start()
    result, error = {}, None
    try: terminal.progress('initializing'); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started, fit_count=terminal.fit_count,
                                 oof_fit_count=terminal.oof_fit_count, final_fit_count=terminal.final_fit_count,
                                 temperature_fit_count=terminal.temperature_fit_count, source_model_forward_executed=False, query_labels_read=False)
            write_json(out/'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel(); ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, engineering_passed=ok, stage=args.stage, scene_count=result.get('scene_count', terminal.completed_scenes),
            fit_count=terminal.fit_count, oof_fit_count=terminal.oof_fit_count, final_fit_count=terminal.final_fit_count,
            temperature_fit_count=terminal.temperature_fit_count, source_model_loaded=False, source_model_forward_executed=False,
            source_model_update_count=0, query_labels_read=False, evaluation_performed=False, formal_eligible=False,
            automatic_next_stage=False, elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if error is not None: summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
            traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(out/name, summary, replace=True)
        finally: terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__': raise SystemExit(main())
