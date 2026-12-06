#!/usr/bin/env python3
"""Measure one fixed feature-preprocessing arm against a sealed full run."""
import time
ENTRY = time.monotonic()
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

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
REFERENCE_DIR = BASE / 'work2_feature_preprocess_full_20261108/runs/full_seed20261106_attempt1'
SELECTION_DIR = BASE / 'work2_feature_preprocess_20261108/runs/select_attempt1'
ARMS = ('source_with_features', 'raw', 'cl2')
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')
POINTS = (91978, 145650, 200947)
SEED = 20261106
INNER, OUTER = 1800, 1830
SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
PREDICTION_SHA = 'f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
FIXED = dict(plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    protocol='9c7b6901d7753eecbb70e4a97b0770d26a65629a8efe7f1770a5fcf6a86d50f9',
    fee_reference='5c59abffa34994f8e3be3b2fcaa3320321afb3adf93eb7cc62335e359b790f67',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    full_worker='4f0ea92fa9cb7fa044d98a933529ed9ccac5e3a089e9c6fb43585c984d15b66f',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65')
CALIBRATION_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RIDGE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
FULL_PROTOCOL = '39f19d777e1dd8da2797193c56196e26e1683cacf1216510e87f41d110330be2'
FULL_RUNTIME = '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'cost_seal.json', 'timeout.json', 'failure_cost.json'}


def need(value, message):
    if not bool(value): raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def bind(path, expected):
    path = Path(path)
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), 'invalid SHA-256')
    need(path.is_file() and not path.is_symlink() and sha(path) == expected, 'SHA mismatch: ' + str(path))


def module_at(path, expected, name):
    bind(path, expected)
    spec = importlib.util.spec_from_file_location(name, str(Path(path).resolve()))
    need(spec is not None and spec.loader is not None, 'module import failed')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    bind(path, expected); return module


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            need(key not in result, 'duplicate JSON key'); result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON number')))


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace: os.replace(target, path)


def write_npz(path, values):
    need(all(isinstance(x, np.ndarray) and x.dtype.kind != 'O' for x in values.values()), 'unsafe NPZ')
    with Path(path).open('xb') as stream:
        np.savez(stream, **values); stream.flush(); os.fsync(stream.fileno())


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def probability_sha(prob):
    need(sys.byteorder == 'little' and prob.dtype == np.float32 and prob.ndim == 2
         and prob.shape[1] == 57 and prob.flags.c_contiguous, 'FP32 probability byte format')
    return hashlib.sha256(memoryview(prob).cast('B')).hexdigest()


def single_predict(query, arm, selection, models, core, torch, check, device='cuda:0'):
    """Return one arm and already-computed sample scores for offline validation."""
    need(arm in ARMS, 'unknown arm'); p0, feat = query['prob'], query['feat']; n = len(p0)
    need(p0.dtype == np.float32 and p0.shape == (n, 57) and feat.dtype == np.float32
         and feat.shape == (n, 256), 'query axes')
    timing = dict(validity_seconds=0., score_seconds=0., mix_seconds=0., blocks=0)
    checks = dict(variant=arm, query_labels_read=False, source_model_forward_executed=False,
                  source_model_update_count=0, point_id_is_raw_row=True)
    if arm == 'source_with_features':
        return dict(prob=p0, pred=p0.argmax(1).astype(np.uint8), checks=checks, timings=timing, sample=None)
    check(); tick = time.perf_counter()
    if arm == 'raw':
        valid = np.isfinite(feat).all(axis=1); norm = np.zeros(n, dtype=np.float64)
        norm[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1)
        valid &= np.isfinite(norm) & (norm > 0)
        state = dict(variant='linear', coefficients=torch.as_tensor(models['raw_B'], dtype=torch.float64),
                     W=torch.as_tensor(models['W'], dtype=torch.float64))
        predict = core.calibration.predict_scores
    else:
        valid = np.asarray(core.query_valid(feat, 'cl2', models['cl2_mean']))
        state = dict(variant='cl2', B=models['cl2_B'], mean=models['cl2_mean']); predict = core.predict_scores
    need(valid.dtype == np.bool_ and valid.shape == (n,), 'invalid validity mask')
    idx = np.flatnonzero(valid); timing['validity_seconds'] = time.perf_counter() - tick
    checks.update(invalid_feature_count=int(n-len(idx)), invalid_feature_rows=np.flatnonzero(~valid).tolist())
    prob = p0.copy(); sample = None
    if len(idx):
        check(); tick = time.perf_counter(); scores = predict(feat[idx], state, device=device, batch_size=1024)
        timing['score_seconds'] = time.perf_counter() - tick; timing['blocks'] = (len(idx)+1023)//1024
        need(isinstance(scores, np.ndarray) and scores.dtype == np.float64 and scores.shape == (len(idx), 57)
             and np.isfinite(scores).all(), 'invalid scores')
        first = np.flatnonzero(valid[:min(16, n)])
        sample = dict(indices=first, state=state, scores=scores[np.searchsorted(idx, first)].copy(), predict=predict)
        tick = time.perf_counter(); chosen = selection['variants'][arm]
        mixed = core.calibration.newmix(p0[idx], scores, chosen['temperature'], chosen['alpha'])
        need(mixed.dtype == np.float64 and np.isfinite(mixed).all(), 'invalid mixed probabilities')
        prob[idx] = mixed.astype(np.float32); timing['mix_seconds'] = time.perf_counter() - tick
    return dict(prob=prob, pred=prob.argmax(1).astype(np.uint8), checks=checks, timings=timing, sample=sample)


def validate_scores(query, sample, check):
    if sample is None or not len(sample['indices']): return None
    check(); cpu = sample['predict'](query['feat'][sample['indices']], sample['state'], device='cpu', batch_size=1024)
    delta = float(np.max(np.abs(cpu - sample['scores'])))
    need(np.isfinite(delta) and delta <= 1e-8, 'CPU/GPU sample score discrepancy'); return delta


def rebind_selection(root, seal, ref, check):
    path = ref.safe_path(root, 'selection_seal.json'); bind(path, SELECTION_SHA)
    for name, digest in seal['files'].items():
        if name != 'support_oof.npz':
            check(); bind(ref.safe_path(root, name), digest)
    bind(path, SELECTION_SHA)


def reference_inputs(selection_seal):
    return dict(plan=FIXED['plan'], protocol=FULL_PROTOCOL, worker=FIXED['full_worker'],
                extractor=FIXED['extractor'], config=FIXED['config'], checkpoint=FIXED['checkpoint'],
                full_reference=FIXED['full_reference'], cache_worker=FIXED['cache_worker'], runtime_worker=FULL_RUNTIME,
                adapter_worker=FIXED['adapter_worker'], core=FIXED['core'], selection_seal=SELECTION_SHA,
                selection_files=selection_seal['files'], selection_inputs=selection_seal['inputs'])


def verify_reference(ref, root, plan, selection_seal, check):
    seal_path = ref.safe_path(root, 'prediction_seal.json'); bind(seal_path, PREDICTION_SHA)
    seal = read_json(seal_path); inputs = reference_inputs(selection_seal)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and seal.get('inputs') == inputs and seal.get('branches') == list(BRANCHES)
         and seal.get('selection_seal') == SELECTION_SHA and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False
         and seal.get('no_full_probability_saved') is True, 'reference seal identity')
    rows, files = seal['scene_predictions'], seal['files']
    need(len(rows) == len(plan['scenes']) == 312 and seal.get('scenes') == [r['scene'] for r in plan['scenes']]
         and [r['scene'] for r in rows] == seal['scenes'], 'reference scene inventory')
    expected = {'input_identity.json', 'runtime.json', 'cost.json'}
    for row, planned in zip(rows, plan['scenes']):
        scene = planned['scene']
        paths = dict(prediction='predictions_'+scene+'.npz', sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json')
        need(row.get('points') == planned['points'] and row.get('paths') == paths
             and set(row.get('sha256', {})) == set(paths)
             and all(files.get(v) == row['sha256'][k] for k, v in paths.items()), 'reference row binding')
        expected.update(paths.values())
    need(set(files) == expected and len(expected) == 939, 'reference inventory')
    selected = {r['scene']: r for r in rows if r['scene'] in SCENES}
    members = {'input_identity.json', 'runtime.json', 'cost.json'} | {
        name for row in selected.values() for name in row['paths'].values()}
    need(len(members) == 12 and len(selected) == 3, 'reference selected members')
    for name in members:
        check(); bind(ref.safe_path(root, name), files[name])
    identity = read_json(ref.safe_path(root, 'input_identity.json'))
    runtime = read_json(ref.safe_path(root, 'runtime.json'))
    cost = read_json(ref.safe_path(root, 'cost.json'))
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == SEED
         and identity.get('query_labels_read') is False and identity.get('physical_gpu') == 1
         and runtime.get('physical_gpu') == 1 and cost.get('query_labels_read') is False
         and cost.get('source_model_forward_executed') is True, 'reference identity/runtime/cost')
    summary_path = ref.safe_path(root, 'summary.json'); summary_sha = sha(summary_path)
    summary = read_json(summary_path); bind(summary_path, summary_sha)
    need(summary.get('stage') == 'full' and summary.get('seed') == SEED and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('scene_count') == 312
         and summary.get('query_labels_read') is False and summary.get('source_model_forward_executed') is True
         and summary.get('prediction_seal_sha256') == PREDICTION_SHA, 'reference summary identity')
    rebind_reference(ref, root, seal, members, summary_sha, check)
    return seal, selected, members, summary_sha


def rebind_reference(ref, root, seal, members, summary_sha, check):
    bind(ref.safe_path(root, 'prediction_seal.json'), PREDICTION_SHA)
    for name in members:
        check(); bind(ref.safe_path(root, name), seal['files'][name])
    bind(ref.safe_path(root, 'summary.json'), summary_sha)
    bind(ref.safe_path(root, 'prediction_seal.json'), PREDICTION_SHA)


def reference_scene(ref, root, record, arm, ids, pred, prob, prob_sha):
    branch = {'source_with_features': 'source', 'raw': 'original_linear', 'cl2': 'support_selected'}[arm]
    index = BRANCHES.index(branch); n = len(ids); m = min(n, 16); arrays = {}
    for kind in ('prediction', 'sample'):
        path = ref.safe_path(root, record['paths'][kind]); bind(path, record['sha256'][kind])
        with np.load(path, allow_pickle=False) as data: arrays[kind] = {key: data[key] for key in data.files}
        bind(path, record['sha256'][kind])
    p, s = arrays['prediction'], arrays['sample']
    need(set(p) == {'scene', 'point_id', 'pred', 'branches'} and set(s) == {'scene', 'point_id', 'prob', 'branches'}
         and str(p['scene']) == str(s['scene']) == record['scene'] and tuple(p['branches']) == tuple(s['branches']) == BRANCHES
         and p['point_id'].dtype == s['point_id'].dtype == np.int64 and np.array_equal(p['point_id'], ids)
         and np.array_equal(s['point_id'], ids[:m]) and p['pred'].dtype == np.uint8 and p['pred'].shape == (6, n)
         and s['prob'].dtype == np.float32 and s['prob'].shape == (6, m, 57), 'reference array schema')
    need(np.array_equal(p['pred'][index], pred), 'reference prediction mismatch: '+record['scene'])
    need(s['prob'][index].tobytes() == prob[:m].tobytes(), 'reference sample mismatch: '+record['scene'])
    path = ref.safe_path(root, record['paths']['checks']); bind(path, record['sha256']['checks'])
    checks = read_json(path); bind(path, record['sha256']['checks']); hashes = checks.get('probability_sha256', {})
    need(checks.get('full_probability_saved') is False and checks.get('source_model_forward_executed') is True
         and checks.get('query_labels_read') is False and hashes.get(branch) == prob_sha,
         'reference full probability SHA mismatch: '+record['scene'])
    if arm == 'cl2':
        need(np.array_equal(p['pred'][4], p['pred'][5]) and s['prob'][4].tobytes() == s['prob'][5].tobytes()
             and hashes.get('cl2_linear') == hashes.get('support_selected')
             and checks.get('adapter_checks', {}).get('selected_branch') == 'cl2_linear'
             and checks.get('adapter_checks', {}).get('selected_exact') is True, 'selected CL2 identity')
    return branch


def scene_loop(out, rows, extractor, io, selection, models, core, torch, terminal, full, fee, ref, reference):
    records = []
    for index, row in enumerate(rows):
        scene = row['scene']; start = time.perf_counter(); terminal.check()
        active = terminal.cost['active_scene'] = dict(scene=scene)
        terminal.active_scene = scene; terminal.progress('scene', index, scene=scene)
        tick = time.perf_counter(); geometry = full.verify_geometry(row, ref, terminal.check)
        active['geometry_before_seconds'] = time.perf_counter()-tick
        tick = time.perf_counter(); before = extractor.sha256_model()
        need(before == MODEL_SHA, 'source state before scene'); active['model_before_seconds'] = time.perf_counter()-tick
        attempted, completed = terminal.forward_attempted, terminal.forward_completed
        def pre(_module, _args):
            terminal.check(); terminal.forward_attempted += 1; terminal.source_forward_executed = True
            active['source_forward_attempted'] = terminal.forward_attempted-attempted
        def post(_module, _args, _output):
            terminal.forward_completed += 1; active['source_forward_fragment_calls'] = terminal.forward_completed-completed
        pre_hook = extractor.model.register_forward_pre_hook(pre); post_hook = extractor.model.register_forward_hook(post)
        try:
            gpu = fee.gpu_start(torch, 'cuda:0'); tick = time.perf_counter()
            extract_tick = time.perf_counter(); extracted = extractor.extract_scene(scene, split='val')
            fee.sync(torch, 'cuda:0'); extraction_seconds = time.perf_counter()-extract_tick
            query = {key: extracted[key] for key in ('point_id', 'coord', 'feat', 'prob')}
            need(len(query['point_id']) == row['points'], 'scene point count')
            result = single_predict(query, terminal.arm, selection, models, core, torch, terminal.check)
            prob, pred = result['prob'], result['pred']
            need(prob.dtype == np.float32 and prob.shape == (row['points'], 57)
                 and pred.dtype == np.uint8 and pred.shape == (row['points'],), 'prediction axes')
            path = 'predictions_'+scene+'.npz'; save_tick = time.perf_counter()
            write_npz(out/path, dict(scene=np.asarray(scene), point_id=query['point_id'].copy(), pred=pred.copy(), arm=np.asarray(terminal.arm)))
            active['prediction_output'] = path; save_seconds = time.perf_counter()-save_tick
            fee.sync(torch, 'cuda:0'); online = time.perf_counter()-tick
            gpu = fee.gpu_finish(torch, 'cuda:0', gpu)
            active.update(online_wall_seconds=online, extraction_seconds=extraction_seconds,
                          save_prediction_seconds=save_seconds, **result['timings'], **gpu)
        finally:
            pre_hook.remove(); post_hook.remove()
        fragments = terminal.forward_completed-completed
        need(fragments > 0 and fragments == terminal.forward_attempted-attempted == extracted['timings']['fragments'], 'forward fragment count')
        tick = time.perf_counter()
        try:
            full.validate_extraction(extracted, scene, SEED, io)
            delta = validate_scores(query, result['sample'], terminal.check)
        finally:
            active['validation_seconds'] = time.perf_counter()-tick
        tick = time.perf_counter()
        try:
            ref.probability_gate(prob, len(pred))
            need(np.array_equal(pred, prob.argmax(1)), 'prediction probability mismatch')
            digest = probability_sha(prob); active['probability_sha256'] = digest
            branch = reference_scene(ref, REFERENCE_DIR, reference[scene], terminal.arm, query['point_id'], pred, prob, digest)
        finally:
            active['reference_comparison_seconds'] = time.perf_counter()-tick
        tick = time.perf_counter(); after = extractor.sha256_model()
        need(after == before == MODEL_SHA, 'source state after scene'); active['model_after_seconds'] = time.perf_counter()-tick
        tick = time.perf_counter(); need(full.verify_geometry(row, ref, terminal.check) == geometry, 'geometry changed')
        active['geometry_after_seconds'] = time.perf_counter()-tick
        tick = time.perf_counter(); sample_path, checks_path = 'sample_'+scene+'.npz', 'checks_'+scene+'.json'
        write_npz(out/sample_path, dict(scene=np.asarray(scene), point_id=query['point_id'][:16].copy(),
                                       prob=prob[:16].copy(), arm=np.asarray(terminal.arm)))
        checks = dict(scene=scene, arm=terminal.arm, round=terminal.round, inference_seed=SEED,
            source_extraction=extracted['checks'], arm_checks=result['checks'], cpu_gpu_score_max_abs=delta,
            probability_sha256=digest, probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[len(pred), 57]),
            full_probability_saved=False, reference_branch=branch, reference_prediction_exact=True,
            reference_sample_exact=True, reference_probability_sha_exact=True, source_model_state_before=before,
            source_model_state_after=after, geometry_sha256=geometry, source_model_forward_executed=True, query_labels_read=False)
        write_json(out/checks_path, checks)
        paths = dict(prediction=path, sample=sample_path, checks=checks_path)
        record = dict(scene=scene, points=len(pred), paths=paths, sha256={k: sha(out/v) for k,v in paths.items()})
        active.update(sample_checks_save_seconds=time.perf_counter()-tick, scene_total_seconds=time.perf_counter()-start,
                      fragments=fragments, extractor_timings=extracted['timings'], cpu_process_max_rss_bytes=fee.cpu_rss())
        terminal.cost['scenes'].append(dict(active)); terminal.completed_scenes += 1; records.append(record)
        terminal.cost.pop('active_scene'); terminal.active_scene = None
    return records


def verify_output(out, arm, round_no, inputs, check):
    seal = read_json(out/'cost_seal.json'); files = seal['files']; rows = seal['scene_records']
    expected = {'input_identity.json', 'runtime.json', 'cost.json'} | {
        prefix+s+suffix for s in SCENES for prefix, suffix in (('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json'))}
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('arm') == arm
         and seal.get('round') == round_no and seal.get('seed') == SEED and seal.get('inputs') == inputs
         and seal.get('query_labels_read') is False and seal.get('full_probability_saved') is False
         and set(files) == expected and len(files) == 12 and [r['scene'] for r in rows] == list(SCENES)
         and {p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == expected, 'cost seal identity')
    for name, digest in files.items(): check(); bind(out/name, digest)
    for row, n in zip(rows, POINTS):
        scene = row['scene']; paths = dict(prediction='predictions_'+scene+'.npz', sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json')
        need(row['points'] == n and row['paths'] == paths and set(row['sha256']) == set(paths)
             and all(files[v] == row['sha256'][k] for k,v in paths.items()), 'cost record identity')
        with np.load(out/paths['prediction'], allow_pickle=False) as p, np.load(out/paths['sample'], allow_pickle=False) as s:
            need(set(p.files) == {'scene','point_id','pred','arm'} and set(s.files) == {'scene','point_id','prob','arm'}
                 and str(p['scene']) == str(s['scene']) == scene and str(p['arm']) == str(s['arm']) == arm
                 and p['point_id'].dtype == s['point_id'].dtype == np.int64
                 and np.array_equal(p['point_id'], np.arange(n)) and np.array_equal(s['point_id'], np.arange(16))
                 and p['pred'].dtype == np.uint8 and p['pred'].shape == (n,) and np.all(p['pred'] < 57)
                 and s['prob'].dtype == np.float32 and s['prob'].shape == (16,57)
                 and np.array_equal(s['prob'].argmax(1), p['pred'][:16]), 'cost artifact schema')
        checks = read_json(out/paths['checks'])
        need(all(checks.get(k) is True for k in ('reference_prediction_exact','reference_sample_exact','reference_probability_sha_exact','source_model_forward_executed'))
             and checks.get('query_labels_read') is False, 'cost exact gates')
    return seal


def execute(args, terminal, fee):
    out, check = terminal.out, terminal.check
    paths = {key: Path(getattr(args, key)) for key in FIXED}; paths['worker'] = Path(__file__).resolve()
    hashes = dict(FIXED, worker=args.worker_sha256)
    for path in list(paths.values()) + [args.selection_dir, args.reference_prediction_dir]:
        need(Path(path).is_absolute() and not overlaps(out, path), 'input absolute path / overlap')
    need(Path(args.selection_dir) == SELECTION_DIR and Path(args.reference_prediction_dir) == REFERENCE_DIR, 'fixed input directory')
    tick = time.perf_counter()
    for key, path in paths.items(): check(); bind(path, hashes[key])
    full = module_at(paths['full_reference'], FIXED['full_reference'], '_cost_full_reference')
    newfull = module_at(paths['full_worker'], FIXED['full_worker'], '_cost_feature_full')
    ref = module_at(paths['cache_worker'], FIXED['cache_worker'], '_cost_cache')
    adapter = module_at(paths['adapter_worker'], FIXED['adapter_worker'], '_cost_adapter')
    plan = read_json(paths['plan']); rows = fee.quantile_rows(full.validate_plan(plan))
    need(not overlaps(out, plan['data_root']), 'output overlaps query data')
    need(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'GPU7 environment')
    import torch
    terminal.torch = torch
    with full.preserve_runtime(torch, terminal):
        with ref.runtime_scope(torch, terminal, device='cuda:0'):
            core = module_at(paths['core'], FIXED['core'], '_cost_feature_core')
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
            need(not overlaps(out, core.calibration.__file__) and not overlaps(out, core.calibration._core.__file__), 'dependency overlap')
            io = module_at(paths['extractor'], FIXED['extractor'], '_cost_feature_io')
            selection, models, selection_seal = newfull.load_selection(args.selection_dir, adapter, ref, check)
            inputs = dict(hashes, selection_seal=SELECTION_SHA, selection_files=selection_seal['files'],
                          selection_inputs=selection_seal['inputs'], reference_prediction=PREDICTION_SHA)
            reference_seal, reference, members, summary_sha = verify_reference(ref, REFERENCE_DIR, plan, selection_seal, check)
            terminal.cost['input_validation_seconds'] = time.perf_counter()-tick
            tick = time.perf_counter(); extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=SEED)
            need(extractor.support_manifest['sha256'] == REGISTRATION_SHA, 'registration identity')
            extractor._ensure_model()
            need(len(extractor.model.state_dict()) == 494 and not extractor.model.training
                 and all(not p.requires_grad for p in extractor.model.parameters()) and extractor.sha256_model() == MODEL_SHA,
                 'strict frozen model state')
            fee.sync(torch, 'cuda:0'); terminal.cost['model_load_and_hash_seconds'] = time.perf_counter()-tick
            fee.initialize_dataset(extractor, io, torch, terminal)
            terminal.runtime.update(inference_seed=SEED, physical_gpu=7, arm=args.arm, round=args.round,
                source_checkpoint_sha256=FIXED['checkpoint'], source_model_state_sha256=MODEL_SHA,
                source_model_state_tensor_count=494, source_model_loaded=True)
            write_json(out/'input_identity.json', dict(inputs=inputs, inference_seed=SEED, arm=args.arm, round=args.round,
                source_model_state_sha256=MODEL_SHA, physical_gpu=7, support_point_labels_read=False,
                support_registration_metadata_read=True, query_labels_read=False, full_probability_saved=False))
            records = scene_loop(out, rows, extractor, io, selection, models, core, torch, terminal, full, fee, ref, reference)
            tick = time.perf_counter(); need(extractor.sha256_model() == MODEL_SHA, 'final source model state')
            terminal.cost['final_model_hash_seconds'] = time.perf_counter()-tick
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    need(not terminal.secondary and terminal.source_forward_executed, 'runtime restoration or source forward')
    tick = time.perf_counter()
    for key, path in paths.items(): check(); bind(path, hashes[key])
    bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    rebind_selection(args.selection_dir, selection_seal, ref, check)
    history = read_json(ref.safe_path(args.selection_dir, 'cost.json'))
    rebind_selection(args.selection_dir, selection_seal, ref, check)
    rebind_reference(ref, REFERENCE_DIR, reference_seal, members, summary_sha, check)
    terminal.cost['final_input_verification_seconds'] = time.perf_counter()-tick
    terminal.runtime.update(source_forward_executed=True, source_model_forward_executed=True)
    terminal.cost.update(fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=True, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, full_probability_saved=False,
        arm=args.arm, round=args.round, inference_seed=SEED, batch_size=1024, amp=False, tf32=False,
        historical_support_solve_count=1148, historical_support_temperature_fit_count=6,
        historical_selection_cost=history, prior_cost_scope='Historical support, raw selection and calibration costs excluded, not free.',
        elapsed_before_seal_seconds=time.monotonic()-terminal.started)
    write_json(out/'runtime.json', terminal.runtime); write_json(out/'cost.json', terminal.cost)
    files = {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name not in MUTABLE}
    need(len(files) == 12, 'sealed member count')
    seal = dict(schema_version=1, status='sealed', arm=args.arm, round=args.round, seed=SEED, inputs=inputs,
                files=files, scene_records=records, query_labels_read=False, full_probability_saved=False)
    tick = time.perf_counter(); write_json(out/'cost_seal.json', seal); verify_output(out, args.arm, args.round, inputs, check)
    rebind_selection(args.selection_dir, selection_seal, ref, check)
    rebind_reference(ref, REFERENCE_DIR, reference_seal, members, summary_sha, check)
    for key, path in paths.items(): check(); bind(path, hashes[key])
    bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    return dict(scene_count=len(records), cost_seal_sha256=sha(out/'cost_seal.json'),
                final_seal_verification_seconds=time.perf_counter()-tick, reference_prediction_exact=True,
                reference_sample_exact=True, reference_probability_sha_exact=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', required=True, choices=ARMS); ap.add_argument('--round', required=True, type=int, choices=(1,2))
    for key in ('plan','protocol','worker-sha256','fee-reference','full-reference','full-worker','adapter-worker','core',
                'cache-worker','extractor','config','checkpoint','selection-dir','reference-prediction-dir','out-dir'):
        ap.add_argument('--'+key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir)
    need(out.is_absolute() and not out.exists(), 'fresh absolute output directory required')
    for key in FIXED: need(not overlaps(out, getattr(args, key)), 'output overlaps input')
    for path in (args.selection_dir, args.reference_prediction_dir, __file__): need(not overlaps(out, path), 'output overlaps input')
    out.mkdir(parents=True, exist_ok=False)
    started = ENTRY if argv is None else time.monotonic(); terminal = None; timer = None; result = {}; error = None
    try:
        fee = module_at(args.fee_reference, FIXED['fee_reference'], '_cost_v2_reference')
        terminal = fee.Terminal(out, args.arm, args.round, started=started)
        timer = threading.Timer(max(.001, INNER-(time.monotonic()-started)), terminal.expire); timer.daemon = True; timer.start()
        result = execute(args, terminal, fee); terminal.check()
        need(result['scene_count'] == 3 and not terminal.secondary, 'incomplete execution')
    except BaseException as problem:
        error = TimeoutError('cost inner wall budget exhausted') if terminal and isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        cost = terminal.cost if terminal else {}
        cost.update(partial=True, elapsed_seconds=time.monotonic()-started, query_labels_read=False,
                    source_forward_attempted=terminal.forward_attempted if terminal else 0,
                    source_forward_fragment_calls=terminal.forward_completed if terminal else 0)
        try: write_json(out/'failure_cost.json', cost)
        except BaseException as secondary:
            if terminal: terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        if timer: timer.cancel()
    ok = error is None and terminal is not None and not terminal.secondary
    summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
        completed=ok, engineering_passed=ok, seed=SEED, arm=args.arm, round=args.round,
        scene_count=terminal.completed_scenes if terminal else 0, query_labels_read=False, fit_count=0,
        closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=terminal.source_forward_executed if terminal else False,
        source_forward_attempted=terminal.forward_attempted if terminal else 0,
        source_forward_fragment_calls=terminal.forward_completed if terminal else 0,
        automatic_next_stage=False, elapsed_seconds=time.monotonic()-started, secondary_errors=terminal.secondary if terminal else [])
    if error is not None:
        summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
            traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    try:
        for name in ('summary.json','run.json','progress.json'): write_json(out/name, summary, replace=True)
    finally:
        if terminal: terminal.finished.set()
    return 0 if ok else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
