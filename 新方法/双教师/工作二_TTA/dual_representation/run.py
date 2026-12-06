#!/usr/bin/env python3
"""Fixed support-only dual-representation selection and cache inference."""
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
import shutil
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

OLD_SEAL = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
CACHE_WORKER = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
PROTOCOL = '37b10b669b9881b621f331f6f866c7f6183e8e99c49bd8738edd3c9843b25ae6'
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
MODEL = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
CHECKPOINT = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
CONFIG = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
REGISTRATION = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
EXTRACTOR = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CACHES = {'smoke': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
          'dev12': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
          'dev24': 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'}
BRANCHES = ('source', 'zero_update', 'original_linear', 'original_relu', 'support_single', 'dual_mixture')
OLD_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
SELECT_FILES = {'selection.json', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'selection_seal.json', 'prediction_seal.json', 'timeout.json', 'failure_cost.json'}
BUDGETS = {'select': (120, 150), 'smoke': (120, 150), 'dev12': (600, 630), 'dev24': (1200, 1230)}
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
                cache_worker=CACHE_WORKER, old_selection_seal=args.old_selection_seal_sha256,
                old_selection_files=old['files'], old_selection_inputs=old['inputs'])


def verify_selection(root, expected, inputs, ref, check):
    path = ref.safe_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and seal.get('inputs') == inputs
         and set(seal['files']) == SELECT_FILES, 'new selection seal identity')
    for name, digest in seal['files'].items(): check(); bind(ref.safe_path(root, name), digest)
    need(seal['files']['models.npz'] == inputs['old_selection_files']['models.npz'], 'model bytes not reused')
    selection = read_json(ref.safe_path(root, 'selection.json'))
    for key in ('single_tuple', 'mix_tuple'):
        pair = selection[key]
        need(isinstance(pair, list) and len(pair) == 2 and ((pair[0] == 0 and pair[1] is None)
             or (pair[0] in (0.05, 0.1, 0.2, 0.4) and pair[1] in ((0., 1.) if key == 'single_tuple' else (0., 1., .5)))), 'selected tuple')
    need(len(selection['grid']) == 13 and len(selection['single_grid']) == 9, 'selection grids')
    models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    validate_models(dict(variants=selection['old_variants'], projection_sha256=W_SHA, query_labels_read=False,
                         source_model_saw_support=True, selection_is_unbiased_evaluation=False), models)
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


def query_gate(query, n):
    need(set(query) == {'point_id', 'coord', 'feat', 'prob'}, 'query field inventory')
    need(query['point_id'].dtype == np.int64 and np.array_equal(query['point_id'], np.arange(n, dtype=np.int64)), 'query point order')
    for key, shape in (('coord', (n, 3)), ('feat', (n, 256))):
        a = query[key]; need(a.dtype == np.float32 and a.shape == shape and np.isfinite(a).all(), 'query '+key)
    probabilities(query['prob'], n)


def predict_scene(query, selection, models, core, torch, check, device='cuda:0'):
    n = len(query['point_id']); query_gate(query, n); p0, feat = query['prob'], query['feat']
    valid = np.linalg.norm(feat.astype(np.float64), axis=1) > 0; idx = np.flatnonzero(valid)
    scores = {}; cpu_gpu = {}; cost = {}; first = np.flatnonzero(valid[:min(16, n)])
    for name in ('linear', 'random_relu'):
        check(); state = dict(variant=name, coefficients=torch.as_tensor(models[name+'_B'], dtype=torch.float64),
                              W=torch.as_tensor(models['W'], dtype=torch.float64))
        tick = time.perf_counter()
        scores[name] = core._core.predict_scores(feat[idx], state, device=device, batch_size=1024) if len(idx) else np.empty((0, 57), np.float64)
        cost[name+'_score_seconds'] = time.perf_counter()-tick
        need(scores[name].shape == (len(idx), 57) and scores[name].dtype == np.float64 and np.isfinite(scores[name]).all(), 'score finite')
        if len(first):
            cpu = core._core.predict_scores(feat[first], state, device='cpu', batch_size=1024)
            positions = np.searchsorted(idx, first); diff = float(np.max(np.abs(cpu-scores[name][positions])))
            need(diff <= 1e-8, 'CPU/GPU sample score discrepancy'); cpu_gpu[name] = diff
        else: cpu_gpu[name] = None
    old = selection['old_variants']; tr = old['linear']['temperature']; tt = old['random_relu']['temperature']
    probs = np.repeat(p0[None, :, :], 6, axis=0)
    tuples = [(old['linear']['alpha'], 0.), (old['random_relu']['alpha'], 1.),
              selection['single_tuple'], selection['mix_tuple']]
    for i, (alpha, beta) in enumerate(tuples, 2):
        tick = time.perf_counter()
        if len(idx):
            mixed = core.mix_probability(p0[idx], scores['linear'], scores['random_relu'], tr, tt, alpha, beta)
            if alpha == 0: need(mixed.dtype == p0.dtype and mixed.tobytes() == p0[idx].tobytes(), 'alpha zero source copy')
            probs[i, idx] = mixed.astype(np.float32)
        if alpha == 0: need(probs[i].tobytes() == p0.tobytes(), 'alpha zero branch')
        probabilities(probs[i], n); cost[BRANCHES[i]+'_mix_seconds'] = time.perf_counter()-tick
    need(probs[0].tobytes() == probs[1].tobytes(), 'zero must equal source')
    pred = probs.argmax(axis=2).astype(np.uint8)
    checks = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
                  model_parameters_unchanged=True, source_zero_exact=True, source_zero_argmax_equal=np.array_equal(pred[0], pred[1]),
                  point_id_is_raw_row=True, invalid_feature_count=int((~valid).sum()), invalid_feature_rows=np.flatnonzero(~valid).tolist(),
                  cpu_gpu_score_max_abs=cpu_gpu, identical_single_mixture=selection['single_tuple'] == selection['mix_tuple'])
    if checks['identical_single_mixture']: need(probs[4].tobytes() == probs[5].tobytes(), 'identical tuples differ')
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
        self.completed_scenes = 0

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
                 worker=(__file__, args.worker_sha256), cache_worker=(args.cache_worker, CACHE_WORKER))
    for path, digest in paths.values(): check(); bind(path, digest); need(not overlaps(out, path), 'output overlaps input')
    for path in (args.old_selection_dir, args.selection_dir, args.cache_root):
        if path: need(not overlaps(out, path), 'output overlaps input directory')
    ref = module_at(args.cache_worker, CACHE_WORKER, '_dual_cache_reference')
    old, old_selection, old_models, oof = verify_old(args.old_selection_dir, args.old_selection_seal_sha256, ref, check, args.stage == 'select')
    inputs = selection_inputs(args, old)
    import torch
    old_backend = dict(interop=torch.get_num_interop_threads(), dtype=torch.get_default_dtype(),
        precision=torch.get_float32_matmul_precision(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, enabled=torch.backends.cudnn.enabled,
        benchmark=torch.backends.cudnn.benchmark, deterministic=torch.backends.cudnn.deterministic,
        algorithms=torch.are_deterministic_algorithms_enabled(), warn=torch.is_deterministic_algorithms_warn_only_enabled())
    device = 'cpu' if args.stage == 'select' else 'cuda:0'
    if device == 'cpu': need(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'select requires empty CUDA_VISIBLE_DEVICES')
    try:
        with ref.runtime_scope(torch, terminal, device=device):
            core = module_at(args.core, args.core_sha256, '_dual_operators')
            terminal.runtime.update(device=device, source_model_forward_executed=False, source_forward_executed=False,
                                    source_model_loaded=False, query_labels_read=False)
            if args.stage == 'select':
                need(args.selection_dir is None and args.selection_seal_sha256 is None and args.cache_root is None
                     and args.cache_seal_sha256 is None, 'select takes no query inputs')
                terminal.progress('support_selection'); validate_oof(oof)
                v = old_selection['variants']; raw = v['linear']; relu = v['random_relu']
                start = time.perf_counter()
                selected = core.select_mixture(oof['source_prob'], oof['linear_score_'+RIDGES[raw['lambda_rel']]],
                    oof['random_relu_score_'+RIDGES[relu['lambda_rel']]], oof['label'], oof['room'], raw['temperature'], relu['temperature'])
                selected.pop('mix_oof_prob'); selected.pop('single_oof_prob')
                selected.update(old_variants=v, projection_sha256=W_SHA, source_model_saw_support=True,
                                selection_is_unbiased_evaluation=False, query_labels_read=False)
                terminal.cost['selection_seconds'] = time.perf_counter()-start
                write_json(out/'selection.json', selected)
                src = ref.safe_path(args.old_selection_dir, 'models.npz')
                with src.open('rb') as f, (out/'models.npz').open('xb') as dest: shutil.copyfileobj(f, dest); dest.flush(); os.fsync(dest.fileno())
                bind(out/'models.npz', old['files']['models.npz']); bind(src, old['files']['models.npz'])
                terminal.cost['historical_reused_selection_cost'] = read_json(ref.safe_path(args.old_selection_dir, 'cost.json'))
                terminal.cost['historical_reuse_note'] = 'Existing support extraction, OOF ridge and temperature costs are historical, not free.'
                records = []; result = dict(scene_count=0, mix_tuple=selected['mix_tuple'], single_tuple=selected['single_tuple'])
            else:
                need(all((args.selection_dir, args.selection_seal_sha256, args.cache_root, args.cache_seal_sha256)), 'query inputs required')
                selection, models, _ = verify_selection(args.selection_dir, args.selection_seal_sha256, inputs, ref, check)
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
    finally:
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
            if sys.exc_info()[0] is None: raise
    need(not terminal.secondary, 'runtime restoration failed')
    for path, digest in paths.values(): check(); bind(path, digest)
    bind(ref.safe_path(args.old_selection_dir, 'selection_seal.json'), OLD_SEAL)
    if args.stage != 'select':
        bind(ref.safe_path(args.selection_dir, 'selection_seal.json'), args.selection_seal_sha256)
        bind(ref.safe_path(args.cache_root, 'cache_seal.json'), args.cache_seal_sha256)
    write_json(out/'input_identity.json', dict(inputs=inputs, source_seed=20261106, source_model_state_sha256=MODEL,
        source_model_loaded=False, source_model_forward_executed=False, source_model_update_count=0,
        support_point_labels_read=args.stage == 'select', query_labels_read=False))
    write_json(out/'runtime.json', terminal.runtime)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started, fit_count=0, temperature_fit_count=0,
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
    result['selection_seal_sha256' if args.stage == 'select' else 'prediction_seal_sha256'] = sha(out/name)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--stage', choices=tuple(BUDGETS), required=True)
    for key in ('core', 'core-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'old-selection-dir',
                'old-selection-seal-sha256', 'cache-worker', 'out-dir'): ap.add_argument('--'+key, required=True)
    for key in ('selection-dir', 'selection-seal-sha256', 'cache-root', 'cache-seal-sha256'): ap.add_argument('--'+key)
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
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started, fit_count=0,
                                 temperature_fit_count=0, source_model_forward_executed=False, query_labels_read=False)
            write_json(out/'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel(); ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, engineering_passed=ok, stage=args.stage, scene_count=result.get('scene_count', terminal.completed_scenes),
            fit_count=0, temperature_fit_count=0, source_model_loaded=False, source_model_forward_executed=False,
            source_model_update_count=0, query_labels_read=False, evaluation_performed=False, formal_eligible=False,
            automatic_next_stage=False, elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if error is not None: summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
            traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(out/name, summary, replace=True)
        finally: terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__': raise SystemExit(main())
