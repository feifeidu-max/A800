#!/usr/bin/env python3
"""Frozen dual-teacher support cache selection and scene prediction, without query GT."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
QUERY_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
OLD_PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
PROTOCOL_SHA = '5fd72b50dfdb6bd95216332524f554ff80ad81a6b2f69831ff3acecd3a337893'
SOURCE_SEAL_SHA = 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018'
ROWS, ROOMS, SCANS, CLASSES, DIM, BATCH = 7135, 191, 237, 57, 256, 1024
VARIANTS = ('room_kernel', 'point_kernel', 'prototype')
BRANCHES = ('source', 'zero_update', 'point_kernel', 'prototype', 'room_kernel')
BETAS, ALPHAS = (1., 5.5, 10.), (0., .25, .5, 1., 2., 4.)
BUDGETS = {'select': (300, 330), 'smoke': (600, 630), 'full': (2400, 2430)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'selection_seal.json', 'prediction_seal.json', 'timeout.json'}


def need(value, message):
    if not bool(value): raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): digest.update(block)
    return digest.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None, 'invalid SHA-256')
    need(sha(path) == expected, 'input SHA mismatch: ' + str(path))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                      allow_nan=False).encode('utf-8')).hexdigest()


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace: os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'object NPZ forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def safe_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe member')
    rel = PurePosixPath(name); need(not rel.is_absolute() and '..' not in rel.parts and str(rel) == name, 'unsafe member')
    path = Path(root); need(not path.is_symlink(), 'sealed root is symlink')
    for part in rel.parts:
        path = path / part; need(not path.is_symlink(), 'sealed path is symlink')
    need(path.is_file(), 'missing sealed member: ' + name)
    return path


def checked_npz(path, expected, keys=None, exact=False):
    bind(path, expected)
    with np.load(str(path), allow_pickle=False) as data:
        need(keys is None or (set(data.files) == set(keys) if exact else set(keys) <= set(data.files)), 'NPZ schema')
        result = {key: data[key] for key in (data.files if keys is None else keys)}
    need(all(value.dtype.kind != 'O' for value in result.values()), 'object NPZ forbidden')
    bind(path, expected); return result


def module_at(path, expected, name):
    bind(path, expected); spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import verified core')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); bind(path, expected)
    return module


def probability_gate(p, n):
    need(isinstance(p, np.ndarray) and p.shape == (n, CLASSES) and p.dtype in (np.float32, np.float64)
         and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
         and np.allclose(p.sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0), 'invalid probability')


def validate_support(source, bank, manifest):
    need(set(source) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}
         and set(bank) == {'scene', 'point_id', 'coord', 'feat', 'label'}, 'support schema')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        a, b = source[key], bank[key]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'source/bank byte mismatch: ' + key)
    scenes, ids, features, labels = source['scene'], source['point_id'], source['feat'], bank['label']
    need(source['row_index'].dtype == np.int64 and np.array_equal(source['row_index'], np.arange(ROWS, dtype=np.int64))
         and scenes.dtype.kind == 'U' and scenes.shape == ids.shape == (ROWS,) and ids.dtype == np.int64
         and np.all(ids >= 0) and len(set(zip(scenes.tolist(), ids.tolist()))) == ROWS, 'support point identity')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) is not None for s in scenes), 'support scene name')
    rooms = np.asarray([str(s)[:9] for s in scenes])
    need(len(np.unique(scenes)) == SCANS and len(np.unique(rooms)) == ROOMS, 'support scan/room inventory')
    need(features.dtype == np.float32 and features.shape == (ROWS, DIM) and np.isfinite(features).all()
         and np.all(np.linalg.norm(features.astype(np.float64), axis=1) > 0), 'support features')
    need(source['coord'].dtype == np.float32 and source['coord'].shape == (ROWS, 3)
         and np.isfinite(source['coord']).all(), 'support coordinates')
    probability_gate(source['prob'], ROWS)
    need(source['prob'].dtype == np.float32 and labels.shape == (ROWS,) and labels.dtype.kind in 'iu'
         and np.array_equal(np.unique(labels), np.arange(CLASSES)), 'support label/space')
    need(np.all(source['prob'][np.arange(ROWS), labels] > 0), 'source has zero support true-class probability')
    need(manifest['control_memory_sha256'] == BANK_SHA and manifest['control_nodes'] == ROWS
         and manifest['num_classes'] == CLASSES and manifest['num_base'] == 12
         and set(manifest['allowed_labels_by_scene']) == set(scenes.tolist())
         and manifest['config_sha256'] == CONFIG_SHA and manifest['checkpoint_sha256'] == CHECKPOINT_SHA
         and manifest['feature_io_sha256'] == EXTRACTOR_SHA
         and manifest['model_sha256_before'] == manifest['model_sha256_after'] == MODEL_SHA
         and manifest['seed'] == 20261106, 'support source manifest identity')
    for scene in np.unique(scenes):
        need(set(map(int, labels[scenes == scene])).issubset(set(manifest['allowed_labels_by_scene'][str(scene)])), 'unauthorized support label')
    counts = np.asarray([len(np.unique(rooms[labels == c])) for c in range(CLASSES)], dtype=np.int64)
    need(np.all(counts >= 2), 'class has fewer than two physical rooms')
    return rooms, counts


def validate_plan(plan):
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == 20261106
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == 12
         and plan.get('bank_manifest_sha256') == BANK_MANIFEST_SHA and plan.get('excluded_support_room_count') == ROOMS
         and plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'fixed query plan identity')
    rows = plan['scenes']; names = [row['scene'] for row in rows]; rooms = [row['physical_room'] for row in rows]
    need(len(names) == 12 and names == sorted(names) and len(set(names)) == len(set(rooms)) == 12
         and 'scene0081_00' in names and all(re.fullmatch(r'scene\d{4}_\d{2}', s) and r == s[:9] for s, r in zip(names, rooms))
         and not set(rooms) & set(plan['excluded_locked_rooms']), 'fixed query scene inventory')
    return rows


def validate_query_cache(root, rows, check):
    seal_path = safe_path(root, 'cache_seal.json'); bind(seal_path, QUERY_CACHE_SHA); seal = read_json(seal_path)
    names = [row['scene'] for row in rows]; identity = seal['input_identity']
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['cache_kind'] == 'source_val_development'
         and seal['scene_count'] == 12 and seal['scene_list'] == names and seal['labels_read'] is False
         and seal['query_gt_loaded'] is False and identity['plan_sha256'] == PLAN_SHA
         and identity['protocol_sha256'] == OLD_PROTOCOL_SHA and identity['extractor_sha256'] == EXTRACTOR_SHA
         and identity['config_sha256'] == CONFIG_SHA and identity['checkpoint_sha256'] == CHECKPOINT_SHA
         and identity['model_state_sha256'] == MODEL_SHA and identity['source_seed'] == 20261106
         and seal['input_identity_sha256'] == json_sha(identity), 'query cache source identity')
    need([record['scene'] for record in seal['scenes']] == names, 'query cache scene order')
    for row, record in zip(rows, seal['scenes']):
        check(); scene = row['scene']; prefix = 'scenes/' + scene + '/'
        need(seal['files'][prefix + 'query.npz'] == record['query_sha256']
             and seal['files'][prefix + 'commit.json'] == record['commit_sha256'], 'query cache member binding')
        path = safe_path(root, prefix + 'commit.json'); bind(path, record['commit_sha256']); commit = read_json(path)
        need(commit['scene'] == scene and commit['status'] == 'committed' and commit['points'] == record['points']
             and commit['query_sha256'] == record['query_sha256'] and commit['source_seed'] == 20261106
             and commit['labels_read'] is False and commit['query_gt_loaded'] is False
             and commit['model_state_sha256'] == MODEL_SHA and commit['coord_bitwise_equal'] is True
             and all(commit['geometry_sha256_before'][k] == commit['geometry_sha256_after'][k] == row['geometry'][k]['sha256']
                     for k in ('coord', 'color', 'normal')), 'query commit identity')
    bind(seal_path, QUERY_CACHE_SHA); return seal


def load_support(args, check):
    source_path, bank_path, manifest_path = Path(args.source_support), Path(args.bank), Path(args.bank_manifest)
    source_seal_path = safe_path(source_path.parent, 'cache_seal.json')
    bind(source_seal_path, SOURCE_SEAL_SHA); source_seal = read_json(source_seal_path)
    need(source_seal['schema_version'] == 1 and source_seal['status'] == 'sealed'
         and source_seal['cache_kind'] == 'source' and source_seal['complete_source_support'] is True
         and source_seal['labels_read'] is False and source_seal['files']['source_support.npz'] == SOURCE_SHA,
         'source support seal identity')
    identity = source_seal['input_identity']
    need(identity['control_memory_sha256'] == BANK_SHA and identity['bank_manifest_sha256'] == BANK_MANIFEST_SHA
         and identity['source_checkpoint_sha256'] == CHECKPOINT_SHA and identity['source_config_sha256'] == CONFIG_SHA
         and identity['source_model_state_sha256'] == MODEL_SHA and identity['extractor_sha256'] == EXTRACTOR_SHA
         and identity['seed'] == 20261106, 'support cache source identity')
    check(); source = checked_npz(source_path, SOURCE_SHA)
    check(); bank = checked_npz(bank_path, BANK_SHA, ('scene', 'point_id', 'coord', 'feat', 'label'))
    bind(manifest_path, BANK_MANIFEST_SHA); manifest = read_json(manifest_path); bind(manifest_path, BANK_MANIFEST_SHA)
    rooms, room_counts = validate_support(source, bank, manifest)
    bind(source_seal_path, SOURCE_SEAL_SHA); check()
    return source, bank['label'].astype(np.int64, copy=True), rooms, room_counts


def validate_selection(selection):
    need(set(selection) == set(VARIANTS), 'selection variant inventory')
    for variant in VARIANTS:
        chosen = selection[variant]
        need(chosen['alpha'] in ALPHAS and ((chosen['alpha'] == 0. and chosen['beta'] is None)
             or (chosen['alpha'] != 0. and chosen['beta'] in BETAS)), 'selection tuple outside fixed grid')
        need(all(np.isfinite(chosen[key]) for key in ('baseline_nll', 'selected_nll', 'improvement'))
             and abs((chosen['baseline_nll']-chosen['selected_nll'])-chosen['improvement']) <= 1e-10,
             'selection loss diagnostics')
        need(len(chosen['grid']) == 16, 'selection unique grid must have 16 rows')
        grid = [(row['beta'], row['alpha']) for row in chosen['grid']]
        expected = {(None, 0.)} | {(b, a) for b in BETAS for a in ALPHAS if a != 0.}
        need(len(set(grid)) == 16 and set(grid) == expected and all(np.isfinite(row['nll']) for row in chosen['grid']), 'selection grid identity')
        baseline = next(row['nll'] for row in chosen['grid'] if row['alpha'] == 0.)
        need(abs(baseline-chosen['baseline_nll']) <= 1e-12, 'selection baseline mismatch')
        best = min(row['nll'] for row in chosen['grid'])
        if baseline-best <= 1e-12:
            expected_row = next(row for row in chosen['grid'] if row['alpha'] == 0.)
        else:
            tied = [row for row in chosen['grid'] if row['nll'] <= best+1e-12]
            expected_row = min(tied, key=lambda row: (row['alpha'], -1. if row['beta'] is None else row['beta']))
        need(chosen['alpha'] == expected_row['alpha'] and chosen['beta'] == expected_row['beta']
             and abs(chosen['selected_nll']-expected_row['nll']) <= 1e-12, 'selection rule mismatch')
    return any(selection[variant]['alpha'] != 0. for variant in VARIANTS)


def verify_selection(root, expected, inputs, check):
    path = safe_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == 'select'
         and seal['query_labels_read'] is False and seal['inputs'].get('worker') == inputs.get('worker')
         and {key: value for key, value in seal['inputs'].items() if key != 'worker'}
         == {key: value for key, value in inputs.items() if key != 'worker'}, 'selection identity mismatch')
    need(set(seal['files']) == {'selection.json', 'support_oof.npz', 'input_identity.json', 'runtime.json', 'cost.json'},
         'selection file inventory')
    for name, digest in seal['files'].items(): check(); bind(safe_path(root, name), digest)
    selection = read_json(safe_path(root, 'selection.json')); any_nonzero = validate_selection(selection['variants'])
    need(selection['any_nonzero'] == any_nonzero, 'selection stop mismatch')
    bind(path, expected); return selection


@contextmanager
def runtime_scope(torch, terminal, device='cuda:0'):
    cuda = device.startswith('cuda')
    need(all(os.environ.get(name) == '4' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
         'CPU4 dispatch environment required')
    if cuda:
        need(device == 'cuda:0' and os.environ.get('CUDA_VISIBLE_DEVICES') == '1' and torch.cuda.is_available() and torch.cuda.device_count() == 1,
             'GPU1 exclusive visible device as cuda:0 required')
        torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
    numpy_rng = np.random.get_state(); python_rng = random.getstate(); cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(0).clone() if cuda else None
    old = dict(threads=torch.get_num_threads(), matmul=torch.backends.cuda.matmul.allow_tf32,
               cudnn=torch.backends.cudnn.allow_tf32, dtype=torch.get_default_dtype())
    try:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        terminal.runtime = dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
            physical_gpu=1 if cuda else None, cpu_threads=4, batch_size=BATCH, computation='FP32 GEMM, FP64 reweight',
            amp=False, tf32=False, source_forward_executed=False, query_labels_read=False)
        yield
    finally:
        errors = []
        try:
            if cuda:
                terminal.cost['peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated(0))
                terminal.cost['peak_reserved_bytes'] = int(torch.cuda.max_memory_reserved(0))
            random.setstate(python_rng); np.random.set_state(numpy_rng); torch.set_rng_state(cpu_rng)
            if cuda: torch.cuda.set_rng_state(cuda_rng, 0)
        except BaseException as error: errors.append('rng/peak: ' + repr(error))
        try:
            torch.set_num_threads(old['threads']); torch.backends.cuda.matmul.allow_tf32 = old['matmul']
            torch.backends.cudnn.allow_tf32 = old['cudnn']
            need(torch.get_default_dtype() == old['dtype'], 'default dtype changed')
        except BaseException as error: errors.append('backend: ' + repr(error))
        terminal.secondary.extend(errors)
        if errors and sys.exc_info()[0] is None: raise RuntimeError('; '.join(errors))


def run_selection(source, labels, rooms, room_counts, op, terminal, device='cuda:0'):
    started = time.perf_counter()
    support = op.prepare_support(source['feat'], labels, rooms)
    weights = np.asarray(op.training_weights(labels, rooms))
    need(weights.dtype == np.float64 and weights.shape == (ROWS,) and np.isfinite(weights).all() and np.all(weights > 0)
         and abs(float(weights.sum())-1.) < 1e-12, 'training weight schema')
    expected_weights = np.empty(ROWS, dtype=np.float64)
    for c in range(CLASSES):
        for room in np.unique(rooms[labels == c]):
            mask = (labels == c) & (rooms == room)
            expected_weights[mask] = 1. / (CLASSES * room_counts[c] * int(mask.sum()))
    need(np.allclose(weights, expected_weights, atol=1e-15, rtol=0), 'class/room/point weights mismatch')
    terminal.cost['support_prepare_seconds'] = time.perf_counter()-started
    selected = {}; oof = dict(row_index=source['row_index'].copy(), scene=source['scene'].copy(),
        point_id=source['point_id'].copy(), room=rooms.copy(), label=labels.copy(), weight=weights,
        source_prob=source['prob'].copy())
    for index, variant in enumerate(VARIANTS):
        terminal.progress('select', index, len(VARIANTS), branch=variant); terminal.check()
        osync = getattr(terminal, 'torch', None)
        if osync is not None and device.startswith('cuda'): osync.cuda.synchronize(0)
        tick = time.perf_counter()
        row = op.select_hyperparams(source['feat'], source['prob'], labels, rooms, support, variant,
                                    device=device, batch_size=BATCH)
        if osync is not None and device.startswith('cuda'): osync.cuda.synchronize(0)
        terminal.cost.setdefault('selection_variants', {})[variant] = dict(selection_seconds=time.perf_counter()-tick)
        scores = row.pop('oof_scores'); prob = row.pop('oof_prob')
        need(set(scores) == set(BETAS), 'OOF score beta inventory')
        for beta, suffix in ((1., 'b1'), (5.5, 'b5p5'), (10., 'b10')):
            score = np.asarray(scores[beta])
            need(score.shape == (ROWS, CLASSES) and score.dtype.kind == 'f' and np.isfinite(score).all(), 'OOF score schema')
            oof[variant + '_score_' + suffix] = score
        if row['alpha'] == 0.:
            need(prob.dtype == source['prob'].dtype and prob.tobytes() == source['prob'].tobytes(), 'alpha-zero OOF changed source')
        probability_gate(prob, ROWS)
        oof[variant + '_prob'] = np.asarray(prob, dtype=np.float64)
        recomputed_nll = float(op.nll(prob, labels, weights))
        need(abs(recomputed_nll-row['selected_nll']) <= 1e-8, 'chosen OOF NLL mismatch')
        selected[variant] = row
    any_nonzero = validate_selection(selected)
    terminal.cost['selection_total_seconds'] = time.perf_counter()-started
    return dict(variants=selected, any_nonzero=any_nonzero, source_model_saw_support=True,
                selection_is_unbiased_evaluation=False, query_labels_read=False), oof


def predict_scene(scene, query, selection, support, op, terminal, device='cuda:0'):
    n = len(query['point_id']); ids, feat, p0 = query['point_id'], query['feat'], query['prob']
    need(set(query) == {'point_id', 'coord', 'feat', 'prob'} and ids.dtype == np.int64
         and np.array_equal(ids, np.arange(n, dtype=np.int64)) and feat.dtype == np.float32 and feat.shape == (n, DIM)
         and query['coord'].dtype == np.float32 and query['coord'].shape == (n, 3)
         and np.isfinite(query['coord']).all(), 'query cache identity')
    probability_gate(p0, n); need(p0.dtype == np.float32, 'source probability must be float32')
    valid = np.isfinite(feat).all(axis=1)
    norms = np.zeros(n, dtype=np.float64)
    norms[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1)
    valid &= np.isfinite(norms) & (norms > 0)
    invalid = np.flatnonzero(~valid)
    probs = np.empty((5, n, CLASSES), dtype=np.float32); probs[0] = p0
    durations = {}; comparisons = {}; comparison_reason = {}; cast_diff = {}
    # Zero branch deliberately exercises a score followed by alpha-zero reweight.
    probe_idx = np.flatnonzero(valid)
    if len(probe_idx):
        terminal.check(); tick = time.perf_counter()
        score = np.asarray(op.score(feat[probe_idx], support, BETAS[0], 'room_kernel', device=device, batch_size=BATCH))
        need(score.shape == (len(probe_idx), CLASSES) and np.isfinite(score).all(), 'zero control score')
        zero = op.reweight(p0[probe_idx], score, 0.)
        need(zero.dtype == p0.dtype and zero.tobytes() == p0[probe_idx].tobytes(), 'alpha-zero not exact')
        durations['zero_update'] = dict(score_and_reweight_seconds=time.perf_counter()-tick,
                                        blocks=(len(probe_idx)+BATCH-1)//BATCH)
        del score, zero
    else:
        durations['zero_update'] = dict(score_and_reweight_seconds=0., blocks=0)
    probs[1] = p0
    for branch_index, variant in enumerate(BRANCHES[2:], 2):
        terminal.check(); chosen = selection['variants'][variant]; probs[branch_index] = p0
        duration = {'score_seconds': 0., 'reweight_seconds': 0., 'blocks': 0}; max_cast = 0.
        comparisons[variant] = None
        if len(probe_idx):
            # For alpha=0, no arbitrary beta is selected: the output is source exactly.
            if chosen['alpha'] != 0.:
                terminal.check(); tick = time.perf_counter()
                score = np.asarray(op.score(feat[probe_idx], support, chosen['beta'], variant, device=device, batch_size=BATCH))
                need(score.shape == (len(probe_idx), CLASSES) and np.isfinite(score).all(), 'query score schema')
                duration['score_seconds'] = time.perf_counter()-tick; duration['blocks'] = (len(probe_idx)+BATCH-1)//BATCH
                tick = time.perf_counter(); q64 = op.reweight(p0[probe_idx], score, chosen['alpha'])
                probability_gate(q64, len(probe_idx)); q32 = q64.astype(np.float32)
                max_cast = float(np.max(np.abs(q64-q32.astype(np.float64))))
                probs[branch_index, probe_idx] = q32; duration['reweight_seconds'] = time.perf_counter()-tick
                first = np.flatnonzero(valid[:min(16, n)])
                if len(first):
                    gpu = np.asarray(op.score(feat[first], support, chosen['beta'], variant, device=device, batch_size=BATCH), dtype=np.float64)
                    cpu = np.asarray(op.score(feat[first], support, chosen['beta'], variant, device='cpu', batch_size=BATCH), dtype=np.float64)
                    comparisons[variant] = float(np.max(np.abs(gpu-cpu)))
                    need(comparisons[variant] <= 1e-5, 'CPU/GPU score discrepancy')
            else:
                need(probs[branch_index].tobytes() == p0.tobytes(), 'alpha-zero chosen branch changed source')
        cast_diff[variant] = max_cast; durations[variant] = duration
        comparison_reason[variant] = ('alpha_zero_no_score' if chosen['alpha'] == 0. else
                                      'no_valid_first16' if comparisons[variant] is None else None)
        probability_gate(probs[branch_index], n)
    need(probs[0].tobytes() == probs[1].tobytes(), 'source/zero bytes differ')
    predictions = np.stack([prob.argmax(1) for prob in probs]).astype(np.uint8)
    checks = dict(query_labels_read=False, source_model_forward_executed=False, seed=20261106,
        source_zero_exact=True, source_zero_argmax_equal=np.array_equal(predictions[0], predictions[1]),
        point_id_is_raw_row=True, invalid_feature_count=len(invalid), invalid_feature_rows=invalid.tolist(),
        probability_finite_normalized=True, selection={v: {'alpha': selection['variants'][v]['alpha'],
        'beta': selection['variants'][v]['beta']} for v in VARIANTS}, cpu_gpu_score_max_abs=comparisons,
        cpu_gpu_score_reason=comparison_reason,
        fp64_to_fp32_max_abs=cast_diff)
    return probs, predictions, checks, durations


def save_scene(out, scene, query, selection, support, op, terminal, device):
    tick = time.perf_counter()
    probs, pred, checks, costs = predict_scene(scene, query, selection, support, op, terminal, device)
    n = len(query['point_id']); ids = query['point_id']
    paths = {key: stem + '_' + scene + suffix for key, stem, suffix in
             (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
              ('sample', 'sample', '.npz'), ('checks', 'checks', '.json'))}
    need(all(np.array_equal(pred[i], probs[i].argmax(1)) for i in range(5)), 'prediction/probability mismatch')
    terminal.check(); save_tick = time.perf_counter()
    write_npz(out / paths['prediction'], dict(scene=np.asarray(scene), point_id=ids.copy(), pred=pred, branches=np.asarray(BRANCHES)))
    write_npz(out / paths['probability'], dict(scene=np.asarray(scene), point_id=ids.copy(), prob=probs, branches=np.asarray(BRANCHES)))
    write_npz(out / paths['sample'], dict(scene=np.asarray(scene), point_id=ids[:16].copy(), prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    write_json(out / paths['checks'], checks)
    costs['save_seconds'] = time.perf_counter()-save_tick; costs['scene_wall_seconds'] = time.perf_counter()-tick
    terminal.check()
    return dict(scene=scene, points=n, paths=paths, sha256={key: sha(out / path) for key, path in paths.items()},
                invalid_feature_count=checks['invalid_feature_count']), costs


def verify_output(out, stage, inputs):
    out = Path(out); name = 'selection_seal.json' if stage == 'select' else 'prediction_seal.json'
    seal = read_json(out / name)
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == stage
         and seal['query_labels_read'] is False and seal['inputs'] == inputs, 'output seal identity')
    for member, digest in seal['files'].items(): bind(safe_path(out, member), digest)
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(seal['files']), 'unsealed member')
    if stage == 'select':
        need(set(seal['files']) == {'selection.json', 'support_oof.npz', 'input_identity.json', 'runtime.json', 'cost.json'}, 'selection files')
        selection = read_json(out / 'selection.json')
        need(selection['any_nonzero'] == validate_selection(selection['variants']), 'selection result')
    else:
        need(tuple(seal['branches']) == BRANCHES and seal['evaluation_performed'] is False, 'prediction branches')
        rows = seal['scene_predictions']; need(len(rows) == (1 if stage == 'smoke' else 12), 'incomplete scenes')
        for row in rows:
            need(all(seal['files'][path] == row['sha256'][key] for key, path in row['paths'].items()), 'scene artifact binding')
            with np.load(str(out / row['paths']['prediction']), allow_pickle=False) as data:
                need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                     and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
                     and data['pred'].shape == (5, row['points']) and np.all(data['pred'] < CLASSES)
                     and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction output schema')
    return seal


class Terminal:
    def __init__(self, out, stage, started=None):
        self.out, self.stage = Path(out), stage; self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[stage]; self.expired, self.finished = threading.Event(), threading.Event()
        self.lock = threading.RLock(); self.cost = dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[])
        self.runtime = {}; self.secondary = []; self.completed_scenes = 0

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('frozen-cache inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None):
        with self.lock:
            self.check(); value = dict(status='running', stage=self.stage, phase=phase, index=index, total=total,
                scene=scene, branch=branch, elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True); write_json(self.out / 'run.json', value, replace=True)
            print('[CACHE]', phase, index, '/', total, scene or '', branch or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try: write_json(self.out / 'timeout.json', dict(status='timeout', stage=self.stage,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally: os._exit(2)

    def finish(self, result, error, inputs):
        if error is None:
            try:
                self.check(); verify_output(self.out, self.stage, inputs)
                if self.stage != 'select': need(result.get('scene_count') == (1 if self.stage == 'smoke' else 12), 'incomplete scene predictions')
            except BaseException as problem: error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, stage=self.stage, engineering_passed=ok, fit_count=0,
                       scene_count=result.get('scene_count', self.completed_scenes), query_labels_read=False,
                       source_model_forward_executed=False, evaluation_performed=False, formal_eligible=False,
                       method_success=False, automatic_next_stage=False, elapsed_seconds=time.monotonic()-self.started,
                       secondary_errors=self.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(self.out / name, summary, replace=True)
        finally: self.finished.set()
        return ok


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    expected = dict(source_support=SOURCE_SHA, bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA,
                    scene_plan=PLAN_SHA, source_cache_seal=QUERY_CACHE_SHA, protocol=PROTOCOL_SHA)
    need(all(getattr(args, key + '_sha256') == value for key, value in expected.items()), 'fixed input SHA mismatch')
    paths = {key: Path(getattr(args, key)) for key in ('source_support', 'bank', 'bank_manifest', 'scene_plan', 'operators', 'protocol')}
    paths['worker'] = Path(__file__); hashes = {key: getattr(args, key + '_sha256') for key in paths}
    for key, path in paths.items(): check(); bind(path, hashes[key])
    for path in list(paths.values()) + [Path(args.source_cache_dir)] + ([Path(args.selection_dir)] if args.selection_dir else []):
        value, target = path.resolve(), out.resolve()
        need(value != target and value not in target.parents and target not in value.parents, 'output overlaps immutable input')
    source, labels, rooms, counts = load_support(args, check)
    rows = validate_plan(read_json(paths['scene_plan']))
    plan = read_json(paths['scene_plan']); data_root = Path(plan['data_root']).resolve()
    need(out.resolve() != data_root and out.resolve() not in data_root.parents and data_root not in out.resolve().parents,
         'output overlaps geometry data')
    cache = validate_query_cache(args.source_cache_dir, rows, check)
    inputs = dict(hashes, source_cache=QUERY_CACHE_SHA)
    selection = None
    if args.stage != 'select':
        need(args.selection_dir and args.selection_seal_sha256, 'sealed support selection required')
        selection = verify_selection(args.selection_dir, args.selection_seal_sha256, inputs, check)
        need(selection['any_nonzero'] is True, 'all selection alphas zero; no query stage')
        inputs = dict(inputs, selection_seal=args.selection_seal_sha256)
    else:
        need(args.selection_dir is None and args.selection_seal_sha256 is None, 'selection stage does not accept selected state')
    import torch
    terminal.torch = torch
    with runtime_scope(torch, terminal):
        op = module_at(paths['operators'], args.operators_sha256, '_frozen_cache_ops')
        need(all(callable(getattr(op, key, None)) for key in ('prepare_support', 'score', 'reweight', 'training_weights',
                                                                'nll', 'select_hyperparams')), 'cache operator API')
        write_json(out / 'runtime.json', terminal.runtime)
        write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=20261106, source_model_state_sha256=MODEL_SHA,
                   source_model_forward_executed=False, support_labels_authorized=True, query_labels_read=False,
                   source_model_saw_support=True, source_support_cache_seal_sha256=SOURCE_SEAL_SHA))
        if args.stage == 'select':
            terminal.progress('prepare_support', 0, len(VARIANTS))
            selection, oof = run_selection(source, labels, rooms, counts, op, terminal)
            write_json(out / 'selection.json', selection); write_npz(out / 'support_oof.npz', oof)
        else:
            terminal.progress('prepare_support', 0, 1)
            tick = time.perf_counter(); support = op.prepare_support(source['feat'], labels, rooms)
            terminal.cost['support_prepare_seconds'] = time.perf_counter()-tick
            cache_records = {row['scene']: row for row in cache['scenes']}; records = []
            selected_rows = [row for row in rows if args.stage == 'full' or row['scene'] == 'scene0081_00']
            need(len(selected_rows) == (1 if args.stage == 'smoke' else 12), 'query stage scene count')
            for index, row in enumerate(selected_rows):
                scene = row['scene']; record = cache_records[scene]
                terminal.progress('scene', index, len(selected_rows), scene=scene); tick = time.perf_counter()
                query = checked_npz(safe_path(args.source_cache_dir, 'scenes/' + scene + '/query.npz'), record['query_sha256'])
                read_time = time.perf_counter()-tick
                result, cost = save_scene(out, scene, query, selection, support, op, terminal, device='cuda:0')
                cost.update(scene=scene, query_read_seconds=read_time)
                bind(safe_path(args.source_cache_dir, 'scenes/' + scene + '/query.npz'), record['query_sha256'])
                records.append(result); terminal.cost['scenes'].append(cost); terminal.completed_scenes += 1
                terminal.progress('scene_predictions', index+1, len(selected_rows), scene=scene)
                del query
    for key, path in paths.items(): check(); bind(path, hashes[key])
    bind(safe_path(args.source_cache_dir, 'cache_seal.json'), QUERY_CACHE_SHA)
    bind(safe_path(Path(args.source_support).parent, 'cache_seal.json'), SOURCE_SEAL_SHA)
    if args.stage != 'select': bind(safe_path(args.selection_dir, 'selection_seal.json'), args.selection_seal_sha256)
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        source_forward_executed=False, support_model_forward_executed=False, query_labels_read=False,
        source_cache_cost='reused sealed preexisting source extraction and support bank; costs not zero and not incurred in this run',
        single_method_scope='load source point probabilities/features; one selected room-kernel score and reweight',
        batch_size=BATCH, amp=False, tf32=False, fit_count=0)
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE); check()
    seal = dict(schema_version=1, status='sealed', stage=args.stage, inputs=inputs,
                files={name: sha(out / name) for name in files}, query_labels_read=False)
    if args.stage == 'select':
        name = 'selection_seal.json'
        result = dict(any_nonzero=selection['any_nonzero'], chosen={v: dict(alpha=selection['variants'][v]['alpha'],
                       beta=selection['variants'][v]['beta']) for v in VARIANTS})
    else:
        name = 'prediction_seal.json'; seal.update(branches=list(BRANCHES), scene_predictions=records,
                                                   evaluation_performed=False, formal_eligible=False)
        result = dict(scene_count=len(records), selection_seal_sha256=args.selection_seal_sha256)
    write_json(out / name, seal); verify_output(out, args.stage, inputs)
    result['selection_seal_sha256' if args.stage == 'select' else 'prediction_seal_sha256'] = sha(out / name)
    return result, inputs


def parser():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--stage', choices=('select', 'smoke', 'full'), required=True)
    for key in ('source-support', 'source-support-sha256', 'bank', 'bank-sha256', 'bank-manifest', 'bank-manifest-sha256',
                'scene-plan', 'scene-plan-sha256', 'source-cache-dir', 'source-cache-seal-sha256', 'operators', 'operators-sha256',
                'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--selection-dir'); ap.add_argument('--selection-seal-sha256')
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error, inputs = {}, None, {}
    try:
        terminal.check(); result, inputs = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('frozen-cache inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, inputs)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
