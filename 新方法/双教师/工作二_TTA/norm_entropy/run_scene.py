#!/usr/bin/env python3
"""Fixed no-GT, one-step normalization-affine entropy scene worker."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import copy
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

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D')
EXTRACTOR = ROOT / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'
CONFIG = ROOT / 'dual_teacher_v4/work2/cfg_regis1.py'
CHECKPOINT = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
OLD_PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
PROTOCOL_SHA = 'd56bf476c08799b3f51d7b76fbe1e1fd299b2bb8eeda527750fb8445e58dbc46'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_SHA = {
    'pointcept/datasets/scannet.py': '22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934',
    'pointcept/datasets/defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pointcept/engines/test.py': '7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084',
    'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py': '868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362',
}
SEED, CLASSES = 20261106, 57
GEOMETRY = ('coord', 'color', 'normal')
BRANCHES = ('source', 'zero_update', 'norm_entropy')
BUDGETS = {'smoke': (600, 630), 'full': (3600, 3630)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def scene_seed(scene):
    return int(json_sha([SEED, 'val', scene])[:8], 16)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def save_arrays(path, arrays):
    need(all(isinstance(a, np.ndarray) and a.dtype.kind != 'O' for a in arrays.values()), 'object arrays forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def safe_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe sealed member')
    parts = PurePosixPath(name)
    need(not parts.is_absolute() and '..' not in parts.parts and str(parts) == name, 'unsafe sealed member')
    path = Path(root)
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed member is a symlink')
    need(path.is_file(), 'sealed member missing: ' + name)
    return path


def bind(path, expected):
    need(re.fullmatch(r'[0-9a-f]{64}', expected or '') is not None, 'invalid SHA-256')
    need(sha(path) == expected, 'input SHA mismatch: ' + str(path))
    return expected


def validate_plan(plan):
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == SEED
         and plan.get('num_classes') == 57 and plan.get('num_base') == 12
         and plan.get('bank_manifest_sha256') == BANK_MANIFEST_SHA
         and plan.get('excluded_support_room_count') == 191, 'fixed plan identity')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'plan no-label selection')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and len(rows) == 12, 'fixed plan needs twelve scenes')
    names, rooms = [], []
    for row in rows:
        scene = row.get('scene', '')
        need(re.fullmatch(r'scene\d{4}_\d{2}', scene) is not None and row.get('physical_room') == scene[:9], 'scene identity')
        geometry = row.get('geometry', {})
        need(set(geometry) == set(GEOMETRY), 'geometry whitelist')
        for key in GEOMETRY:
            entry = geometry[key]
            expected = Path(plan['data_root']) / 'val' / scene / (key + '.npy')
            need(Path(entry['path']) == expected and re.fullmatch(r'[0-9a-f]{64}', entry['sha256']) is not None, 'geometry identity')
        names.append(scene)
        rooms.append(scene[:9])
    need(names == sorted(names) and len(set(names)) == len(set(rooms)) == 12
         and not set(rooms) & set(plan.get('excluded_locked_rooms', [])), 'fixed scene inventory')
    need('scene0081_00' in names, 'fixed smoke scene missing')
    return rows


def verify_cache(root, expected, rows, check):
    root = Path(root)
    path = safe_path(root, 'cache_seal.json')
    need(expected == CACHE_SHA, 'historical cache identity')
    bind(path, expected)
    seal = read_json(path)
    names = [row['scene'] for row in rows]
    identity = seal['input_identity']
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed'
         and seal['cache_kind'] == 'source_val_development' and seal['scene_count'] == 12
         and seal['scene_list'] == names and seal['labels_read'] is False
         and seal['query_gt_loaded'] is False, 'historical cache inventory')
    need(identity['plan_sha256'] == PLAN_SHA and identity['protocol_sha256'] == OLD_PROTOCOL_SHA
         and identity['extractor_sha256'] == EXTRACTOR_SHA and identity['config_sha256'] == CONFIG_SHA
         and identity['checkpoint_sha256'] == CHECKPOINT_SHA and identity['registration_sha256'] == REGISTRATION_SHA
         and identity['source_sha256'] == SOURCE_SHA and identity['model_state_sha256'] == MODEL_SHA
         and identity['source_seed'] == SEED and identity['split'] == 'val'
         and seal['input_identity_sha256'] == json_sha(identity)
         and seal['model_state_before'] == seal['model_state_after'] == MODEL_SHA, 'historical cache source identity')
    expected_files = {'runtime.json'} | {'scenes/' + scene + '/' + name for scene in names for name in ('query.npz', 'commit.json')}
    need(set(seal['files']) == expected_files, 'historical cache file inventory')
    need([row['scene'] for row in seal['scenes']] == names, 'historical cache scene order')
    bind(safe_path(root, 'runtime.json'), seal['files']['runtime.json'])
    for plan, record in zip(rows, seal['scenes']):
        check()
        scene = plan['scene']
        prefix = 'scenes/' + scene + '/'
        need(type(record['points']) is int and record['points'] > 0
             and record['query_sha256'] == seal['files'][prefix + 'query.npz']
             and record['commit_sha256'] == seal['files'][prefix + 'commit.json'], 'historical cache record')
        commit_path = safe_path(root, prefix + 'commit.json')
        bind(commit_path, record['commit_sha256'])
        commit = read_json(commit_path)
        checks = commit['extractor_checks']
        need(commit['status'] == 'committed' and commit['scene'] == scene and commit['physical_room'] == scene[:9]
             and commit['split'] == 'val' and commit['query_sha256'] == record['query_sha256']
             and commit['points'] == record['points'] and commit['seed'] == scene_seed(scene)
             and commit['source_seed'] == SEED and commit['model_state_sha256'] == MODEL_SHA
             and commit['labels_read'] is False and commit['query_gt_loaded'] is False
             and commit['coord_bitwise_equal'] is True and checks['same_forward'] is True
             and checks['query_gt_loaded'] is False and checks['amp'] is False
             and checks['point_id_is_raw_row'] is True and checks['raw_points'] == record['points'], 'historical commit identity')
        need(all(commit['geometry_sha256_before'][k] == commit['geometry_sha256_after'][k] == plan['geometry'][k]['sha256']
                 for k in GEOMETRY), 'historical geometry identity')
    bind(path, expected)
    return seal


def load_historical(root, record, check):
    scene, n = record['scene'], record['points']
    path = safe_path(root, 'scenes/' + scene + '/query.npz')
    check()
    bind(path, record['query_sha256'])
    with np.load(str(path), allow_pickle=False) as data:
        need(set(data.files) == {'point_id', 'coord', 'feat', 'prob'}, 'historical query fields')
        ids, prob = data['point_id'], data['prob']
    need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), 'historical raw point axis')
    probability_gate(prob, n)
    bind(path, record['query_sha256'])
    check()
    return prob


def probability_gate(prob, n):
    need(isinstance(prob, np.ndarray) and prob.dtype == np.float32 and prob.shape == (n, CLASSES)
         and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
         and np.allclose(prob.sum(1), 1., atol=1e-5, rtol=0), 'invalid float32 probability')


def compare_prob(a, b):
    need(a.shape == b.shape and a.ndim == 2, 'probability comparison axis')
    return dict(max_abs_diff=float(np.max(np.abs(a - b))),
                argmax_different=int(np.count_nonzero(a.argmax(1) != b.argmax(1))))


def source_parity(a, b):
    result = compare_prob(a, b)
    need(result['argmax_different'] == 0 and result['max_abs_diff'] <= 1e-5, 'same-run source parity failed')
    return result


def imported_source_paths(modules):
    loaded = {}
    for name, module in modules:
        if name == 'pointcept' or name.startswith('pointcept.'):
            origin = getattr(module, '__file__', None)
            if origin is not None:
                path = Path(origin).resolve()
                need(ROOT.resolve() in path.parents, 'pointcept import escaped fixed checkout')
                loaded[name] = str(path)
            else:
                paths = [Path(value).resolve() for value in getattr(module, '__path__', [])]
                need(paths and all(ROOT.resolve() in path.parents for path in paths), 'pointcept namespace escaped fixed checkout')
                loaded[name] = dict(namespace_paths=[str(path) for path in paths])
    return loaded


def module_at(path, expected, name):
    bind(path, expected)
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import verified module')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(path, expected)
    return module


def capture_rng(torch, cuda):
    return dict(python=random.getstate(), numpy=copy.deepcopy(np.random.get_state()),
                cpu=torch.get_rng_state().clone(),
                cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)


def restore_rng(torch, state, cuda):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if cuda:
        torch.cuda.set_rng_state(state['cuda'], 0)


def rng_equal(a, b):
    return (a['python'] == b['python'] and a['numpy'][0] == b['numpy'][0]
            and np.array_equal(a['numpy'][1], b['numpy'][1]) and a['numpy'][2:] == b['numpy'][2:]
            and np.array_equal(a['cpu'].cpu().numpy(), b['cpu'].cpu().numpy())
            and ((a['cuda'] is None and b['cuda'] is None)
                 or (a['cuda'] is not None and b['cuda'] is not None
                     and np.array_equal(a['cuda'].cpu().numpy(), b['cuda'].cpu().numpy()))))


def backend_state(torch):
    return dict(threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                dtype=str(torch.get_default_dtype()), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_enabled=torch.backends.cudnn.enabled,
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                matmul_precision=torch.get_float32_matmul_precision())


def tree_fingerprint(value):
    digest = hashlib.sha256()
    def visit(v):
        if isinstance(v, dict):
            digest.update(b'dict')
            for key in sorted(v):
                digest.update(str(key).encode('utf-8')); visit(v[key])
        elif isinstance(v, (tuple, list)):
            digest.update(type(v).__name__.encode('ascii'))
            for item in v:
                visit(item)
        elif v is None:
            digest.update(b'none')
        else:
            if hasattr(v, 'detach'):
                v = v.detach().cpu().contiguous().numpy()
            array = np.asarray(v)
            need(array.dtype.kind != 'O', 'fragment contains unsupported object')
            digest.update(array.dtype.str.encode('ascii'))
            digest.update(str(array.shape).encode('ascii'))
            digest.update(array.tobytes())
    visit(value)
    return digest.hexdigest()


def prepare_fragments(extractor, io, scene, torch, cuda):
    dataset = extractor._dataset('val')
    prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
    raw = np.asarray(dataset.raw_coord)
    need(raw.ndim == 2 and raw.shape[1] == 3 and raw.dtype == np.float32 and len(raw) > 0
         and np.isfinite(raw).all(), 'invalid raw geometry')
    n = len(raw)
    segment = np.asarray(prepared.pop('segment'))
    need(segment.ndim == 1 and len(segment) == n and np.all(segment == io.IGNORE_INDEX), 'segment is not raw-axis constant ignore')
    need(prepared.get('inverse') is None, 'inverse mapping unsupported')
    if 'origin_segment' in prepared:
        origin = np.asarray(prepared['origin_segment'])
        need(len(origin) == n and np.all(origin == io.IGNORE_INDEX), 'origin segment is not constant ignore')
    fragments = prepared.pop('fragment_list')
    need(isinstance(fragments, (tuple, list)) and len(fragments) > 0, 'missing fragments')
    counts = np.zeros(n, np.int64)
    indices = []
    for fragment in fragments:
        raw_index = fragment['index']
        if hasattr(raw_index, 'detach'):
            raw_index = raw_index.detach().cpu().numpy()
        index = np.asarray(raw_index)
        need(index.ndim == 1 and np.issubdtype(index.dtype, np.integer) and len(index) > 0
             and np.all((index >= 0) & (index < n)) and len(np.unique(index)) == len(index), 'invalid fragment indices')
        index = index.astype(np.int64, copy=True)
        counts[index] += 1
        indices.append(index)
    need(np.all(counts > 0), 'fragment visits do not cover raw points')
    weights = [1.0 / (float(n) * counts[index].astype(np.float64)) for index in indices]
    weight_sum = sum(float(w.sum(dtype=np.float64)) for w in weights)
    need(abs(weight_sum - 1.0) <= 1e-12, 'scene visit weights do not sum to one')
    return dict(raw=raw.copy(), fragments=fragments, indices=indices, counts=counts, weights=weights,
                weight_sum=weight_sum, input_hash=tree_fingerprint(fragments), post_rng=capture_rng(torch, cuda))


def sync(torch, cuda):
    if cuda:
        torch.cuda.synchronize(0)


def tensor_arrays(names, params, grads=False):
    arrays = {'names': np.asarray(names)}
    for i, parameter in enumerate(params):
        value = parameter.grad if grads else parameter
        if value is not None:
            a = value.detach().cpu().contiguous().numpy().copy()
            need(a.dtype.kind in 'fiu' and np.isfinite(a).all(), 'nonfinite parameter or gradient')
            arrays['%05d' % i] = a
    return arrays


def params_equal(a, b):
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                   and a[k].tobytes() == b[k].tobytes() for k in a)


def fresh_batch(fragment, expected_index, collate, io, torch, device):
    batch = io.query_model_input(collate([copy.deepcopy(fragment)]))
    index = batch['index'].detach().cpu().numpy()
    need(np.array_equal(index, expected_index), 'collation changed fragment index')
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def play_arm(extractor, io, ops, torch, collate, prepared, lr, collect_grad_source, check, progress, totals):
    cuda = extractor.device.startswith('cuda')
    model = extractor.model
    names, params = ops.configure(model)
    need(len(names) == len(params) and len(params) > 0 and len(set(names)) == len(names), 'no unique normalization parameters')
    need(not any(module.training for module in model.modules()), 'model must remain eval')
    selected = {id(parameter) for parameter in params}
    need(all(parameter.requires_grad == (id(parameter) in selected) for parameter in model.parameters()), 'trainable parameter scope')
    source = tensor_arrays(names, params)
    state_before = ops.state_fingerprint(model)
    optimizer = ops.make_optimizer(params, lr)
    optimizer.zero_grad(set_to_none=True)
    accumulator = io.FragmentAccumulator(len(prepared['raw']), CLASSES) if collect_grad_source else None
    captured = []
    def capture(_module, _inputs, output):
        feature = output.feat if hasattr(output, 'feat') else output
        need(isinstance(feature, torch.Tensor) and feature.ndim == 2 and feature.shape[1] == 256, 'backbone feature hook')
        captured.append(feature.detach())
    handle = model.backbone.register_forward_hook(capture) if accumulator is not None else None
    totals.update(forward_seconds=0., backward_seconds=0., update_seconds=0., aggregate_seconds=0.,
                  forward_calls=0, backward_calls=0, update_steps=0)
    losses = []
    restore_rng(torch, prepared['post_rng'], cuda)
    try:
        for fragment_index, (fragment, index, weights) in enumerate(zip(prepared['fragments'], prepared['indices'], prepared['weights']), 1):
            check()
            progress('adapt', fragment_index, len(prepared['fragments']))
            batch = fresh_batch(fragment, index, collate, io, torch, extractor.device)
            captured.clear()
            sync(torch, cuda); tick = time.perf_counter()
            logits = model(batch)['seg_logits']
            need(logits.shape == (len(index), CLASSES) and logits.dtype == torch.float32, 'unexpected logits shape/dtype')
            weight = torch.as_tensor(weights, dtype=torch.float32, device=logits.device)
            loss = ops.entropy_weighted(logits, weight)
            need(loss.ndim == 0 and bool(torch.isfinite(loss).item()), 'nonfinite entropy loss')
            if accumulator is not None:
                need(len(captured) == 1 and captured[0].shape[0] == len(index), 'source hook/logit mismatch')
                prob = torch.softmax(logits.detach(), dim=-1).float().cpu().numpy()
                feat = captured[0].float().cpu().numpy()
            sync(torch, cuda); totals['forward_seconds'] += time.perf_counter() - tick
            totals['forward_calls'] += 1
            losses.append(float(loss.detach().cpu().item()))
            progress('backward', fragment_index, len(prepared['fragments']))
            tick = time.perf_counter(); loss.backward(); sync(torch, cuda)
            totals['backward_seconds'] += time.perf_counter() - tick; totals['backward_calls'] += 1
            if accumulator is not None:
                tick = time.perf_counter(); accumulator.add(index, prob, feat)
                totals['aggregate_seconds'] += time.perf_counter() - tick
            captured.clear()
            del batch, logits, loss, weight
            if extractor.cfg.get('empty_cache', False) and cuda:
                torch.cuda.empty_cache()
        grads = tensor_arrays(names, params, grads=True)
        grad_keys = sorted(k for k in grads if k != 'names')
        need(grad_keys, 'no normalization gradients')
        grad_norm = float(np.sqrt(sum(float(np.square(grads[k].astype(np.float64)).sum()) for k in grad_keys)))
        need(np.isfinite(grad_norm) and grad_norm > 0, 'gradient norm is not finite and positive')
        progress('update', len(prepared['fragments']), len(prepared['fragments']))
        sync(torch, cuda); tick = time.perf_counter(); optimizer.step(); sync(torch, cuda)
        totals['update_seconds'] = time.perf_counter() - tick; totals['update_steps'] = 1
        after = tensor_arrays(names, params)
        state_after = ops.state_fingerprint(model)
        need(all(state_after[k] == state_before[k] for k in ('non_norm_parameters', 'buffers')), 'non-normalization parameters or buffers changed')
        if lr == 0:
            need(params_equal(source, after), 'zero learning rate changed normalization parameters')
        else:
            need(not params_equal(source, after), 'adaptation step did not change normalization parameters')
        grad_prob = None
        if accumulator is not None:
            tick = time.perf_counter(); grad_prob, _ = accumulator.finish(None, len(prepared['raw']))
            totals['aggregate_seconds'] += time.perf_counter() - tick
            probability_gate(grad_prob, len(prepared['raw']))
        return dict(names=names, source=source, after=after, gradients=grads, grad_norm=grad_norm,
                    loss=float(sum(losses)), fragment_losses=losses, counts=totals, grad_prob=grad_prob)
    finally:
        if handle is not None:
            handle.remove()


def play_eval(extractor, io, ops, torch, collate, prepared, check, progress, costs):
    cuda = extractor.device.startswith('cuda')
    model = extractor.model
    accumulator = io.FragmentAccumulator(len(prepared['raw']), CLASSES)
    captured = []
    def capture(_module, _inputs, output):
        feature = output.feat if hasattr(output, 'feat') else output
        need(isinstance(feature, torch.Tensor) and feature.ndim == 2 and feature.shape[1] == 256, 'eval backbone feature hook')
        captured.append(feature.detach())
    handle = model.backbone.register_forward_hook(capture)
    costs.update(forward_seconds=0., aggregate_seconds=0., forward_calls=0)
    state_before = ops.state_fingerprint(model)
    restore_rng(torch, prepared['post_rng'], cuda)
    try:
        with torch.no_grad():
            for fragment_index, (fragment, index) in enumerate(zip(prepared['fragments'], prepared['indices']), 1):
                check()
                progress('evaluate', fragment_index, len(prepared['fragments']))
                batch = fresh_batch(fragment, index, collate, io, torch, extractor.device)
                captured.clear(); sync(torch, cuda); tick = time.perf_counter()
                logits = model(batch)['seg_logits']
                need(logits.shape == (len(index), CLASSES) and logits.dtype == torch.float32
                     and len(captured) == 1 and captured[0].shape[0] == len(index), 'eval feature/logit mismatch')
                prob = torch.softmax(logits, dim=-1).float().cpu().numpy()
                feat = captured[0].float().cpu().numpy()
                sync(torch, cuda); costs['forward_seconds'] += time.perf_counter() - tick; costs['forward_calls'] += 1
                tick = time.perf_counter(); accumulator.add(index, prob, feat)
                costs['aggregate_seconds'] += time.perf_counter() - tick
                captured.clear(); del batch, logits, prob, feat
                if extractor.cfg.get('empty_cache', False) and cuda:
                    torch.cuda.empty_cache()
        tick = time.perf_counter(); prob, _ = accumulator.finish(None, len(prepared['raw']))
        costs['aggregate_seconds'] += time.perf_counter() - tick
        probability_gate(prob, len(prepared['raw']))
        state_after = ops.state_fingerprint(model)
        need(all(state_after[k] == state_before[k] for k in ('parameters', 'buffers', 'non_norm_parameters')),
             'evaluation changed model parameters or buffers')
        return prob, costs
    finally:
        handle.remove()


def validate_reference(reference, scene, n):
    need(set(reference) == {'point_id', 'coord', 'feat', 'prob', 'timings', 'checks'}, 'source extractor fields')
    ids, coord, feat, prob = (reference[k] for k in ('point_id', 'coord', 'feat', 'prob'))
    need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), 'reference point axis')
    need(coord.dtype == np.float32 and coord.shape == (n, 3) and np.isfinite(coord).all(), 'reference coordinates')
    need(feat.dtype == np.float32 and feat.shape == (n, 256) and np.isfinite(feat).all(), 'reference same-pass features')
    probability_gate(prob, n)
    checks = reference['checks']
    need(checks['same_forward'] is True and checks['query_gt_loaded'] is False and checks['amp'] is False
         and checks['point_id_is_raw_row'] is True and checks['raw_points'] == n
         and checks['scene_seed'] == scene_seed(scene) and checks['min_point_visits'] >= 1
         and checks['original_mapping'] == 'identity' and reference['timings']['fragments'] > 0, 'reference source checks')


def scene_run(extractor, io, ops, torch, collate, scene, n, check, cost, progress=lambda *args: None):
    cuda = extractor.device.startswith('cuda')
    model = extractor.model
    initial_rng = capture_rng(torch, cuda)
    initial_backend = backend_state(torch)
    initial_fingerprint = ops.state_fingerprint(model)
    initial_model_sha = extractor.sha256_model()
    snapshot = ops.snapshot_model(model)
    result = None
    try:
        need(initial_model_sha == MODEL_SHA, 'source model SHA before scene')
        cost['phase'] = 'reference'
        progress('source', None, None, None)
        sync(torch, cuda); tick = time.perf_counter()
        reference = extractor.extract_scene(scene, split='val')
        sync(torch, cuda); cost['reference_wall_seconds'] = time.perf_counter() - tick
        validate_reference(reference, scene, n)
        need(ops.state_fingerprint(model) == initial_fingerprint and rng_equal(initial_rng, capture_rng(torch, cuda)), 'independent source mutated model or RNG')
        cost['reference_timings'] = reference['timings']
        cost['reference_forward_fragment_calls'] = int(reference['timings']['fragments'])
        cost['phase'] = 'prepare'
        progress('prepare', None, None, None)
        tick = time.perf_counter()
        with extractor._rng(scene_seed(scene)):
            prepared = prepare_fragments(extractor, io, scene, torch, cuda)
            cost['prepare_seconds'] = time.perf_counter() - tick
            need(len(prepared['raw']) == n and reference['coord'].tobytes() == prepared['raw'].tobytes(), 'prepared/reference raw axis mismatch')
            source_prob = reference['prob']
            outputs = {}
            for label, lr in (('zero_update', 0.0), ('norm_entropy', 0.001)):
                check()
                ops.restore_model(model, snapshot)
                need(ops.state_fingerprint(model) == initial_fingerprint, 'source model restore before branch')
                cost['phase'] = label + '_gradient'
                arm_progress = lambda phase, part, total: progress(phase, label, part, total)
                cost[label] = {'gradient_pass': {}}
                arm = play_arm(extractor, io, ops, torch, collate, prepared, lr, label == 'zero_update', check,
                               arm_progress, cost[label]['gradient_pass'])
                need(tree_fingerprint(prepared['fragments']) == prepared['input_hash'], 'fragment input changed during gradient pass')
                cost['phase'] = label + '_evaluation'
                cost[label]['evaluation_pass'] = {}
                prob, timing = play_eval(extractor, io, ops, torch, collate, prepared, check, arm_progress,
                                         cost[label]['evaluation_pass'])
                need(tree_fingerprint(prepared['fragments']) == prepared['input_hash'], 'fragment input changed during evaluation')
                outputs[label] = (arm, prob)
            zero, zero_prob = outputs['zero_update']
            adapted, adapted_prob = outputs['norm_entropy']
            need(params_equal(zero['source'], adapted['source']), 'branch normalization initial parameters differ')
            grad_parity = source_parity(source_prob, zero['grad_prob'])
            zero_parity = source_parity(source_prob, zero_prob)
            probability_gate(adapted_prob, n)
            counts = ops.norm_module_counts(model)
            need(set(counts) == {'BatchNorm1d', 'LayerNorm'} and all(type(v) is int and v >= 0 for v in counts.values())
                 and sum(counts.values()) > 0, 'invalid norm module counts')
            need(backend_state(torch) == initial_backend, 'backend changed during scene')
            result = dict(reference=source_prob.copy(), grad_source=zero['grad_prob'], zero=zero_prob,
                          adapted=adapted_prob, zero_arm=zero, adapted_arm=adapted, counts=counts,
                          checks=dict(grad_source_vs_reference=grad_parity, zero_update_vs_reference=zero_parity,
                                      source_definition='independent frozen extractor',
                                      raw_axis_identity=True, inverse_none=True, constant_ignore_only=True,
                                      fragment_input_unchanged=True, weight_sum=prepared['weight_sum'],
                                      min_visits=int(prepared['counts'].min()), max_visits=int(prepared['counts'].max()),
                                      fragments=len(prepared['fragments']), scene_seed=scene_seed(scene),
                                      zero_lr_parameters_unchanged=True, query_labels_read=False,
                                      weights='1/(raw_points*visit_count[index])',
                                      objective='visit-balanced mean of fragment entropy, not entropy of aggregated probability'))
    finally:
        cost['phase_at_cleanup'] = cost.get('phase')
        failures = []
        try:
            ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint, 'full model/gradient/flags restoration failed')
            need(extractor.sha256_model() == initial_model_sha == MODEL_SHA, 'model SHA after scene')
            cost['model_restored'] = True
        except BaseException as error:
            failures.append('model: ' + repr(error))
        try:
            restore_rng(torch, initial_rng, cuda)
            need(rng_equal(initial_rng, capture_rng(torch, cuda)), 'scene RNG restoration failed')
            cost['rng_restored'] = True
        except BaseException as error:
            failures.append('rng: ' + repr(error))
        if backend_state(torch) != initial_backend:
            failures.append('backend changed during scene')
        cost['cleanup_errors'] = failures
        if failures:
            raise RuntimeError('scene cleanup failure: ' + '; '.join(failures))
    result['checks'].update(model_restored=True, rng_restored=True, backend_unchanged=True,
                            model_sha256_before=initial_model_sha, model_sha256_after=extractor.sha256_model())
    return result


def state_arrays(result):
    zero, adapted = result['zero_arm'], result['adapted_arm']
    arrays = {'names': np.asarray(zero['names'])}
    for prefix, group in (('source', zero['source']), ('zero_after', zero['after']),
                          ('zero_grad', zero['gradients']), ('adapted_after', adapted['after']),
                          ('adapted_grad', adapted['gradients'])):
        for key, value in group.items():
            if key != 'names':
                arrays[prefix + '_' + key] = value
    return arrays


def save_scene(out, scene, result, historical, cost, check):
    tick = time.perf_counter()
    n = len(result['reference'])
    ids = np.arange(n, dtype=np.int64)
    probs = [result['reference'], result['zero'], result['adapted']]
    prediction = dict(scene=np.asarray(scene), point_id=ids, pred=np.stack([p.argmax(1) for p in probs]).astype(np.uint8),
                      branches=np.asarray(BRANCHES))
    sample = dict(scene=np.asarray(scene), point_id=ids[:16].copy(), prob=np.stack([p[:16] for p in probs]),
                  grad_source_prob=result['grad_source'][:16].copy(), branches=np.asarray(BRANCHES))
    checks = result['checks']
    checks['historical_cache_vs_reference'] = compare_prob(result['reference'], historical)
    checks['historical_cache_role'] = 'historical comparison only, not a same-run exact-parity gate'
    for label, arm in (('zero_update', result['zero_arm']), ('norm_entropy', result['adapted_arm'])):
        checks[label] = dict(lr=0.0 if label == 'zero_update' else 0.001,
                             loss=arm['loss'], fragment_losses=arm['fragment_losses'], grad_norm=arm['grad_norm'],
                             gradient_tensors=len(arm['gradients']) - 1, updates=arm['counts']['update_steps'])
    checks['norm_module_counts'] = result['counts']
    check()
    names = {'prediction': 'predictions_' + scene + '.npz', 'sample': 'sample_' + scene + '.npz',
             'adaptation_state': 'adaptation_state_' + scene + '.npz', 'checks': 'checks_' + scene + '.json'}
    save_arrays(out / names['prediction'], prediction)
    save_arrays(out / names['sample'], sample)
    save_arrays(out / names['adaptation_state'], state_arrays(result))
    write_json(out / names['checks'], checks)
    check()
    cost['save_seconds'] = time.perf_counter() - tick
    cost['phase'] = 'scene_saved'
    return dict(scene=scene, points=n, paths=names, sha256={k: sha(out / name) for k, name in names.items()})


def load_source(args, rows):
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'worker requires only physical GPU7')
    need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'worker requires CPU4 dispatch environment')
    need(not any(name == 'pcseg' or name.startswith('pcseg.') or name == 'softgroup_ops'
                 or name == 'clip_tokenizer' or name == 'pointcept' or name.startswith('pointcept.') for name in sys.modules), 'fresh source process required')
    need(Path(args.extractor).resolve() == EXTRACTOR.resolve() and Path(args.config).resolve() == CONFIG.resolve()
         and Path(args.checkpoint).resolve() == CHECKPOINT.resolve(), 'fixed source paths required')
    io = module_at(args.extractor, EXTRACTOR_SHA, '_norm_frozen_source')
    extractor = io.FrozenExtractor(args.config, args.checkpoint, device='cuda:0', seed=SEED)
    need(extractor.root.resolve() == ROOT.resolve() and extractor.config_sha256 == CONFIG_SHA
         and extractor.checkpoint_sha256 == CHECKPOINT_SHA and extractor.support_manifest['sha256'] == REGISTRATION_SHA
         and extractor.source_sha256 == SOURCE_SHA and extractor.class_names == list(io.CLASS_NAMES)
         and extractor.num_classes == 57 and extractor.num_base == 12 and extractor.shot == 5 and extractor.regis == 1,
         'source identity mismatch')
    import torch
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'exactly one visible GPU7 required')
    need(torch.get_num_threads() == 4 and torch.get_default_dtype() == torch.float32, 'source CPU threads/dtype mismatch')
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    before_rng = capture_rng(torch, True)
    before_backend = backend_state(torch)
    need(extractor.sha256_model() == MODEL_SHA, 'loaded source model mismatch')
    need(rng_equal(before_rng, capture_rng(torch, True)) and backend_state(torch) == before_backend, 'source construction changed RNG/backend')
    # Construct once under the source seed scope so reference and replay both reuse it.
    with extractor._rng(scene_seed(rows[0]['scene'])):
        extractor._dataset('val')
    need(rng_equal(before_rng, capture_rng(torch, True)) and backend_state(torch) == before_backend, 'dataset construction changed external RNG/backend')
    from pointcept.datasets.utils import collate_fn
    loaded = imported_source_paths(list(sys.modules.items()))
    ops = module_at(args.operators, args.operators_sha256, '_norm_entropy_ops')
    need(all(callable(getattr(ops, name, None)) for name in ('snapshot_model', 'restore_model', 'configure', 'norm_module_counts',
                                                               'entropy_weighted', 'make_optimizer', 'state_fingerprint')), 'operator API mismatch')
    runtime = dict(python=sys.version, executable=sys.executable, numpy=np.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
                   physical_gpu=7, cpu_threads=4, backend=before_backend, pointcept_modules=loaded,
                   source_seed=SEED, model_state_sha256=MODEL_SHA, amp=False, query_labels_read=False)
    return extractor, io, ops, torch, collate_fn, runtime


def verify_output(out, mode):
    out = Path(out)
    seal = read_json(out / 'prediction_seal.json')
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['mode'] == mode
         and tuple(seal['branches']) == BRANCHES and seal['query_labels_read'] is False
         and seal['evaluation_performed'] is False, 'prediction seal metadata')
    rows = seal['scene_predictions']
    need(len(rows) == (1 if mode == 'smoke' else 12), 'incomplete prediction seal')
    need(set(seal['files']).isdisjoint(MUTABLE), 'mutable file in seal')
    for name, digest in seal['files'].items():
        bind(safe_path(out, name), digest)
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(seal['files']), 'unsealed artifact')
    for row in rows:
        for kind, name in row['paths'].items():
            need(seal['files'][name] == row['sha256'][kind], 'scene artifact binding')
        with np.load(str(out / row['paths']['prediction']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'}
                 and str(data['scene']) == row['scene'] and tuple(data['branches']) == BRANCHES
                 and data['pred'].shape == (3, row['points']) and data['pred'].dtype == np.uint8
                 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction artifact schema')
    return seal


class Terminal:
    def __init__(self, out, mode, started=None):
        self.out, self.mode = Path(out), mode
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[mode]
        self.expired, self.finished = threading.Event(), threading.Event()
        self.lock = threading.RLock()
        self.cost = {'scenes': [], 'inner_budget_seconds': self.inner, 'outer_budget_seconds': self.outer}
        self.secondary = []
        self.torch = None

    def capture_peak(self):
        if self.torch is not None:
            self.cost.update(peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated(0)),
                             peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved(0)))

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= self.inner:
            self.expired.set()
            raise TimeoutError('worker inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None, fragment_index=None, fragment_total=None):
        with self.lock:
            self.check()
            value = dict(status='running', mode=self.mode, phase=phase, scene=scene, branch=branch,
                         fragment_index=fragment_index, fragment_total=fragment_total, index=index,
                         total=total, elapsed_seconds=time.monotonic() - self.started, query_labels_read=False)
            write_json(self.out / 'run.json', value, replace=True)
            write_json(self.out / 'progress.json', value, replace=True)
            print('[NORM]', phase, index, '/', total, scene or '', flush=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set()
        _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out / 'timeout.json', dict(status='timeout', mode=self.mode,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally:
                os._exit(2)

    def finish(self, result, error):
        with self.lock:
            if error is None:
                try:
                    self.check()
                    verify_output(self.out, self.mode)
                    need(result.get('scene_count') == (1 if self.mode == 'smoke' else 12)
                         and result.get('fit_count') == result['scene_count'], 'incomplete scene updates')
                except BaseException as problem:
                    error = problem
            ok = error is None and not self.secondary
            record = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                          completed=ok, mode=self.mode, scene_count=result.get('scene_count', 0),
                          fit_count=result.get('fit_count', 0), query_labels_read=False,
                          prediction_seal_sha256=result.get('prediction_seal_sha256'), engineering_passed=ok,
                          elapsed_seconds=time.monotonic()-self.started, evaluation_performed=False,
                          formal_eligible=False, method_success=False, automatic_next_stage=False,
                          secondary_errors=self.secondary)
            if error is not None:
                record['primary_error'] = dict(type=type(error).__name__, message=str(error),
                                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
            for name in ('summary.json', 'run.json', 'progress.json'):
                try:
                    write_json(self.out / name, record, replace=True)
                except BaseException as problem:
                    self.secondary.append(name + ': ' + repr(problem))
                    ok = False
            self.finished.set()
            return ok


def execute(args, terminal):
    check = terminal.check
    start = time.perf_counter()
    fixed = ((args.scene_plan_sha256, PLAN_SHA), (args.source_cache_seal_sha256, CACHE_SHA),
             (args.extractor_sha256, EXTRACTOR_SHA), (args.config_sha256, CONFIG_SHA),
             (args.checkpoint_sha256, CHECKPOINT_SHA), (args.protocol_sha256, PROTOCOL_SHA))
    need(all(actual == expected for actual, expected in fixed), 'fixed CLI SHA mismatch')
    paths = {'scene_plan': Path(args.scene_plan), 'extractor': Path(args.extractor), 'config': Path(args.config),
             'checkpoint': Path(args.checkpoint), 'operators': Path(args.operators), 'protocol': Path(args.protocol),
             'worker': Path(__file__)}
    hashes = {name: getattr(args, name + '_sha256') for name in paths}
    for name in paths:
        check(); bind(paths[name], hashes[name])
    rows = validate_plan(read_json(paths['scene_plan']))
    data_root = Path(read_json(paths['scene_plan'])['data_root']).resolve()
    out = terminal.out.resolve()
    for path in list(paths.values()) + [Path(args.source_cache_dir), data_root]:
        path = path.resolve()
        need(out != path and out not in path.parents and path not in out.parents, 'output overlaps input')
    cache = verify_cache(args.source_cache_dir, args.source_cache_seal_sha256, rows, check)
    selected = [row for row in rows if args.mode == 'full' or row['scene'] == 'scene0081_00']
    need(len(selected) == (1 if args.mode == 'smoke' else 12), 'selected scene count')
    for row in selected:
        for key in GEOMETRY:
            check(); bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
    for relative, digest in SOURCE_SHA.items():
        check(); bind(ROOT / relative, digest)
    terminal.cost['input_validation_seconds'] = time.perf_counter() - start
    terminal.progress('load_source', 0, len(selected))
    tick = time.perf_counter()
    extractor, io, ops, torch, collate, runtime = load_source(args, selected)
    terminal.torch = torch
    terminal.cost['source_model_load_seconds'] = time.perf_counter() - tick
    need(extractor.data_root.resolve() == data_root, 'source/plan data root mismatch')
    registration = Path(extractor.support_manifest['path'])
    bind(registration, REGISTRATION_SHA)
    write_json(out / 'runtime.json', runtime)
    write_json(out / 'input_identity.json', dict(inputs=hashes, cache_seal_sha256=CACHE_SHA, source_sha256=SOURCE_SHA,
               registration_sha256=REGISTRATION_SHA, model_state_sha256=MODEL_SHA, source_seed=SEED,
               query_labels_read=False, historical_cache_protocol_sha256=OLD_PROTOCOL_SHA))
    cache_records = {row['scene']: row for row in cache['scenes']}
    initial_rng = capture_rng(torch, True)
    initial_state = ops.state_fingerprint(extractor.model)
    initial_backend = backend_state(torch)
    records = []
    for index, row in enumerate(selected):
        scene = row['scene']
        terminal.progress('scene', index, len(selected), scene)
        cost = dict(scene=scene, phase='start', wall_started=time.perf_counter())
        terminal.cost['scenes'].append(cost)
        for key in GEOMETRY:
            check(); bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        hist_start = time.perf_counter()
        historical = load_historical(args.source_cache_dir, cache_records[scene], check)
        cost['historical_cache_read_seconds'] = time.perf_counter() - hist_start
        def scene_progress(phase, branch, fragment_index, fragment_total):
            terminal.progress(phase, index, len(selected), scene=scene, branch=branch,
                              fragment_index=fragment_index, fragment_total=fragment_total)
        result = scene_run(extractor, io, ops, torch, collate, scene, cache_records[scene]['points'], check, cost, scene_progress)
        for key in GEOMETRY:
            check(); bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        records.append(save_scene(out, scene, result, historical, cost, check))
        cost['wall_seconds'] = time.perf_counter() - cost.pop('wall_started')
        terminal.progress('scene_predictions', index + 1, len(selected), scene)
        del result, historical
    need(ops.state_fingerprint(extractor.model) == initial_state and extractor.sha256_model() == MODEL_SHA
         and rng_equal(initial_rng, capture_rng(torch, True)) and backend_state(torch) == initial_backend,
         'worker final model/RNG/backend mismatch')
    for name in paths:
        check(); bind(paths[name], hashes[name])
    bind(registration, REGISTRATION_SHA)
    for relative, digest in SOURCE_SHA.items():
        check(); bind(ROOT / relative, digest)
    bind(Path(args.source_cache_dir) / 'cache_seal.json', CACHE_SHA)
    for row in selected:
        for key in GEOMETRY:
            check(); bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
    terminal.cost.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                         peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)),
                         elapsed_before_seal_seconds=time.monotonic()-terminal.started,
                         reference_included=True, no_amp=True, no_automatic_oom_fallback=True,
                         source_forward_passes_per_scene=1, gradient_forward_passes_per_scene=2,
                         final_eval_forward_passes_per_scene=2, backward_passes_per_scene=2,
                         adaptation_updates_per_scene=1, zero_lr_updates_per_scene=1)
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE)
    check()
    seal = dict(schema_version=1, status='sealed', mode=args.mode, branches=list(BRANCHES),
                inputs=hashes, cache_seal_sha256=CACHE_SHA, scene_predictions=records,
                files={name: sha(out / name) for name in files}, query_labels_read=False,
                evaluation_performed=False, formal_eligible=False)
    write_json(out / 'prediction_seal.json', seal)
    verify_output(out, args.mode)
    return dict(scene_count=len(records), fit_count=len(records), zero_lr_step_count=len(records),
                prediction_seal_sha256=sha(out / 'prediction_seal.json'))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--mode', required=True, choices=('smoke', 'full'))
    for key in ('scene-plan', 'scene-plan-sha256', 'source-cache-dir', 'source-cache-seal-sha256',
                'extractor', 'extractor-sha256', 'config', 'config-sha256', 'checkpoint', 'checkpoint-sha256',
                'operators', 'operators-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        result.add_argument('--' + key, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required; prior attempts are retained')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.mode, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True
    timer.start()
    result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('worker inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
        try:
            terminal.capture_peak()
        except BaseException as secondary:
            terminal.secondary.append('peak memory: ' + repr(secondary))
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel()
        completed = terminal.finish(result, error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
