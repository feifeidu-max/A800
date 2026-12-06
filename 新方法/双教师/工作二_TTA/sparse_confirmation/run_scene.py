#!/usr/bin/env python3
"""Produce fixed source-only graph predictions from a sealed validation cache."""
import time
ENTRY = time.monotonic()
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import re
import sys
import traceback
from types import ModuleType
sys.dont_write_bytecode = True
import numpy as np

INNER = 1200
SCENE_COUNT, CLASSES, DIM, SEED = 24, 57, 256, 20261106
BRANCHES = ('source', 'source__l2_t1', 'source__l2_t10')
SELECTION_PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
OPERATORS_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SUPPORT_ROOMS_SHA = '8e418dded5965b05aa336847e7cd05aed8c9a0078b2475c4476158134b746f6a'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
HELPER_SHA = '59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21'
SOURCE_SHA = {
    'pointcept/datasets/scannet.py': '22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934',
    'pointcept/datasets/defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pointcept/engines/test.py': '7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084',
    'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py': '868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362',
}
DATA_ROOT = '/datasets/public/ScanNet200'
INDEX_PATH = '/duqifei/duqifei/fewshot/HOP3D/pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt'
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
INDEX_COUNT = 312
SELECTION_ROOMS = ('scene0011', 'scene0015', 'scene0019', 'scene0025', 'scene0030', 'scene0046',
                   'scene0050', 'scene0063', 'scene0064', 'scene0077', 'scene0081', 'scene0084')
LOCKED_ROOMS = ('scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533')
GEOMETRY = ('coord', 'color', 'normal')
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
MUTABLE = {'prediction_seal.json', 'summary.json', 'run.json', 'progress.json'}
LIMITATIONS = [
    'The fixed source model has seen the complete support set.',
    'These disjoint selection rooms have historical validation exposure and are not a blind test.',
    'Source seed 20261106 is not a formal dual-source-seed result.',
    'Predictions are not an evaluation or evidence of method success.',
    'Source extraction cost is not included; the full graph and node features are not saved.',
]


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp') if replace else path
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()),
         'object arrays are forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def safe_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe sealed path')
    relative = PurePosixPath(name)
    need(not relative.is_absolute() and '..' not in relative.parts and str(relative) == name, 'unsafe sealed path')
    path = Path(root)
    need(not path.is_symlink(), 'sealed root symlink')
    for part in relative.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed path symlink')
    need(path.is_file(), 'missing sealed file: ' + name)
    return path


def fingerprint(value):
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, dict):
            digest.update(b'D')
            for key in sorted(item):
                digest.update(str(key).encode('utf-8') + b'\0')
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b'L')
            for child in item:
                visit(child)
        elif item is None:
            digest.update(b'N')
        else:
            array = np.asarray(item)
            need(array.dtype.kind in 'biufcUS', 'invalid fingerprint dtype')
            need(array.dtype.kind not in 'fc' or np.isfinite(array).all(), 'nonfinite fingerprint input')
            digest.update(array.dtype.str.encode('ascii') + b'\0' + str(array.shape).encode('ascii') + b'\0')
            digest.update(memoryview(np.ascontiguousarray(array)).cast('B'))
    visit(value)
    return digest.hexdigest()


def check_rooms(value, count, field):
    need(isinstance(value, list) and len(value) == count and all(isinstance(x, str) and
         re.fullmatch(r'scene\d{4}', x) for x in value) and len(set(value)) == count, field + ' inventory')
    return set(value)


def validate_plan(plan):
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == SEED
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == 12
         and plan.get('bank_manifest_sha256') == BANK_MANIFEST_SHA
         and plan.get('excluded_support_room_count') == 191, 'fixed validation plan identity')
    need(plan.get('confirmation_role') == 'disjoint_from_selection'
         and plan.get('selection_plan_sha256') == SELECTION_PLAN_SHA, 'confirmation selection identity')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'selection must not use labels or predictions')
    support = check_rooms(plan.get('excluded_support_rooms'), 191, 'support rooms')
    selection = check_rooms(plan.get('excluded_selection_rooms'), 12, 'selection rooms')
    locked = check_rooms(plan.get('excluded_locked_rooms'), 7, 'locked rooms')
    need(json_sha(sorted(support)) == SUPPORT_ROOMS_SHA, 'support room identity')
    need(selection == set(SELECTION_ROOMS), 'selection room identity')
    need(locked == set(LOCKED_ROOMS), 'locked room identity')
    need(plan.get('data_root') == DATA_ROOT and plan.get('official_index_path') == INDEX_PATH
         and plan.get('official_index_sha256') == INDEX_SHA and plan.get('official_scene_count') == INDEX_COUNT,
         'official validation source identity')
    need(sha(INDEX_PATH) == INDEX_SHA, 'official validation index SHA')
    index = Path(INDEX_PATH).read_text(encoding='utf-8').splitlines()
    need(len(index) == INDEX_COUNT and len(set(index)) == INDEX_COUNT and
         all(re.fullmatch(r'scene\d{4}_\d{2}', name) for name in index), 'official scene inventory')
    excluded = support | selection | locked
    expected, seen = [], set()
    for name in sorted(index):
        room = name[:9]
        if room not in excluded and room not in seen:
            expected.append(name)
            seen.add(room)
            if len(expected) == SCENE_COUNT:
                break
    need(len(expected) == SCENE_COUNT and sha(INDEX_PATH) == INDEX_SHA, 'insufficient or changed official index')
    scenes = plan.get('scenes')
    need(isinstance(scenes, list) and len(scenes) == SCENE_COUNT
         and all(isinstance(row, dict) for row in scenes), 'confirmation scene inventory')
    need([row.get('scene') for row in scenes] == expected, 'confirmation scenes are not first eligible rooms')
    for row in scenes:
        scene = row['scene']
        need(row.get('physical_room') == scene[:9] and scene[:9] not in excluded, 'excluded physical room')
        geometry = row.get('geometry')
        need(isinstance(geometry, dict) and set(geometry) == set(GEOMETRY), 'geometry inventory')
        for name in GEOMETRY:
            entry = geometry[name]
            expected_path = str(PurePosixPath(DATA_ROOT) / 'val' / scene / (name + '.npy'))
            need(isinstance(entry, dict) and entry.get('path') == expected_path
                 and valid_sha(entry.get('sha256')), 'geometry path or SHA')
    return scenes


def load_seal(root, expected):
    need(valid_sha(expected), 'invalid cache seal SHA')
    path = safe_path(root, 'cache_seal.json')
    need(sha(path) == expected, 'cache seal SHA mismatch')
    seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed', 'cache not sealed')
    return seal


def verify_commit(root, item, record, files):
    scene, n = item['scene'], record['points']
    prefix = 'scenes/' + scene + '/'
    path = safe_path(root, prefix + 'commit.json')
    need(sha(path) == record['commit_sha256'], 'cache commit SHA')
    commit = read_json(path)
    checks = commit.get('extractor_checks', {})
    need(commit.get('status') == 'committed' and commit.get('scene') == scene
         and commit.get('physical_room') == item['physical_room'] and commit.get('split') == 'val'
         and commit.get('query_sha256') == record['query_sha256'] and commit.get('points') == n
         and commit.get('query_bytes') == record.get('query_bytes')
         and commit.get('source_seed') == SEED and commit.get('seed') == int(json_sha([SEED, 'val', scene])[:8], 16)
         and commit.get('model_state_sha256') == MODEL_SHA, 'cache commit identity')
    need(commit.get('labels_read') is False and commit.get('query_gt_loaded') is False
         and commit.get('coord_bitwise_equal') is True and checks.get('same_forward') is True
         and checks.get('query_gt_loaded') is False and checks.get('point_id_is_raw_row') is True
         and checks.get('amp') is False and checks.get('scene_seed') == commit['seed']
         and checks.get('raw_points') == n and checks.get('min_point_visits', 0) >= 1
         and checks.get('max_point_visits', 0) >= checks['min_point_visits'], 'cache extraction checks')
    need(commit.get('rng_backend_before') is not None and
         commit.get('rng_backend_before') == commit.get('rng_backend_after'), 'cache source RNG/backend changed')
    for key in GEOMETRY:
        need(commit.get('geometry_sha256_before', {}).get(key) == item['geometry'][key]['sha256']
             and commit.get('geometry_sha256_after', {}).get(key) == item['geometry'][key]['sha256'],
             'cache geometry identity: ' + key)
    need(files[prefix + 'commit.json'] == record['commit_sha256'] and sha(path) == record['commit_sha256'],
         'cache commit changed while reading')
    return commit


def verify_cache(root, expected, scenes, plan_sha, protocol_sha, check):
    seal = load_seal(root, expected)
    names = [row['scene'] for row in scenes]
    need(seal.get('cache_kind') == 'source_val_development' and seal.get('scene_count') == SCENE_COUNT
         and seal.get('scene_list') == names and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False and seal.get('formal_eligible') is False,
         'validation cache inventory')
    identity = seal.get('input_identity', {})
    fixed = dict(plan_sha256=plan_sha, protocol_sha256=protocol_sha, extractor_sha256=EXTRACTOR_SHA,
                 config_sha256=CONFIG_SHA, checkpoint_sha256=CHECKPOINT_SHA, n7_helper_sha256=HELPER_SHA,
                 registration_sha256=REGISTRATION_SHA, source_sha256=SOURCE_SHA, model_state_sha256=MODEL_SHA,
                 source_seed=SEED, split='val')
    need(all(identity.get(key) == value for key, value in fixed.items())
         and valid_sha(identity.get('worker_sha256')), 'fixed cache source recipe')
    need(seal.get('input_identity_sha256') == json_sha(identity)
         and seal.get('model_state_before') == seal.get('model_state_after') == MODEL_SHA
         and seal.get('rng_backend_before') is not None
         and seal.get('rng_backend_before') == seal.get('rng_backend_after'), 'cache identity or source state')
    records, files = seal.get('scenes'), seal.get('files')
    need(isinstance(records, list) and [row.get('scene') for row in records] == names, 'cache scene order')
    inventory = {'runtime.json'} | {'scenes/' + name + '/' + kind for name in names
                                    for kind in ('query.npz', 'commit.json')}
    need(isinstance(files, dict) and set(files) == inventory and all(valid_sha(x) for x in files.values()),
         'cache sealed file inventory')
    scenes_dir = Path(root) / 'scenes'
    need(not scenes_dir.is_symlink() and scenes_dir.is_dir()
         and {p.name for p in scenes_dir.iterdir()} == set(names), 'cache physical scene inventory')
    runtime_path = safe_path(root, 'runtime.json')
    need(sha(runtime_path) == files['runtime.json'], 'cache runtime SHA')
    runtime = read_json(runtime_path)
    need(runtime.get('model_state_sha256') == MODEL_SHA and runtime.get('source_seed') == SEED
         and runtime.get('labels_read') is False and runtime.get('initial') == seal['rng_backend_before']
         and sha(runtime_path) == files['runtime.json'], 'cache runtime source identity')
    for item, record in zip(scenes, records):
        check()
        scene = item['scene']
        folder = scenes_dir / scene
        need(not folder.is_symlink() and folder.is_dir()
             and {p.name for p in folder.iterdir()} == {'query.npz', 'commit.json'}, 'cache scene files')
        need(type(record.get('points')) is int and record['points'] > 0
             and type(record.get('query_bytes')) is int and record['query_bytes'] > 0
             and valid_sha(record.get('query_sha256')) and valid_sha(record.get('commit_sha256'))
             and files['scenes/' + scene + '/query.npz'] == record['query_sha256']
             and files['scenes/' + scene + '/commit.json'] == record['commit_sha256'], 'cache scene hash identity')
        query_path = safe_path(root, 'scenes/' + scene + '/query.npz')
        need(query_path.stat().st_size == record['query_bytes'], 'cache query size')
        verify_commit(root, item, record, files)
    need(sha(safe_path(root, 'cache_seal.json')) == expected, 'cache seal changed')
    return seal


def load_query(path, n):
    with np.load(path, allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'point_id', 'coord', 'feat', 'prob'}, 'query whitelist')
        result = {key: data[key] for key in ('point_id', 'coord', 'feat', 'prob')}
    ids = result['point_id']
    need(ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64)),
         'query original point order')
    for key, shape in (('coord', (n, 3)), ('feat', (n, DIM)), ('prob', (n, CLASSES))):
        value = result[key]
        need(value.dtype == np.float32 and value.shape == shape and np.isfinite(value).all(), 'invalid query ' + key)
    prob = result['prob']
    need(np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1., atol=1e-5, rtol=0),
         'invalid source probabilities')
    return result


def graph_gate(graph, n):
    inverse, count = graph['inverse'], graph['node_count']
    indptr, indices, weight = graph['csr_indptr'], graph['csr_indices'], graph['csr_weight']
    nodes = len(count)
    need(inverse.dtype == count.dtype == np.int64 and inverse.shape == (n,) and count.ndim == 1
         and nodes > 0 and np.all(count > 0) and np.all((inverse >= 0) & (inverse < nodes))
         and np.array_equal(np.bincount(inverse, minlength=nodes), count), 'graph inverse/count')
    need(indptr.dtype == indices.dtype == np.int64 and weight.dtype == np.float64
         and indptr.shape == (nodes + 1,) and indices.ndim == weight.ndim == 1
         and indptr[0] == 0 and indptr[-1] == len(indices) == len(weight)
         and np.all(np.diff(indptr) >= 0) and np.all((indices >= 0) & (indices < nodes))
         and np.isfinite(weight).all() and np.all(weight > 0), 'graph CSR')
    degree = np.diff(indptr)
    isolated = graph['isolated_mask']
    need(isolated.dtype == np.bool_ and isolated.shape == (nodes,) and np.array_equal(isolated, degree == 0)
         and np.array_equal(graph['degree'], degree) and int(graph['isolated_count']) == int(isolated.sum()),
         'graph isolated/degree')
    row = np.repeat(np.arange(nodes, dtype=np.int64), degree)
    need(np.all(row != indices), 'graph self edge')
    sums = np.bincount(row, weights=weight, minlength=nodes)
    need(np.allclose(sums[~isolated], 1., rtol=0, atol=1e-12) and np.all(sums[isolated] == 0), 'graph row sums')
    sigma = float(graph['sigma2'])
    need(np.isfinite(sigma) and sigma > 0, 'graph bandwidth')
    return dict(node_count=nodes, point_count=n, directed_edge_count=len(indices),
                undirected_edge_count=int(graph['undirected_edge_count']),
                underflow_edge_count=int(graph['underflow_edge_count']), isolated_nodes=int(isolated.sum()),
                isolated_fraction=float(isolated.mean()), sigma2=sigma,
                row_sum_max_error=float(np.max(np.abs(sums[~isolated] - 1), initial=0)),
                degree_histogram=np.bincount(degree).tolist())


def max_error(left, right):
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)), initial=0))


def predict_graph(query, graph, op, check):
    n, raw = len(query['point_id']), query['prob']
    inverse, count, isolated = graph['inverse'], graph['node_count'], graph['isolated_mask']
    nodes, size = len(count), min(n, 16)
    costs, checks = {}, {}
    start = time.perf_counter()
    prediction = np.empty((3, n), dtype=np.uint8)
    prediction[0] = np.argmax(raw, axis=1).astype(np.uint8)
    need(np.array_equal(prediction[0], np.argmax(raw, axis=1)), 'source argmax mismatch')
    costs['source_argmax_seconds'] = time.perf_counter() - start
    start = time.perf_counter()
    node = op.pool_probability(raw, inverse, count)
    costs['node_probability_pool_seconds'] = time.perf_counter() - start
    need(node.dtype == np.float64 and node.shape == (nodes, CLASSES) and np.isfinite(node).all(), 'node pooling')
    probe_count = min(nodes, 16)
    selected = np.flatnonzero(inverse < probe_count)
    expected = np.zeros((probe_count, CLASSES), dtype=np.float64)
    np.add.at(expected, inverse[selected], raw[selected].astype(np.float64))
    expected /= count[:probe_count, None]
    need(np.allclose(node[:probe_count], expected, rtol=0, atol=1e-12), 'independent node pooling')
    zeros = np.zeros((nodes, CLASSES), dtype=np.float64)
    nonzero = np.ones_like(zeros)
    nonzero[isolated] = 0
    for lam, message, name in ((0., nonzero, 'zero_lambda'), (2., zeros, 'zero_message')):
        unchanged = op.lift_probability(raw[:size], inverse[:size], message, lam, isolated)
        need(unchanged.dtype == raw.dtype and unchanged.tobytes() == raw[:size].tobytes(), name + ' dtype/bytes')
        checks[name + '_original_dtype_and_bytes'] = True
    del zeros, nonzero, unchanged, selected, expected
    sample_prob = [raw[:size].astype(np.float64)]
    sample_message = []
    for branch_index, steps in enumerate((1, 10), start=1):
        check()
        start = time.perf_counter()
        propagated = op.propagate(node, graph, 2., steps)
        propagate_seconds = time.perf_counter() - start
        message, node_prob = propagated['message'], propagated['node_prob']
        need(message.dtype == node_prob.dtype == np.float64 and message.shape == node_prob.shape == node.shape
             and np.isfinite(message).all() and np.isfinite(node_prob).all()
             and np.all(message[isolated] == 0) and np.all(node_prob[node == 0] == 0), 'node probability update')
        start = time.perf_counter()
        lifted = op.lift_probability(raw, inverse, message, 2., isolated)
        lift_seconds = time.perf_counter() - start
        need(lifted.shape == raw.shape and np.isfinite(lifted).all() and np.all((lifted >= 0) & (lifted <= 1))
             and np.all(lifted[raw == 0] == 0), 'lift finite and zero support')
        if not np.any(message):
            need(lifted.dtype == raw.dtype and lifted.tobytes() == raw.tobytes(), 'all-zero full lift bytes')
        else:
            need(lifted.dtype == np.float64 and np.allclose(lifted[~isolated[inverse]].sum(1), 1., rtol=0, atol=1e-12)
                 and np.array_equal(lifted[isolated[inverse]], raw[isolated[inverse]]), 'lift normalization/isolation')
        anchor = raw[:size].astype(np.float64)
        if not np.any(message):
            direct = anchor.copy()
        else:
            logits = np.full(anchor.shape, -np.inf, np.float64)
            np.log(anchor, out=logits, where=anchor > 0)
            logits += 2. * message[inverse[:size]]
            direct = np.exp(logits - logits.max(axis=1, keepdims=True))
            direct /= direct.sum(axis=1, keepdims=True)
            direct[isolated[inverse[:size]]] = anchor[isolated[inverse[:size]]]
        errors = {'independent': max_error(lifted[:size], direct)}
        for chunk in (1, 7, 8):
            part = np.concatenate([op.lift_probability(raw[j:min(j + chunk, size)],
                                  inverse[j:min(j + chunk, size)], message, 2., isolated)
                                  for j in range(0, size, chunk)])
            errors['chunk_' + str(chunk)] = max_error(part, lifted[:size])
        reverse = op.lift_probability(raw[:size][::-1].copy(), inverse[:size][::-1].copy(), message, 2., isolated)[::-1]
        errors['reverse'] = max_error(reverse, lifted[:size])
        need(max(errors.values()) <= 1e-10, 'first sixteen independent/chunk/reverse lift')
        prediction[branch_index] = lifted.argmax(1).astype(np.uint8)
        sample_prob.append(lifted[:size].astype(np.float64))
        sample_message.append(message[inverse[:size]].copy())
        checks[BRANCHES[branch_index]] = dict(errors=errors, trace=propagated['trace'],
                                              all_zero_message=not np.any(message), zero_support_preserved=True)
        costs[BRANCHES[branch_index]] = dict(propagate_seconds=propagate_seconds, lift_seconds=lift_seconds)
        del propagated, message, node_prob, lifted
    checks['source_matches_raw_argmax'] = True
    sample = dict(point_id=query['point_id'][:size].copy(), coord=query['coord'][:size].copy(),
                  feat=query['feat'][:size].copy(), source_prob=raw[:size].copy(), inverse=inverse[:size].copy(),
                  isolated=isolated[inverse[:size]].copy(), branches=np.asarray(BRANCHES), pred=prediction[:, :size].copy(),
                  prob=np.asarray(sample_prob), message=np.asarray(sample_message))
    return prediction, sample, checks, costs


def load_operators(path, expected):
    need(expected == OPERATORS_SHA, 'fixed operators SHA argument')
    raw = Path(path).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, 'operator SHA before loading')
    module = ModuleType('_sparse_confirmation_fixed_operators')
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    need((module.VOXEL, module.RADIUS, module.K, module.CLASSES) == (.05, .3, 6, CLASSES), 'fixed graph parameters')
    return module


def peak_rss():
    try:
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == 'darwin' else value * 1024
    except ImportError:
        return None


def verify_output(out, expected_scenes):
    out = Path(out)
    seal = read_json(out / 'prediction_seal.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('query_gt_loaded') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False, 'prediction seal metadata')
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(isinstance(rows, list) and [row.get('scene') for row in rows] == expected_scenes
         and len(rows) == SCENE_COUNT and isinstance(files, dict) and files
         and set(files).isdisjoint(MUTABLE), 'prediction scene inventory')
    need({p.name for p in out.iterdir() if p.name not in MUTABLE} == set(files), 'unsealed output inventory')
    for name, digest in files.items():
        need(valid_sha(digest) and sha(safe_path(out, name)) == digest, 'sealed output changed: ' + name)
    for row in rows:
        scene, n = row['scene'], row.get('n_points')
        name = 'predictions_' + scene + '.npz'
        need(type(n) is int and n > 0 and row.get('path') == name and files.get(name) == row.get('sha256'),
             'prediction record identity')
        with np.load(safe_path(out, name), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction fields')
            scene_value, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
            need(scene_value.shape == () and scene_value.dtype.kind == 'U' and str(scene_value) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64))
                 and pred.dtype == np.uint8 and pred.shape == (len(BRANCHES), n) and np.all(pred < CLASSES)
                 and branches.dtype.kind == 'U' and branches.shape == (len(BRANCHES),)
                 and tuple(branches) == BRANCHES, 'prediction array identity')
    return seal


def progress(out, phase, index, started, scene=None):
    record = dict(status='running', phase=phase, index=index, total=SCENE_COUNT, scene=scene,
                  elapsed_seconds=time.monotonic() - started, query_labels_read=False, query_gt_loaded=False,
                  formal_eligible=False, source_seed=SEED)
    for name in ('run.json', 'progress.json'):
        write_json(Path(out) / name, record, replace=True)


def execute(args, out, started):
    def check():
        if time.monotonic() - started >= INNER:
            raise TimeoutError('fixed inner 1200-second budget exhausted')

    paths = dict(scene_plan=Path(args.scene_plan), operators=Path(args.operators), protocol=Path(args.protocol),
                 worker=Path(__file__))
    inputs = dict(cache=args.cache_seal_sha256, scene_plan=args.scene_plan_sha256, operators=args.operators_sha256,
                  protocol=args.protocol_sha256, worker=args.worker_sha256)
    need(all(valid_sha(value) for value in inputs.values()) and inputs['operators'] == OPERATORS_SHA,
         'invalid or changed input SHA bindings')
    tick = time.perf_counter()
    for key, path in paths.items():
        check()
        need(sha(path) == inputs[key], 'input SHA mismatch: ' + key)
    plan = read_json(paths['scene_plan'])
    scenes = validate_plan(plan)
    cache = verify_cache(args.cache_dir, inputs['cache'], scenes, inputs['scene_plan'], inputs['protocol'], check)
    op = load_operators(paths['operators'], inputs['operators'])
    from threadpoolctl import threadpool_info, threadpool_limits
    with threadpool_limits(limits=4):
        pools = threadpool_info()
        need(all(pool.get('num_threads', 0) <= 4 for pool in pools), 'CPU thread pool exceeds four')
        write_json(Path(out) / 'input_identity.json', dict(inputs=inputs, source_seed=SEED, fit_count=0,
                   fixed_selection_plan_sha256=SELECTION_PLAN_SHA, support_rooms_sha256=SUPPORT_ROOMS_SHA,
                   cache_input_identity=cache['input_identity'], query_labels_read=False, query_gt_loaded=False,
                   raw_geometry_read=False, formal_eligible=False, limitations=LIMITATIONS))
        write_json(Path(out) / 'runtime.json', dict(python=sys.version, numpy=np.__version__, device='cpu',
                   cpu_threads=4, native_threadpools=pools, source_seed=SEED, fit_count=0, random_used=False,
                   source_extraction_executed=False, source_extraction_cost_included=False))
        costs = dict(input_validation_and_operator_load_seconds=time.perf_counter() - tick, scenes=[],
                     source_extraction_executed=False, source_extraction_cost_included=False,
                     cpu_threads=4, device='cpu', fit_count=0)
        records = []
        for index, (item, record) in enumerate(zip(scenes, cache['scenes'])):
            check()
            scene, n = item['scene'], record['points']
            progress(out, 'scene_start', index, started, scene)
            tick = time.perf_counter()
            verify_commit(args.cache_dir, item, record, cache['files'])
            path = safe_path(args.cache_dir, 'scenes/' + scene + '/query.npz')
            need(sha(path) == record['query_sha256'], 'query SHA before loading')
            query = load_query(path, n)
            read_seconds = time.perf_counter() - tick
            before = fingerprint(query)
            tick = time.perf_counter()
            pool = op.pool_geometry(query['coord'], query['feat'])
            geometry_pool_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            graph = op.build_graph(pool)
            build_seconds = time.perf_counter() - tick
            graph_stats = graph_gate(graph, n)
            graph_before = fingerprint(graph)
            prediction, sample, checks, scene_cost = predict_graph(query, graph, op, check)
            need(fingerprint(query) == before and fingerprint(graph) == graph_before, 'query or graph mutated')
            need(sha(path) == record['query_sha256'], 'query SHA after scene')
            verify_commit(args.cache_dir, item, record, cache['files'])
            check()
            tick = time.perf_counter()
            name = 'predictions_' + scene + '.npz'
            write_npz(Path(out) / name, dict(scene=np.asarray(scene), point_id=query['point_id'].copy(),
                      pred=prediction, branches=np.asarray(BRANCHES)))
            prediction_save = time.perf_counter() - tick
            tick = time.perf_counter()
            write_npz(Path(out) / ('sample_' + scene + '.npz'), sample)
            sample_save = time.perf_counter() - tick
            tick = time.perf_counter()
            write_json(Path(out) / ('checks_' + scene + '.json'), dict(scene=scene, graph=graph_stats, checks=checks,
                       query_fingerprint_before=before, query_fingerprint_after=before,
                       graph_fingerprint_before=graph_before, graph_fingerprint_after=graph_before,
                       graph_saved=False, graph_saved_scope='fingerprint and statistics only; no graph arrays or node features',
                       sample_selection='first min(16, point_count) points', query_labels_read=False, query_gt_loaded=False))
            checks_save = time.perf_counter() - tick
            records.append(dict(scene=scene, n_points=n, path=name, sha256=sha(Path(out) / name)))
            costs['scenes'].append(dict(scene=scene, query_read_and_initial_sha_seconds=read_seconds,
                                       geometry_pool_seconds=geometry_pool_seconds, graph_build_seconds=build_seconds,
                                       prediction_save_seconds=prediction_save, sample_save_seconds=sample_save,
                                       checks_save_seconds=checks_save, **scene_cost))
            del query, pool, graph, prediction, sample
            progress(out, 'scene_complete', index + 1, started, scene)
        check()
        for key, path in paths.items():
            need(sha(path) == inputs[key], 'input changed: ' + key)
        need(sha(INDEX_PATH) == INDEX_SHA and sha(safe_path(args.cache_dir, 'cache_seal.json')) == inputs['cache']
             and sha(safe_path(args.cache_dir, 'runtime.json')) == cache['files']['runtime.json'], 'cache/index changed')
        for item, record in zip(scenes, cache['scenes']):
            check()
            verify_commit(args.cache_dir, item, record, cache['files'])
        costs.update(elapsed_before_seal_seconds=time.monotonic() - started, peak_rss_bytes=peak_rss(),
                     source_cache_query_bytes=sum(row['query_bytes'] for row in cache['scenes']),
                     cost_scope='existing source cache read plus CPU graph and predictions; no source extraction')
        write_json(Path(out) / 'cost.json', costs)
        names = sorted(p.name for p in Path(out).iterdir() if p.name not in MUTABLE)
        check()
        write_json(Path(out) / 'prediction_seal.json', dict(schema_version=1, status='sealed', branches=list(BRANCHES),
                   inputs=inputs, files={name: sha(Path(out) / name) for name in names}, scene_predictions=records,
                   query_labels_read=False, query_targets_read=False, query_gt_loaded=False, evaluation_performed=False,
                   formal_eligible=False, method_success=False, fit_count=0, source_seed=SEED))
        verify_output(out, [row['scene'] for row in scenes])
        check()


def child_main(args, out, started):
    try:
        execute(args, out, started)
    except BaseException as error:
        try:
            write_json(Path(out) / 'failure.json', dict(type=type(error).__name__, message=str(error),
                       traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__))))
        except BaseException:
            traceback.print_exc()
        raise SystemExit(2 if isinstance(error, TimeoutError) else 1)


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-dir', 'cache-seal-sha256', 'scene-plan', 'scene-plan-sha256', 'operators',
                 'operators-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        result.add_argument('--' + name, required=True)
    return result


def main(argv=None):
    started = ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    for value in (args.cache_dir, args.scene_plan, args.operators, args.protocol, __file__, DATA_ROOT, INDEX_PATH):
        need(not overlaps(out, value), 'output overlaps immutable input or data')
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    process, error, status = None, None, 'failed'
    try:
        progress(out, 'start', 0, started)
        old_env = {key: os.environ.get(key) for key in THREAD_ENV}
        try:
            for key in THREAD_ENV:
                os.environ[key] = '4'
            process = multiprocessing.get_context('spawn').Process(target=child_main, args=(args, str(out), started))
            process.start()
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        process.join(max(0., INNER - (time.monotonic() - started)))
        if process.is_alive():
            status = 'timeout'
            error = dict(type='TimeoutError', message='fixed inner 1200-second budget exhausted')
        elif process.exitcode == 2 or time.monotonic() - started >= INNER:
            status = 'timeout'
            error = read_json(out / 'failure.json') if (out / 'failure.json').is_file() else dict(
                type='TimeoutError', message='fixed inner 1200-second budget exhausted')
        elif process.exitcode != 0:
            error = read_json(out / 'failure.json') if (out / 'failure.json').is_file() else dict(
                type='ChildProcessError', message='prediction worker exited with code ' + str(process.exitcode))
        else:
            seal = read_json(out / 'prediction_seal.json')
            need(seal.get('status') == 'sealed' and len(seal.get('scene_predictions', [])) == SCENE_COUNT,
                 'missing complete prediction seal')
            status = 'completed'
    except BaseException as problem:
        error = dict(type=type(problem).__name__, message=str(problem),
                     traceback=''.join(traceback.format_exception(type(problem), problem, problem.__traceback__)))
    finally:
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
    if status == 'completed' and time.monotonic() - started >= INNER:
        status, error = 'timeout', dict(type='TimeoutError', message='fixed inner 1200-second budget exhausted')
    record = dict(status=status, completed=status == 'completed', decision='predictions_sealed' if status == 'completed' else 'stop',
                  scene_count=SCENE_COUNT if status == 'completed' else None, fit_count=0, source_seed=SEED,
                  query_labels_read=False, query_targets_read=False, query_gt_loaded=False, raw_geometry_read=False,
                  evaluation_performed=False, automatic_next_stage=False, formal_eligible=False, method_success=False,
                  inner_seconds=INNER, elapsed_seconds=time.monotonic() - started, limitations=LIMITATIONS)
    if status == 'completed':
        record['prediction_seal_sha256'] = sha(out / 'prediction_seal.json')
    if error is not None:
        record['primary_error'] = error
    for name in ('run.json', 'progress.json', 'summary.json'):
        write_json(out / name, record, replace=True)
    if status == 'completed' and time.monotonic() - started >= INNER:
        record.update(status='timeout', completed=False, decision='stop',
                      primary_error=dict(type='TimeoutError', message='deadline exceeded during terminal writes'))
        record.pop('prediction_seal_sha256', None)
        for name in ('run.json', 'progress.json', 'summary.json'):
            write_json(out / name, record, replace=True)
        status = 'timeout'
    return 0 if status == 'completed' else 2 if status == 'timeout' else 1


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
