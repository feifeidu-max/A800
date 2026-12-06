"""Geometry-only ScanNet++ preparation and CPU full-30 probability aggregation.

The NumPy subset follows the recorded Pointcept transforms; it never constructs
an official Dataset or calls get_data. It is not a certified replacement for the
real Pointcept pipeline: formal evaluation remains disabled pending a real-scene
comparison. Support uses the lighter registration recipe, not full train-time
augmentation. Labels are joined only AFTER geometry selection, by raw point ID.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    'cross_domain_target_data', Path(__file__).with_name('target_data.py'))
_boundary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_boundary)
TargetDataBoundary, ProtocolError = _boundary.TargetDataBoundary, _boundary.ProtocolError

MODEL_INPUT_KEYS = frozenset(('coord', 'grid_coord', 'feat', 'offset'))
GEOMETRY_KEYS = ('coord', 'color', 'normal', 'point_id')


def _literal(node):
    """Read only literal configuration values; never execute/import a snapshot."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        if node.args or any(k.arg is None for k in node.keywords):
            raise ProtocolError('Expanded configuration expressions are not supported')
        return {k.arg: _literal(k.value) for k in node.keywords}
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_literal(n) for n in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ProtocolError('Non-literal configuration value; supply an audited resolved recipe') from exc


def _config_node(tree, name, *keys):
    matches = [n.value for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    if len(matches) != 1:
        raise ProtocolError('Expected one explicit configuration assignment for ' + name)
    node = matches[0]
    for key in keys:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
            values = {k.arg: k.value for k in node.keywords}
        elif isinstance(node, ast.Dict):
            values = {_literal(k): v for k, v in zip(node.keys, node.values)}
        else:
            raise ProtocolError('Configuration path is not an explicit dictionary')
        if key not in values:
            raise ProtocolError('Missing configuration field: ' + key)
        node = values[key]
    return node


def validate_source_feature_config(source_model, feat_keys=('color', 'normal')):
    if source_model.get('backbone', {}).get('in_channels') != 6:
        raise ProtocolError('Source backbone must consume exactly 6 feature channels')
    if tuple(feat_keys) != ('color', 'normal'):
        raise ProtocolError('Expected feature order RGB then normal; coordinates are not features')


def _strip_transport(transforms, *, query=False):
    """Remove label copies and transport only; reject other unknown operations."""
    result = []
    for raw in transforms:
        item = deepcopy(raw)
        kind = item.get('type')
        if kind == 'Copy':
            if not query or item.get('keys_dict') != {'segment': 'origin_segment'}:
                raise ProtocolError('Unreviewed Copy operation')
            continue
        if kind == 'ToTensor':
            if set(item) != {'type'}:
                raise ProtocolError('Unreviewed ToTensor options')
            continue
        if kind == 'Collect':
            validate_source_feature_config({'backbone': {'in_channels': 6}}, item.get('feat_keys', ()))
            if set(item) - {'type', 'keys', 'feat_keys'}:
                raise ProtocolError('Unreviewed Collect options')
            continue
        if kind == 'GridSample':
            # Index every geometry field together; no segment/sampled_index exists.
            item['keys'] = GEOMETRY_KEYS
        result.append(item)
    return result


def recipes_from_snapshots(source_phase1_path, pp_phase2_path):
    """Extract only relevant literal fields from the two read-only snapshots.

    No inherited runtime config is executed. A change requiring inherited data
    fields or new transform types fails closed instead of guessing a pipeline.
    """
    paths = [Path(source_phase1_path), Path(pp_phase2_path)]
    trees = [ast.parse(p.read_text(encoding='utf-8')) for p in paths]
    channels = _literal(_config_node(trees[0], 'model', 'backbone', 'in_channels'))
    source_transforms = _literal(_config_node(trees[0], 'data', 'test', 'test_cfg', 'post_transform'))
    source_collect = [s for s in source_transforms if s.get('type') == 'Collect']
    if len(source_collect) != 1:
        raise ProtocolError('Source feature collection is not explicit')
    validate_source_feature_config({'backbone': {'in_channels': channels}}, source_collect[0]['feat_keys'])
    test_transforms = _literal(_config_node(trees[1], 'data', 'test', 'transform'))
    test_cfg = _literal(_config_node(trees[1], 'data', 'test', 'test_cfg'))
    support_transforms = _literal(_config_node(trees[1], 'data', 'regis1', 'transform'))
    provenance = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    test = dict(transform=_strip_transport(test_transforms, query=True),
                voxelize=deepcopy(test_cfg['voxelize']), crop=deepcopy(test_cfg['crop']),
                post_transform=_strip_transport(test_cfg['post_transform'], query=True),
                aug_transform=deepcopy(test_cfg['aug_transform']),
                source_in_channels=channels, feature_keys=('color', 'normal'),
                snapshot_sha256=provenance)
    test['voxelize']['keys'] = GEOMETRY_KEYS
    support = dict(transform=_strip_transport(support_transforms), source_in_channels=channels,
                   feature_keys=('color', 'normal'), snapshot_sha256=provenance)
    _validate_recipe(test, query=True)
    _validate_recipe(support, query=False)
    return {'test_recipe': test, 'support_recipe': support}


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ProtocolError(name + ' must be a positive integer')
    return int(value)


def _validate_transform(item, allowed):
    kind = item.get('type')
    options = {
        'CenterShift': {'type', 'apply_z'},
        'NormalizeColor': {'type'},
        'RandomRotateTargetAngle': {'type', 'angle', 'axis', 'center', 'p'},
        'GridSample': {'type', 'grid_size', 'hash_type', 'mode', 'keys', 'return_inverse', 'return_grid_coord'},
        'SphereCrop': {'type', 'point_max', 'mode'},
    }
    if kind not in allowed or set(item) - options[kind]:
        raise ProtocolError('Unreviewed geometry transform or options: ' + str(kind))
    if kind == 'GridSample':
        size = item.get('grid_size')
        if isinstance(size, bool) or not isinstance(size, (int, float)) or not np.isfinite(size) or size <= 0:
            raise ProtocolError('Grid size must be finite and positive')
        if item.get('hash_type') != 'fnv' or item.get('mode') not in ('train', 'test'):
            raise ProtocolError('Only audited FNV train/test GridSample is supported')
        if tuple(item.get('keys', ())) != GEOMETRY_KEYS:
            raise ProtocolError('GridSample must carry geometry and raw point IDs together')
    if kind == 'SphereCrop':
        _positive_int(item.get('point_max'), 'point_max')
        if item.get('mode') not in ('random', 'center', 'all'):
            raise ProtocolError('Unsupported sphere crop mode')
    if kind == 'RandomRotateTargetAngle':
        angles = np.asarray(item.get('angle', []), dtype=float)
        center = np.asarray(item.get('center'), dtype=float)
        if (angles.ndim != 1 or not angles.size or not np.isfinite(angles).all()
                or item.get('p') != 1 or item.get('axis') not in ('x', 'y', 'z')
                or center.shape != (3,) or not np.isfinite(center).all()):
            raise ProtocolError('Only explicit p=1 rotations with a fixed geometric center are supported')


def _validate_recipe(recipe, *, query):
    validate_source_feature_config({'backbone': {'in_channels': recipe.get('source_in_channels')}},
                                   recipe.get('feature_keys', ()))
    transforms = recipe.get('transform', [])
    allowed = {'CenterShift', 'NormalizeColor', 'GridSample'}
    if not query:
        allowed |= {'SphereCrop', 'RandomRotateTargetAngle'}
    for item in transforms:
        _validate_transform(item, allowed)
        if item['type'] == 'GridSample':
            if item.get('mode') != 'train' or (query and not item.get('return_inverse')):
                raise ProtocolError('Pre-sampling requires train mode and query raw inverse')
        if item['type'] == 'SphereCrop' and item.get('mode') == 'all':
            raise ProtocolError('Support returns one geometric crop, not all-mode fragments')
    if sum(s['type'] == 'NormalizeColor' for s in transforms) != 1:
        raise ProtocolError('Exactly one RGB NormalizeColor is required')
    if not query and not any(s['type'] == 'GridSample' and s.get('return_grid_coord') for s in transforms):
        raise ProtocolError('Support requires grid coordinates')
    if query:
        voxel = recipe['voxelize']
        _validate_transform(voxel, {'GridSample'})
        if voxel['mode'] != 'test' or not voxel.get('return_grid_coord') or voxel.get('return_inverse'):
            raise ProtocolError('Query voxelization must return test fragments with grid coordinates')
        if recipe.get('crop') is not None:
            _validate_transform(recipe['crop'], {'SphereCrop'})
            if recipe['crop']['mode'] != 'all':
                raise ProtocolError('Query crops must cover all points')
        if not recipe.get('aug_transform'):
            raise ProtocolError('At least one explicit query augmentation is required')
        for aug in recipe['aug_transform']:
            for item in aug:
                _validate_transform(item, {'RandomRotateTargetAngle'})
        for item in recipe.get('post_transform', []):
            _validate_transform(item, {'CenterShift'})


def _geometry(data):
    if set(data) != set(GEOMETRY_KEYS):
        raise ProtocolError('Geometry builder accepts only coord/color/normal/point_id')
    n = _positive_int(len(data['coord']), 'point count')
    result = {}
    for name in ('coord', 'color', 'normal'):
        values = np.asarray(data[name], dtype=np.float32)
        if values.shape != (n, 3) or not np.isfinite(values).all():
            raise ProtocolError('Invalid geometry field: ' + name)
        result[name] = values.copy()
    if np.any(result['color'] < 0) or np.any(result['color'] > 255):
        raise ProtocolError('NormalizeColor expects raw RGB in [0, 255]')
    ids = _indices(data['point_id'], n, unique=True)
    if not np.array_equal(ids, np.arange(n)):
        raise ProtocolError('Input geometry must retain raw point order')
    result['point_id'] = ids.copy()
    return result


def _indices(values, size, *, unique=False):
    a = np.asarray(values)
    if a.ndim != 1 or not len(a) or not np.issubdtype(a.dtype, np.integer):
        raise ProtocolError('Point indices must be a nonempty integer vector')
    if np.any(a < 0) or np.any(a >= size):
        raise ProtocolError('Point index out of range')
    if unique and len(np.unique(a)) != len(a):
        raise ProtocolError('Duplicate point index in one fragment or mapping')
    return a.astype(np.int64, copy=False)


def _select(data, index):
    # data is produced only inside this geometry builder, never from labels.
    return {k: v[index].copy() for k, v in data.items()}


def _grid_groups(coord, size):
    grid = np.floor(coord / np.array(size)).astype(np.int64)
    grid -= grid.min(axis=0)
    unsigned = grid.astype(np.uint64)
    hashed = np.full(len(grid), np.uint64(14695981039346656037), dtype=np.uint64)
    for axis in range(3):
        hashed *= np.uint64(1099511628211)
        hashed = np.bitwise_xor(hashed, unsigned[:, axis])
    order = np.argsort(hashed)
    _, inverse_sorted, counts = np.unique(hashed[order], return_inverse=True, return_counts=True)
    inverse = np.empty_like(inverse_sorted)
    inverse[order] = inverse_sorted
    starts = np.cumsum(np.insert(counts, 0, 0)[:-1])
    return grid, order, counts, starts, inverse


def _grid_train(data, spec, rng):
    grid, order, counts, starts, inverse = _grid_groups(data['coord'], spec['grid_size'])
    selected = order[starts + rng.randint(0, counts.max(), counts.size) % counts]
    result = _select(data, selected)
    if spec.get('return_grid_coord'):
        result['grid_coord'] = grid[selected]
    return result, inverse


def _grid_test(data, spec):
    grid, order, counts, starts, _ = _grid_groups(data['coord'], spec['grid_size'])
    fragments = []
    for residual in range(int(counts.max())):
        selected = order[starts + residual % counts]
        part = _select(data, selected)
        part['index'] = selected
        part['grid_coord'] = grid[selected]
        fragments.append(part)
    return fragments


def _sphere_crop(data, spec, rng):
    n, limit = len(data['coord']), spec['point_max']
    if spec['mode'] != 'all':
        if n <= limit:
            return data
        center = rng.randint(n) if spec['mode'] == 'random' else n // 2
        distance = np.sum(np.square(data['coord'] - data['coord'][center]), axis=1)
        return _select(data, np.argsort(distance)[:limit])
    if n <= limit:
        return [data]
    priority, covered = rng.rand(n) * 1e-3, np.zeros(n, dtype=bool)
    result = []
    while not covered.all():
        center = np.argmin(priority)
        distance = np.sum(np.power(data['coord'] - data['coord'][center], 2), axis=1)
        selected = np.argsort(distance)[:limit]
        maximum = np.max(distance[selected])
        if maximum <= 0:
            # The snapshot divides by zero here and may never finish. Fail closed.
            raise ProtocolError('Degenerate all-mode SphereCrop would divide by zero')
        result.append(_select(data, selected))
        priority[selected] += np.square(1 - distance[selected] / maximum)
        covered[selected] = True
    return result


def _simple_transform(data, spec, rng):
    kind = spec['type']
    if kind == 'NormalizeColor':
        data['color'] = data['color'] / 127.5 - 1
    elif kind == 'CenterShift':
        lower, upper = data['coord'].min(axis=0), data['coord'].max(axis=0)
        shift = [(lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2,
                 lower[2] if spec.get('apply_z', True) else 0]
        data['coord'] -= shift
    elif kind == 'RandomRotateTargetAngle':
        angle = rng.choice(spec['angle']) * np.pi
        cosine, sine = np.cos(angle), np.sin(angle)
        rotations = {
            'x': [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]],
            'y': [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]],
            'z': [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]],
        }
        rotation = np.asarray(rotations[spec['axis']])
        data['coord'] -= spec['center']
        data['coord'] = np.dot(data['coord'], rotation.T)
        data['coord'] += spec['center']
        data['normal'] = np.dot(data['normal'], rotation.T)
    else:
        raise ProtocolError('Unsupported pointwise transform')
    return data


def _sequence(data, transforms, rng):
    inverse = None
    for spec in transforms:
        if spec['type'] == 'GridSample':
            data, current_inverse = _grid_train(data, spec, rng)
            if spec.get('return_inverse'):
                inverse = current_inverse if inverse is None else current_inverse[inverse]
        elif spec['type'] == 'SphereCrop':
            data = _sphere_crop(data, spec, rng)
        else:
            data = _simple_transform(data, spec, rng)
    return data, inverse


def _model_fragment(data, index):
    n = len(data['coord'])
    model_input = dict(coord=np.asarray(data['coord'], dtype=np.float32),
                       grid_coord=np.asarray(data['grid_coord'], dtype=np.int64),
                       feat=np.concatenate((data['color'], data['normal']), axis=1).astype(np.float32),
                       offset=np.asarray([n], dtype=np.int64))
    if set(model_input) != MODEL_INPUT_KEYS or model_input['feat'].shape != (n, 6):
        raise ProtocolError('Invalid model input whitelist/features')
    if not all(np.isfinite(v).all() for v in model_input.values()):
        raise ProtocolError('Non-finite prepared model input')
    return dict(model_input=model_input, index=np.asarray(index, dtype=np.int64).copy(),
                point_id=data['point_id'].copy())


def _preparation_metadata(recipe, seed, *, support=False):
    return dict(seed=int(seed), snapshot_sha256=deepcopy(recipe.get('snapshot_sha256', {})),
                formal_eval_ready=False, real_official_preparation_verified=False,
                not_verified_official_equivalence=True,
                preparation='audited NumPy subset; synthetic differential tests are not real-scene verification',
                differences=[
                    'No official get_data, label assets, segment copies, or sampled_index in geometry preparation',
                    'Local NumPy RandomState; reproducible per explicit call seed, not global worker RNG',
                    'ToTensor/Collect replaced by explicit whitelist; optional torch conversion is CPU-only',
                    'Raw point IDs are explicitly selected with geometry; all-crop weights are discarded as in tester',
                    'CPU accumulator sums float64 softmax; official tester uses model/device tensor precision',
                    'Degenerate zero-distance all-crop fails instead of dividing by zero',
                    ('Support uses regis1 transforms, not full train augmentation; optional crop is geometry-only'
                     if support else 'Raw inverse restores all 30 summed probability columns after fragment aggregation'),
                ])


def build_query_geometry(geometry, test_recipe, *, seed=0, formal_eval=False):
    """Prepare original-scene fragments without ever receiving a GT array."""
    if formal_eval:
        raise ProtocolError('Formal evaluation requires a real-scene official preparation comparison first')
    _validate_recipe(test_recipe, query=True)
    data = _geometry(geometry)
    raw_count = len(data['coord'])
    rng = np.random.RandomState(seed)
    prepared, inverse = _sequence(data, test_recipe['transform'], rng)
    fragments = []
    for aug in test_recipe['aug_transform']:
        augmented, _ = _sequence(deepcopy(prepared), aug, rng)
        for part in _grid_test(augmented, test_recipe['voxelize']):
            crops = _sphere_crop(part, test_recipe['crop'], rng) if test_recipe.get('crop') else [part]
            for crop in crops:
                crop, _ = _sequence(crop, test_recipe.get('post_transform', []), rng)
                fragments.append(_model_fragment(crop, crop['index']))
    size = len(prepared['coord'])
    coverage = np.zeros(size, dtype=bool)
    for fragment in fragments:
        index = _indices(fragment['index'], size, unique=True)
        if not np.array_equal(fragment['point_id'], prepared['point_id'][index]):
            raise ProtocolError('Fragment raw point identity was lost')
        coverage[index] = True
    if not coverage.all():
        raise ProtocolError('Query fragments miss prepared points')
    _validate_raw_mapping(size, prepared['point_id'], inverse)
    return dict(fragment_list=fragments, num_points=size, num_raw_points=raw_count,
                point_id=prepared['point_id'].copy(), inverse=inverse,
                metadata=_preparation_metadata(test_recipe, seed))


class TargetSceneAdapter:
    def __init__(self, root, protocol, registration, train_scenes, val_scenes, test_recipe,
                 support_recipe=None, *, seed=0):
        self.boundary = TargetDataBoundary(root, protocol, registration, train_scenes, val_scenes)
        self.protocol = deepcopy(protocol)
        self.test_recipe, self.support_recipe = deepcopy(test_recipe), deepcopy(support_recipe)
        self.seed = seed
        _validate_recipe(self.test_recipe, query=True)
        if self.support_recipe is not None:
            _validate_recipe(self.support_recipe, query=False)

    def prepare_query(self, scene, *, seed=None, formal_eval=False):
        if formal_eval:
            raise ProtocolError('Formal evaluation is gated pending real-scene preparation verification')
        relative = str(scene) if '/' in str(scene) else 'val/' + str(scene)
        data = self.boundary.load_query(relative)
        result = build_query_geometry(data, self.test_recipe, seed=self.seed if seed is None else seed)
        result['name'] = relative
        return result

    def prepare_support(self, entry, *, seed=None):
        if self.support_recipe is None:
            raise ProtocolError('Supply the explicitly audited support recipe')
        key = (entry.get('relative_path'), entry.get('raw_class_id'))
        if key not in self.boundary.entries or entry != self.boundary.entries[key]:
            raise ProtocolError('Support entry differs from the registered manifest')
        loaded = self.boundary.load_support(*key)
        target = loaded['support_target']
        if not np.isin(target, [-1, entry['internal_class_id']]).all():
            raise ProtocolError('Support boundary exposed unauthorized labels')
        geometry = _geometry({k: loaded[k] for k in GEOMETRY_KEYS})
        actual_seed = self.seed if seed is None else seed
        prepared, _ = _sequence(geometry, self.support_recipe['transform'], np.random.RandomState(actual_seed))
        ids = _indices(prepared['point_id'], len(target), unique=True)
        fragment = _model_fragment(prepared, ids)
        # No GT was passed to any transform or used to select a crop center.
        fragment['support_target'] = np.asarray(target[ids], dtype=np.int64).copy()
        fragment['has_supervision'] = bool(np.any(fragment['support_target'] >= 0))
        fragment['authorization'] = deepcopy(loaded['authorization'])
        fragment['num_raw_points'] = len(target)
        fragment['metadata'] = _preparation_metadata(self.support_recipe, actual_seed, support=True)
        return fragment


def _validate_raw_mapping(size, point_id, inverse):
    raw_size = size if inverse is None else len(inverse)
    ids = _indices(point_id, raw_size, unique=True)
    if len(ids) != size:
        raise ProtocolError('Prepared representative point ID count mismatch')
    if inverse is None:
        if not np.array_equal(np.sort(ids), np.arange(size)):
            raise ProtocolError('Missing raw point coverage without an inverse mapping')
        return ids, None
    inv = _indices(inverse, size)
    if not np.array_equal(inv[ids], np.arange(size)):
        raise ProtocolError('Raw inverse does not map each representative back to its prepared point')
    return ids, inv


class ProbabilityAccumulator:
    """Sum per-fragment softmax in all 30 columns, then restore raw order.

    `index` always addresses prepared points. A fragment cannot repeat an index;
    overlapping fragments/augmentations CAN contribute to the same point across
    calls. `full30prob` is a SUM, not a normalized average; divide by count[:,None]
    when a mean distribution is needed. Argmax is always over all 30 columns.
    """
    def __init__(self, num_points, protocol, point_id=None, inverse=None):
        self.num_points = _positive_int(num_points, 'num_points')
        if protocol.get('num_internal_classes') != 30 or len(protocol['internal_class_names']) != 30:
            raise ProtocolError('This accumulator requires the recorded full 30-column protocol')
        ids = np.arange(self.num_points) if point_id is None else point_id
        ids, inv = _validate_raw_mapping(self.num_points, ids, inverse)
        self.point_id = ids.copy()
        self.inverse = None if inv is None else inv.copy()
        self.full30prob = np.zeros((self.num_points, 30), dtype=np.float64)
        self.count = np.zeros(self.num_points, dtype=np.int64)

    def add_logits(self, index, logits):
        index = _indices(index, self.num_points, unique=True)
        values = np.asarray(logits, dtype=np.float64)
        if values.shape != (len(index), 30) or not np.isfinite(values).all():
            raise ProtocolError('Expected finite per-point full-30 logits')
        probabilities = np.exp(values - np.max(values, axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        self.add_probabilities(index, probabilities)

    def add_probabilities(self, index, probabilities):
        index = _indices(index, self.num_points, unique=True)
        values = np.asarray(probabilities, dtype=np.float64)
        if (values.shape != (len(index), 30) or not np.isfinite(values).all()
                or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=1e-6)):
            raise ProtocolError('Expected normalized nonnegative full-30 probabilities')
        self.full30prob[index] += values
        self.count[index] += 1

    def finalize(self):
        missing = np.flatnonzero(self.count == 0)
        if missing.size:
            raise ProtocolError('Missing prediction coverage for %d prepared points' % missing.size)
        order = np.argsort(self.point_id) if self.inverse is None else self.inverse
        probability = self.full30prob[order].copy()
        count = self.count[order].copy()
        return dict(full30prob=probability, count=count, point_id=np.arange(len(order), dtype=np.int64),
                    pred_internal=np.argmax(probability, axis=1).astype(np.int64))


def aggregate_query(query, protocol, predict):
    """Small runner seam: predict receives only the four whitelisted arrays."""
    accumulator = ProbabilityAccumulator(query['num_points'], protocol, query['point_id'], query['inverse'])
    for fragment in query['fragment_list']:
        if set(fragment['model_input']) != MODEL_INPUT_KEYS:
            raise ProtocolError('Unexpected model input field')
        accumulator.add_logits(fragment['index'], predict(fragment['model_input']))
    return accumulator.finalize()


def to_torch_model_input(fragment):
    """Optional CPU conversion. Importing this module needs neither torch nor spconv."""
    values = fragment['model_input']
    if set(values) != MODEL_INPUT_KEYS:
        raise ProtocolError('Unexpected model input field')
    import torch
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in values.items()}
