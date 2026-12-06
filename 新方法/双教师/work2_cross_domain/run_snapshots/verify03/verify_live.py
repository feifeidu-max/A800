"""Real-scene integration gate. Run only in the authorized live HOP3D environment.

No query annotation is opened. The official DefaultDataset prepares geometry
with all-minus-one placeholder labels; native target get_data is never called.
All official fragments are compared. The support preparation is traversed in
fixed bounded slices; one bounded query fragment is forwarded. This is
integration evidence, not an accuracy or efficacy evaluation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SNAPSHOT_HASHES = {
    'dataset_defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    'engine_test.py': '7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084',
    'model_default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pp_phase2.py': '00d2f3324323da4a8679f5af7fa89ad74c48eb1f8f9674cac80e8ebef11ce029',
    'scannetpp.py': 'ae112c661305ba2e36b4ce025b4b6d74f36f2c2dcb79d198308981d797191639',
    'source_phase1.py': 'd8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549',
    'transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
}
LIVE_SOURCES = {'dataset_defaults.py': 'pointcept/datasets/defaults.py',
                'engine_test.py': 'pointcept/engines/test.py',
                'model_default.py': 'pointcept/models/default.py',
                'scannetpp.py': 'pointcept/datasets/scannetpp.py',
                'transform.py': 'pointcept/datasets/transform.py'}
EXPECTED_PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def sibling(name):
    spec = importlib.util.spec_from_file_location('_live_verify_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check(report, name, condition):
    report.setdefault('checks', {})[name] = bool(condition)
    if not condition:
        raise AssertionError(name)


def array_hash(value):
    array = np.ascontiguousarray(as_numpy(value))
    header = json.dumps([str(array.dtype), list(array.shape)]).encode('utf-8')
    digest = hashlib.sha256(header)
    digest.update(array.tobytes())
    return digest.hexdigest()


def as_numpy(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def compare_arrays(left, right, *, atol=0., rtol=0.):
    left, right = as_numpy(left), as_numpy(right)
    same_shape = left.shape == right.shape
    finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
    equal = bool(same_shape and np.array_equal(left, right))
    close = bool(same_shape and finite and np.allclose(left, right, atol=atol, rtol=rtol))
    delta = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))) if same_shape and left.size else None
    return dict(passed=close, exact_equal=equal, same_dtype=left.dtype == right.dtype,
                shape=list(left.shape), other_shape=list(right.shape), max_abs_diff=delta,
                atol=atol, rtol=rtol, left_sha256=array_hash(left), right_sha256=array_hash(right))


@contextmanager
def numpy_seed(seed):
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


class GridTrace:
    """Observe the original train GridSample's raw row IDs without GT or new keys.

    Main invocation uses exact config/placeholder labels. A RNG-replayed grid-only
    invocation carries IDs in a diagnostic color array; GridSample cannot select
    by color. Its sampled coordinates must equal the main invocation. No params
    are changed and the main output plus post-call RNG state are preserved.
    """
    def __init__(self, transform):
        self.transform = transform
        self.indices = None

    def __call__(self, data):
        if self.indices is not None:
            raise AssertionError('Expected only one preprocessing grid invocation')
        before = np.random.get_state()
        probe = dict(data)
        n = len(data['coord'])
        probe['color'] = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], (n, 3))
        result = self.transform(data)
        after = np.random.get_state()
        try:
            np.random.set_state(before)
            traced = self.transform(probe)
        finally:
            np.random.set_state(after)
        if not np.array_equal(result['coord'], traced['coord']):
            raise AssertionError('Geometry-only grid trace changed sampled coordinates')
        self.indices = traced['color'][:, 0].copy()
        return result


def official_dataset(relative, root, config, *, test_mode, DefaultDataset):
    """The only data reader in the official branch reads three geometry assets."""
    selected = (Path(root) / relative).resolve()
    root = Path(root).resolve()
    if root not in selected.parents:
        raise ValueError('Scene escapes target root')

    class GeometryDataset(DefaultDataset):
        def get_data_list(self):
            return [str(selected)]

        def get_data(self, idx):
            if idx != 0:
                raise IndexError('One fixed verification scene only')
            data = {key: np.load(selected / (key + '.npy'), allow_pickle=False).astype(np.float32)
                    for key in ('coord', 'color', 'normal')}
            n = len(data['coord'])
            if n == 0 or any(x.shape != (n, 3) or not np.isfinite(x).all() for x in data.values()):
                raise ValueError('Invalid real geometry')
            data.update(segment=np.full(n, -1, dtype=np.int32), name=selected.name)
            return data

    dataset = GeometryDataset(split=relative.split('/')[0], data_root=str(root),
        transform=deepcopy(config.transform), test_mode=test_mode,
        test_cfg=deepcopy(config.test_cfg) if test_mode else None, cache=False, loop=1)
    traces = []
    for index, transform in enumerate(dataset.transform.transforms):
        if type(transform).__name__ == 'GridSample':
            trace = GridTrace(transform)
            dataset.transform.transforms[index] = trace
            traces.append(trace)
    if len(traces) != 1:
        raise AssertionError('Expected the exact recorded single preprocessing GridSample')
    return dataset, traces[0]


def compare_fragment(adapter_fragment, official_fragment, *, include_index=True):
    comparisons = {}
    for key in ('coord', 'grid_coord', 'feat', 'offset'):
        comparisons[key] = compare_arrays(adapter_fragment['model_input'][key], official_fragment[key])
    if include_index:
        comparisons['index'] = compare_arrays(adapter_fragment['index'], official_fragment['index'])
    return dict(passed=all(v['passed'] and v['same_dtype'] for v in comparisons.values()), fields=comparisons)


def limited_fragment(fragment, maximum):
    original = len(fragment['model_input']['coord'])
    n = min(original, maximum)
    values = {k: v[:n].copy() for k, v in fragment['model_input'].items() if k != 'offset'}
    values['offset'] = np.asarray([n], dtype=np.int64)
    return values, dict(original_points=original, forwarded_points=n, diagnostic_prefix_only=n != original)


def aggregation_diagnostic(logits, official_fragment, query, np_adapter):
    """Use actual fragment indices/multiplicity on CPU; never allocate scene x30 GPU.

    Only the one real-forward fragment has logits. Reuse these SAME per-point
    logits at their actual occurrences in every official fragment, on the covered
    subset only. This isolates sum/softmax precision from backbone inference.
    It is explicitly not full-scene predictions or a formal accuracy result.
    """
    import torch
    values = logits.detach().float().cpu()
    first_index = as_numpy(official_fragment['index'])[:len(values)].astype(np.int64)
    unique, reverse = np.unique(first_index, return_inverse=True)
    if len(unique) != len(first_index):
        raise AssertionError('A fragment must not repeat prepared indices')
    value_by_compact = torch.empty_like(values)
    value_by_compact[torch.from_numpy(reverse)] = values
    native = torch.zeros((len(unique), values.shape[1]), dtype=torch.float32)
    double = np.zeros((len(unique), values.shape[1]), dtype=np.float64)
    count = np.zeros(len(unique), dtype=np.int64)
    probabilities = torch.nn.functional.softmax(value_by_compact, dim=-1)
    x = value_by_compact.numpy().astype(np.float64)
    p64 = np.exp(x - x.max(axis=1, keepdims=True))
    p64 /= p64.sum(axis=1, keepdims=True)
    for fragment in query['fragment_list']:
        index = as_numpy(fragment['index'])
        pos = np.searchsorted(unique, index)
        valid = pos < len(unique)
        valid[valid] &= unique[pos[valid]] == index[valid]
        rows = pos[valid]
        tensor_rows = torch.from_numpy(rows)
        native[tensor_rows] += probabilities[tensor_rows]
        double[rows] += p64[rows]
        count[rows] += 1
    if not np.all(count > 0):
        raise AssertionError('Diagnostic covered subset is incomplete')
    native_np = native.numpy()
    diff = np.abs(native_np.astype(np.float64) - double)
    mismatch = native_np.argmax(axis=1) != double.argmax(axis=1)
    inverse = as_numpy(query['inverse'])
    raw_multiplicity = np.bincount(inverse, minlength=np_adapter['num_points'])[unique]
    return dict(scope='one actual forward, same point logits reused at real fragment overlaps; CPU precision diagnostic only',
        full_scene_inference=False, native_dtype='torch.float32', numpy_dtype='float64',
        points=len(unique), raw_points_covered=int(raw_multiplicity.sum()),
        min_contributions=int(count.min()), max_contributions=int(count.max()),
        max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
        argmax_disagreements=int(mismatch.sum()), raw_argmax_disagreements=int(raw_multiplicity[mismatch].sum()),
        torch_sha256=array_hash(native_np), numpy_sha256=array_hash(double),
        count_sha256=array_hash(count), finite=bool(np.isfinite(diff).all()),
        recommendation='Formal inference must use torch float32 softmax and indexed probability sums in fragment order, then argmax/inverse; NumPy float64 is diagnostic only.')


def head_step_diagnostic(source, features, base_logits, target, spec, seed):
    import torch
    original = source.make_head(seed)
    original_before = sibling('live_model').module_state_sha256(original)
    tested = deepcopy(original)
    maximum = 2048
    targets = np.asarray(target, dtype=np.int64)
    positive = np.flatnonzero(targets >= 12)
    if not len(positive):
        raise AssertionError('No authorized support positive in bounded real feature fragment')
    rows = positive[:maximum]
    selected = features[torch.as_tensor(rows, device=features.device)].detach()
    labels = torch.as_tensor(targets[rows], device=features.device, dtype=torch.long)
    old_new = {name: value.detach().clone() for name, value in tested.named_parameters() if value.requires_grad}
    frozen_before = {name: value.detach().clone() for name, value in tested.named_parameters() if not value.requires_grad}
    source_before = tested.source_logits(selected).detach().clone()
    training = spec['head_training']
    optimizer = torch.optim.AdamW(tested.novel_parameters(), lr=training['learning_rate'],
                                 weight_decay=training['weight_decay'])
    tested.train()
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(tested(selected), labels)
    loss.backward()
    finite_gradients = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                           for p in tested.novel_parameters())
    grad_norm = torch.nn.utils.clip_grad_norm_(list(tested.novel_parameters()), training['gradient_clip_norm'])
    optimizer.step()
    source_after = tested.source_logits(selected).detach()
    changed = {name: not torch.equal(old_new[name], value.detach()) for name, value in tested.named_parameters()
               if name in old_new}
    frozen_equal = all(torch.equal(frozen_before[name], value.detach()) for name, value in tested.named_parameters()
                       if name in frozen_before)
    return dict(passed=bool(torch.isfinite(loss).item() and finite_gradients and all(changed.values())
            and frozen_equal and torch.equal(source_before, source_after)
            and original_before == sibling('live_model').module_state_sha256(original)),
        authorized_points=len(rows), loss=float(loss.detach().cpu()), gradient_norm=float(grad_norm.detach().cpu()),
        finite_gradients=finite_gradients, changed_new_parameters=changed, frozen_head_parameters_unchanged=frozen_equal,
        base_logits_unchanged=torch.equal(source_before, source_after),
        fresh_head_unchanged=original_before == sibling('live_model').module_state_sha256(original),
        source_consistency=compare_arrays(source_before, base_logits[torch.as_tensor(rows, device=features.device)],
                                         atol=1e-5, rtol=1e-5),
        training_scope='one AdamW step on a deepcopy of a new head; original source/new head preserved')


def preflight(args, report, live):
    root, snapshot = Path(args.root).resolve(), Path(args.snapshot_dir).resolve()
    spec = read_json(args.execution_spec)
    protocol, registration = read_json(args.protocol), read_json(args.registration)
    report['execution_spec'] = spec
    report['bindings'] = dict(execution_spec_sha256=live.file_sha256(args.execution_spec),
        protocol_file_sha256=live.file_sha256(args.protocol), registration_file_sha256=live.file_sha256(args.registration),
        protocol_sha256=protocol.get('protocol_sha256'), registration_sha256=registration.get('manifest_sha256'),
        source_sha256={name: live.file_sha256(HERE / name) for name in (
            'live_model.py', 'target_adapter.py', 'target_data.py', 'novel_head.py', 'protocol.py', 'verify_live.py')})
    check(report, 'execution_gpu_authorized', spec.get('gpu_execution_allowed') is True)
    check(report, 'execution_gpu7_only', spec.get('allowed_future_gpu') == 7 and os.environ.get('CUDA_VISIBLE_DEVICES') == '7')
    resources = spec.get('gpu_execution', {})
    check(report, 'execution_resource_policy', resources.get('cuda_visible_devices') == '7'
          and resources.get('device') == 'cuda:0' and resources.get('max_concurrent_processes') == 1
          and resources.get('torch_memory_fraction') == live.DEFAULT_MEMORY_FRACTION
          and resources.get('max_fragment_points') == 102400
          and resources.get('terminate_existing_processes') is False)
    check(report, 'execution_float32_evaluation', spec.get('evaluation', {}).get('probability_accumulation_dtype') == 'torch.float32')
    check(report, 'execution_dimensions', spec.get('internal_classes') == 30
          and spec.get('evaluation_base_classes') == 7 and spec.get('evaluation_novel_classes') == 18)
    check(report, 'execution_freeze_policy', spec.get('frozen_backbone_mode') == 'eval'
          and spec.get('trainable_parameters') == ['novel_proto', 'classifier_n']
          and spec.get('frozen_parameters') == ['backbone', 'base_proto', 'classifier'])
    check(report, 'protocol_digest', digest_json({k:v for k,v in protocol.items() if k != 'protocol_sha256'}) == protocol.get('protocol_sha256'))
    check(report, 'registered_protocol', registration.get('protocol_sha256') == protocol['protocol_sha256'] == spec.get('protocol_sha256'))
    check(report, 'registration_digest', digest_json({k:v for k,v in registration.items() if k != 'manifest_sha256'}) == registration.get('manifest_sha256'))
    check(report, 'source_weight_bound', spec.get('source_checkpoint_sha256') == live.SOURCE_WEIGHT_SHA256)
    check(report, 'source_class_order', tuple(protocol['source_base_names']) == live.SOURCE_BASE_NAMES)
    check(report, 'registered_shot_trial', registration['shot'] == spec['first_shot'] and registration['trial'] == spec['first_trial'])
    check(report, 'seed_predeclared', args.seed in spec['initialization_seeds'])
    check(report, 'bounded_fragment_size', 0 < args.max_forward_points <= 102400)
    snapshot_hashes = {}
    for name, expected in SNAPSHOT_HASHES.items():
        snapshot_hashes[name] = live.file_sha256(snapshot / name)
        check(report, 'snapshot:' + name, snapshot_hashes[name] == expected)
    actual_paths = {name: root / relative for name, relative in LIVE_SOURCES.items()}
    actual_paths.update({'source_phase1.py': Path(args.source_config), 'pp_phase2.py': Path(args.target_config)})
    report['bindings']['snapshot_sha256'] = snapshot_hashes
    report['bindings']['live_source_sha256'] = {}
    for name, path in actual_paths.items():
        actual_hash = live.file_sha256(path)
        report['bindings']['live_source_sha256'][str(path.resolve())] = actual_hash
        check(report, 'live_source:' + name, actual_hash == snapshot_hashes[name])
    check(report, 'weight_hash', live.file_sha256(args.weight) == live.SOURCE_WEIGHT_SHA256)
    report['bindings']['source_checkpoint_sha256'] = live.SOURCE_WEIGHT_SHA256
    target = Path(args.target_root).resolve()
    train_path, val_path = target / 'splits/nvs_sem_train.txt', target / 'splits/nvs_sem_val.txt'
    official_reg = target / ('scpp_regis_%d_%d.txt' % (registration['shot'], registration['seed']))
    check(report, 'train_split_hash', live.file_sha256(train_path) == registration['train_split_sha256'])
    check(report, 'val_split_hash', live.file_sha256(val_path) == registration['val_split_sha256'])
    check(report, 'registration_txt_hash', live.file_sha256(official_reg) == registration['registration_sha256'])
    compiled = sibling('audit_registration').parse_registration(official_reg, train_path, val_path, protocol)
    check(report, 'registration_recompiled', compiled == registration)
    train, val = train_path.read_text().splitlines(), val_path.read_text().splitlines()
    check(report, 'fifty_original_val_scenes', len(val) == 50 and len(set(val)) == 50)
    return spec, protocol, registration, train, val


def run(args, report):
    live, adapter = sibling('live_model'), sibling('target_adapter')
    spec, protocol, registration, train, val = preflight(args, report, live)
    import torch
    report['environment'] = dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
        numpy=np.__version__, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    check(report, 'recorded_runtime', sys.version_info[:2] == (3, 8) and torch.__version__.split('+')[0].startswith('2.1.')
          and Path(sys.executable).resolve() == Path(EXPECTED_PYTHON).resolve())
    live.activate_repository(args.root)
    target_config = live.load_live_config(args.target_config)
    report['bindings']['resolved_target_recipe_sha256'] = digest_json(dict(
        test=target_config.data.test, support=target_config.data.regis1))
    recipes = adapter.recipes_from_snapshots(Path(args.snapshot_dir) / 'source_phase1.py',
                                             Path(args.snapshot_dir) / 'pp_phase2.py')
    data = adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, val,
                                     seed=args.seed, **recipes)
    from pointcept.datasets.defaults import DefaultDataset
    entry, query_scene = registration['entries'][0], val[0]
    report['support_entry'], report['query_scene'] = entry, query_scene
    support_dir = (Path(args.target_root) / entry['relative_path']).resolve()
    query_dir = (Path(args.target_root) / 'val' / query_scene).resolve()
    allowed = {str(directory / (name + '.npy')) for directory in (support_dir, query_dir)
               for name in ('coord', 'color', 'normal')}
    support_label = str(support_dir / 'segment.npy')
    opened, permit_support = [], [False]
    original_load = np.load
    def guarded_load(path, *pos, **kw):
        resolved = str(Path(path).resolve())
        permitted = resolved in allowed or (permit_support[0] and resolved == support_label)
        opened.append(dict(path=resolved, permitted=permitted))
        if not permitted:
            raise AssertionError('Unauthorized array read: ' + resolved)
        return original_load(path, *pos, **kw)
    report['opened_arrays'] = opened
    with patch('numpy.load', side_effect=guarded_load):
        print('[verify] real support official preparation', flush=True)
        official_support, support_trace = official_dataset(entry['relative_path'], args.target_root,
            target_config.data.regis1, test_mode=False, DefaultDataset=DefaultDataset)
        with numpy_seed(args.seed):
            support_reference = official_support.prepare_train_data(0)
        check(report, 'official_support_placeholder_only', bool(np.all(as_numpy(support_reference['segment']) == -1)))
        permit_support[0] = True
        try:
            support = data.prepare_support(entry, seed=args.seed)
        finally:
            permit_support[0] = False
        support_comparison = compare_fragment(support, support_reference, include_index=False)
        support_comparison['index'] = compare_arrays(support['index'], support_trace.indices)
        support_comparison['passed'] &= support_comparison['index']['passed']
        report['support_preparation'] = support_comparison
        check(report, 'real_support_preparation', support_comparison['passed'])
        del support_reference, official_support
        print('[verify] real original query official preparation', flush=True)
        official_query, query_trace = official_dataset('val/' + query_scene, args.target_root,
            target_config.data.test, test_mode=True, DefaultDataset=DefaultDataset)
        with numpy_seed(args.seed):
            query_reference = official_query.prepare_test_data(0)
        check(report, 'official_query_placeholder_only', bool(np.all(query_reference['segment'] == -1)
                                                             and np.all(query_reference['origin_segment'] == -1)))
        query = data.prepare_query(query_scene, seed=args.seed)
        comparisons = dict(inverse=compare_arrays(query['inverse'], query_reference['inverse']),
                           representative_ids=compare_arrays(query['point_id'], query_trace.indices))
        report['query_preparation'] = dict(mapping=comparisons, fragment_count=len(query['fragment_list']), fragments=[])
        check(report, 'query_mapping', all(v['passed'] for v in comparisons.values()))
        check(report, 'query_fragment_count', len(query['fragment_list']) == len(query_reference['fragment_list']) > 0)
        for index, (left, right) in enumerate(zip(query['fragment_list'], query_reference['fragment_list'])):
            comparison = compare_fragment(left, right)
            comparison['fragment'] = index
            report['query_preparation']['fragments'].append(comparison)
            check(report, 'real_query_fragment:%d' % index, comparison['passed'])
        check(report, 'no_query_gt_read', all(item['permitted'] and item['path'] != str(query_dir / 'segment.npy') for item in opened))
        report['query_gt_loaded'] = False
        report['real_official_preparation_verified'] = True
        del official_query
        print('[verify] source strict load; bounded real fragment forwards', flush=True)
        source = live.FrozenSource(args.source_config, args.weight, args.seed, 'cuda:0')
        report['source'] = source.metadata
        torch.cuda.reset_peak_memory_stats(0)
        report['live_fragments'] = {}
        support_parts, positive_features, positive_logits, positive_labels = [], [], [], []
        support_size = len(support['model_input']['coord'])
        head = source.make_head(args.seed).eval()
        # Fixed consecutive slices cover the full support preparation irrespective
        # of labels. This diagnostic partition is never used for formal accuracy.
        for start in range(0, support_size, args.max_forward_points):
            end = min(start + args.max_forward_points, support_size)
            inputs = {k: v[start:end].copy() for k, v in support['model_input'].items() if k != 'offset'}
            inputs['offset'] = np.asarray([end-start], dtype=np.int64)
            result = source.infer_fragment(inputs)
            with torch.no_grad():
                predicted = torch.cat([head.source_logits(chunk) for chunk in result['features'].split(4096)], dim=0)
            comparison = compare_arrays(predicted, result['base_logits'], atol=1e-5, rtol=1e-5)
            support_parts.append(dict(start=start, stop=end, source_logits=comparison))
            check(report, 'real_model_source_logits:support:%d' % start, comparison['passed'])
            targets = support['support_target'][start:end]
            rows = np.flatnonzero(targets >= 12)[:2048]
            if len(rows):
                selected = torch.as_tensor(rows, device=source.device)
                positive_features.append(result['features'][selected].cpu())
                positive_logits.append(result['base_logits'][selected].cpu())
                positive_labels.append(targets[rows])
            print('[verify] fixed support diagnostic slice %d/%d' % (end, support_size), flush=True)
            del result, predicted
        report['live_fragments']['support'] = dict(parts=support_parts, points=support_size,
            geometry_partition='all consecutive bounded slices, fixed before reading labels; diagnostic only')
        check(report, 'support_positive_coverage', bool(positive_features))
        step = head_step_diagnostic(source, torch.cat(positive_features).to(source.device),
            torch.cat(positive_logits).to(source.device), np.concatenate(positive_labels), spec, args.seed)
        report['head_one_step'] = step
        check(report, 'head_one_step', step['passed'] and step['source_consistency']['passed'])
        inputs, size = limited_fragment(query['fragment_list'][0], args.max_forward_points)
        result = source.infer_fragment(inputs)
        with torch.no_grad():
            predicted = torch.cat([head.source_logits(chunk) for chunk in result['features'].split(4096)], dim=0)
            logits30 = torch.cat([head(chunk).cpu() for chunk in result['features'].split(4096)], dim=0)
        comparison = compare_arrays(predicted, result['base_logits'], atol=1e-5, rtol=1e-5)
        report['live_fragments']['query'] = dict(size=size, source_logits=comparison,
            features_sha256=array_hash(result['features']), logits_sha256=array_hash(result['base_logits']))
        check(report, 'real_model_source_logits:query', comparison['passed'])
        report['aggregation'] = aggregation_diagnostic(logits30, query_reference['fragment_list'][0],
                                                       query_reference, query)
        check(report, 'aggregation_finite', report['aggregation']['finite'])
            del predicted, head, result, inputs
        torch.cuda.synchronize(0)
        report['gpu_memory'] = dict(cap_fraction=live.DEFAULT_MEMORY_FRACTION,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
            current_allocated_bytes=torch.cuda.memory_allocated(0), current_reserved_bytes=torch.cuda.memory_reserved(0))
        report['state_after'] = dict(source_sha256=source.state_hash(), backbone_sha256=source.backbone_hash())
        check(report, 'source_parameters_and_buffers_unchanged', report['state_after']['source_sha256'] == source.initial_state_sha256)
        check(report, 'backbone_parameters_and_buffers_unchanged', report['state_after']['backbone_sha256'] == source.initial_backbone_sha256)
        check(report, 'source_still_frozen_eval', source.assert_frozen())
    check(report, 'execution_spec_unchanged_during_gate', live.file_sha256(args.execution_spec) == report['bindings']['execution_spec_sha256'])
    check(report, 'authored_code_unchanged_during_gate', all(live.file_sha256(HERE / name) == value
          for name, value in report['bindings']['source_sha256'].items()))
    report['bindings']['loaded_pointcept_modules_sha256'] = {
        str(Path(module.__file__).resolve()): live.file_sha256(module.__file__)
        for name, module in list(sys.modules.items()) if name.startswith('pointcept')
        and getattr(module, '__file__', None) and str(module.__file__).endswith('.py')}
    report['gate_pass'] = bool(report['checks']) and all(report['checks'].values())
    report['formal_eval_implementation'] = 'torch.float32 softmax -> indexed probability sum in fragment order -> argmax -> raw inverse'
    report['adapter_formal_eval_lock_changed'] = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'target-root', 'protocol', 'registration', 'source-config', 'weight', 'snapshot-dir', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--execution-spec', default=str(HERE / 'execution_spec.json'))
    parser.add_argument('--target-config')
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--max-forward-points', type=int, default=102400)
    args = parser.parse_args()
    args.target_config = args.target_config or str(Path(args.root) / 'configs/scannetpp/phase2_entropy_256_k5_5.py')
    output = Path(args.out).resolve()
    if output.exists():
        raise FileExistsError('Refuse to overwrite live verification evidence')
    report = dict(version=1, gate_pass=False, real_official_preparation_verified=False,
        started_unix=time.time(), query_gt_loaded=False, arguments=vars(args),
        scope='one registered real support chunk and first original query scene; bounded model integration gate',
        limitations=['One scene/seed does not prove equivalence on every scene.',
                     'Fixed bounded support slices and one query fragment; no model efficacy or accuracy evaluation.',
                     'Float32/float64 aggregation diagnostic reuses one real forward on covered indices only.',
                     'Formal runner must validate these exact file hashes and use official float32 accumulation.',
                     'The target_adapter formal_eval lock is unchanged.'])
    try:
        run(args, report)
    except Exception as exc:
        report.update(error=str(exc), traceback=traceback.format_exc())
        print(report['traceback'], file=sys.stderr, flush=True)
    finally:
        report['finished_unix'] = time.time()
        report['report_sha256'] = digest_json(report)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps(dict(gate_pass=report['gate_pass'], out=str(output),
                              error=report.get('error')), ensure_ascii=False), flush=True)
    return 0 if report['gate_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
