"""Synthetic CPU tests only; never open actual dataset arrays or model weights."""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import target_adapter as adapter
from protocol import evaluation_confusion, metrics

ROOT = Path(__file__).parent
SNAPSHOT = ROOT / 'evidence/source_snapshot_20261106'
TRANSFORM_SHA256 = '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7'


def load_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def small_geometry():
    # Nonuniform voxel occupancy, negative coordinates, repeated points within
    # the 1cm voxel, and enough different 2cm cells for overlapping sphere crops.
    coord = np.array([
        [-.011, -.004, .003], [-.010, -.003, .004], [-.006, -.003, .004],
        [.008, .011, .001], [.012, .012, .003], [.013, .014, .002],
        [.026, .024, .007], [.029, .025, .008], [.041, .039, .011],
        [.054, .051, .015], [.069, .067, .018], [.083, .081, .022],
        [.095, .097, .029], [.113, .111, .034], [.126, .123, .038],
        [.149, .151, .041], [.172, .169, .044], [.196, .194, .049],
    ], dtype=np.float32)
    n = len(coord)
    color = (np.arange(n * 3).reshape(n, 3) * 13 % 256).astype(np.float32)
    normal = np.tile(np.array([0., 0., 1.], dtype=np.float32), (n, 1))
    return dict(coord=coord, color=color, normal=normal, point_id=np.arange(n, dtype=np.int64))


def reference_transform_classes():
    """Only execute reviewed, hash-pinned class ASTs; no snapshot import.

    These definitions use np, plus random for the fixed-angle rotation. Module
    imports, registry decorators and every other downloaded definition are
    excluded. Run this authored test file with python -I from outside snapshots.
    """
    path = SNAPSHOT / 'transform.py'
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != TRANSFORM_SHA256:
        raise AssertionError('Transform snapshot changed; review before executing the selected AST')
    wanted = {'GridSample', 'SphereCrop', 'CenterShift', 'NormalizeColor', 'RandomRotateTargetAngle'}
    tree = ast.parse(content.decode('utf-8'))
    definitions = [deepcopy(n) for n in tree.body if isinstance(n, ast.ClassDef) and n.name in wanted]
    if {n.name for n in definitions} != wanted:
        raise AssertionError('Missing audited reference transform')
    for node in definitions:
        node.decorator_list = []
    selected = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    namespace = {'np': np, 'random': random}
    exec(compile(selected, '<reviewed-synthetic-transform-reference>', 'exec'), namespace)
    return {name: namespace[name] for name in wanted}


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = load_json('evidence/protocol_7plus18_candidate.json')
        cls.registration = load_json('evidence/target_k5_trial1_manifest.json')
        cls.train_scenes = (ROOT / 'evidence/remote_registration_20261106/nvs_sem_train.txt').read_text().splitlines()
        cls.val_scenes = (ROOT / 'evidence/remote_registration_20261106/nvs_sem_val.txt').read_text().splitlines()
        cls.recipes = adapter.recipes_from_snapshots(SNAPSHOT / 'source_phase1.py', SNAPSHOT / 'pp_phase2.py')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cross_domain_synthetic_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.entry = deepcopy(self.registration['entries'][0])
        self.query_scene = self.val_scenes[0]
        self.geometry = small_geometry()
        n = len(self.geometry['coord'])
        self.support_labels = np.resize(np.array([17, 0, 13, 3, -1, 17], dtype=np.int64), n)
        self.query_labels = np.resize(np.array([3, 17, 0], dtype=np.int64), n)
        for relative, labels in [(self.entry['relative_path'], self.support_labels),
                                  ('val/' + self.query_scene, self.query_labels)]:
            path = self.root / relative
            path.mkdir(parents=True)
            for key in ('coord', 'color', 'normal'):
                np.save(path / (key + '.npy'), self.geometry[key])
            # Second ScanNet++ label is deliberately never an extra supervision source.
            np.save(path / 'segment.npy', np.column_stack((labels, np.full(n, 76))))
        self.test_recipe = deepcopy(self.recipes['test_recipe'])
        self.test_recipe['crop']['point_max'] = 4
        self.support_recipe = deepcopy(self.recipes['support_recipe'])
        # A geometry-only training crop; attach support masks only afterwards.
        self.support_recipe['transform'].insert(2, dict(type='SphereCrop', point_max=5, mode='random'))
        self.data = adapter.TargetSceneAdapter(self.root, self.protocol, self.registration,
            self.train_scenes, self.val_scenes, self.test_recipe, self.support_recipe, seed=31)

    def assert_same_inputs(self, left, right):
        self.assertEqual(set(left['model_input']), adapter.MODEL_INPUT_KEYS)
        self.assertEqual(set(right['model_input']), adapter.MODEL_INPUT_KEYS)
        for key in adapter.MODEL_INPUT_KEYS:
            np.testing.assert_array_equal(left['model_input'][key], right['model_input'][key])
        np.testing.assert_array_equal(left['index'], right['index'])
        np.testing.assert_array_equal(left['point_id'], right['point_id'])

    @staticmethod
    def deterministic_predict(model_input):
        if set(model_input) != adapter.MODEL_INPUT_KEYS:
            raise AssertionError('Runner received a label or extra field')
        feat = model_input['feat']
        # CPU-only stand-in; this is not a Pointcept model accuracy test.
        return feat[:, :1] * np.linspace(-2., 2., 30)[None, :] + model_input['coord'][:, 2:3]

    def test_snapshot_recipe_is_literal_and_source_features_are_validated(self):
        self.assertEqual(self.recipes['test_recipe']['source_in_channels'], 6)
        self.assertEqual(self.recipes['test_recipe']['feature_keys'], ('color', 'normal'))
        pre_grid = [s for s in self.recipes['test_recipe']['transform'] if s['type'] == 'GridSample'][0]
        self.assertEqual(pre_grid['grid_size'], .01)
        self.assertTrue(pre_grid['return_inverse'])
        self.assertEqual(self.test_recipe['voxelize']['grid_size'], .02)
        with self.assertRaises(adapter.ProtocolError):
            adapter.validate_source_feature_config({'backbone': {'in_channels': 9}})
        with self.assertRaises(adapter.ProtocolError):
            adapter.validate_source_feature_config({'backbone': {'in_channels': 6}}, ('coord', 'color'))
        with self.assertRaises(adapter.ProtocolError):
            adapter._literal(ast.parse('__import__("os").getcwd()', mode='eval').body)

    def test_query_never_reads_gt_or_instance_and_gt_changes_do_not_change_predictions(self):
        original = np.load
        opened = []
        def geometry_only(path, *args, **kwargs):
            opened.append(Path(path).name)
            if Path(path).name not in ('coord.npy', 'color.npy', 'normal.npy'):
                raise AssertionError('Query opened non-geometry data')
            return original(path, *args, **kwargs)
        with patch('numpy.load', side_effect=geometry_only):
            first = self.data.prepare_query(self.query_scene)
        before = adapter.aggregate_query(first, self.protocol, self.deterministic_predict)
        # Any query GT change, including invalid content, is invisible to preparation.
        (self.root / 'val' / self.query_scene / 'segment.npy').write_bytes(b'not even a valid array')
        (self.root / 'val' / self.query_scene / 'instance.npy').write_bytes(b'forbidden instance GT')
        with patch('numpy.load', side_effect=geometry_only):
            second = self.data.prepare_query('val/' + self.query_scene)
        self.assertEqual(opened, ['coord.npy', 'color.npy', 'normal.npy'] * 2)
        self.assertEqual(len(first['fragment_list']), len(second['fragment_list']))
        for a, b in zip(first['fragment_list'], second['fragment_list']):
            self.assert_same_inputs(a, b)
            self.assertNotIn('segment', a)
            self.assertNotIn('support_target', a)
        after = adapter.aggregate_query(second, self.protocol, self.deterministic_predict)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        self.assertEqual(before['full30prob'].shape, (len(self.geometry['coord']), 30))
        self.assertTrue(np.all(before['count'] > 0))

    def test_support_gt_cannot_choose_crop_and_only_registered_class_is_supervised(self):
        first = self.data.prepare_support(self.entry)
        # Change positives, base labels, other novel labels, and second label column.
        changed = np.resize(np.array([0, 13, 17, -1, 17, 76], dtype=np.int64), len(self.support_labels))
        np.save(self.root / self.entry['relative_path'] / 'segment.npy', np.column_stack((changed, changed)))
        second = self.data.prepare_support(self.entry)
        self.assert_same_inputs(first, second)
        np.testing.assert_array_equal(first['support_target'],
            np.where(self.support_labels[first['point_id']] == 17, 12, -1))
        np.testing.assert_array_equal(second['support_target'],
            np.where(changed[second['point_id']] == 17, 12, -1))
        self.assertTrue(set(second['support_target']).issubset({-1, 12}))
        self.assertNotIn('authorization', second['model_input'])
        self.assertNotIn('segment', second['model_input'])
        self.assertNotIn('mask', second['model_input'])
        # Predictions must also be identical under support GT changes.
        np.testing.assert_array_equal(self.deterministic_predict(first['model_input']),
                                      self.deterministic_predict(second['model_input']))

    def test_nonregistered_labels_and_base_gt_changes_leave_support_mask_unchanged(self):
        first = self.data.prepare_support(self.entry)
        changed = self.support_labels.copy()
        changed[changed != 17] = 76
        np.save(self.root / self.entry['relative_path'] / 'segment.npy', np.column_stack((changed, changed)))
        second = self.data.prepare_support(self.entry)
        self.assert_same_inputs(first, second)
        np.testing.assert_array_equal(first['support_target'], second['support_target'])

    def test_crop_without_positive_is_returned_without_label_driven_resampling(self):
        first = self.data.prepare_support(self.entry)
        unselected = np.setdiff1d(np.arange(len(self.support_labels)), first['point_id'])
        self.assertGreater(len(unselected), 0)
        labels = np.zeros(len(self.support_labels), dtype=np.int64)
        labels[unselected[0]] = 17
        np.save(self.root / self.entry['relative_path'] / 'segment.npy', labels)
        second = self.data.prepare_support(self.entry)
        self.assert_same_inputs(first, second)
        self.assertFalse(second['has_supervision'])
        self.assertTrue(np.all(second['support_target'] == -1))

    def test_rgb_normal_feature_order_normalization_and_raw_ids(self):
        support = self.data.prepare_support(self.entry)
        ids = support['point_id']
        np.testing.assert_array_equal(support['model_input']['feat'][:, :3], self.geometry['color'][ids] / 127.5 - 1)
        np.testing.assert_array_equal(support['model_input']['feat'][:, 3:], self.geometry['normal'][ids])
        self.assertEqual(support['model_input']['feat'].shape[1], 6)
        self.assertEqual(support['model_input']['feat'].dtype, np.float32)
        self.assertEqual(support['model_input']['grid_coord'].dtype, np.int64)
        np.testing.assert_array_equal(support['model_input']['offset'], [len(ids)])

    def test_original_val_scenes_only_and_formal_evaluation_is_gated(self):
        self.assertEqual(len(self.val_scenes), 50)
        with patch('numpy.load', side_effect=AssertionError('must fail before reading arrays')):
            for bad in ('val_grid1mm_chunk6x6_stride3x3/' + self.query_scene + '_0',
                        'val/' + self.query_scene + '_0', self.entry['relative_path']):
                with self.subTest(path=bad), self.assertRaises(adapter.ProtocolError):
                    self.data.prepare_query(bad)
            with self.assertRaises(adapter.ProtocolError):
                self.data.prepare_query(self.query_scene, formal_eval=True)
        metadata = self.data.prepare_query(self.query_scene)['metadata']
        self.assertFalse(metadata['formal_eval_ready'])
        self.assertFalse(metadata['real_official_preparation_verified'])
        self.assertTrue(metadata['not_verified_official_equivalence'])

    def test_wrong_entry_is_rejected_before_support_io(self):
        with patch('numpy.load', side_effect=AssertionError('unauthorized data access')):
            for change in ({'raw_class_id': 0}, {'internal_class_id': 0}, {'parent_scene': self.query_scene}):
                with self.subTest(change=change), self.assertRaises(adapter.ProtocolError):
                    self.data.prepare_support(dict(self.entry, **change))

    def test_manifest_parents_remain_groups_and_no_fake_one_shot_loo_is_created(self):
        # This adapter preserves existing registration; it does not invent a dev split.
        entries = self.data.boundary.entries.values()
        self.assertEqual(len(entries), 90)
        self.assertEqual(len({e['parent_scene'] for e in entries}), 78)
        repeats = {}
        for raw in (45, 61, 37):
            parents = [e['parent_scene'] for e in entries if e['raw_class_id'] == raw]
            repeats[str(raw)] = len(parents) - len(set(parents))
        self.assertEqual(repeats, self.registration['within_class_parent_repeats'])
        one = load_json('evidence/target_k1_trial1_manifest.json')
        for raw in self.protocol['target_novel_raw_to_internal']:
            registered = [e for e in one['entries'] if e['raw_class_id'] == int(raw)]
            self.assertEqual(len(registered), 1)
            self.assertEqual(len({e['parent_scene'] for e in registered}), 1)
        self.assertFalse(hasattr(self.data, 'leave_one_out'))

    def test_unreviewed_transforms_and_label_fields_fail_closed(self):
        for spec in (dict(type='RandomDropout'), dict(type='Copy', keys_dict={'segment': 'origin_segment'}),
                     dict(type='GridSample', grid_size=.02, hash_type='fnv', mode='train', keys=('coord', 'segment'))):
            bad = deepcopy(self.test_recipe)
            bad['transform'].append(spec)
            with self.subTest(spec=spec), self.assertRaises(adapter.ProtocolError):
                adapter.build_query_geometry(self.geometry, bad)
        with self.assertRaises(adapter.ProtocolError):
            adapter.build_query_geometry(dict(self.geometry, segment=np.zeros(18)), self.test_recipe)
        bad = deepcopy(self.test_recipe)
        bad['crop']['mode'] = 'random'
        with self.assertRaises(adapter.ProtocolError):
            adapter.build_query_geometry(self.geometry, bad)

    def test_numpy_preparation_does_not_import_torch_pointcept_or_spconv(self):
        import builtins
        original = builtins.__import__
        def cpu_only(name, *args, **kwargs):
            if name.split('.')[0] in {'torch', 'pointcept', 'spconv'}:
                raise AssertionError('Unexpected heavyweight dependency')
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=cpu_only):
            query = self.data.prepare_query(self.query_scene)
            adapter.aggregate_query(query, self.protocol, self.deterministic_predict)
            self.data.prepare_support(self.entry)

    def test_pipeline_does_not_change_global_rng_state(self):
        before = np.random.get_state()
        self.data.prepare_query(self.query_scene)
        self.data.prepare_support(self.entry)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])


class AccumulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = load_json('evidence/protocol_7plus18_candidate.json')

    @staticmethod
    def probs(winners):
        result = np.zeros((len(winners), 30))
        result[np.arange(len(winners)), winners] = 1
        return result

    def test_stride_residual_fragments_restore_raw_with_optional_inverse(self):
        # Prepared representatives [raw 2, raw 0, raw 4]; residual raw points
        # map to representative rows. Noncontiguous fragment indices are legal.
        acc = adapter.ProbabilityAccumulator(3, self.protocol, point_id=[2, 0, 4], inverse=[1, 1, 0, 0, 2, 2])
        acc.add_probabilities([2, 0], self.probs([29, 0]))
        acc.add_probabilities([1], self.probs([5]))
        acc.add_probabilities([0, 1], self.probs([0, 5]))
        result = acc.finalize()
        np.testing.assert_array_equal(result['pred_internal'], [5, 5, 0, 0, 29, 29])
        np.testing.assert_array_equal(result['count'], [2, 2, 2, 2, 1, 1])
        np.testing.assert_array_equal(result['point_id'], np.arange(6))
        self.assertEqual(result['full30prob'].shape, (6, 30))
        np.testing.assert_allclose(result['full30prob'].sum(axis=1), result['count'])
        # Without inverse a permutation must still return raw order.
        acc = adapter.ProbabilityAccumulator(3, self.protocol, point_id=[2, 0, 1])
        acc.add_probabilities([0, 1, 2], self.probs([29, 5, 12]))
        np.testing.assert_array_equal(acc.finalize()['pred_internal'], [5, 12, 29])

    def test_all_30_columns_are_summed_before_argmax_and_source_private_is_wrong(self):
        acc = adapter.ProbabilityAccumulator(3, self.protocol)
        logits = np.full((3, 30), -50.)
        logits[np.arange(3), [0, 5, 12]] = 50.
        acc.add_logits([0, 1, 2], logits)
        result = acc.finalize()
        cm = evaluation_confusion(result['pred_internal'].tolist(), [3, 3, 17], self.protocol)
        self.assertEqual(np.asarray(cm).shape, (25, 26))
        self.assertEqual(cm[0][-1], 1)
        self.assertAlmostEqual(metrics(cm, 7)['iou'][0], .5)
        self.assertEqual(metrics(cm, 7)['source_private_predictions_on_valid_gt'], 1)
        self.assertGreater(result['full30prob'][0, 0], .999)

    def test_sumsoftmax_not_softmax_of_sum_and_no_early_argmax(self):
        acc = adapter.ProbabilityAccumulator(1, self.protocol)
        first, second = np.full((1, 30), -50.), np.full((1, 30), -50.)
        first[0, :2], second[0, :2] = [3, 0], [0, 1]
        acc.add_logits([0], first)
        acc.add_logits([0], second)
        probability = acc.finalize()['full30prob'][0]
        self.assertAlmostEqual(probability[0], 1 / (1 + np.exp(-3)) + 1 / (1 + np.exp(1)))
        self.assertEqual(int(np.argmax(probability)), 0)
        self.assertAlmostEqual(probability.sum(), 2.)

    def test_duplicate_index_is_rejected_without_partial_accumulation(self):
        acc = adapter.ProbabilityAccumulator(2, self.protocol)
        with self.assertRaises(adapter.ProtocolError):
            acc.add_logits([0, 0], np.zeros((2, 30)))
        np.testing.assert_array_equal(acc.count, [0, 0])
        self.assertEqual(float(acc.full30prob.sum()), 0.)
        with self.assertRaises(adapter.ProtocolError):
            adapter.ProbabilityAccumulator(2, self.protocol, point_id=[0, 0])

    def test_missing_coverage_and_invalid_inverse_are_rejected(self):
        acc = adapter.ProbabilityAccumulator(3, self.protocol)
        acc.add_logits([0, 2], np.zeros((2, 30)))
        with self.assertRaisesRegex(adapter.ProtocolError, 'Missing prediction coverage'):
            acc.finalize()
        for ids, inv in [([0, 2], [0, 0, 0]), ([0, 2], [0, 2, 1]), ([0, 2], [0, -1, 1])]:
            with self.subTest(ids=ids, inverse=inv), self.assertRaises(adapter.ProtocolError):
                adapter.ProbabilityAccumulator(2, self.protocol, point_id=ids, inverse=inv)
        with self.assertRaises(adapter.ProtocolError):
            adapter.ProbabilityAccumulator(2, self.protocol, point_id=[0, 2])

    def test_invalid_logits_probabilities_or_indices_are_rejected(self):
        acc = adapter.ProbabilityAccumulator(2, self.protocol)
        for index, values in [([0], np.zeros((1, 25))), ([0], np.full((1, 30), np.nan)),
                              ([2], np.zeros((1, 30))), ([True], np.zeros((1, 30))),
                              ([0.], np.zeros((1, 30)))]:
            with self.subTest(index=index), self.assertRaises(adapter.ProtocolError):
                acc.add_logits(index, values)
        with self.assertRaises(adapter.ProtocolError):
            acc.add_probabilities([0], np.ones((1, 30)))


class SnapshotDifferentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = reference_transform_classes()
        cls.recipes = adapter.recipes_from_snapshots(SNAPSHOT / 'source_phase1.py', SNAPSHOT / 'pp_phase2.py')

    def reference_call(self, name, spec, data, seed=71):
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            return self.reference[name](**{k: v for k, v in spec.items() if k != 'type'})(deepcopy(data))
        finally:
            np.random.set_state(state)

    def test_train_grid_fnv_inverse_and_features_equal_snapshot(self):
        spec = dict(type='GridSample', grid_size=.01, hash_type='fnv', mode='train',
                    keys=adapter.GEOMETRY_KEYS, return_grid_coord=True, return_inverse=True)
        for seed in (0, 19, 71):
            with self.subTest(seed=seed):
                expected = self.reference_call('GridSample', spec, small_geometry(), seed)
                actual, inverse = adapter._grid_train(small_geometry(), spec, np.random.RandomState(seed))
                for key in (*adapter.GEOMETRY_KEYS, 'grid_coord'):
                    np.testing.assert_array_equal(actual[key], expected[key])
                np.testing.assert_array_equal(inverse, expected['inverse'])

    def test_test_grid_residual_indices_equal_snapshot_and_cover_every_point(self):
        spec = dict(type='GridSample', grid_size=.04, hash_type='fnv', mode='test',
                    keys=adapter.GEOMETRY_KEYS, return_grid_coord=True)
        expected = self.reference_call('GridSample', spec, small_geometry())
        actual = adapter._grid_test(small_geometry(), spec)
        self.assertEqual(len(actual), len(expected))
        self.assertGreater(len(actual), 1)
        for left, right in zip(actual, expected):
            for key in (*adapter.GEOMETRY_KEYS, 'grid_coord', 'index'):
                np.testing.assert_array_equal(left[key], right[key])
        np.testing.assert_array_equal(np.unique(np.concatenate([p['index'] for p in actual])),
                                      np.arange(len(small_geometry()['coord'])))

    def test_sphere_all_indices_coords_and_features_equal_snapshot(self):
        data = small_geometry()
        data['index'] = data['point_id'].copy()
        data['grid_coord'] = np.floor(data['coord'] / .02).astype(np.int64)
        spec = dict(type='SphereCrop', point_max=5, mode='all')
        for seed in (0, 19, 71):
            with self.subTest(seed=seed):
                expected = self.reference_call('SphereCrop', spec, data, seed)
                actual = adapter._sphere_crop(deepcopy(data), spec, np.random.RandomState(seed))
                self.assertEqual(len(actual), len(expected))
                for left, right in zip(actual, expected):
                    for key in ('coord', 'color', 'normal', 'grid_coord', 'index'):
                        np.testing.assert_array_equal(left[key], right[key])
                    np.testing.assert_array_equal(left['point_id'], data['point_id'][right['index']])
                self.assertTrue(np.all(np.bincount(np.concatenate([p['index'] for p in actual]),
                                                   minlength=len(data['coord'])) > 0))

    def test_complete_geometry_query_matches_snapshot_subset_on_synthetic_points(self):
        recipe = deepcopy(self.recipes['test_recipe'])
        recipe['crop']['point_max'] = 4
        state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(31)
            random.seed(31)
            prepared = small_geometry()
            for step in recipe['transform']:
                prepared = self.reference[step['type']](**{k: v for k, v in step.items() if k != 'type'})(prepared)
            inverse = prepared.pop('inverse')
            representative = prepared['point_id'].copy()
            reference_fragments = []
            for aug in recipe['aug_transform']:
                augmented = deepcopy(prepared)
                for step in aug:
                    augmented = self.reference[step['type']](**{k: v for k, v in step.items() if k != 'type'})(augmented)
                voxel = recipe['voxelize']
                for part in self.reference['GridSample'](**{k: v for k, v in voxel.items() if k != 'type'})(augmented):
                    crop = recipe['crop']
                    for fragment in self.reference['SphereCrop'](**{k: v for k, v in crop.items() if k != 'type'})(part):
                        for step in recipe['post_transform']:
                            fragment = self.reference[step['type']](**{k: v for k, v in step.items() if k != 'type'})(fragment)
                        reference_fragments.append(fragment)
        finally:
            np.random.set_state(state)
            random.setstate(py_state)
        actual = adapter.build_query_geometry(small_geometry(), recipe, seed=31)
        self.assertEqual(len(actual['fragment_list']), len(reference_fragments))
        np.testing.assert_array_equal(actual['inverse'], inverse)
        np.testing.assert_array_equal(actual['point_id'], representative)
        for left, right in zip(actual['fragment_list'], reference_fragments):
            np.testing.assert_array_equal(left['index'], right['index'])
            np.testing.assert_array_equal(left['point_id'], representative[right['index']])
            np.testing.assert_array_equal(left['model_input']['coord'], right['coord'].astype(np.float32))
            np.testing.assert_array_equal(left['model_input']['grid_coord'], right['grid_coord'])
            np.testing.assert_array_equal(left['model_input']['feat'],
                                          np.concatenate((right['color'], right['normal']), axis=1).astype(np.float32))

    def test_safe_support_grid_then_random_crop_keeps_raw_mask_ids(self):
        # Official SphereCrop(random) does not carry a custom point_id. A separate
        # harmless origin_coord array lets this reference identify the selected
        # rows; our path maps point IDs explicitly and never uses segment labels.
        geometry = small_geometry()
        grid = dict(type='GridSample', grid_size=.02, hash_type='fnv', mode='train',
                    keys=adapter.GEOMETRY_KEYS, return_grid_coord=True)
        prepared, _ = adapter._grid_train(geometry, grid, np.random.RandomState(2))
        crop = dict(type='SphereCrop', point_max=4, mode='random')
        reference_input = deepcopy(prepared)
        reference_input['origin_coord'] = np.repeat(prepared['point_id'][:, None], 3, axis=1)
        expected = self.reference_call('SphereCrop', crop, reference_input, seed=17)
        actual = adapter._sphere_crop(deepcopy(prepared), crop, np.random.RandomState(17))
        np.testing.assert_array_equal(actual['point_id'], expected['origin_coord'][:, 0])
        np.testing.assert_array_equal(actual['coord'], expected['coord'])

    def test_degenerate_sphere_fails_instead_of_official_zero_division(self):
        geometry = small_geometry()
        geometry['coord'][:] = 0
        geometry['index'] = geometry['point_id'].copy()
        with self.assertRaisesRegex(adapter.ProtocolError, 'Degenerate'):
            adapter._sphere_crop(geometry, dict(point_max=3, mode='all'), np.random.RandomState(0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
