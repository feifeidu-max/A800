"""CPU tests with a fake REGISTrain parent and in-memory original-cache fixtures."""

import copy
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = ['base_%d' % i for i in range(12)]
ALL_NAMES = BASE + ['novel_%d' % i for i in range(45)]
CANONICAL = ALL_NAMES[::2] + ALL_NAMES[1::2]
BF_NAMES = BASE + [name for name in CANONICAL if name not in BASE]
BF_TO_CANONICAL = np.array([CANONICAL.index(name) for name in BF_NAMES])


class FakeParent:
    def __init__(self, samples, transform, seed=20, **kwargs):
        self.samples, self.transform, self.parent_seed = samples, transform, seed
        self.base_class_names = BASE[:]
        self.novel_class_names = BF_NAMES[12:]

    def get_data(self, idx):
        return {k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in self.samples[idx % len(self.samples)].items()}


class FakeRegistry:
    def register_module(self):
        def register(cls):
            self.registered = cls
            return cls
        return register


registry = FakeRegistry()
modules = {name: types.ModuleType(name) for name in (
    'pointcept', 'pointcept.datasets', 'pointcept.datasets.builder',
    'pointcept.datasets.scannet', 'dual_teacher_v4', 'dual_teacher_v4.gfs_class_space_v4')}
modules['pointcept.datasets.builder'].DATASETS = registry
modules['pointcept.datasets.scannet'].ScanNet200Dataset_REGISTrain = FakeParent
modules['dual_teacher_v4.gfs_class_space_v4'].GFS57_INTERLEAVED = CANONICAL
modules['dual_teacher_v4.gfs_class_space_v4'].BASE_NAMES = BASE
modules['dual_teacher_v4'].gfs_class_space_v4 = modules['dual_teacher_v4.gfs_class_space_v4']
MODULE_PATH = Path(__file__).resolve().with_name('matched_teacher_dataset.py')
spec = importlib.util.spec_from_file_location('matched_teacher_dataset_fixture', str(MODULE_PATH))
dataset_module = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, modules):
    spec.loader.exec_module(dataset_module)


class Reindex:
    def __init__(self, indices=None, tensors=False):
        self.indices, self.tensors, self.seen = indices, tensors, None

    def __call__(self, data):
        self.seen = {key: data[key].copy() for key in ('segment', 'mask', 'anchor_teacher', 'anchor_conf', 'anchor_mask')}
        index = np.arange(len(data['segment'])) if self.indices is None else np.asarray(self.indices)
        result = {key: value[index] if isinstance(value, np.ndarray) and len(value) == len(data['segment']) else value
                  for key, value in data.items()}
        if self.tensors:
            import torch
            result = {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                      for key, value in result.items()}
        return result


def payload(fields):
    stream = io.BytesIO()
    np.savez(stream, **fields)
    return stream.getvalue()


def fixtures(scene='scene0000_00'):
    semantic = np.array([12, 12, 13, 12, 13, 12, -1, 12], dtype=np.int16)
    instance_bf = np.array([12, 13, 13, 12, 12, 12, 12, 12], dtype=np.int16)
    index = np.array([7, 1, 6, 0, 4, 3, 2, 5])
    region = dict(point_index=index, orig_ai=semantic[index], n_points=np.array(8))
    instance = dict(top1=BF_TO_CANONICAL[instance_bf], conf=np.linspace(0.05, 0.95, 8),
                    valid=np.ones(8, dtype=bool), instance_fc=np.array([0, 0, 1, 2, 1, 3, 4, 5]))
    raw = dict(name=scene, coord=np.zeros((11, 3), dtype=np.float32),
               segment=np.array([0, -1, -1, -1, -1, -1, -1, -100, 17, -1, 20]),
               mask=np.array([1] * 8 + [0] * 3, dtype=np.int32))
    return raw, region, instance, semantic, instance_bf


class MemoryFiles:
    def __init__(self, entries):
        self.entries, self.calls = entries, []
        self.load = np.load

    def __call__(self, path, allow_pickle=False):
        self.calls.append(path)
        if path not in self.entries:
            raise FileNotFoundError(path)
        return self.load(io.BytesIO(self.entries[path]), allow_pickle=allow_pickle)


def make_files(region, instance, scenes=('scene0000_00',)):
    entries = {}
    for scene in scenes:
        entries[str(dataset_module.REGION_DIR / (scene + '.npz'))] = payload(region)
        entries[str(dataset_module.INSTANCE_DIR / (scene + '.npz'))] = payload(instance)
    return MemoryFiles(entries)


class MatchedDatasetTests(unittest.TestCase):
    def make_dataset(self, raw, transform, mode='consensus', **kwargs):
        return dataset_module.ScanNet200Dataset_MatchedTeacherControl(
            samples=raw if isinstance(raw, list) else [raw], transform=transform, mode=mode,
            seed=20, selection_seed=11, **kwargs)

    def test_registration_and_matched_modes_after_reindex(self):
        raw, region, instance, semantic, instance_bf = fixtures()
        order = np.array([9, 7, 0, 2, 4, 3, 1, 10])
        files = make_files(region, instance)
        outputs, reports = {}, {}
        with mock.patch.object(dataset_module.np, 'load', side_effect=files):
            for mode in dataset_module.FLAGS:
                transform = Reindex(order)
                dataset = self.make_dataset(raw, transform, mode)
                self.assertEqual(dataset.parent_seed, 20)
                outputs[mode] = result = dataset.prepare_train_data(0)
                reports[mode] = json.loads(result['_matched_teacher_report'])
                np.testing.assert_array_equal(transform.seen['anchor_teacher'], list(range(8)) + [-1] * 3)
                np.testing.assert_array_equal(transform.seen['segment'], raw['segment'])
                self.assertFalse(np.any(transform.seen['anchor_conf']))
                self.assertFalse(np.any(transform.seen['anchor_mask']))
                self.assertTrue(np.all(result['anchor_conf'] == 0))
                selected = result['anchor_mask']
                self.assertEqual(selected.dtype, np.bool_)
                self.assertTrue(np.all(result['anchor_teacher'][~selected] == -1))
                self.assertTrue(np.all(result['anchor_teacher'][selected] == dataset_module.FLAGS[mode]))
                self.assertTrue(np.all(result['mask'][selected] == 1))
                self.assertTrue(np.all(raw['segment'][order][selected] < 0))
                np.testing.assert_array_equal(result['segment'][~selected], raw['segment'][order][~selected])
                self.assertEqual(reports[mode]['injected_points'], int(selected.sum()))
                self.assertEqual(reports[mode]['quota_scope'], 'post_transform_native_gate_common_teacher_pool')
        self.assertIs(registry.registered, dataset_module.ScanNet200Dataset_MatchedTeacherControl)
        self.assertEqual(dataset_module.ScanNet200Dataset_MatchedTeacherControl.__bases__, (FakeParent,))
        for label in (12, 13):
            counts = [int(np.sum(outputs[mode]['segment'][outputs[mode]['anchor_mask']] == label))
                      for mode in ('semantic', 'instance', 'consensus')]
            self.assertEqual(len(set(counts)), 1)
            self.assertGreater(counts[0], 0)
        self.assertEqual(int(outputs['no_offline_anchors']['anchor_mask'].sum()), 0)
        np.testing.assert_array_equal(outputs['no_offline_anchors']['segment'], raw['segment'][order])
        self.assertEqual(reports['semantic']['strata'], reports['instance']['strata'])
        self.assertEqual(reports['instance']['strata'], reports['consensus']['strata'])
        self.assertEqual(len({r['native_gate_pool_sha256'] for r in reports.values()}), 1)
        # Oracle uses original point indices, bf semantic labels and name-mapped instance labels.
        native_ids = np.where(order < 8, order, 0)
        predicted_sem = np.where(order < 8, semantic[native_ids], -1)
        predicted_inst = np.where(order < 8, instance_bf[native_ids], -1)
        valid = order < 8
        groups = np.where(valid, instance['instance_fc'][native_ids], -1)
        segment = raw['segment'][order]
        expected, _ = dataset_module.select_matched_teacher_anchors(
            predicted_sem, predicted_inst, valid, np.where(segment < 0, -1, segment), valid,
            np.full(len(order), raw['name']), np.where(valid, order, -1), groups,
            num_classes=57, num_base=12, seed=11)
        for mode in ('semantic', 'instance', 'consensus'):
            self.assertTrue(np.array_equal(outputs[mode]['anchor_mask'], expected[mode] >= 0))
            np.testing.assert_array_equal(outputs[mode]['segment'][expected[mode] >= 0], expected[mode][expected[mode] >= 0])

    def test_identity_no_extra_rng_and_confidence_not_used(self):
        raw, region, instance, _, _ = fixtures()
        np_state, py_state = np.random.get_state(), random.getstate()
        with mock.patch.object(dataset_module.np, 'load', side_effect=make_files(region, instance)):
            first = self.make_dataset(raw, Reindex(), 'semantic').prepare_train_data(0)
        modified = copy.deepcopy(instance)
        modified['conf'] = modified['conf'][::-1].copy()
        with mock.patch.object(dataset_module.np, 'load', side_effect=make_files(region, modified)):
            second = self.make_dataset(raw, Reindex(), 'semantic').prepare_train_data(0)
        reverse = np.arange(len(raw['segment']) - 1, -1, -1)
        with mock.patch.object(dataset_module.np, 'load', side_effect=make_files(region, instance)):
            reordered = self.make_dataset(raw, Reindex(reverse), 'semantic').prepare_train_data(0)
        np.testing.assert_array_equal(first['segment'], second['segment'])
        np.testing.assert_array_equal(first['anchor_mask'], second['anchor_mask'])
        np.testing.assert_array_equal(first['segment'][reverse], reordered['segment'])
        self.assertEqual(json.loads(first['_matched_teacher_report'])['native_gate_pool_sha256'],
                         json.loads(reordered['_matched_teacher_report'])['native_gate_pool_sha256'])
        current = np.random.get_state()
        self.assertEqual(np_state[0], current[0])
        np.testing.assert_array_equal(np_state[1], current[1])
        self.assertEqual(np_state[2:], current[2:])
        self.assertEqual(py_state, random.getstate())

    def test_small_lru_and_scene_point_count(self):
        raw, region, instance, _, _ = fixtures()
        second = dict(raw, name='scene0001_00')
        files = make_files(region, instance, (raw['name'], second['name']))
        dataset = self.make_dataset([raw, second], Reindex(), teacher_cache_size=1)
        with mock.patch.object(dataset_module.np, 'load', side_effect=files):
            first = dataset.prepare_train_data(0)
            again = dataset.prepare_train_data(0)
            self.assertEqual(len(files.calls), 2)
            dataset.prepare_train_data(1)
            dataset.prepare_train_data(0)
            self.assertEqual(len(files.calls), 6)
        np.testing.assert_array_equal(first['segment'], again['segment'])
        changed = dict(raw, mask=np.array([1] * 7 + [0] * 4, dtype=np.int32))
        dataset.samples = [changed]
        with self.assertRaisesRegex(ValueError, 'n_points'):
            dataset.prepare_train_data(0)

    def test_missing_and_invalid_cache_fields_fail_closed(self):
        raw, region, instance, _, _ = fixtures()
        for kind in ('region_missing', 'instance_missing', 'field_missing', 'duplicate', 'index',
                     'semantic_shape', 'instance_shape', 'label', 'valid_group', 'n_points'):
            r, i = copy.deepcopy(region), copy.deepcopy(instance)
            if kind == 'field_missing':
                del i['instance_fc']
            elif kind == 'duplicate':
                r['point_index'][1] = r['point_index'][0]
            elif kind == 'index':
                r['point_index'][0] = 8
            elif kind == 'semantic_shape':
                r['orig_ai'] = r['orig_ai'][:, None]
            elif kind == 'instance_shape':
                i['top1'] = i['top1'][:-1]
            elif kind == 'label':
                i['top1'][0] = 57
            elif kind == 'valid_group':
                i['instance_fc'][6] = -1  # Instance valid even where semantic abstains.
            elif kind == 'n_points':
                r['n_points'] = np.array(7)
            files = make_files(r, i)
            if kind in ('region_missing', 'instance_missing'):
                path = dataset_module.REGION_DIR if kind == 'region_missing' else dataset_module.INSTANCE_DIR
                del files.entries[str(path / (raw['name'] + '.npz'))]
            with self.subTest(kind=kind), mock.patch.object(dataset_module.np, 'load', side_effect=files):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.make_dataset(raw, Reindex()).prepare_train_data(0)

    def test_bad_parent_or_tracking_and_unsafe_transforms_fail(self):
        raw, region, instance, _, _ = fixtures()
        files = make_files(region, instance)
        for kind in ('missing_scene', 'nonprefix', 'shape', 'tracking'):
            sample = copy.deepcopy(raw)
            transform = Reindex()
            if kind == 'missing_scene':
                sample['name'] = ''
            elif kind == 'nonprefix':
                sample['mask'][0], sample['mask'][8] = 0, 1
            elif kind == 'shape':
                sample['mask'] = sample['mask'][:-1]
            else:
                def transform(data):
                    data['anchor_teacher'][0] = -1
                    return data
            with self.subTest(kind=kind), mock.patch.object(dataset_module.np, 'load', side_effect=files):
                with self.assertRaises(ValueError):
                    self.make_dataset(sample, transform).prepare_train_data(0)
        for name in ('ShufflePoint', 'CropBoundary'):
            unsafe = types.SimpleNamespace(transforms=[type(name, (), {})()])
            with self.subTest(transform=name), self.assertRaisesRegex(ValueError, 'does not track'):
                self.make_dataset(raw, unsafe)
        collect = type('Collect', (), {'keys': ('segment',), 'kwargs': {}})()
        with self.assertRaisesRegex(ValueError, 'Collect'):
            self.make_dataset(raw, types.SimpleNamespace(transforms=[collect]))
        collect.keys = ('segment', 'mask', 'anchor_conf', 'anchor_teacher', 'anchor_mask')
        collect.kwargs = {'feat_keys': ('anchor_teacher',)}
        with self.assertRaisesRegex(ValueError, 'model features'):
            self.make_dataset(raw, types.SimpleNamespace(transforms=[collect]))

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'CPU PyTorch is not installed')
    def test_transform_cpu_tensors_keep_types_and_no_point_ids(self):
        import torch
        raw, region, instance, _, _ = fixtures()
        with mock.patch.object(dataset_module.np, 'load', side_effect=make_files(region, instance)):
            result = self.make_dataset(raw, Reindex([9, 7, 0, 2, 4, 3, 1], tensors=True)).prepare_train_data(0)
        self.assertIsInstance(result['segment'], torch.Tensor)
        self.assertEqual(result['segment'].device.type, 'cpu')
        self.assertEqual(result['anchor_teacher'].dtype, torch.int64)
        self.assertEqual(result['anchor_mask'].dtype, torch.bool)
        self.assertEqual(result['anchor_conf'].dtype, torch.float32)
        self.assertTrue(set(result['anchor_teacher'].tolist()) <= {-1, 2})


if __name__ == '__main__':
    unittest.main()
