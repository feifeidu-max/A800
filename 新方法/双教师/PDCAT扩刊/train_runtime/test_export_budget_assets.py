#!/usr/bin/env python3
"""CPU-only isolation and contract tests for export_budget_assets.py."""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('export_budget_assets', HERE / 'export_budget_assets.py')
export = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(export)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='export_budget_test_', dir=str(HERE))
        self.root = Path(self.tmp.name)
        self.space = export.ClassSpace(
            ['base-a', 'base-b', 'novel-a', 'novel-b', 'other'],
            ['base-b', 'base-a'],
            ['novel-b', 'base-a', 'novel-a', 'base-b'],
            5, 2, 2,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def make_sample(self, name='s1', labels=None):
        dataset = self.root / 'data'
        sample = dataset / 'train' / name
        sample.mkdir(parents=True)
        if labels is None:
            labels = np.array([0, 2, 3, -1, 1, 4], dtype=np.int64)
        coords = np.arange(len(labels) * 3, dtype=np.float32).reshape(-1, 3)
        np.save(str(sample / 'coord.npy'), coords, allow_pickle=False)
        np.save(str(sample / 'color.npy'), np.zeros((len(labels), 3), dtype=np.uint8), allow_pickle=False)
        np.save(str(sample / 'normal.npy'), np.ones((len(labels), 3), dtype=np.float32), allow_pickle=False)
        np.save(str(sample / 'segment200.npy'), labels, allow_pickle=False)
        return dataset, sample, coords

    def make_support(self, data='2\ttrain/s1\n3\ttrain/s2\n'):
        dataset = self.root / 'data'
        (dataset / 'train' / 's1').mkdir(parents=True, exist_ok=True)
        (dataset / 'train' / 's2').mkdir(parents=True, exist_ok=True)
        path = dataset / 'sc200_regis_1_10.txt'
        path.write_bytes(data.encode('utf-8'))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        info = {'path': str(path), 'ledger_sha256': sha, 'sha256': sha,
                'matches_ledger_sha256': True, 'count_and_shots_match': True,
                'expected_classes': 2, 'expected_shot': 1, 'registrations': 2,
                'unique_class_scene_pairs': 2, 'per_class_shots': {'2': 1, '3': 1}}
        row = {'id': 'sc200_k1_r1', 'dataset': 'sc200', 'shot': 1, 'regis': 1, 'support': info}
        spec = {'root': dataset, 'train_prefixes': ('train',), 'num_novel': 2}
        return row, spec, path

    def test_ast_reads_only_literals_without_executing_source(self):
        marker = self.root / 'executed'
        source = self.root / 'classes.py'
        source.write_text("CLASS_LABELS_200 = ('a', 'b')\n"
                          "CLASS_LABELS_BASE = ['b']\n"
                          "CLASS_LABELS_BASE_NOVEL = ['a', 'b']\n"
                          "open({!r}, 'w').write('unsafe')\n".format(str(marker)), encoding='utf-8')
        values, sha = export.parse_class_constants(source, 'CLASS_LABELS_200')
        self.assertEqual(values['CLASS_LABELS_BASE'], ['b'])
        self.assertEqual(sha, hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertFalse(marker.exists())

    def test_ast_rejects_nonliteral_or_duplicate_assignments(self):
        source = self.root / 'classes.py'
        source.write_text("CLASS_LABELS_200 = make_classes()\nCLASS_LABELS_BASE = []\n"
                          "CLASS_LABELS_BASE_NOVEL = []\n", encoding='utf-8')
        with self.assertRaises(ValueError):
            export.parse_class_constants(source, 'CLASS_LABELS_200')
        source.write_text("CLASS_LABELS_200 = []\nCLASS_LABELS_200 = []\n"
                          "CLASS_LABELS_BASE = []\nCLASS_LABELS_BASE_NOVEL = []\n", encoding='utf-8')
        with self.assertRaises(ValueError):
            export.parse_class_constants(source, 'CLASS_LABELS_200')

    def test_basefirst_mapping_and_base_protection(self):
        labels = np.array([0, 1, 2, 3, 4, -1], dtype=np.int16)
        base = export.project_base(labels, self.space)
        self.assertEqual(base.dtype, np.int16)
        np.testing.assert_array_equal(base, [1, 0, -1, -1, -1, -1])
        self.assertEqual(self.space.classes, ['base-b', 'base-a', 'novel-b', 'novel-a'])
        self.assertEqual(self.space.raw_id_to_basefirst, {1: 0, 0: 1, 3: 2, 2: 3})
        mask = export.authorized_mask(labels, 2, {2}, self.space)
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, [False, False, True, False, False, False])
        self.assertFalse(np.any(mask & (base != -1)))
        with self.assertRaises(ValueError):
            export.authorized_mask(labels, 0, {0}, self.space)
        with self.assertRaises(ValueError):
            export.authorized_mask(labels, 3, {2}, self.space)

    def test_unregistered_novel_changes_do_not_change_outputs(self):
        dataset, sample, coords = self.make_sample()
        spec = {'root': dataset, 'train_prefixes': ('train',), 'label_file': 'segment200.npy'}
        first, first_masks, _ = export.export_sample(self.root / 'one', 'sc200', spec, self.space, 'train/s1', {2})
        labels = np.load(str(sample / 'segment200.npy'), allow_pickle=False)
        labels[2] = 4
        np.save(str(sample / 'segment200.npy'), labels, allow_pickle=False)
        second, second_masks, _ = export.export_sample(self.root / 'two', 'sc200', spec, self.space, 'train/s1', {2})
        self.assertEqual(first['sha256'], second['sha256'])
        self.assertEqual(first_masks[2]['mask_sha256'], second_masks[2]['mask_sha256'])
        self.assertEqual(first['coord_sha256'], second['coord_sha256'])
        self.assertFalse((self.root / 'one' / 'masks' / 'sc200' / '3').exists())
        self.assertEqual(first_masks[2]['positive_count'], 1)
        self.assertEqual(first['n_points'], len(coords))

    def test_reversed_and_repeated_point_ids_preserve_alignment(self):
        labels = np.array([0, 2, 3, -1, 1, 4], dtype=np.int64)
        base = export.project_base(labels, self.space)
        mask = export.authorized_mask(labels, 2, {2}, self.space)
        ids = np.array([5, 4, 3, 2, 1, 0, 1], dtype=np.int64)
        np.testing.assert_array_equal(export.gather_by_point_ids(base, ids), base[ids])
        np.testing.assert_array_equal(export.gather_by_point_ids(mask, ids), mask[ids])
        self.assertTrue(export.gather_by_point_ids(mask, ids)[4])
        self.assertTrue(export.gather_by_point_ids(mask, ids)[6])
        for invalid in (np.array([-1]), np.array([6]), np.array([0.0]), np.array([True])):
            with self.assertRaises(ValueError):
                export.gather_by_point_ids(base, invalid)

    def test_coordinate_digest_binds_original_order(self):
        dataset, sample, coords = self.make_sample()
        spec = {'root': dataset, 'train_prefixes': ('train',), 'label_file': 'segment200.npy'}
        base, _, _ = export.export_sample(self.root / 'out', 'sc200', spec, self.space, 'train/s1', {2})
        self.assertEqual(base['coord_sha256'], export.file_digest(sample / 'coord.npy'))
        np.save(str(sample / 'coord.npy'), coords[::-1], allow_pickle=False)
        self.assertNotEqual(base['coord_sha256'], export.file_digest(sample / 'coord.npy'))

    def test_invalid_relative_paths_are_rejected(self):
        invalid = ['/train/s1', '../train/s1', 'train/../s1', 'train/./s1',
                   'train//s1', 'train/s1/', 'val/s1', 'test/s1',
                   'train/s1/segment.npy', 'C:/train/s1', 'train\\s1', '', 'train/s.1']
        for path in invalid:
            with self.subTest(path=path), self.assertRaises(ValueError):
                export.validate_relative_sample(path, ('train',))
        self.assertEqual(export.validate_relative_sample('train/s1', ('train',)), 'train/s1')
        self.assertEqual(export.validate_relative_sample(export.CHUNK_PREFIX + '/abc_2',
                                                         ('train', export.CHUNK_PREFIX)),
                         export.CHUNK_PREFIX + '/abc_2')

    def test_symlinked_sample_or_geometry_is_rejected(self):
        dataset, sample, _ = self.make_sample()
        outside = self.root / 'outside'
        outside.mkdir()
        (dataset / 'train' / 'linked').symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            export.checked_sample_dir(dataset, 'train/linked', ('train',))
        (sample / 'coord.npy').unlink()
        (sample / 'coord.npy').symlink_to(outside / 'coord.npy')
        with self.assertRaises(ValueError):
            export.checked_sample_file(sample, 'coord.npy')

    def test_source_label_bounds_and_dtype_fail_closed(self):
        path = self.root / 'labels.npy'
        for labels in (np.array([-2, 0], dtype=np.int64), np.array([0, 5], dtype=np.int64),
                       np.array([0, 1], dtype=np.float32)):
            np.save(str(path), labels, allow_pickle=False)
            with self.assertRaises(ValueError):
                export.read_source_labels(path, 'sc200', 5, 2)
        np.save(str(path), np.array([-1, 0], dtype=np.int64), allow_pickle=False)
        labels, _ = export.read_source_labels(path, 'sc200', 5, 2)
        np.testing.assert_array_equal(labels, [-1, 0])
        with self.assertRaises(ValueError):
            export.read_source_labels(path, 'sc200', 5, 3)

    def test_scannetpp_reads_only_first_label_column(self):
        path = self.root / 'labels.npy'
        source = np.array([[2, 999, -999], [-1, -999, 999], [0, 999, 999]], dtype=np.int16)
        np.save(str(path), source, allow_pickle=False)
        labels, _ = export.read_source_labels(path, 'scpp', 5, 3)
        np.testing.assert_array_equal(labels, [2, -1, 0])
        np.testing.assert_array_equal(export.project_base(labels, self.space), [-1, -1, 1])
        np.testing.assert_array_equal(export.authorized_mask(labels, 2, {2}, self.space), [True, False, False])

    def test_support_hash_lines_class_shots_and_fold(self):
        row, spec, path = self.make_support()
        result = export.read_support(row, spec, self.space)
        self.assertEqual(result['fold'], 1)
        self.assertEqual(result['support_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual([r['line'] for r in result['records']], [1, 2])
        self.assertEqual([r['basefirst_id'] for r in result['records']], [3, 2])
        path.write_bytes(path.read_bytes() + b'2\ttrain/s2\n')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            export.read_support(row, spec, self.space)

    def test_illegal_support_class_and_path_are_rejected_even_with_matching_hash(self):
        for text in ('0\ttrain/s1\n3\ttrain/s2\n', '2\t../train/s1\n3\ttrain/s2\n',
                     '2\t/train/s1\n3\ttrain/s2\n', '2\ttrain/s1\n2\ttrain/s1\n'):
            with self.subTest(text=text):
                row, spec, _ = self.make_support(text)
                with self.assertRaises(ValueError):
                    export.read_support(row, spec, self.space)

    def test_support_requires_the_exact_official_novel_set(self):
        row, spec, _ = self.make_support('2\ttrain/s1\n2\ttrain/s2\n')
        row['support']['per_class_shots'] = {'2': 2}
        with self.assertRaisesRegex(ValueError, 'class set'):
            export.read_support(row, spec, self.space)

    def test_exclusive_output_does_not_replace_existing_files(self):
        path = self.root / 'out' / 'base.npy'
        sha = export.save_array_exclusive(path, np.array([1, -1], dtype=np.int16))
        with self.assertRaises(FileExistsError):
            export.save_array_exclusive(path, np.array([0, 0], dtype=np.int16))
        self.assertEqual(export.file_digest(path), sha)
        meta = self.root / 'out' / 'registry.json'
        export.save_json_exclusive(meta, {'schema': 'test'})
        with self.assertRaises(FileExistsError):
            export.save_json_exclusive(meta, {'schema': 'overwrite'})
        self.assertEqual(json.loads(meta.read_text())['schema'], 'test')

    def test_geometry_count_mismatch_and_empty_support_fail(self):
        dataset, sample, _ = self.make_sample()
        spec = {'root': dataset, 'train_prefixes': ('train',), 'label_file': 'segment200.npy'}
        with self.assertRaisesRegex(ValueError, 'not authorized'):
            export.export_sample(self.root / 'out1', 'sc200', spec, self.space, 'train/s1', {3, 99})
        np.save(str(sample / 'normal.npy'), np.zeros((5, 3), dtype=np.float32), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            export.export_sample(self.root / 'out2', 'sc200', spec, self.space, 'train/s1', {2})

    def test_zero_positive_authorized_sample_fails(self):
        dataset, _, _ = self.make_sample(labels=np.array([0, 1, 2, -1], dtype=np.int16))
        spec = {'root': dataset, 'train_prefixes': ('train',), 'label_file': 'segment200.npy'}
        with self.assertRaisesRegex(ValueError, 'no positive'):
            export.export_sample(self.root / 'out', 'sc200', spec, self.space, 'train/s1', {3})

    def test_chunk_fields_and_run_name_checks(self):
        self.assertEqual(export.scene_fields('train/scene001'), ('scene001', None))
        self.assertEqual(export.scene_fields(export.CHUNK_PREFIX + '/scene001_12'),
                         ('scene001', export.CHUNK_PREFIX + '/scene001_12'))
        with self.assertRaises(ValueError):
            export.scene_fields(export.CHUNK_PREFIX + '/scene001_no')
        for name in ('../outside', '/absolute', 'dir/name', '..', 'a\\b'):
            self.assertIsNone(export.RUN_NAME.fullmatch(name))


if __name__ == '__main__':
    unittest.main(verbosity=2)
