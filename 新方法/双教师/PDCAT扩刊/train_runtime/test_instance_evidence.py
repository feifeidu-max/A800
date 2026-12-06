#!/usr/bin/env python3
"""Focused CPU tests for exact point joins and evidence provenance gates."""

import importlib.util
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('instance_evidence', str(HERE / 'instance_evidence.py'))
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def ev(labels, conf=None, valid=None, aux=None):
    labels = np.asarray(labels, dtype=np.int32)
    n = len(labels)
    return {'label': labels, 'conf': np.asarray(conf if conf is not None else [0.5] * n, dtype=np.float32),
            'valid': np.asarray(valid if valid is not None else [True] * n, dtype=np.bool_),
            'aux': None if aux is None else np.asarray(aux, dtype=np.int64)}


class EvidenceTests(unittest.TestCase):
    def test_shuffled_indices_and_signed_zero(self):
        parent = np.array([[1, 2, 3], [-0., 5, 6], [7, 8, 9]], dtype=np.float32)
        child = parent[[2, 1, 0]].copy()
        child[1, 0] = 0.
        indices, status = mod.exact_join(parent, child, ev([0, 1, 2]))
        np.testing.assert_array_equal(indices, [2, 1, 0])
        np.testing.assert_array_equal(status, [0, 0, 0])

    def test_duplicate_same_evidence_uses_lowest_parent_representative(self):
        parent = np.array([[1, 2, 3], [9, 8, 7], [1, 2, 3]], dtype=np.float32)
        indices, status = mod.exact_join(parent, parent[[2]], ev([5, 1, 5], aux=[3, 1, 3]))
        np.testing.assert_array_equal(indices, [0])
        np.testing.assert_array_equal(status, [1])

    def test_reused_parent_join_matches_independent_queries(self):
        parent = np.array([[1, 2, 3], [1, 2, 3], [7, 8, 9]], dtype=np.float32)
        evidence = ev([0, 0, 1], aux=[4, 4, 5])
        prepared = mod.prepare_join(parent, evidence)
        for child in (parent[[2, 0]], parent[[1, 1]]):
            got = mod.query_join(prepared, child)
            expected = mod.exact_join(parent, child, evidence)
            np.testing.assert_array_equal(got[0], expected[0])
            np.testing.assert_array_equal(got[1], expected[1])

    def test_duplicate_conflicts_including_opaque_aux_are_unknown(self):
        parent = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.float32)
        cases = [ev([0, 1]), ev([0, 0], conf=[0.5, 0.6]), ev([0, 0], valid=[True, False]),
                 ev([0, 0], aux=[0, 1])]
        for evidence in cases:
            with self.subTest(evidence=evidence):
                indices, status = mod.exact_join(parent, parent[:1], evidence)
                np.testing.assert_array_equal(indices, [-1])
                np.testing.assert_array_equal(status, [3])

    def test_both_invalid_duplicate_has_no_evidence_conflict(self):
        p = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.float32)
        indices, status = mod.exact_join(p, p[:1], ev([0, 9], conf=[0.1, 0.9], valid=[False, False], aux=[1, 2]))
        np.testing.assert_array_equal(indices, [0])
        np.testing.assert_array_equal(status, [1])
        labels, conf, valid = mod.project_arrays(ev([0, 9], valid=[False, False]), indices, np.arange(10, dtype=np.int16))
        np.testing.assert_array_equal(labels, [-1])
        np.testing.assert_array_equal(conf, [0.])
        np.testing.assert_array_equal(valid, [False])

    def test_one_float32_step_is_missing_not_nearest_neighbor(self):
        parent = np.array([[1., 2., 3.]], dtype=np.float32)
        child = parent.copy()
        child[0, 0] = np.nextafter(child[0, 0], np.float32(2.))
        indices, status = mod.exact_join(parent, child, ev([0]))
        np.testing.assert_array_equal(indices, [-1])
        np.testing.assert_array_equal(status, [2])
        labels, conf, valid = mod.project_arrays(ev([0]), indices, np.array([0], dtype=np.int16))
        np.testing.assert_array_equal(labels, [-1])
        np.testing.assert_array_equal(conf, [0.])
        np.testing.assert_array_equal(valid, [False])

    def test_nonfinite_and_wrong_coordinate_dtype_rejected(self):
        good = np.zeros((1, 3), dtype=np.float32)
        for bad in (np.zeros((1, 3), dtype=np.float64), np.array([[np.nan, 0, 0]], dtype=np.float32),
                    np.array([[np.inf, 0, 0]], dtype=np.float32)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mod.exact_join(bad, good, ev([0]))

    def test_class_name_bijection_and_invalid_space(self):
        contract = {'canonical_names': ['b', 'a'], 'basefirst_names': ['a', 'b']}
        np.testing.assert_array_equal(mod.name_bijection(contract['canonical_names'], contract['basefirst_names']), [1, 0])
        np.testing.assert_array_equal(mod.validate_space('basefirst', ['a', 'b'], contract), [0, 1])
        for space, names in [('bad', ['a', 'b']), ('basefirst', ['b', 'a']), ('basefirst', ['a', 'a'])]:
            with self.subTest(space=space, names=names), self.assertRaises(ValueError):
                mod.validate_space(space, names, contract)
        with self.assertRaises(ValueError):
            mod.name_bijection(['a', 'x'], ['a', 'b'])

    def test_cache_missing_wrong_scene_and_wrong_length_rejected(self):
        with tempfile.TemporaryDirectory(prefix='instance_evidence_test_') as td:
            path = Path(td) / 's.npz'
            with self.assertRaisesRegex(ValueError, 'missing cache'):
                mod.load_evidence(path, 'scene', 2)
            np.savez(path, scene_id=np.array('scene'), n_vertices=np.array(2), top1=np.array([0, 1], dtype=np.int32),
                     conf=np.array([0.3, 0.4], dtype=np.float32), valid=np.array([True, True]))
            with self.assertRaisesRegex(ValueError, 'scene name'):
                mod.load_evidence(path, 'other', 2)
            with self.assertRaisesRegex(ValueError, 'point count'):
                mod.load_evidence(path, 'scene', 3)
            x = mod.load_evidence(path, 'scene', 2)
            self.assertEqual(x['fields'], ['scene_id', 'n_vertices', 'top1', 'conf', 'valid'])

    def test_manifest_requires_content_and_independent_lineage(self):
        contract = {'canonical_names': ['b', 'a'], 'basefirst_names': ['a', 'b'], 'official_class_table_sha256': 'table'}
        with tempfile.TemporaryDirectory(prefix='instance_evidence_test_') as td:
            root = Path(td)
            producer = root / 'producer.py'
            producer.write_text('test', encoding='utf-8')
            manifest = root / 'manifest.json'
            m = {'schema': 'pdcat_instance_source_manifest_v1', 'source_cache_dir': td,
                 'official_class_table_sha256': 'table', 'class_space': 'basefirst', 'class_names': ['a', 'b'],
                 'producer_path': str(producer), 'producer_sha256': mod.digest(producer), 'files': {'scene': 'a' * 64},
                 'source_kind': 'derived_raw_prediction', 'predictions': {'scene': {'path': str(producer), 'sha256': mod.digest(producer)}}}
            manifest.write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'independence'):
                mod.verify_source_manifest(manifest, root, contract)
            m['support_independence'] = {'status': 'proven', 'review': 'reviewed',
                                         'lineage': [{'path': str(producer), 'sha256': mod.digest(producer)}]}
            manifest.write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'independent review'):
                mod.verify_source_manifest(manifest, root, contract)
            with mock.patch.object(mod, 'APPROVED_SOURCE_MANIFEST_SHA256', {mod.digest(manifest)}):
                source, mapping, _ = mod.verify_source_manifest(manifest, root, contract)
                np.testing.assert_array_equal(mapping, [0, 1])
                mod.check_bound_cache(source, 'scene', {'sha256': 'a' * 64})
                with self.assertRaisesRegex(ValueError, 'content-bound'):
                    mod.check_bound_cache(source, 'scene', {'sha256': 'b' * 64})
                producer.write_text('changed', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'producer SHA256'):
                    mod.verify_source_manifest(manifest, root, contract)

    def test_explicit_abstention_is_whitelisted_and_payload_has_three_fields(self):
        with tempfile.TemporaryDirectory(prefix='instance_evidence_test_') as td:
            root = Path(td)
            with mock.patch.object(mod, 'SOURCES', {'scpp_reprojected': ('scpp', root)}), mock.patch.object(mod, 'CACHE', root):
                with self.assertRaisesRegex(ValueError, 'missing cache'):
                    mod.resolve_project_evidence('scpp_reprojected', '280b83fcf3', 3, 'fail')
                with self.assertRaisesRegex(ValueError, 'missing cache'):
                    mod.resolve_project_evidence('scpp_reprojected', 'another_scene', 3, 'explicit_abstention')
                evidence, source_status = mod.resolve_project_evidence('scpp_reprojected', '280b83fcf3', 3, 'explicit_abstention')
                self.assertEqual(source_status, 'unavailable_original_prediction')
                labels, conf, valid = mod.project_arrays(evidence, np.arange(3), np.array([0], dtype=np.int16))
                np.testing.assert_array_equal(labels, [-1, -1, -1])
                np.testing.assert_array_equal(conf, [0., 0., 0.])
                np.testing.assert_array_equal(valid, [False, False, False])
                payload, sidecar = root / 'payload.npz', root / 'join.npz'
                a, b = mod.write_project_files(payload, sidecar, labels, conf, valid, np.arange(3), np.zeros(3, np.uint8))
                self.assertEqual(a, mod.digest(payload))
                self.assertEqual(b, mod.digest(sidecar))
                with np.load(payload, allow_pickle=False) as z:
                    self.assertEqual(set(z.files), {'instance_label', 'instance_conf', 'instance_valid'})
                with np.load(sidecar, allow_pickle=False) as z:
                    self.assertEqual(set(z.files), {'parent_index', 'join_status', 'unknown_mask'})
                    self.assertTrue(z['unknown_mask'].all())

    def test_registration_wrapper_hardlinks_identical_payload_and_binds_support(self):
        with tempfile.TemporaryDirectory(prefix='instance_evidence_test_') as td:
            root = Path(td)
            src = root / 'source'
            src.mkdir()
            payload = src / 'payloads/train/a.npz'
            join = src / 'joins/train/a.npz'
            labels = np.array([-1, 1], dtype=np.int16)
            conf = np.array([0., 0.7], dtype=np.float32)
            valid = np.array([False, True])
            payload_sha, join_sha = mod.write_project_files(payload, join, labels, conf, valid,
                                                            np.array([0, 1]), np.array([0, 0], dtype=np.uint8))
            record = {'path': 'payloads/train/a.npz', 'sha256': payload_sha, 'n_points': 2,
                      'coord_sha256': 'coord', 'valid_count': 1, 'geometry_unresolved_count': 0,
                      'source_sha256': 'source-sha', 'source_status': 'derived_raw_prediction',
                      'join_path': 'joins/train/a.npz', 'join_sha256': join_sha, 'parent': 'train/a'}
            source = {'schema': 'pdcat_instance_evidence_v1', 'complete': True, 'training_strict_ready': True,
                      'support_independent': True, 'dataset': 'scpp', 'adapter_sha256': 'budget', 'classes': ['a', 'b'],
                      'records': {'train/a': record}, 'source': 'test', 'source_manifest': 'source-manifest',
                      'source_manifest_sha256': 'sha', 'source_class_space': 'basefirst', 'source_class_names': ['a', 'b'],
                      'source_to_basefirst': [0, 1], 'support_independence': {}, 'source_provenance': {},
                      'missing_teacher_policy': 'explicit_abstention', 'prediction_coverage_complete': False,
                      'unavailable_scenes': [], 'geometry_incomplete_scenes': [],
                      'geometry_unresolved_count': 0, 'unknown_count': 1, 'full_success': False}
            (src / 'manifest.json').write_text(json.dumps(source), encoding='utf-8')
            reg = {'dataset': 'scpp', 'shot': 5, 'fold': 2, 'support_sha256': 'support', 'path': 'registry', 'sha256': 'regsha'}
            budget = {'datasets': {'scpp': {'base_labels': {'train/a': {'n_points': 2, 'coord_sha256': 'coord'}}}}}
            contract = {'basefirst_names': ['a', 'b']}
            def make_output(name):
                path = root / name
                path.mkdir()
                return path
            with mock.patch.object(mod, 'OUTPUT_ROOT', root):
                with mock.patch.object(mod, 'load_budget', return_value=(budget, reg, [], 'budget')):
                    with mock.patch.object(mod, 'class_contract', return_value=contract):
                        with mock.patch.object(mod, 'output_directory', side_effect=make_output):
                            mod.wrap_registration('source', 'target')
            result = json.loads((root / 'target/manifest.json').read_text())
            self.assertTrue(result['complete'])
            self.assertEqual(result['support_sha256'], 'support')
            self.assertFalse(result['prediction_coverage_complete'])
            self.assertTrue(payload.samefile(root / 'target/payloads/train/a.npz'))
            self.assertTrue(join.samefile(root / 'target/joins/train/a.npz'))

    def test_teacher_ply_reads_only_safe_geometry_and_checks_precision(self):
        with tempfile.TemporaryDirectory(prefix='instance_evidence_test_') as td:
            path = Path(td) / 'source.ply'
            header = (b'ply\nformat binary_little_endian 1.0\nelement vertex 2\n'
                      b'property double x\nproperty double y\nproperty double z\n'
                      b'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
            dtype = np.dtype([('x', '<f8'), ('y', '<f8'), ('z', '<f8'),
                              ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
            points = np.zeros(2, dtype=dtype)
            points['x'] = [0.0, 1.0]
            points['y'] = [2.0, 3.0]
            points['z'] = [4.0, 5.0]
            with path.open('wb') as stream:
                stream.write(header)
                points.tofile(stream)
            np.testing.assert_array_equal(mod.read_teacher_geometry(path), [[0, 2, 4], [1, 3, 5]])
            points['x'][1] = 0.1
            with path.open('wb') as stream:
                stream.write(header)
                points.tofile(stream)
            with self.assertRaisesRegex(ValueError, 'exactly as float32'):
                mod.read_teacher_geometry(path)
            unsafe = header.replace(b'end_header', b'property uchar semantic_label\nend_header')
            with path.open('wb') as stream:
                stream.write(unsafe)
                points.tofile(stream)
            with self.assertRaisesRegex(ValueError, 'label-bearing'):
                mod.read_teacher_geometry(path)

    def test_teacher_geometry_alignment_marks_missing_and_conflict_unknown(self):
        source = np.array([[1, 2, 3], [1, 2, 3], [7, 8, 9]], dtype=np.float32)
        target = np.array([[7, 8, 9], [1, 2, 3], [0, 0, 0]], dtype=np.float32)
        labels, conf, valid, rank, indices, status = mod.align_teacher_geometry(source, target, ev([0, 1, 2], aux=[0, 1, 2]))
        np.testing.assert_array_equal(indices, [2, -1, -1])
        np.testing.assert_array_equal(status, [0, 3, 2])
        np.testing.assert_array_equal(labels, [2, -1, -1])
        np.testing.assert_array_equal(valid, [True, False, False])
        np.testing.assert_array_equal(conf[1:], [0., 0.])
        np.testing.assert_array_equal(rank, [2, -1, -1])

    def test_prediction_rle_and_reconstruction(self):
        class Tensor:
            def __init__(self, values, dtype):
                self.array = np.asarray(values, dtype=dtype)
            def cpu(self):
                return self
            def float(self):
                return self
            def numpy(self):
                return self.array
        prediction = {'ins': [{'length': 4, 'counts': [1, 2]}, {'length': 4, 'counts': [2, 2]}],
                      'conf': Tensor([0.9, 0.8], np.float32), 'final_class': Tensor([7, 8], np.int64)}
        class_map = {'space': 'basefirst', 'gfs30_names': ['a', 'b'],
                     'map': {'7': {'gfs_id': 0}, '8': {'gfs_id': 1}}}
        contract = {'canonical_names': ['b', 'a'], 'basefirst_names': ['a', 'b']}
        labels, conf, valid, rank = mod.reconstruct_scpp(prediction, class_map, contract, 4)
        np.testing.assert_array_equal(labels, [0, 0, 1, -1])
        np.testing.assert_array_equal(valid, [True, True, True, False])
        np.testing.assert_array_equal(rank, [0, 0, 1, -1])
        np.testing.assert_allclose(conf, [0.9, 0.9, 0.8, 0.0])
        with self.assertRaisesRegex(ValueError, 'out of bounds'):
            mod.rle_mask({'length': 4, 'counts': [4, 2]}, 4)

    def test_rescore_negative_label_becomes_unknown(self):
        with tempfile.TemporaryDirectory(prefix='instance_evidence_test_') as td:
            path = Path(td) / 's.npz'
            np.savez(path, scene_id=np.array('scene'), n=np.array(2),
                     top1_plain_s150=np.array([1, -1], dtype=np.int32),
                     conf_plain_s150=np.array([0.5, 0.0], dtype=np.float32),
                     valid_orig=np.array([True, True]))
            x = mod.load_evidence(path, 'scene', 2, 'rescore')
            np.testing.assert_array_equal(x['original_valid'], [True, True])
            np.testing.assert_array_equal(x['valid'], [True, False])

    def test_invalid_label_range_is_not_cast_or_clipped(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            mod.project_arrays(ev([3]), np.array([0]), np.array([0, 1], dtype=np.int16))

    def test_relative_path_validation(self):
        for bad in ('../train/x', 'train/../x', 'train//x', '/train/x', 'train\\x', 'train/x/other'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mod.safe_relative(bad)
        self.assertEqual(str(mod.safe_relative('train/scene0000_00')), 'train/scene0000_00')


if __name__ == '__main__':
    unittest.main(verbosity=2)
