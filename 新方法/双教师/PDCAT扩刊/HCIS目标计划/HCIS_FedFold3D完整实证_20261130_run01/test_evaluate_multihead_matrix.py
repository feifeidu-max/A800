#!/usr/bin/env python3
"""Synthetic-only tests; no worker, official data, or server is accessed."""

import sys

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np


ENTRY = Path(__file__).resolve().with_name('evaluate_multihead_matrix.py')
SPEC = importlib.util.spec_from_file_location('_test_multihead_cpu', ENTRY)
E = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = E
SPEC.loader.exec_module(E)


class MatrixTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / 'out'
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        self.axes = {'sc200': [('scene0000_00', 5), ('scene0001_00', 4)],
                     'scpp': [('0000000001', 5), ('0000000002', 4)]}
        # Secondary SCPP columns deliberately contain out-of-range values and must be ignored.
        self.raw = {'sc200': [np.array([23, 48, -1, 199, 8], np.int32)[:, None],
                              np.array([65, 23, 118, -1], np.int32)],
                    'scpp': [np.array([[0, 999], [17, 999], [-1, 12], [99, 70], [2, 999]], np.int16),
                             np.array([76, 0, 70, -1], np.int16)]}
        self.predicted = {'sc200': [(0, 12, 56, 56, 1), (56, 0, 14, 0)],
                          'scpp': [(0, 12, 29, 29, 1), (29, 0, 8, 0)]}
        self.specs = {}
        for key, base in E.DATASETS.items():
            axes = self.axes[key]
            root = self.root / (key + '_fake_dataset')
            identity = []
            for (scene, _), raw in zip(axes, self.raw[key]):
                label = root / 'val' / scene / base.label_file
                label.parent.mkdir(parents=True)
                np.save(label, raw, allow_pickle=False)
                identity.append((scene, E.sha(label.read_bytes()), 3))
            self.specs[key] = replace(base, root=root, scene_count=2, points=9, valid_points=6,
                                      axes_sha256=E.axes_sha(axes),
                                      gt_inventory_sha256=E.axes_sha(identity) if key == 'scpp' else None)

    def write_seal(self, path, doc, name='prediction_seal.json'):
        payload = E.json_bytes(doc)
        (path / name).write_bytes(payload)
        return path, E.sha(payload)

    def bin_run(self, name='r1', key='sc200', model='dualteacher', reg=1, current=False,
                branches=None, modify=None, arrays=None):
        ds = self.specs[key]
        path = self.root / name
        pred = path / 'predictions'
        pred.mkdir(parents=True)
        if branches is None:
            branches = E.R1_BRANCHES if (model, key, reg) == ('dualteacher', 'sc200', 1) else E.MATRIX_BRANCHES
        rows = []
        for i, (scene, points) in enumerate(self.axes[key]):
            matrix = np.zeros((len(branches), points), dtype=np.uint8)
            matrix[0] = self.predicted[key][i]
            if arrays is not None:
                matrix = arrays(matrix, i)
            payload = matrix.tobytes(order='C')
            (pred / (scene + '.bin')).write_bytes(payload)
            rows.append(dict(scene=scene, points=points, sha256=E.sha(payload)))
        doc = dict(schema=E.MATRIX_SEAL if current else E.SC200_SEAL, status='sealed', dataset=ds.name,
                   scope=f'{model}_{key}_k5_r{reg}' if current else 'official_sc200_full_validation',
                   model_family=model, shot=5, registration=reg, seed=20261106,
                   query_labels_read=False, evaluation_performed=False, features_or_scores_written=False,
                   manifest_sha256=E.SC200_MANIFEST if key == 'sc200' else E.SCPP_REPORT, num_classes=ds.classes,
                   checkpoint_sha256=E.CHECKPOINTS[model, key][reg - 1],
                   model_state_sha256=E.DUAL_STATES[reg - 1] if model == 'dualteacher' else 'f' * 64,
                   script_sha256=E.SC200_WORKER, axes_sha256=ds.axes_sha256, branches=list(branches),
                   layout='uint8 C-order B x N', point_order='original raw NPY rows', rows=rows,
                   total_points=ds.points, prediction_bytes=ds.points * len(branches))
        if current:
            doc.update(dataset_key=key, class_names=list(ds.class_names), raw_class_ids=list(ds.raw_ids),
                       class_order_sha256=E.sha(E.json_bytes(ds.class_names)), core_script_sha256=E.SC200_WORKER,
                       source_ledger_sha256=E.MATRIX_LEDGER,
                       geometry_inventory_sha256=E.SC200_GEOMETRY if key == 'sc200' else E.SCPP_GEOMETRY,
                       inverse_rule='identity' if key == 'sc200' else 'official inverse on labels only')
        if modify is not None:
            modify(doc)
        return self.write_seal(path, doc)

    def fold_run(self, name='fold', alter_archive=None, alter_doc=None):
        ds = self.specs['scpp']
        path = self.root / name
        pdir = path / 'predictions'
        pdir.mkdir(parents=True)
        rooms = []
        for i, (scene, n) in enumerate(self.axes['scpp']):
            filename = scene + '.npz'
            labels = {b: np.array(self.predicted['scpp'][i], dtype='u1') for b in E.FOLD_KEYS}
            labels['folded_a075'].fill(0)
            content = io.BytesIO()
            if alter_archive is not None and i == 1:
                alter_archive(labels)
            np.savez_compressed(content, **labels)
            payload = content.getvalue()
            (pdir / filename).write_bytes(payload)
            rooms.append(dict(scene=scene, raw_points=n, prediction_file='predictions/' + filename,
                              prediction_bytes=len(payload), prediction_sha256=E.sha(payload), parity_passed=True,
                              labels_sha256={b: E.sha(labels[b].tobytes()) for b in E.FOLD_KEYS}))
        index = ''.join(f"{r['scene']}:{r['prediction_sha256']}\n" for r in rooms).encode('ascii')
        doc = dict(schema=1, phase='full', status='passed', key='scpp_k5_r1', shot=5, regis=1, seed=20261106,
                   model_state_sha256=E.SCPP_FOLD_STATE, query_geometry_sha256=E.SCPP_GEOMETRY,
                   query_gt_read=False, asset_sha256={E.SCPP_FOLD_CKPT_KEY: E.SCPP_FOLD_CHECKPOINT},
                   worker_sha256='0' * 64, parent_gate_sha256='1' * 64, class_names=list(ds.class_names),
                   raw_class_ids=list(ds.raw_ids), scene_order=[s for s, _ in self.axes['scpp']],
                   prediction_keys=list(E.FOLD_KEYS), label_axis='implicit original row, uint8 base-first (0..29)',
                   rooms=rooms, prediction_index_sha256=E.sha(index),
                   budget=dict(raw_points=9, output_prediction_bytes=sum(r['prediction_bytes'] for r in rooms)))
        if alter_doc is not None:
            alter_doc(doc)
        return self.write_seal(path, doc, 'completed.json')

    def assert_no_gt(self, pairs, reason, **extra):
        with patch.object(E, 'read_target', side_effect=AssertionError('GT before global preflight')) as trap:
            with self.assertRaisesRegex(ValueError, reason):
                E.evaluate(pairs, self.out, self.scratch, datasets=self.specs, **extra)
            trap.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_joint_cli_metrics_and_no_gt_before_both_inventories(self):
        a, b = self.bin_run(), self.fold_run()
        events = []
        stage = E.snapshot_predictions
        read = E.read_target

        def snapshot(run, dest):
            stage(run, dest)
            events.append(('preflight', run.dataset.key))

        def target(dataset, scene, points):
            events.append(('target', dataset.key))
            return read(dataset, scene, points)

        with patch.object(E, 'DATASETS', self.specs), patch.object(E, 'snapshot_predictions', snapshot), \
                patch.object(E, 'read_target', target), redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(E.main(['--pred', str(a[0]), a[1], '--pred', str(b[0]), b[1], '--out', str(self.out),
                                     '--scratch-dir', str(self.scratch)]), 0)
        self.assertEqual(events, [('preflight', 'sc200'), ('preflight', 'scpp'), ('target', 'sc200'),
                                  ('target', 'sc200'), ('target', 'scpp'), ('target', 'scpp')])
        receipt = json.loads((self.out / 'evaluation_seal.json').read_bytes())
        result = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(receipt['gt_files_opened'], 4)
        self.assertTrue(receipt['all_predictions_verified_before_first_gt_read'])
        self.assertEqual(json.loads(printed.getvalue())['evaluation_seal_sha256'],
                         E.sha((self.out / 'evaluation_seal.json').read_bytes()))
        self.assertEqual(receipt['inputs'][0]['branches'], list(E.R1_BRANCHES))
        for name, digest in receipt['files'].items():
            self.assertEqual(E.sha((self.out / name).read_bytes()), digest)
        first, fold = result['runs']
        self.assertEqual(first['scores']['source_p0']['accuracy'], 100)
        self.assertEqual(fold['scores']['a075']['accuracy'], 100)
        self.assertAlmostEqual(fold['scores']['folded_a075']['accuracy'], 100 / 3)
        self.assertAlmostEqual(fold['scores']['a075']['base_iou'], 25)
        self.assertAlmostEqual(fold['scores']['a075']['novel_iou'], 100 / 9)
        self.assertAlmostEqual(fold['scores']['a075']['hm'], 200 / 13)
        self.assertAlmostEqual(fold['scores']['a075']['miou'], 100 / 6)
        for ds in result['datasets'].values():
            self.assertEqual((ds['total_points'], ds['valid_points'], ds['ignored_points']), (9, 6, 3))
            self.assertEqual(ds['per_scene'][0]['out_of_task_points'], 1)
            self.assertEqual(ds['per_scene'][0]['raw_ignore_points'], 1)
        with np.load(self.out / 'confusion.npz', allow_pickle=False) as cm:
            self.assertEqual(cm['run_001'].shape, (36, 57, 57))
            self.assertEqual(cm['run_002'].shape, (6, 30, 30))
            self.assertEqual(cm['run_002'][2, 12, 12], 1)
            self.assertEqual(cm['run_002'][2, 29, 29], 1)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_last_file_wrong_digest_never_opens_gt(self):
        first = self.bin_run()
        fold = self.fold_run()
        scene = self.axes['scpp'][-1][0]
        path = fold[0] / 'predictions' / (scene + '.npz')
        payload = path.read_bytes()
        path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        self.assert_no_gt([first, fold], 'prediction file SHA-256 mismatch')

    def test_cli_seal_sha_and_late_directory_inventory(self):
        first = self.bin_run()
        fold = self.fold_run()
        self.assert_no_gt([first, (fold[0], 'a' * 64)], 'CLI seal SHA-256 mismatch')
        (fold[0] / 'predictions' / 'unexpected.npy').write_bytes(b'fake')
        self.assert_no_gt([first, fold], 'prediction directory inventory')

    def test_bin_metadata_fails_even_if_resealed(self):
        def swap_axis(doc):
            doc['rows'].reverse()
            doc['axes_sha256'] = E.axes_sha([(r['scene'], r['points']) for r in doc['rows']])
        for i, (edit, reason) in enumerate([
            (swap_axis, 'ordered branches or raw layout'),
            (lambda d: d['rows'].reverse(), 'ordered raw scene axes'),
            (lambda d: d.update(checkpoint_sha256='e' * 64), 'checkpoint'),
            (lambda d: d['branches'].reverse(), 'ordered branches'),
            (lambda d: d.update(query_labels_read=True), 'bin seal identity'),
        ]):
            with self.subTest(case=i):
                self.assert_no_gt([self.bin_run('invalid' + str(i), modify=edit)], reason)

    def test_late_bin_range_and_size_checks(self):
        def invalid(a, scene):
            if scene:
                a[-1, -1] = 57
            return a
        def short(a, scene):
            return a[:, :-1] if scene else a
        self.assert_no_gt([self.bin_run('range', arrays=invalid)], 'out-of-range uint8')
        self.assert_no_gt([self.bin_run('short', arrays=short)], 'wrong file size')

    def test_fold_member_dtype_shape_range_and_key_checks(self):
        for i, (edit, reason) in enumerate([
            (lambda a: a.update(a075=a['a075'].astype('i1')), 'member shape, dtype'),
            (lambda a: a.update(a075=a['a075'][:, None]), 'member shape, dtype'),
            (lambda a: a['a075'].fill(30), 'out-of-range prediction'),
            (lambda a: a.update(extra=a['a075']), 'exactly the six branch members'),
        ]):
            with self.subTest(case=i):
                self.assert_no_gt([self.fold_run('badfold' + str(i), edit)], reason)

    def test_fold_bad_index_member_sha_and_partial_gate(self):
        for i, (edit, reason) in enumerate([
            (lambda d: d.update(prediction_index_sha256='d' * 64), 'prediction index SHA-256'),
            (lambda d: d['rooms'][-1]['labels_sha256'].update(a075='d' * 64), 'wrong member SHA-256'),
            (lambda d: d.update(phase='gate'), 'full, passed'),
        ]):
            with self.subTest(case=i):
                self.assert_no_gt([self.fold_run('fold_receipt' + str(i), alter_doc=edit)], reason)

    def test_fold_archive_with_duplicate_members(self):
        pred, digest = self.fold_run()
        seal_file = pred / 'completed.json'
        doc = json.loads(seal_file.read_bytes())
        row = doc['rooms'][-1]
        archive_path = pred / row['prediction_file']
        with zipfile.ZipFile(archive_path, 'a') as archive, warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            archive.writestr('a075.npy', archive.read('a075.npy'))
        payload = archive_path.read_bytes()
        row.update(prediction_sha256=E.sha(payload), prediction_bytes=len(payload))
        doc['budget']['output_prediction_bytes'] = sum(r['prediction_bytes'] for r in doc['rooms'])
        index = ''.join(f"{r['scene']}:{r['prediction_sha256']}\n" for r in doc['rooms']).encode('ascii')
        doc['prediction_index_sha256'] = E.sha(index)
        self.assert_no_gt([self.write_seal(pred, doc, 'completed.json')], 'without duplicates')

    def test_same_gt_loaded_once_and_original_prediction_not_reopened(self):
        a = self.bin_run()
        b = self.bin_run('other_sc', model='hop3d', current=True)
        original_read = E.read_target
        seen = []

        def read_target(dataset, scene, n):
            if not seen:
                late = a[0] / 'predictions' / (self.axes['sc200'][-1][0] + '.bin')
                late.write_bytes(b'changed after the barrier')
            seen.append(scene)
            return original_read(dataset, scene, n)

        with patch.object(E, 'read_target', read_target):
            result = E.evaluate([a, b], self.out, self.scratch, datasets=self.specs)
        self.assertEqual(seen, [r[0] for r in self.axes['sc200']])
        self.assertEqual(result['gt_files_opened'], 2)
        first = json.loads((self.out / 'eval.json').read_bytes())['runs'][0]
        self.assertEqual(first['scores']['source_p0']['accuracy'], 100)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_expanded_scpp_matrix_requires_independent_profile(self):
        names = E.MATRIX_BRANCHES + ('e3__test', 'e5__test')
        scpp = self.bin_run('scpp_matrix', key='scpp', model='hop3d', current=True, branches=names)
        self.assert_no_gt([scpp], 'ordered branches')
        docs = dict(schema=E.MATRIX_PROFILE, scopes={'hop3d_scpp_k5_r1': dict(
            checkpoint_sha256=E.CHECKPOINTS['hop3d', 'scpp'][0], branches=list(names))})
        path = self.root / 'matrix_expected.json'
        path.write_bytes(E.json_bytes(docs))
        self.assert_no_gt([scpp], 'matrix profile SHA-256 mismatch', matrix_profile=(path, 'b' * 64))
        bad = docs['scopes']['hop3d_scpp_k5_r1']
        pinned = bad['checkpoint_sha256']
        bad['checkpoint_sha256'] = 'e' * 64
        path.write_bytes(E.json_bytes(docs))
        self.assert_no_gt([scpp], 'matrix profile checkpoint', matrix_profile=(path, E.sha(path.read_bytes())))
        bad['checkpoint_sha256'] = pinned
        path.write_bytes(E.json_bytes(docs))
        digest = E.sha(path.read_bytes())
        result = E.evaluate([scpp], self.out, self.scratch, matrix_profile=(path, digest), datasets=self.specs)
        self.assertEqual(result['matrix_profile_sha256'], digest)
        self.assertEqual(result['inputs'][0]['branches'], list(names))
        self.assertEqual(result['gt_files_opened'], 2)

    def test_scpp_gt_identity_drift_is_not_published(self):
        fold = self.fold_run()
        scene = self.axes['scpp'][-1][0]
        target = self.specs['scpp'].root / 'val' / scene / 'segment.npy'
        np.save(target, np.array([76, 2, 70, -1], dtype=np.int16), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, 'GT byte identity'):
            E.evaluate([fold], self.out, self.scratch, datasets=self.specs)
        self.assertFalse(self.out.exists())

    def test_prediction_hardlink_refused(self):
        a = self.bin_run()
        scene = self.axes['sc200'][-1][0]
        path = a[0] / 'predictions' / (scene + '.bin')
        path.unlink()
        target = self.specs['sc200'].root / 'val' / scene / self.specs['sc200'].label_file
        try:
            path.hardlink_to(target)
        except (AttributeError, OSError):
            self.skipTest('hardlinks not available')
        self.assert_no_gt([a], 'non-aliased file')

    def test_existing_output_refused_and_requires_isolated_interpreter(self):
        a = self.bin_run()
        self.out.mkdir()
        receipt = self.out / 'keep'
        receipt.write_bytes(b'keep')
        with patch.object(E, 'read_target', side_effect=AssertionError('preflight')) as trap:
            with self.assertRaisesRegex(ValueError, 'output directory must be new'):
                E.evaluate([a], self.out, datasets=self.specs)
            trap.assert_not_called()
        self.assertEqual(receipt.read_bytes(), b'keep')
        no_i = subprocess.run([sys.executable, '-B', str(ENTRY), '--help'], capture_output=True)
        self.assertEqual(no_i.returncode, 2)
        self.assertIn(b'-I -B', no_i.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
