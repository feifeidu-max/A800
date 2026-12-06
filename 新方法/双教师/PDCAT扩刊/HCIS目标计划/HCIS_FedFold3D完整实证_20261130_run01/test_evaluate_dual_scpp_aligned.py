#!/usr/bin/env python3
"""Synthetic-only tests for the aligned adapter; no worker or formal GT is opened."""

import sys

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


ENTRY = Path(__file__).resolve().with_name('evaluate_dual_scpp_aligned.py')
SPEC = importlib.util.spec_from_file_location('_test_aligned_evaluator', ENTRY)
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
OLD, E, C = A.load_scorers()
np = C.np


def json_file(path, value):
    payload = C.json_bytes(value)
    path.write_bytes(payload)
    return C.sha(payload)


class AlignedTest(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name).resolve()
        self.out = self.root / 'out'
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        source_ds = C.DATASETS['scpp']
        self.axes = [('0000000001', 5), ('0000000002', 4)]
        self.labels = [[0, 12, 1, 0, 1], [29, 0, 8, 0]]
        gt = self.root / 'fake_gt'
        gt_id = []
        for (scene, _), labels in zip(self.axes, ([[0, 999], [17, 90], [-1, 1], [99, 1], [2, 120]], [76, 0, 70, -1])):
            path = gt / 'val' / scene / source_ds.label_file
            path.parent.mkdir(parents=True)
            np.save(path, np.asarray(labels, dtype=np.int32), allow_pickle=False)
            gt_id.append((scene, C.sha(path.read_bytes()), 3))
        self.dataset = replace(source_ds, root=gt, scene_count=2, points=9, valid_points=6,
                               axes_sha256=C.axes_sha(self.axes), gt_inventory_sha256=C.axes_sha(gt_id))
        self.branches = list(C.MATRIX_BRANCHES + A.REQUIRED_EXTRAS + (A.LOSO[0], A.LOSO[2]))
        self.scopes = {}
        for scope in A.SCOPES:
            config, checkpoint, _, _ = OLD.PINS[scope]
            self.scopes[scope] = dict(config_sha256=config, checkpoint_sha256=checkpoint,
                                      support_seal_sha256=C.sha((scope + '_support').encode('ascii')),
                                      parent_fit_seal_sha256=C.sha((scope + '_fit').encode('ascii')),
                                      aligned_readouts_sha256=C.sha((scope + '_readouts').encode('ascii')))
        self.runs = [self.make_run(scope) for scope in A.SCOPES]

    def make_profile(self, branches=None, edit=None):
        if branches is None:
            branches = self.branches
        path = self.root / 'expected.json'
        doc = dict(schema=A.PROFILE_SCHEMA, branches=branches, branch_order_sha256=A.order_sha(C, branches),
                   scopes={scope: dict(v) for scope, v in self.scopes.items()})
        if edit is not None:
            edit(doc)
        return path, json_file(path, doc)

    def make_run(self, scope, directory_name=None):
        root = self.root / (scope if directory_name is None else directory_name)
        pdir = root / 'predictions'
        pdir.mkdir(parents=True)
        ds, branches = self.dataset, self.branches
        pins = self.scopes[scope]
        _, _, registration, state = OLD.PINS[scope]
        rows = []
        for (scene, n), base in zip(self.axes, self.labels):
            pred = np.repeat(np.array(base, dtype='u1')[None, :], len(branches), axis=0)
            blob = pred.tobytes(order='C')
            (pdir / (scene + '.bin')).write_bytes(blob)
            rows.append(dict(scene=scene, points=n, sha256=C.sha(blob), representatives=n - 1,
                             inverse_sha256_le_int64='1' * 64))
        assets = {
            '/stage/query_multihead_dual_scpp.py': OLD.DUAL_WORKER_SHA256,
            '/stage/query_multihead_dual_scpp_aligned.py': A.QUERY_WORKER_SHA256,
            '/fake/support/result/seal.json': pins['support_seal_sha256'],
            '/fake/fit/aligned_readouts.npz': pins['aligned_readouts_sha256'],
        }
        doc = dict(schema=C.MATRIX_SEAL, status='sealed', dataset=ds.name, dataset_key='scpp', model_family='dualteacher',
                   scope=scope, shot=5, seed=C.SEED, registration=int(scope[-1]), num_classes=ds.classes,
                   config_sha256=pins['config_sha256'], checkpoint_sha256=pins['checkpoint_sha256'],
                   registration_sha256=registration, model_state_sha256=state, support_seal_sha256=pins['support_seal_sha256'],
                   source_ledger_sha256=OLD.DUAL_LEDGER_SHA256, manifest_sha256=C.SCPP_REPORT,
                   geometry_inventory_sha256=C.SCPP_GEOMETRY, extractor_sha256=OLD.EXTRACTOR_SHA256,
                   script_sha256=OLD.MATRIX_WORKER_SHA256, core_script_sha256=C.SC200_WORKER,
                   class_order_sha256=C.sha(C.json_bytes(ds.class_names)), axes_sha256=ds.axes_sha256,
                   branches=branches, layout='uint8 C-order B x N', point_order='original raw NPY rows',
                   inverse_rule='official inverse on labels only', total_points=ds.points,
                   prediction_bytes=len(branches) * ds.points, geometry_paths_verified=ds.scene_count * 3,
                   query_labels_read=False, evaluation_performed=False, features_or_scores_written=False,
                   branch_order_sha256=A.order_sha(C, branches), parent_fit_seal_sha256=pins['parent_fit_seal_sha256'],
                   extra_branch_order_sha256=A.order_sha(C, branches[len(C.MATRIX_BRANCHES):]),
                   spectral_rule=A.SPECTRAL_RULE, input_candidate_sha256=assets,
                   extra_branch_parameters={b: dict(temperature=1.0, alpha=1.0) for b in branches[len(C.MATRIX_BRANCHES):]},
                   runtime=dict(readout_device='CPU FP64', network_isolated=True), class_names=list(ds.class_names),
                   raw_class_ids=list(ds.raw_ids), rows=rows)
        return root, json_file(root / 'prediction_seal.json', doc)

    def edit_seal(self, folder, edit):
        path = folder / 'prediction_seal.json'
        doc = json.loads(path.read_bytes())
        edit(doc)
        return folder, json_file(path, doc)

    def evaluate(self, runs=None, profile=None, single_scope=None):
        return A.evaluate(OLD, E, C, self.runs if runs is None else runs, self.out, self.scratch,
                          profile=self.make_profile() if profile is None else profile,
                          single_scope=single_scope, datasets={'scpp': self.dataset})

    def no_gt(self, reason, **kwargs):
        with patch.object(C, 'read_target', side_effect=AssertionError('read GT despite invalid preflight')) as target:
            with self.assertRaisesRegex(ValueError, reason):
                self.evaluate(**kwargs)
            target.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_all_five_snapshotted_before_gt_and_same_axis(self):
        events = []
        stage, read = OLD.stage_query, C.read_target

        def snapshot(core, case, folder):
            stage(core, case, folder)
            events.append(case.run.scope)

        def target(ds, scene, n):
            events.append(scene)
            return read(ds, scene, n)

        with patch.object(OLD, 'stage_query', snapshot), patch.object(C, 'read_target', target):
            digest = self.evaluate(runs=list(reversed(self.runs)))
        self.assertEqual(events, list(A.SCOPES) + [s for s, _ in self.axes])
        receipt = (self.out / 'evaluation_seal.json').read_bytes()
        self.assertEqual(C.sha(receipt), digest)
        report = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(report['gt_files_opened'], 2)
        self.assertEqual([r['scope'] for r in report['runs']], list(A.SCOPES))
        self.assertEqual([r['scores'][A.SPECTRAL[0]]['accuracy'] for r in report['runs']], [100] * 5)
        self.assertEqual(report['runs'][-1]['aligned_readouts_sha256'], self.scopes[A.SCOPES[-1]]['aligned_readouts_sha256'])
        self.assertEqual(report['evaluator_sources_sha256'][A.OLD_SCORER], A.OLD_SCORER_SHA256)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_last_raw_value_out_of_range_even_with_fresh_hashes(self):
        folder = self.runs[-1][0]
        scene = self.axes[-1][0]
        path = folder / 'predictions' / (scene + '.bin')
        payload = path.read_bytes()[:-1] + bytes([30])
        path.write_bytes(payload)
        bad = self.edit_seal(folder, lambda d: d['rows'][-1].update(sha256=C.sha(payload)))
        self.no_gt('out-of-range uint8', runs=[*self.runs[:-1], bad])

    def test_illegal_prefix_or_spectral_family_rejected(self):
        off = len(C.MATRIX_BRANCHES)
        for offset, token in ((off, 'e5__old_point_control'), (self.branches.index(A.SPECTRAL[-1]), 'e4__unlisted__eps10'),
                              (len(self.branches) - 1, 'e2__loso__unspecified')):
            with self.subTest(token=token):
                arms = list(self.branches)
                arms[offset] = token
                self.no_gt('aligned branch prefix', profile=self.make_profile(arms))

    def test_extra_and_missing_prediction_files_never_open_gt(self):
        folder = self.runs[-1][0] / 'predictions'
        extra = folder / 'unsealed.bin'
        extra.write_bytes(b'unsealed')
        self.no_gt('prediction directory inventory')
        extra.unlink()
        path = folder / (self.axes[-1][0] + '.bin')
        path.unlink()
        self.no_gt('prediction directory inventory')

    def test_profile_and_worker_order_digests_are_recomputed(self):
        self.no_gt('profile branch_order_sha256', profile=self.make_profile(edit=lambda d: d.update(branch_order_sha256='0' * 64)))
        folder = self.runs[-1][0]
        self.runs[-1] = self.edit_seal(folder, lambda d: d.update(extra_branch_order_sha256='0' * 64))
        self.no_gt('seal branch order digest mismatch')

    def test_different_loso_axis_rejected_even_when_seal_rehashed(self):
        folder = self.runs[-1][0]

        def remove_loso(doc):
            branches = doc['branches'][:-1]
            doc['branches'] = branches
            doc['branch_order_sha256'] = A.order_sha(C, branches)
            doc['extra_branch_order_sha256'] = A.order_sha(C, branches[len(C.MATRIX_BRANCHES):])
            doc['prediction_bytes'] = len(branches) * self.dataset.points

        self.runs[-1] = self.edit_seal(folder, remove_loso)
        self.no_gt('ordered branches or scope differs')

    def test_missing_or_repeated_registration_is_refused(self):
        self.no_gt('exactly five prediction directories', runs=self.runs[:-1])
        duplicate = self.root / 'another_r1'
        shutil.copytree(self.runs[0][0], duplicate)
        dup = self.edit_seal(duplicate, lambda d: d.update(wall_seconds=12))
        self.no_gt('distinct scopes r1 through r5', runs=[*self.runs[:-1], dup])

    def test_support_fit_artifacts_and_config_are_independently_bound(self):
        original = json.loads((self.runs[-1][0] / 'prediction_seal.json').read_bytes())
        for edit, reason in (
            (lambda d: d.update(config_sha256='0' * 64), 'config, support'),
            (lambda d: d.update(parent_fit_seal_sha256='0' * 64), 'parent fit'),
            (lambda d: d['input_candidate_sha256'].update({'/fake/support/result/seal.json': '0' * 64}), 'asset: seal.json'),
            (lambda d: d['input_candidate_sha256'].update({'/fake/fit/aligned_readouts.npz': '0' * 64}), 'asset: aligned_readouts.npz'),
        ):
            with self.subTest(reason=reason):
                folder = self.runs[-1][0]
                json_file(folder / 'prediction_seal.json', original)
                self.runs[-1] = self.edit_seal(folder, edit)
                self.no_gt(reason)

    def test_single_scope_keeps_actual_loso_axis_without_fill(self):
        scope = A.SCOPES[1]
        omit = self.branches.pop()
        run = self.make_run(scope, directory_name='single_with_fewer_loso')
        full_profile = self.make_profile()
        self.no_gt('profile must contain exactly these scopes', runs=[run], profile=full_profile, single_scope=scope)
        profile = self.make_profile(edit=lambda d: d.update(scopes={scope: self.scopes[scope]}))
        self.evaluate(runs=[run], profile=profile, single_scope=scope)
        report = json.loads((self.out / 'eval.json').read_bytes())
        result, = report['runs']
        self.assertEqual(result['scope'], scope)
        self.assertEqual(result['branches'], self.branches)
        self.assertNotIn(omit, result['scores'])
        self.assertIn(A.LOSO[0], result['scores'])

    def test_ordered_scene_axis_and_last_file_sha_are_checked(self):
        folder, _ = self.runs[-1]
        path = folder / 'predictions' / (self.axes[-1][0] + '.bin')
        blob = path.read_bytes()
        path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
        self.no_gt('prediction file SHA-256 mismatch')
        self.runs[-1] = self.edit_seal(folder, lambda d: d['rows'].reverse())
        self.no_gt('ordered raw scene axes')


if __name__ == '__main__':
    unittest.main(verbosity=2)
