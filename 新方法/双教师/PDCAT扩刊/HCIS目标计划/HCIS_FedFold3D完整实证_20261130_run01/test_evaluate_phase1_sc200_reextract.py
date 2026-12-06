#!/usr/bin/env python3
"""Synthetic-only tests for the SC200 Phase1 re-extraction scoring adapter."""

import sys

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ENTRY = Path(__file__).resolve().with_name('evaluate_phase1_sc200_reextract.py')
SPEC = importlib.util.spec_from_file_location('_test_phase1_sc200_reextract', ENTRY)
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
E, C = A.load_scorers()
np = C.np


def write_json(path, value):
    blob = C.json_bytes(value)
    path.write_bytes(blob)
    return C.sha(blob)


class ReextractTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / 'out'
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        self.dataset = self.root / 'synthetic_gt'
        self.axes = [('scene0000_00', 4), ('scene0001_00', 3)]
        self.truth = ([23, 48, -1, 199], [8, 65, 23])
        self.guesses = ([0, 12, 0, 0], [1, 56, 0])
        for (scene, _), labels in zip(self.axes, self.truth):
            path = self.dataset / 'val' / scene / 'segment200.npy'
            path.parent.mkdir(parents=True)
            np.save(path, np.asarray(labels, dtype=np.int32), allow_pickle=False)
        self.ds = replace(C.DATASETS['sc200'], root=self.dataset, scene_count=2, points=7, valid_points=5,
                          axes_sha256=C.axes_sha(self.axes))
        self.phase_source = {'pointcept/fake_phase1.py': '1' * 64}
        self.dual_source = {'pointcept/fake_dual.py': '2' * 64}
        phase_source = engine_sha(self.phase_source)
        for mock in (patch.dict(E.PINS, {'sc200': replace(E.PINS['sc200'], source_hash=phase_source)}),
                     patch.object(A, 'DUAL_SOURCE_MAP_SHA256', engine_sha(self.dual_source))):
            mock.start()
            self.addCleanup(mock.stop)

    def support(self, reg, dual=False, plan_variant='normal', *, edit=None, runtime_edit=None):
        name = 'dual' if dual else 'union'
        path = self.root / f'{name}_{reg}_{plan_variant}'
        path.mkdir()
        roster, pin = A.ROSTERS[reg], E.PINS['sc200']
        hop_plan = C.sha(f'plan_{reg}_{plan_variant}'.encode('ascii'))
        tags = dict(A.base_tags(reg), hop_seal_sha256=roster.seal, selected_key_sha256=roster.keys,
                    hop_bank_sha256=C.sha(f'bank_{reg}'.encode('ascii')), hop_plan_sha256=hop_plan,
                    source_sha256=self.dual_source if dual else self.phase_source)
        if dual:
            state = C.DUAL_STATES[reg - 1]
            tags.update(config_sha256=A.DUAL_CONFIGS[reg], checkpoint_sha256=C.CHECKPOINTS['dualteacher', 'sc200'][reg - 1],
                        ledger_sha256=A.DUAL_LEDGER_SHA256, teacher_control='frozen_dualteacher_backbone_only',
                        support_policy='e6_fixed_hop3d_whitelist_not_legacy_sampling')
            extra = dict(support_scope=A.DUAL_SCOPE, rows=roster.rows, paired_key_sha256=roster.keys,
                         model_state_update_count=0, query_data_read=False)
            runtime = dict(worker_sha256=A.DUAL_SHA256, launch_pool_sha256=A.DUAL_LAUNCH_SHA256,
                           support_scope=A.DUAL_SCOPE, scene_passes=roster.scenes, fragments=roster.scenes)
        else:
            state = pin.state
            tags.update(A.phase1_tags(E, reg))
            extra = dict(support_scope=A.UNION_SCOPE, hop_selected_rows=roster.rows)
            runtime = dict(worker_sha256=A.UNION_SHA256, exact_extractor_sha256=pin.worker,
                           source_classes=12, target_classes=57, source_head_used=False,
                           query_gt_loaded=False, train_segment_loaded=False, feature_union=True)
        extra.update(model_state_sha256=state, source_head_used=False, train_segment_loaded=False, query_gt_loaded=False)
        if edit is not None:
            edit(tags, extra)
        runtime.update(amp=False, tf32=False)
        if runtime_edit is not None:
            runtime_edit(runtime)
        plan = dict(version=1, split='train', shot=5, regis=reg, seed=C.SEED, num_base=C.BASE, num_classes=57,
                    registration_sha256=roster.registration, registration_entries_sha256=roster.entries,
                    hop_plan_sha256=hop_plan, scenes=['synthetic_authorized_training_scene'])
        plan['plan_sha256'] = engine_sha(plan)
        # Omitted bank/manifest files are intentional: the evaluator must read only lineage JSON.
        files = {'bank.npz': 'a' * 64, 'support_manifest.json': 'b' * 64,
                 'identity.json': write_json(path / 'identity.json', dict(inputs=tags, seed=C.SEED, model_state_sha256=state)),
                 'runtime.json': write_json(path / 'runtime.json', runtime),
                 'plan.json': write_json(path / 'plan.json', plan)}
        digest = write_json(path / 'seal.json', dict(schema_version=1, status='complete', stage='support', key=A.key(reg),
                                                    seed=C.SEED, inputs=tags, extra=extra, files=files))
        return str(reg), path, digest

    def query(self, reg, left=None, dual=None, *, mutate=None, edit=None, runtime_edit=None, name='normal'):
        path = self.root / f'query_{reg}_{name}'
        pdir = path / 'predictions'
        pdir.mkdir(parents=True)
        roster, pin = A.ROSTERS[reg], E.PINS['sc200']
        tags = dict(A.phase1_tags(E, reg), source_sha256=self.phase_source, query_manifest_sha256=C.SC200_MANIFEST,
                    query_inventory_sha256=C.SC200_GEOMETRY, support_seal_sha256=left[2] if left else A.LEGACY_PHASE1_R1_SHA256,
                    paired_key_sha256=roster.keys, hop3d_support_seal_sha256=roster.seal,
                    dual_support_seal_sha256=dual[2] if dual else A.LEGACY_DUAL_R1_SHA256,
                    dual_support_worker_sha256=A.DUAL_SHA256 if dual else None)
        files, rows = {}, []
        for j, ((scene, n), labels) in enumerate(zip(self.axes, self.guesses)):
            pred = np.asarray(labels, dtype=np.uint8)
            if mutate is not None and j == 1:
                pred = mutate(pred)
            pred_file = pdir / (scene + '.npy')
            np.save(pred_file, pred, allow_pickle=False)
            h = C.sha(pred_file.read_bytes())
            files[f'predictions/{scene}.npy'] = h
            rows.append(dict(scene=scene, points=n, sha256=h, argmax_sha256=C.sha(pred.tobytes()), original_mapping='identity',
                             fragments=1, min_point_visits=1, max_point_visits=1,
                             scene_seed=int(engine_sha([C.SEED, 'val', scene])[:8], 16)))
        pairing = dict(hop_phase1_rows=roster.rows, dual_rows=roster.rows, matched_rows=roster.rows,
                       hop_phase1_only=0, dual_only=0, matched_classes=57, matched_key_sha256=roster.keys,
                       same_raw_id_label_disagreements=0, identical_selected_key_sets=True)
        extra = dict(model_state_sha256=pin.state, source_head_used=False, train_segment_loaded=False, query_gt_loaded=False,
                     full_query_inventory=True, class_order='base_first', label_dtype='uint8',
                     label_shape='one local index per original point', scenes=rows, coordinate_policy=A.COORD_POLICY,
                     coordinate_rows_checked=roster.rows, shared_backbone_head_count=5, strict_pairing=pairing,
                     raw_sgca=dict(ridge_relative=0.01, lambda_absolute=1e-3, relative_solve_residual=0.0,
                                   score=pin.readout_rule, fusion=False, intercept=False))
        runtime = dict(worker_sha256=A.QUERY_SHA256, exact_extractor_sha256=pin.worker, union_worker_sha256=A.UNION_SHA256,
                       dual_reextract_producer_sha256=A.DUAL_SHA256, coordinate_policy=A.COORD_POLICY,
                       coordinate_scenes=roster.scenes, unique_coordinate_rows=roster.rows, amp=False, tf32=False,
                       backbone_state_sha256=pin.state, only_geometry_files=E.GEOMETRY, source_head_executed=False,
                       query_gt_loaded=False, train_segment_loaded=False, voxel_size_m=0.02, phase1_test_crop=None,
                       source_classes=C.BASE, readout_task_classes=57)
        if runtime_edit is not None:
            runtime_edit(runtime)
        files['runtime.json'] = write_json(path / 'runtime.json', runtime)
        np.savez(path / 'raw_sgca.npz', W=np.zeros((256, 57), dtype=np.float64))
        files['raw_sgca.npz'] = C.sha((path / 'raw_sgca.npz').read_bytes())
        if edit is not None:
            edit(tags, extra, files)
        digest = write_json(path / 'seal.json', dict(schema_version=1, status='complete', stage='query', key=A.key(reg),
                                                    seed=C.SEED, inputs=tags, extra=extra, files=files))
        return str(reg), path, digest

    def evaluate(self, queries, phase1=(), dual=()):
        return A.evaluate(E, C, queries, phase1, dual, self.out, self.scratch, datasets={'sc200': self.ds})

    def no_gt(self, reason, q, phase=(), dual=()):
        with patch.object(C, 'read_target', side_effect=AssertionError('GT before full preflight')) as trap:
            with self.assertRaisesRegex(ValueError, reason):
                self.evaluate(q, phase, dual)
            trap.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_five_native_scopes_and_single_gt_read_per_scene(self):
        phase = [self.support(r) for r in range(2, 6)]
        dual = [self.support(r, True) for r in range(2, 6)]
        queries = [self.query(1)] + [self.query(r, x, y) for r, (x, y) in enumerate(zip(phase, dual), 2)]
        events, stage, read = [], E.stage_query, C.read_target

        def snap(c, case, dest):
            stage(c, case, dest)
            events.append(case.run.registration)

        def target(ds, scene, n):
            events.append(scene)
            return read(ds, scene, n)

        with patch.object(E, 'stage_query', snap), patch.object(C, 'read_target', target):
            digest = self.evaluate(queries, phase, dual)
        self.assertEqual(events, [1, 2, 3, 4, 5] + [s for s, _ in self.axes])
        report = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(report['gt_files_opened'], 2)
        self.assertEqual([r['scores']['raw_sgca']['accuracy'] for r in report['runs']], [100] * 5)
        self.assertEqual(report['runs'][3]['paired_key_sha256'], A.ROSTERS[4].keys)
        self.assertEqual(report['runs'][3]['dual_model_state_sha256'], C.DUAL_STATES[3])
        self.assertEqual(digest, C.sha((self.out / 'evaluation_seal.json').read_bytes()))

    def test_r1_union_receipt_is_optional_and_still_uses_legacy_dual(self):
        phase = self.support(1)
        query = self.query(1, phase)
        self.no_gt('support lineage mismatch', [query])
        self.evaluate([query], [phase])
        report = json.loads((self.out / 'eval.json').read_bytes())
        self.assertEqual(report['runs'][0]['dual_support_seal_sha256'], A.LEGACY_DUAL_R1_SHA256)

    def test_r2_requires_both_receipts_and_rejects_a_borrowed_registration(self):
        left, right = self.support(2), self.support(2, True)
        q = self.query(2, left, right)
        self.no_gt('requires one Phase1 union', [q], [left])
        borrowed = ('2', *self.support(3, True)[1:])
        self.no_gt('invalid native support seal', [q], [left], [borrowed])

    def test_rejects_cross_ancestry_and_wrong_model(self):
        left, right = self.support(4), self.support(4, True)
        q = self.query(4, left, right)
        other = self.support(4, True, 'alien')
        self.no_gt('do not share the exact HOP roster plan', [q], [left], [other])
        wrong = self.support(4, True, 'wrongstate', edit=lambda _, ex: ex.update(model_state_sha256='0'*64))
        self.no_gt('model state or HOP roster mismatch', [q], [left], [wrong])

    def test_support_producer_and_strict_pairing_are_independently_bound(self):
        left, right = self.support(3), self.support(3, True)
        bad = self.query(3, left, right, edit=lambda t, e, f: e['strict_pairing'].update(dual_only=1))
        self.no_gt('strict HOP pairing differs', [bad], [left], [right])
        stale = self.query(3, left, right, name='stale', runtime_edit=lambda r: r.update(dual_reextract_producer_sha256='0'*64))
        self.no_gt('support producer or coordinate', [stale], [left], [right])
        wrong = self.support(3, True, 'badproducer', runtime_edit=lambda r: r.update(worker_sha256='0'*64))
        self.no_gt('re-extraction producer receipt mismatch', [stale], [left], [wrong])

    def test_last_prediction_dtype_shape_and_range_before_any_gt(self):
        p1, d1 = self.support(2), self.support(2, True)
        q1 = self.query(2, p1, d1)
        p5, d5 = self.support(5), self.support(5, True)
        edits = ((lambda x: x[:, None], 'invalid prediction NPY shape'),
                 (lambda x: x.astype(np.int8), 'invalid prediction NPY shape'),
                 (lambda x: np.full_like(x, 57), 'out-of-range Phase1 prediction'))
        for i, (change, error) in enumerate(edits):
            with self.subTest(i=i):
                bad = self.query(5, p5, d5, name=str(i), mutate=change)
                self.no_gt(error, [q1, bad], [p1, p5], [d1, d5])

    def test_cli_sha_and_point_axis(self):
        p, d = self.support(5), self.support(5, True)
        q = self.query(5, p, d)
        self.no_gt('SHA-256 mismatch', [(q[0], q[1], '0'*64)], [p], [d])
        q = self.query(5, p, d, name='order', edit=lambda t, e, f: e['scenes'].reverse())
        self.no_gt('ordered raw scene axes', [q], [p], [d])


def engine_sha(value):
    return E.canonical_sha(C, value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
