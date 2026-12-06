#!/usr/bin/env python3
"""Only synthetic CPU fixtures; no real query labels, models, server, or GPU."""
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'fold_scpp_active_pair.py'
spec = importlib.util.spec_from_file_location('_test_scpp_active_pair', ENTRY)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
E = P.module_with_sha(HERE / 'evaluate_multihead_matrix.py', P.EVALUATOR_SHA, '_test_scpp_active_scorer')
CORE = next(HERE.parents[2].glob('*_TTA/pipeline_revisit_20261112/code_v1/core.py'))
C = P.module_with_sha(CORE, P.CORE_SHA, '_test_scpp_active_mix')


def numeric(n, flips=0, max_abs=0.0, margin=0):
    return dict(points=n, flips=flips, flip_fraction=flips / n, max_abs=max_abs,
                flips_outside_2x_row_abs_bound=margin)


class PairTests(unittest.TestCase):
    def test_gate_uses_only_fixed_active_constraints(self):
        n = 10_000
        row = dict(raw_points=n, numeric={k: numeric(n, flips=1, max_abs=5e-4) for k in P.STAGES},
                   historical={k: {'native_mismatches': 71} for k in P.ARCHIVE_STAGES})
        self.assertTrue(P.active_ok(row))
        for invalid in (numeric(n, flips=2), numeric(n, max_abs=5.01e-4), numeric(n, margin=1),
                        numeric(n, max_abs=float('nan'))):
            row['numeric']['a075'] = invalid
            self.assertFalse(P.active_ok(row))

    def test_new_gate_cannot_be_substituted_for_historical_gate(self):
        rows = [dict(scene=s, raw_points=10, numeric={k: numeric(10) for k in P.STAGES}) for s in P.GATE_SCENES]
        digest = P.file_sha(ENTRY)
        content = dict(P.identity(digest), schema=P.GATE_SCHEMA, status='passed', phase='active-gate',
                       scene_order=list(P.GATE_SCENES), rooms=rows)
        with tempfile.TemporaryDirectory() as root:
            new, old = Path(root) / P.GATE_FILE, Path(root) / 'gate.json'
            payload = E.json_bytes(content)
            new.write_bytes(payload)
            old.write_bytes(payload)
            P.verify_gate(new, P.sha(payload), digest)
            with self.assertRaisesRegex(ValueError, 'expected active gate'):
                P.verify_gate(old, P.sha(payload), digest)
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                P.verify_gate(new, '0' * 64, digest)
            with self.assertRaisesRegex(ValueError, 'passed active gate'):
                P.verify_gate(new, P.sha(payload), '0' * 64)

    def test_legacy_readout_uses_fp64_mean_and_preserves_invalid_rows(self):
        sums = np.array([[2., -1.], [0., 0.], [np.nan, 2.]], dtype=np.float32)
        visits = np.array([3, 5, 1], dtype=np.int32)
        p = np.array([[.8, .2], [.2, .8], [.7, .3]], dtype=np.float32)
        f = p[:, ::-1].copy()
        w = np.array([[.7, .3], [.2, .8]])
        a, b, bad = P.legacy_readout_pair(C, sums, visits, p, f, w, .5, .4)
        self.assertEqual(bad, 2)
        expected_scores = (sums[:1].astype(np.float64) / 3) @ w
        np.testing.assert_array_equal(a[:1], C.mix(p[:1], expected_scores, .5, .4))
        np.testing.assert_array_equal(b[:1], C.mix(f[:1], expected_scores, .5, .4))
        np.testing.assert_array_equal(a[1:], p[1:])
        np.testing.assert_array_equal(b[1:], f[1:])

    def test_scene_keeps_original_axis_and_reports_archive_separately(self):
        pool = P.module_with_sha(HERE / 'fold_scpp_pool.py', P.POOL_SHA, '_test_scpp_active_pool')
        with tempfile.TemporaryDirectory() as tmp:
            root, scene = Path(tmp), P.CPU_ANCHOR['scene']
            d = root / 'val' / scene
            d.mkdir(parents=True)
            xyz = np.array([[0., 0., 0.], [.005, 0., 0.], [1., 0., 0.]], dtype=np.float32)
            np.save(d / 'color.npy', np.zeros((3, 3), dtype=np.uint8))
            np.save(d / 'normal.npy', np.tile([0., 0., 1.], (3, 1)))
            archive = root / (scene + '.npz')
            old = np.array([1, 0, 1], dtype=np.int8)
            np.savez_compressed(archive, **{k: old for k in ('b0', 'a050', 'a075', 'a100')})
            take = np.array([1, 1, 0], dtype=np.int64)
            p0 = np.array([[.2, .8], [.9, .1]], dtype=np.float32)
            acc = SimpleNamespace(prob=p0, feat=np.zeros((2, 2), dtype=np.float32), count=np.array([1, 3]))
            row = dict(raw_points=3, inverse_sha256=pool.sha_array(take, '<i8'), timing={})
            digest = P.file_sha(archive)
            with patch.object(pool, 'DATA', root), patch.object(pool, 'HISTORY', root):
                result = P.finish_pair(pool, C, scene, acc, p0.copy(), xyz, take,
                                       pool.first_for_inverse(take, 3, 2), np.eye(2), row, digest)
            self.assertEqual(tuple(result), P.BRANCHES)
            for key in P.BRANCHES[:6]:
                np.testing.assert_array_equal(result[key], [0, 0, 1])
            for key in P.ARCHIVE_STAGES:
                np.testing.assert_array_equal(result['archive_' + key], old)
                self.assertEqual(row['historical'][key]['native_mismatches'], 1)
            self.assertTrue(P.active_ok(row))
            self.assertFalse(row['cpu_replay_corroboration']['enters_pass_rule'])
            self.assertEqual(P.file_sha(archive), digest)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pred = self.root / 'new_active_pair'
        p = self.pred / 'predictions'
        p.mkdir(parents=True)
        self.out = self.root / 'new_independent_scores'
        axes = [('0000000001', 5), ('0000000002', 4)]
        truth = (np.array([[0, 999], [17, 999], [-1, 12], [99, 70], [2, 999]], np.int16),
                 np.array([76, 0, 70, -1], np.int16))
        data = self.root / 'fake_scpp'
        ids, rooms = [], []
        for i, ((scene, n), gt, good) in enumerate(zip(axes, truth, ([0, 12, 29, 29, 1], [29, 0, 8, 0]))):
            target = data / 'val' / scene / 'segment.npy'
            target.parent.mkdir(parents=True)
            np.save(target, gt, allow_pickle=False)
            ids.append((scene, P.file_sha(target), 3))
            labels = {k: np.array(good, dtype=np.uint8) for k in P.BRANCHES}
            if i == 0:
                labels['folded_a075'][2] = 0  # Raw mismatch, ignored by scoring.
                labels['archive_a075'][0] = 1  # Valid mismatch, changes scores.
            fname = scene + '.npz'
            path = p / fname
            np.savez_compressed(path, **labels)
            hashes = {k: P.sha(a.tobytes()) for k, a in labels.items()}
            h = {k: dict(labels_sha256=hashes['archive_' + k],
                         native_mismatches=int(np.sum(labels[k] != labels['archive_' + k])),
                         folded_mismatches=int(np.sum(labels['folded_' + k] != labels['archive_' + k])))
                 for k in P.ARCHIVE_STAGES}
            h['archive_sha256'] = str(i + 1) * 64
            row = dict(scene=scene, raw_points=n, prediction_file='predictions/' + fname,
                       prediction_sha256=P.file_sha(path), prediction_bytes=path.stat().st_size,
                       numeric={k: numeric(n, int(np.sum(labels[k] != labels['folded_' + k]))) for k in P.STAGES},
                       labels_sha256=hashes, historical=h)
            row['active_pair_passed'] = P.active_ok(row)
            rooms.append(row)
        base = E.DATASETS['scpp']
        self.ds = replace(base, root=data, scene_count=2, points=9, valid_points=6,
                          axes_sha256=E.axes_sha(axes), gt_inventory_sha256=E.axes_sha(ids))
        hp = patch.object(P, 'HISTORY_SHA', P.index_sha({r['scene']: r['historical']['archive_sha256'] for r in rooms}))
        hp.start()
        self.addCleanup(hp.stop)
        self.doc = dict(P.identity(P.file_sha(ENTRY)), schema=P.PRED_SCHEMA, phase='active-full', status='sealed',
                        parent_active_gate_sha256='1' * 64, prediction_keys=list(P.BRANCHES),
                        raw_point_order='original NPY rows', scene_order=[s for s, _ in axes], rooms=rooms,
                        class_names=list(self.ds.class_names), raw_class_ids=list(self.ds.raw_ids),
                        prediction_index_sha256=P.index_sha({r['scene']: r['prediction_sha256'] for r in rooms}),
                        budget=dict(raw_points=9, output_prediction_bytes=sum(r['prediction_bytes'] for r in rooms)),
                        active_pair_thresholds_passed=False, differences=P.difference_totals(rooms))
        self.seal = self.pred / P.PRED_FILE
        self.seal.write_bytes(E.json_bytes(self.doc))

    def test_full_score_keeps_both_contrasts_of_a_complete_negative_pair(self):
        result_path = P.independent_score(E, self.pred, P.file_sha(self.seal), self.out, dataset=self.ds)
        result = json.loads((self.out / 'active_pair_eval.json').read_bytes())
        self.assertEqual(result['coverage']['valid_points'], 6)
        self.assertFalse(result['active_pair_thresholds_passed'])
        self.assertEqual(result['scores']['a075']['accuracy'], 100)
        a = result['differences']['same_forward_fold_minus_native']['a075']
        h = result['differences']['historical_native_minus_archive']['a075']
        self.assertEqual(a['flips'], 1)
        self.assertEqual(a['metric_delta_percentage_points']['accuracy'], 0)
        self.assertEqual(h['flips'], 1)
        self.assertGreater(h['metric_delta_percentage_points']['hm'], 0)
        seal = json.loads(result_path.read_bytes())
        for name, digest in seal['files'].items():
            self.assertEqual(P.file_sha(self.out / name), digest)
        with self.assertRaisesRegex(ValueError, 'fresh independent evaluation'):
            P.independent_score(E, self.pred, P.file_sha(self.seal), self.out, dataset=self.ds)

    def test_late_corruption_does_not_allow_any_target_reads(self):
        late = self.pred / self.doc['rooms'][-1]['prediction_file']
        data = late.read_bytes()
        late.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with patch.object(E, 'read_target', side_effect=AssertionError('premature label read')) as trap:
            with self.assertRaisesRegex(ValueError, 'prediction file SHA-256 mismatch'):
                P.independent_score(E, self.pred, P.file_sha(self.seal), self.out, dataset=self.ds)
            trap.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_historical_schema_cannot_enter_independent_scoring(self):
        self.doc.update(schema=1, phase='full', status='passed')
        self.seal.write_bytes(E.json_bytes(self.doc))
        with patch.object(E, 'read_target', side_effect=AssertionError('premature label read')) as trap:
            with self.assertRaisesRegex(ValueError, 'not a complete active-pair'):
                P.independent_score(E, self.pred, P.file_sha(self.seal), self.out, dataset=self.ds)
            trap.assert_not_called()


if __name__ == '__main__':
    unittest.main()
