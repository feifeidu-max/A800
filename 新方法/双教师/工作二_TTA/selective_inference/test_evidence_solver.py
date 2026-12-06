"""Synthetic CPU tests only; no GPU initialization, GT, files or old solver arms.

Run: python -B selective_inference/test_evidence_solver.py
Python 3.8 syntax is checked locally. A CPU run is NOT CUDA/Torch 2.1 validation.
"""
import ast
import builtins
import inspect
import json
import math
from pathlib import Path
import time
import unittest
from unittest import mock

import numpy as np

try:
    from . import evidence_solver as solver
except ImportError:
    import evidence_solver as solver


C = 57


def memory_from_scores(scores=None, full=True):
    scores = {} if scores is None else scores
    labels, scenes, feat = [], [], []
    classes = range(C) if full else sorted(scores)
    for c in classes:
        entries = scores.get(c, [('scene%04d_00' % (2 * c), 0.1),
                                 ('scene%04d_00' % (2 * c + 1), 0.1)])
        for scene, value in entries:
            labels.append(c)
            scenes.append(scene)
            feat.append([value, math.sqrt(max(0.0, 1.0 - value * value))])
    m = len(labels)
    return {'feat': np.asarray(feat, dtype=np.float32).reshape(m, 2),
            'coord': np.zeros((m, 3), dtype=np.float32),
            'label': np.asarray(labels, dtype=np.int32),
            'scene': np.asarray(scenes, dtype='U32'),
            'point_id': np.arange(m, dtype=np.int64),
            'patch': np.asarray(['patch%d' % i for i in range(m)])}


def probabilities(n=1, a=0, b=1, pa=0.6):
    prob = np.zeros((n, C), dtype=np.float64)
    prob[:, a], prob[:, b] = pa, 1.0 - pa
    return prob


def fixed_evidence(prob, value=1.0):
    # Isolate decode from retrieval using a genuine schema with controlled scores.
    result = solver.compute_evidence(np.tile([1.0, 0.0], (len(prob), 1)), prob,
                                     memory_from_scores())
    arrays = result['arrays']
    for key in ('bilateral', 'unilateral', 'mean_margin'):
        arrays[key].fill(value)
        arrays[key][arrays['candidate_classes'] == arrays['baseline'][:, None]] = 0.0
    return result


class EvidenceTests(unittest.TestCase):
    def test_full_bank_schema_finite_and_json_safe(self):
        prob = probabilities(3)
        result = solver.compute_evidence(np.tile([2.0, 0.0], (3, 1)), prob,
                                         memory_from_scores(), batch_size=2)
        arrays, meta = result['arrays'], result['metadata']
        expected = {'candidate_classes': ((3, 6), np.int64),
                    'bilateral': ((3, 6), np.float32), 'unilateral': ((3, 6), np.float32),
                    'mean_margin': ((3, 6), np.float32), 'baseline': ((3,), np.int64),
                    'candidate_room_counts': ((3, 6), np.int32),
                    'available': ((3, 6), np.bool_), 'class_scores': ((3, 57), np.float32)}
        self.assertEqual(set(arrays), set(expected))
        for key, (shape, dtype) in expected.items():
            self.assertEqual(arrays[key].shape, shape)
            self.assertEqual(arrays[key].dtype, dtype)
            self.assertTrue(np.isfinite(arrays[key]).all())
        self.assertEqual(meta['format_version'], 1)
        self.assertEqual(meta['num_classes'], 57)
        self.assertEqual(meta['num_base'], 12)
        self.assertEqual(meta['unique_support_nodes'], 114)
        self.assertEqual(meta['cosine_pairs'], 342)
        self.assertEqual(meta['missing_classes'], [])
        self.assertFalse(meta['quantile_is_confidence_bound'])
        self.assertFalse(meta['rooms_assumed_independent'])
        json.dumps(meta, allow_nan=False)
        compact = solver.compute_evidence(np.tile([1.0, 0.0], (3, 1)), prob,
                                          memory_from_scores(), include_class_scores=False)
        self.assertNotIn('class_scores', compact['arrays'])
        for key in compact['arrays']:
            np.testing.assert_array_equal(arrays[key], compact['arrays'][key])

    def test_room_merge_max_and_same_room_duplicate_invariance(self):
        memory = memory_from_scores({
            0: [('scene0000_00', 0.2), ('scene0000_01', 0.4), ('scene0001_00', 0.6)],
            1: [('scene0002_00', 0.7), ('scene0003_00', 0.8)]})
        query, prob = np.asarray([[1.0, 0.0]]), probabilities()
        initial = solver.compute_evidence(query, prob, memory, batch_size=7)
        np.testing.assert_allclose(initial['arrays']['class_scores'][0, 0], 0.5, atol=1e-7)
        self.assertEqual(initial['metadata']['class_room_counts'][0], 2)
        duplicate = {k: np.concatenate([v, v[[0, 1, 1, 3]]]) for k, v in memory.items()}
        duplicate['patch'][-4:] = 'repeat'
        result = solver.compute_evidence(query, prob, duplicate, batch_size=7)
        self.assertEqual(result['metadata']['duplicate_rows_removed'], 4)
        self.assertEqual(result['metadata']['unique_support_nodes'], initial['metadata']['unique_support_nodes'])
        for key in initial['arrays']:
            np.testing.assert_array_equal(initial['arrays'][key], result['arrays'][key])
        # Even fresh raw IDs or another scan within the same room cannot add
        # room weight or alter a maximum when the feature values are repeated.
        duplicate['point_id'][-4:] = np.arange(10000, 10004)
        duplicate['scene'][-4:] = ['scene0000_02', 'scene0000_03', 'scene0000_03', 'scene0002_01']
        result = solver.compute_evidence(query, prob, duplicate, batch_size=7)
        for key in initial['arrays']:
            np.testing.assert_array_equal(initial['arrays'][key], result['arrays'][key])

    def test_class_candidates_mean_rule_force_source_and_ties(self):
        scores = {c: [('scene%04d_00' % (2 * c), 0.9 - c * 0.01),
                      ('scene%04d_00' % (2 * c + 1), 0.9 - c * 0.01)] for c in range(C)}
        # Class 7 has a larger single maximum, but a lower room mean than top 6.
        scores[7] = [('scene0014_00', 1.0), ('scene0015_00', -1.0)]
        prob = probabilities(a=56)
        result = solver.compute_evidence(np.asarray([[1.0, 0.0]]), prob,
                                         memory_from_scores(scores))
        np.testing.assert_array_equal(result['arrays']['candidate_classes'][0], [0, 1, 2, 3, 4, 56])
        self.assertGreater(result['arrays']['class_scores'][0, 5], result['arrays']['class_scores'][0, 56])
        self.assertEqual(len(set(result['arrays']['candidate_classes'][0])), 6)
        tied = solver.compute_evidence(np.asarray([[1.0, 0.0]]), prob, memory_from_scores())
        np.testing.assert_array_equal(tied['arrays']['candidate_classes'][0], [0, 1, 2, 3, 4, 56])
        normal = solver.compute_evidence(np.asarray([[1.0, 0.0]]), probabilities(), memory_from_scores())
        np.testing.assert_array_equal(normal['arrays']['candidate_classes'][0], np.arange(6))

    def test_q25_matches_explicit_cartesian_enumeration(self):
        memory = memory_from_scores({
            0: [('scene0000_00', -0.4), ('scene0000_01', -0.8), ('scene0001_00', 0.7)],
            1: [('scene0002_00', -0.2), ('scene0003_00', 0.5), ('scene0004_00', 0.9)]})
        result = solver.compute_evidence(np.asarray([[1.0, 0.0]]), probabilities(), memory,
                                         batch_size=3)
        arrays = result['arrays']
        slot = int(np.flatnonzero(arrays['candidate_classes'][0] == 1)[0])
        # Manual unit copies and room maxima, independent of the solver helpers.
        unit = memory['feat'].astype(np.float64)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        room_values = {}
        for c, scene, value in zip(memory['label'], memory['scene'], unit[:, 0]):
            key = (int(c), str(scene)[:9])
            room_values[key] = max(room_values.get(key, -np.inf), float(value))
        va = [v for (c, _), v in room_values.items() if c == 0]
        vb = [v for (c, _), v in room_values.items() if c == 1]
        enumerated = sorted(b - a for b in vb for a in va)
        index = 0.25 * (len(enumerated) - 1)
        lo = math.floor(index)
        exact = enumerated[lo] + (index - lo) * (enumerated[lo + 1] - enumerated[lo])
        self.assertAlmostEqual(arrays['bilateral'][0, slot], exact, places=6)
        self.assertAlmostEqual(arrays['unilateral'][0, slot], np.quantile(vb, 0.25), places=6)
        self.assertAlmostEqual(arrays['mean_margin'][0, slot], np.mean(vb) - np.mean(va), places=6)
        # The bilateral Cartesian Q25 is not Q25(b)-Q25(a).
        self.assertGreater(abs(exact - (np.quantile(vb, 0.25) - np.quantile(va, 0.25))), 0.1)
        own = arrays['candidate_classes'][0] == 0
        self.assertEqual(arrays['bilateral'][0, own].item(), 0.0)
        self.assertEqual(arrays['mean_margin'][0, own].item(), 0.0)

    def test_less_than_two_rooms_keeps_score_but_rejects_all_modes(self):
        for missing_side in (0, 1):
            with self.subTest(side=missing_side):
                scores = {0: [('scene0000_00', -0.8), ('scene0001_00', -0.8)],
                          1: [('scene0002_00', 0.9), ('scene0003_00', 0.9)]}
                scores[missing_side] = scores[missing_side][:1]
                memory = memory_from_scores(scores)
                prob = probabilities(pa=0.55)
                result = solver.compute_evidence(np.asarray([[1.0, 0.0]]), prob, memory)
                arrays = result['arrays']
                slot = np.flatnonzero(arrays['candidate_classes'][0] == 1)[0]
                self.assertTrue(np.isfinite(arrays['bilateral'][0, slot]))
                self.assertFalse(arrays['available'][0, slot])
                for mode in solver.MODES:
                    out = solver.decode(prob, result, mode, eta=1.0, tau=0.0, sigma=0.1)
                    np.testing.assert_array_equal(out['predictions'], [0])
                    self.assertFalse(out['changed'].any())

    def test_missing_support_and_empty_queries_are_explicit(self):
        prob = probabilities(a=56)
        for memory in (memory_from_scores({}, full=False),
                       memory_from_scores({1: [('scene0001_00', 0.8), ('scene0002_00', 0.9)]}, full=False)):
            result = solver.compute_evidence(np.asarray([[1.0, 0.0]]), prob, memory)
            self.assertIn(56, result['metadata']['missing_classes'])
            self.assertTrue(np.isneginf(result['arrays']['class_scores'][0, 56]))
            json.dumps(result['metadata'], allow_nan=False)
            for mode in solver.MODES:
                out = solver.decode(prob, result, mode, eta=1.0, tau=0.0, sigma=1.0)
                np.testing.assert_array_equal(out['predictions'], [56])
        result = solver.compute_evidence(np.empty((0, 2)), np.empty((0, 57)), memory_from_scores())
        self.assertEqual(result['arrays']['candidate_classes'].shape, (0, 6))
        out = solver.decode(np.empty((0, 57)), result, eta=1.0, tau=0.0, sigma=1.0)
        self.assertEqual(out['predictions'].shape, (0,))
        json.dumps(out['diagnostics'], allow_nan=False)

    def test_readonly_inputs_and_cpu_batch_consistency(self):
        rng = np.random.RandomState(72)
        memory = memory_from_scores()
        query = rng.normal(size=(9, 2)).astype(np.float32)
        query[0] = 0  # Defined zero-vector cosine is zero, not NaN.
        prob = rng.dirichlet(np.ones(C), size=9)
        values = [query, prob] + list(memory.values())
        originals = [v.copy() for v in values]
        for v in values:
            v.flags.writeable = False
        small = solver.compute_evidence(query, prob, memory, batch_size=1)
        large = solver.compute_evidence(query, prob, memory, batch_size=2048)
        for key in small['arrays']:
            np.testing.assert_allclose(small['arrays'][key], large['arrays'][key], atol=1e-6)
        for value in small['arrays'].values():
            value.flags.writeable = False
        snapshots = {k: v.copy() for k, v in small['arrays'].items()}
        for mode in solver.MODES:
            solver.decode(prob, small, mode, eta=1.0, tau=0.0, sigma=1.0)
        for original, value in zip(originals, values):
            np.testing.assert_array_equal(original, value)
        for key, original in snapshots.items():
            np.testing.assert_array_equal(original, small['arrays'][key])

    def test_cpu_never_imports_torch_and_no_target_label_interface(self):
        original_import = builtins.__import__

        def block_torch(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise AssertionError('CPU path attempted a Torch import')
            return original_import(name, *args, **kwargs)

        with mock.patch('builtins.__import__', side_effect=block_torch):
            result = solver.compute_evidence(np.asarray([[1.0, 0.0]]), probabilities(), memory_from_scores())
            solver.decode(probabilities(), result, eta=0.5, tau=0.0, sigma=1.0)
        for function in (solver.compute_evidence, solver.decode, solver.apply_change_quota):
            for name in inspect.signature(function).parameters:
                self.assertNotIn(name, ('gt', 'target', 'labels', 'label', 'target_labels'))

    def test_fail_closed_invalid_inputs_and_conflicting_identity(self):
        prob, query, memory = probabilities(), np.asarray([[1.0, 0.0]]), memory_from_scores()
        for kwargs in ({'device': 'gpu'}, {'device': 'cuda:-1'}, {'batch_size': 0},
                       {'batch_size': True}, {'batch_size': 1.5}, {'include_class_scores': 'yes'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                solver.compute_evidence(query, prob, memory, **kwargs)
        with self.assertRaises(TypeError):
            solver.compute_evidence(query, prob, memory, epsilon=1e-6)
        for bad in (prob[:, :12], prob * 2, np.full((1, 57), np.nan)):
            with self.assertRaises(ValueError):
                solver.compute_evidence(query, bad, memory)
        bad_memory = {k: v.copy() for k, v in memory.items()}
        bad_memory['scene'][0] = 'unknown_room'
        with self.assertRaises(ValueError):
            solver.compute_evidence(query, prob, bad_memory)
        duplicate = {k: np.concatenate([v, v[:1]]) for k, v in memory.items()}
        duplicate['feat'][-1] = [1.0, 0.0]
        with self.assertRaises(ValueError):
            solver.compute_evidence(query, prob, duplicate)


class DecodeTests(unittest.TestCase):
    def test_strict_delta_margin_boundary_without_tolerance(self):
        prob = probabilities(pa=0.6)
        evidence = fixed_evidence(prob, 1.0)
        margin = np.log((prob[0, 0] + solver.EPSILON) / (prob[0, 1] + solver.EPSILON))
        for mode in solver.MODES:
            for eta, changes in ((np.nextafter(margin, -np.inf), False),
                                 (margin, False), (np.nextafter(margin, np.inf), True)):
                with self.subTest(mode=mode, eta=eta):
                    out = solver.decode(prob, evidence, mode, eta=eta, tau=0.0, sigma=1.0)
                    self.assertEqual(bool(out['changed'][0]), changes)
                    self.assertEqual(out['predictions'][0], 1 if changes else 0)
            threshold = margin + 0.2
            out = solver.decode(prob, evidence, mode, eta=threshold, tau=0.2, sigma=1.0)
            self.assertFalse(out['changed'][0])
            out = solver.decode(prob, evidence, mode, eta=threshold + 1e-12, tau=0.2, sigma=1.0)
            self.assertTrue(out['changed'][0])

    def test_residual_winner_not_raw_evidence_winner_and_tie_lower_class(self):
        prob = np.zeros((1, C), dtype=np.float64)
        prob[0, :3] = [0.4, 0.35, 0.25]
        evidence = fixed_evidence(prob, 0.0)
        cs = evidence['arrays']['candidate_classes'][0]
        for c, e in ((1, 0.5), (2, 0.7)):
            evidence['arrays']['bilateral'][0, cs == c] = e
        out = solver.decode(prob, evidence, eta=1.0, tau=0.0, sigma=1.0)
        self.assertEqual(out['predictions'][0], 1)
        prob[0, :3] = [0.4, 0.3, 0.3]
        evidence = fixed_evidence(prob)
        # Reverse every candidate field to ensure tie handling does not use slot order.
        for key, value in evidence['arrays'].items():
            if value.shape == (1, 6):
                evidence['arrays'][key] = value[:, ::-1].copy()
        for mode in solver.MODES:
            out = solver.decode(prob, evidence, mode, eta=0.5, tau=0.0, sigma=1.0)
            self.assertEqual(out['predictions'][0], 1)

    def test_cap_high_confidence_and_full_class_fallback_identity(self):
        prob = probabilities(3, a=56, b=1, pa=0.8)
        prob[1, :] = 0.0
        prob[1, 56] = 1.0
        evidence = fixed_evidence(prob, 100.0)
        for mode in solver.MODES:
            out = solver.decode(prob, evidence, mode, eta=100.0, tau=0.0, sigma=0.001)
            np.testing.assert_array_equal(out['predictions'], [56, 56, 56])
            self.assertEqual(out['diagnostics']['retained_logprob_columns'], 57)
            self.assertFalse(out['changed'].any())
            np.testing.assert_array_equal(out['score_for_quota'], [0.0, 0.0, 0.0])
        # All zero/negative evidence rejects with exact baseline (including class 56).
        prob = probabilities(2, a=56, b=1, pa=0.51)
        evidence = fixed_evidence(prob, -1.0)
        for mode in solver.MODES[:3]:
            out = solver.decode(prob, evidence, mode, eta=1.0, tau=0.0, sigma=0.001)
            np.testing.assert_array_equal(out['predictions'], prob.argmax(axis=1))
        for mode in solver.MODES:
            out = solver.decode(prob, evidence, mode, eta=0.0, tau=0.0, sigma=1.0)
            np.testing.assert_array_equal(out['predictions'], prob.argmax(axis=1))

    def test_source_only_uses_shared_candidates_not_support_values(self):
        prob = probabilities(2, pa=0.6)
        evidence = fixed_evidence(prob, 0.8)
        first = solver.decode(prob, evidence, 'source_only', eta=0.5, tau=0.0, sigma=0.1)
        for key in ('bilateral', 'unilateral', 'mean_margin'):
            evidence['arrays'][key].fill(-20)
        second = solver.decode(prob, evidence, 'source_only', eta=0.5, tau=0.0, sigma=100.0)
        for key in ('predictions', 'changed', 'score_for_quota'):
            np.testing.assert_array_equal(first[key], second[key])
        self.assertTrue(first['changed'].all())
        margin = np.log((prob[:, 0] + solver.EPSILON) / (prob[:, 1] + solver.EPSILON))
        np.testing.assert_allclose(first['score_for_quota'], -margin, rtol=0, atol=0)
        self.assertFalse(first['diagnostics']['source_only_is_support_free_baseline'])
        # A stronger source alternative outside the shared retrieval set is not
        # silently substituted for a candidate by source_only.
        prob = probabilities(a=0, b=56, pa=0.51)
        evidence = fixed_evidence(prob)
        self.assertNotIn(56, evidence['arrays']['candidate_classes'][0])
        out = solver.decode(prob, evidence, 'source_only', eta=1.0, tau=0.0, sigma=1.0)
        self.assertFalse(out['changed'][0])

    def test_mode_channels_sigma_and_quota_scores(self):
        prob = probabilities(pa=0.6)
        evidence = fixed_evidence(prob)
        evidence['arrays']['bilateral'].fill(0.1)
        evidence['arrays']['unilateral'].fill(0.9)
        evidence['arrays']['mean_margin'].fill(0.5)
        margin = np.log((0.6 + solver.EPSILON) / (0.4 + solver.EPSILON))
        for mode, changed, value in (('bilateral', False, 0.1), ('unilateral', True, 0.9),
                                     ('mean_margin', True, 0.5)):
            out = solver.decode(prob, evidence, mode, eta=1.0, tau=0.0, sigma=1.0)
            self.assertEqual(bool(out['changed'][0]), changed)
            self.assertAlmostEqual(out['score_for_quota'][0], value - margin if changed else 0.0, places=6)
            scaled = solver.decode(prob, evidence, mode, eta=1.0, tau=0.0, sigma=100.0)
            self.assertFalse(scaled['changed'][0])
            json.dumps(out['diagnostics'], allow_nan=False)
            json.dumps(out['timings'], allow_nan=False)

    def test_decode_fail_closed(self):
        prob = probabilities()
        evidence = fixed_evidence(prob)
        for overrides in ({'mode': 'joint'}, {'sigma': 0}, {'sigma': -1}, {'sigma': np.nan},
                          {'eta': -1}, {'eta': True}, {'tau': -1}, {'cap': solver.CAP + 1e-12}):
            kwargs = dict(eta=0.5, tau=0.0, sigma=1.0)
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                solver.decode(prob, evidence, **kwargs)
        with self.assertRaises(TypeError):
            solver.decode(prob, evidence, eta=1.0, tau=0.0)
        with self.assertRaises(TypeError):
            solver.decode(prob, evidence, eta=1.0, tau=0.0, sigma=1.0, unknown=True)
        evidence['arrays']['bilateral'][0, 1] = -np.inf
        with self.assertRaises(ValueError):
            solver.decode(prob, evidence, eta=1.0, tau=0.0, sigma=1.0)

    def test_complete_timings_include_preparation_and_decode(self):
        query, prob, memory = np.asarray([[1.0, 0.0]]), probabilities(), memory_from_scores()
        actual_prepare = solver._prepare_memory

        def slow_prepare(*args):
            time.sleep(0.01)
            return actual_prepare(*args)

        with mock.patch.object(solver, '_prepare_memory', side_effect=slow_prepare):
            t = time.perf_counter()
            evidence = solver.compute_evidence(query, prob, memory)
            elapsed = time.perf_counter() - t
        timing = evidence['metadata']['timings']
        self.assertGreaterEqual(timing['prepare_s'], 0.01)
        self.assertGreaterEqual(timing['total_s'], sum(v for k, v in timing.items() if k != 'total_s'))
        self.assertLessEqual(timing['total_s'], elapsed)
        original = solver._evidence_arrays

        def slow_validate(*args):
            time.sleep(0.01)
            return original(*args)

        with mock.patch.object(solver, '_evidence_arrays', side_effect=slow_validate):
            out = solver.decode(prob, evidence, eta=1.0, tau=0.0, sigma=1.0)
        self.assertGreaterEqual(out['timings']['total_s'], 0.01)
        self.assertGreaterEqual(out['timings']['total_s'], out['timings']['prepare_s'])


class QuotaTests(unittest.TestCase):
    def test_denominator_all_N_actual_change_ranking_and_ties(self):
        baseline = np.zeros(200, dtype=np.int64)
        pred = baseline.copy()
        pred[:5] = [1, 2, 3, 4, 5]
        score = np.zeros(200)
        score[:5] = [0.5, 0.5, 0.8, 0.1, 0.2]
        score[100] = 1e6  # Unchanged point can never consume quota.
        ids = np.arange(200, dtype=np.int64)
        ids[[0, 1]] = ids[[1, 0]]
        for value in (pred, baseline, score, ids):
            value.flags.writeable = False
        out = solver.apply_change_quota(pred, baseline, score, 0.01, point_id=ids)
        np.testing.assert_array_equal(np.flatnonzero(out['changed']), [1, 2])
        self.assertEqual(out['diagnostics']['target_changes'], 2)
        self.assertEqual(out['diagnostics']['denominator_points'], 200)
        self.assertEqual(out['diagnostics']['available_changes'], 5)
        self.assertEqual(out['diagnostics']['status'], 'ok')
        self.assertEqual(out['diagnostics']['actual_fraction'], 0.01)
        default = solver.apply_change_quota(pred, baseline, score, 0.01)
        np.testing.assert_array_equal(np.flatnonzero(default['changed']), [0, 2])
        order = np.random.RandomState(9).permutation(200)
        reordered = solver.apply_change_quota(pred[order], baseline[order], score[order], 0.01,
                                               point_id=ids[order])
        np.testing.assert_array_equal(reordered['predictions'][np.argsort(order)], out['predictions'])
        json.dumps(out['diagnostics'], allow_nan=False)

    def test_unreachable_never_forces_changes_and_floor_zero(self):
        baseline = np.zeros(301, dtype=np.int64)
        pred = baseline.copy()
        pred[:2] = 1
        score = np.ones(301)
        result = solver.apply_change_quota(pred, baseline, score, 0.01)
        self.assertEqual(result['diagnostics']['target_changes'], 3)
        self.assertEqual(result['diagnostics']['status'], 'unreachable')
        self.assertEqual(result['diagnostics']['forced_changes'], 0)
        np.testing.assert_array_equal(result['predictions'], pred)
        floor = solver.apply_change_quota(pred, baseline, score, 0.005)
        self.assertEqual(floor['diagnostics']['target_changes'], 1)
        zero = solver.apply_change_quota(pred, baseline, score, 0.0)
        np.testing.assert_array_equal(zero['predictions'], baseline)
        empty = solver.apply_change_quota(baseline[:0], baseline[:0], score[:0], 0.01)
        self.assertEqual(empty['diagnostics']['status'], 'ok')
        self.assertEqual(empty['diagnostics']['actual_fraction'], 0.0)

    def test_quota_invalid_settings(self):
        base = np.zeros(2, dtype=np.int64)
        pred = np.ones(2, dtype=np.int64)
        score = np.ones(2)
        for quota in (-1, 2, np.nan, True):
            with self.assertRaises(ValueError):
                solver.apply_change_quota(pred, base, score, quota)
        with self.assertRaises(ValueError):
            solver.apply_change_quota(pred, base, score, 0.5, point_id=np.zeros(2, dtype=int))
        with self.assertRaises(ValueError):
            solver.apply_change_quota(pred, base, np.array([np.nan, 1.0]), 0.5)


class CompatibilityTests(unittest.TestCase):
    def test_python38_syntax(self):
        for filename in (Path(solver.__file__), Path(__file__)):
            ast.parse(filename.read_text(encoding='utf-8'), filename=str(filename), feature_version=8)


if __name__ == '__main__':
    print('CPU-only synthetic checks; CUDA execution and Torch 2.1 runtime are NOT tested.', flush=True)
    unittest.main(verbosity=2)
