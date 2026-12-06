"""Isolated CPU unit tests; run with python -I -X utf8 -B this_file.py."""

import ast
import importlib.util
import json
import pickle
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np


MODULE_PATH = Path(__file__).resolve().with_name("reliability_sampling.py")
SPEC = importlib.util.spec_from_file_location("reliability_sampling", MODULE_PATH)
rs = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rs
SPEC.loader.exec_module(rs)


def evidence(scenes=(), classes=(), bins=(), correct=(), authorized=()):
    return rs.CorrectnessEvidence(scenes, classes, bins, correct, authorized)


def empty_evidence():
    return evidence()


class CompatibilityTests(unittest.TestCase):
    def test_python38_grammar(self):
        for path in (MODULE_PATH, Path(__file__).resolve()):
            with self.subTest(path=path):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=8)

    def test_frozen_slotted_records_pickle_roundtrip(self):
        records = evidence([0, 1], [0, 0], [0, 0], [1, 0], [True, True])
        model = rs.fit_reliability(records, records)
        summary = rs.aggregate_exposure([0], [0], [0], [0.5], [True], [True], ["support"])
        state = rs.epoch_sampling_state([0], [1], summary)
        for record in (records, model, summary, state):
            with self.subTest(record=type(record).__name__):
                self.assertFalse(hasattr(record, "__dict__"))
                self.assertEqual(pickle.loads(pickle.dumps(record)), record)


class ReliabilityTests(unittest.TestCase):
    def test_eight_bin_encoding(self):
        agreement = np.repeat([False, True], 4)
        semantic = np.tile(np.repeat([False, True], 2), 2)
        instance = np.tile([False, True], 4)
        np.testing.assert_array_equal(rs.evidence_bins(agreement, semantic, instance), np.arange(8))
        self.assertEqual(rs.evidence_bins(True, False, True), 5)
        with self.assertRaises(ValueError):
            rs.evidence_bins(True, False, None)

    def test_hierarchical_shrinkage_and_empty_class_bin_fallback(self):
        prior = evidence([0, 1], [0, 0], [0, 1], [1, 0], [True, True])
        labeled = evidence([2, 3], [7, 7], [0, 0], [0, 1], [True, True])
        model = rs.fit_reliability(prior, labeled)
        self.assertAlmostEqual(model.global_prior, 0.5)
        self.assertFalse(model.global_is_fallback)
        self.assertEqual(model.bin_scene_counts, (1, 1, 0, 0, 0, 0, 0, 0))
        np.testing.assert_allclose(model.bin_prior, [0.6, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(model.score(7, 0), (1 + 4 * 0.6) / 6)
        self.assertAlmostEqual(model.score(7, 1), 0.4)
        self.assertAlmostEqual(model.score(99, 0), 0.6)
        self.assertAlmostEqual(model.score(99, 7), 0.5)
        np.testing.assert_allclose(model.score([7, 99, 7], [0, 0, 1]), [(1 + 2.4) / 6, 0.6, 0.4])

    def test_global_and_shared_priors_are_scene_equal(self):
        prior = evidence([0, 0, 0, 1], [0, 1, 2, 0], [0, 0, 1, 0],
                         [1, 1, 1, 0], [True] * 4)
        model = rs.fit_reliability(prior, empty_evidence())
        self.assertAlmostEqual(model.global_prior, 0.5)
        self.assertEqual(model.bin_scene_counts[:2], (2, 1))
        self.assertAlmostEqual(model.bin_prior[0], 0.5)
        self.assertAlmostEqual(model.bin_prior[1], 0.6)

    def test_million_repeated_points_do_not_outvote_an_independent_scene(self):
        count = 1_000_000
        scenes = np.zeros(count + 1, dtype=np.int64)
        scenes[-1] = 1
        classes = np.zeros(count + 1, dtype=np.int64)
        bins = np.zeros(count + 1, dtype=np.int64)
        correct = np.ones(count + 1, dtype=bool)
        correct[-1] = False
        authorized = np.ones(count + 1, dtype=bool)
        records = evidence(scenes, classes, bins, correct, authorized)
        model = rs.fit_reliability(records, records)
        self.assertEqual(model.prior_records_used, count + 1)
        self.assertEqual(model.bin_scene_counts[0], 2)
        self.assertAlmostEqual(model.global_prior, 0.5)
        self.assertAlmostEqual(model.bin_prior[0], 0.5)
        self.assertAlmostEqual(model.score(0, 0), 0.5)

    def test_unknown_and_unauthorized_are_skipped_not_negative(self):
        prior = evidence([0, 1, 2, 3], [0] * 4, [0] * 4,
                         [1, None, 0, 0], [True, True, False, False])
        labeled = evidence([4, 5, 6], [5] * 3, [0] * 3,
                           [1, None, 0], [True, True, False])
        model = rs.fit_reliability(prior, labeled)
        self.assertEqual((model.prior_records_used, model.class_records_used), (1, 1))
        self.assertEqual(model.global_prior, 1.0)
        self.assertEqual(model.score(5, 0), 1.0)

    def test_fully_empty_prior_requires_explicit_fallback(self):
        unknown = evidence([0], [0], [0], [None], [True])
        labeled = evidence([1], [8], [0], [1], [True])
        with self.assertRaisesRegex(ValueError, "fallback_prior"):
            rs.fit_reliability(unknown, labeled)
        model = rs.fit_reliability(unknown, labeled, fallback_prior=0.35)
        self.assertTrue(model.global_is_fallback)
        self.assertEqual(model.global_prior, 0.35)
        self.assertAlmostEqual(model.score(99, 0), 0.35)
        self.assertAlmostEqual(model.score(8, 0), 0.35)

    def test_class_bin_needs_a_known_negative_before_fitting(self):
        prior = evidence([0, 1], [0, 0], [0, 1], [0, 1], [True, True])
        positives = evidence([2, 3, 4], [7, 7, 7], [0, 0, 0],
                             [1, 1, None], [True, True, True])
        model = rs.fit_reliability(prior, positives)
        self.assertAlmostEqual(model.bin_prior[0], 0.4)
        self.assertAlmostEqual(model.score(7, 0), 0.4)
        with_negative = evidence([2, 3, 4], [7, 7, 7], [0, 0, 0],
                                 [1, 1, 0], [True, True, True])
        fitted = rs.fit_reliability(prior, with_negative)
        self.assertAlmostEqual(fitted.score(7, 0), (2 + 4 * 0.4) / 7)

    def test_semantic_only_is_shared_and_does_not_guess_instance_bit(self):
        prior = evidence([0, 1], [0, 0], [0, 1], [1, 0], [True, True])
        labeled = evidence([2], [7], [0], [1], [True])
        model = rs.fit_reliability(prior, labeled)
        self.assertAlmostEqual(model.score_semantic_only(0), 0.5)
        self.assertNotEqual(model.score_semantic_only(0), model.bin_prior[0])
        self.assertAlmostEqual(model.score_semantic_only(3), model.global_prior)
        with self.assertRaises(ValueError):
            model.score(7, None)
        with self.assertRaises(ValueError):
            model.score_semantic_only(4)

    def test_pseudo_weight_replaces_old_noise_factor(self):
        reliability = np.array([0.0, 0.5, 1.0])
        class_weight = np.array([2.0, 2.0, 2.0])
        old_h_noise = 0.2
        result = rs.raw_pseudo_weight(reliability, class_weight)
        np.testing.assert_allclose(result, [0.5, 1.25, 2.0])
        self.assertFalse(np.allclose(result, class_weight * old_h_noise))
        self.assertFalse(np.allclose(result, result * old_h_noise))
        self.assertEqual(rs.raw_pseudo_weight(1.0), 1.0)
        self.assertEqual(rs.raw_pseudo_weight(0.0), 0.25)
        with self.assertRaises(TypeError):
            rs.raw_pseudo_weight(0.5, 2.0, noise=0.2)

    def test_invalid_correctness_and_invalid_ids_are_rejected(self):
        for invalid in (-1, 2, float("nan"), float("inf"), "0"):
            with self.subTest(correct=invalid), self.assertRaises(ValueError):
                rs.fit_reliability(evidence([0], [0], [0], [invalid], [False]), empty_evidence(),
                                   fallback_prior=0.5)
        invalid_records = [
            evidence([-1], [0], [0], [1], [True]),
            evidence([0], [-1], [0], [1], [True]),
            evidence([0], [0], [-1], [1], [True]),
            evidence([0], [0], [8], [1], [True]),
            evidence([0], [0], [0], [1], [1]),
            evidence([float("nan")], [0], [0], [1], [True]),
        ]
        for records in invalid_records:
            with self.subTest(records=records), self.assertRaises(ValueError):
                rs.fit_reliability(records, empty_evidence(), fallback_prior=0.5)

    def test_invalid_reliability_and_weights_are_rejected(self):
        for value in (-1.0, 1.01, float("nan"), float("inf")):
            with self.subTest(reliability=value), self.assertRaises(ValueError):
                rs.raw_pseudo_weight(value)
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(weight=value), self.assertRaises(ValueError):
                rs.raw_pseudo_weight(0.5, value)
        for value in (-1.0, 1.01, float("nan")):
            with self.subTest(fallback=value), self.assertRaises(ValueError):
                rs.fit_reliability(empty_evidence(), empty_evidence(), fallback_prior=value)


class ExposureSamplingTests(unittest.TestCase):
    def test_exposure_uses_valid_trusted_sources_and_joint_cap(self):
        summary = rs.aggregate_exposure(
            [8, 3, 6],
            ["x", "x", "x", "x", "x", "y", "y", "z", "w"],
            [8, 8, 8, 8, 8, 8, 3, 6, 6],
            [0.6, 0.6, 100, 100, 100, 0.25, 2, 0.3, 100],
            [True, True, True, False, True, True, True, True, True],
            [True, True, True, True, False, True, True, True, True],
            ["support", "anchor", "pseudo", "support", "anchor", "support", "anchor", "support", "pseudo"],
        )
        self.assertEqual(summary.class_ids, (8, 3, 6))
        np.testing.assert_allclose(summary.support, [0.75, 0.0, 0.3])
        np.testing.assert_allclose(summary.anchor, [0.5, 1.0, 0.0])
        np.testing.assert_allclose(summary.total, [1.25, 1.0, 0.3])

    def test_repeated_source_must_be_capped_after_worker_records_are_gathered(self):
        together = rs.aggregate_exposure([1], ["same", "same"], [1, 1], [0.75, 0.75],
                                         [True, True], [True, True], ["support", "support"])
        one_worker = rs.aggregate_exposure([1], ["same"], [1], [0.75], [True], [True], ["support"])
        self.assertEqual(together.total, (1.0,))
        self.assertGreater(2 * one_worker.total[0], together.total[0])

    def test_empty_exposure_has_all_requested_classes(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            summary = rs.aggregate_exposure([2, 1], [], [], [], [], [], [])
        self.assertEqual(summary.class_ids, (2, 1))
        self.assertEqual(summary.total, (0.0, 0.0))

    def test_coldstart_preserves_base_and_draws_without_replacement(self):
        state = rs.epoch_sampling_state([10, 20, 30], [0.6, 0.3, 0.1])
        np.testing.assert_allclose(state.probabilities, [0.6, 0.3, 0.1])
        self.assertIsNone(state.exposure)
        self.assertEqual(state.multipliers, (1.0, 1.0, 1.0))
        draw = rs.sample_classes(state, 3, seed=10)
        self.assertEqual(len(draw), 3)
        self.assertEqual(set(draw), {10, 20, 30})
        self.assertEqual(len(rs.sample_classes(state, 0, seed=10)), 0)
        with self.assertRaises(ValueError):
            rs.sample_classes(state, 4, seed=10)

    def test_zero_base_probability_stays_zero(self):
        state = rs.epoch_sampling_state([0, 1, 2], [0.7, 0.3, 0.0])
        self.assertEqual(state.probabilities[2], 0.0)
        self.assertEqual(set(rs.sample_classes(state, 2, seed=1)), {0, 1})
        with self.assertRaises(ValueError):
            rs.sample_classes(state, 3, seed=1)

    def test_unrepresentable_base_distribution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unrepresentable"):
            rs.epoch_sampling_state([0, 1], [np.nextafter(0.0, 1.0), 1e308])

    def test_constant_exposure_preserves_nonuniform_baseline(self):
        summary = rs.aggregate_exposure([0, 1, 2], [0, 1, 2], [0, 1, 2], [1, 1, 1],
                                        [True] * 3, [True] * 3, ["support"] * 3)
        state = rs.epoch_sampling_state([0, 1, 2], [0.7, 0.2, 0.1], summary)
        np.testing.assert_allclose(state.multipliers, [1, 1, 1])
        np.testing.assert_allclose(state.probabilities, [0.7, 0.2, 0.1])

    def test_low_exposure_priority_multiplier_and_empirical_draws(self):
        summary = rs.aggregate_exposure([0, 1, 2], [1, 2], [1, 2], [9, 99],
                                        [True, True], [True, True], ["support", "anchor"], cap=100)
        state = rs.epoch_sampling_state([0, 1, 2], [0.1, 0.6, 0.3], summary)
        priority = 1 / np.sqrt(np.array([0.0, 9.0, 99.0]) + 1)
        expected_multiplier = np.clip(priority / priority.mean(), 0.5, 2.0)
        expected_probability = np.array([0.1, 0.6, 0.3]) * expected_multiplier
        expected_probability /= expected_probability.sum()
        np.testing.assert_allclose(state.multipliers, expected_multiplier)
        np.testing.assert_allclose(state.probabilities, expected_probability)
        self.assertGreater(state.probabilities[0], state.base_probabilities[0])
        self.assertLess(state.probabilities[2], state.base_probabilities[2])
        rng = np.random.default_rng(1920)
        draws = [rs.sample_classes(state, 1, seed=rng)[0] for _ in range(3000)]
        frequency = np.mean(np.asarray(draws) == 0)
        self.assertLess(abs(frequency - expected_probability[0]), 0.04)
        self.assertGreater(frequency, state.base_probabilities[0] + 0.1)

    def test_seed_is_deterministic(self):
        state = rs.epoch_sampling_state([0, 1, 2, 3], [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_array_equal(rs.sample_classes(state, 3, seed=43),
                                      rs.sample_classes(state, 3, seed=43))
        with self.assertRaises(ValueError):
            rs.sample_classes(state, -1, seed=43)
        with self.assertRaises(ValueError):
            rs.sample_classes(state, 1.5, seed=43)

    def test_epoch_state_is_deeply_immutable_and_json_roundtrips(self):
        state = rs.epoch_sampling_state([0, 1], [0.25, 0.75])
        with self.assertRaises(FrozenInstanceError):
            state.probabilities = (0.5, 0.5)
        with self.assertRaises(TypeError):
            state.probabilities[0] = 0.5
        payload = state.to_payload()
        restored = rs.EpochSamplingState.from_payload(json.loads(json.dumps(payload)))
        self.assertEqual(restored, state)
        payload["probabilities"][0] = 0.9
        self.assertEqual(state.probabilities[0], 0.25)
        original = [0.25, 0.75]
        constructed = rs.EpochSamplingState([0, 1], original, original, [1, 1], None)
        original[0] = 0.9
        self.assertEqual(constructed.probabilities[0], 0.25)

    def test_rejects_invalid_exposure_and_sampling_inputs(self):
        def aggregate(weight=1.0, cap=1.0, valid=True, trusted=True, source=0, label=0, kind="support"):
            return rs.aggregate_exposure([0, 1], [source], [label], [weight], [valid], [trusted], [kind], cap=cap)

        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(weight=value), self.assertRaises(ValueError):
                aggregate(weight=value, valid=False)
        for value in (-1.0, 0.0, float("nan"), float("inf")):
            with self.subTest(cap=value), self.assertRaises(ValueError):
                aggregate(cap=value)
        for kwargs in ({"source": -1}, {"source": float("nan")}, {"label": -1},
                       {"label": 2}, {"valid": 1}, {"trusted": 1}, {"kind": "unknown"},
                       {"kind": -1}, {"kind": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                aggregate(**kwargs)
        for base in ([-1, 2], [float("nan"), 1], [float("inf"), 1], [0, 0]):
            with self.subTest(base=base), self.assertRaises(ValueError):
                rs.epoch_sampling_state([0, 1], base)
        with self.assertRaises(ValueError):
            rs.epoch_sampling_state([0, 0], [0.5, 0.5])
        with self.assertRaises(ValueError):
            rs.epoch_sampling_state([1, 0], [0.5, 0.5], aggregate())
        with self.assertRaises(ValueError):
            rs.epoch_sampling_state([0, 1], [0.5, 0.5],
                                    rs.ExposureSummary((0, 1), (0, 0), (0, 0), (0, float("nan"))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
