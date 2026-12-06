"""Five synthetic CPU tests for frozen-score temperature calibration."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("score_calibration_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def data():
    labels = np.tile(np.arange(57, dtype=np.int64), 3)
    rooms = np.repeat(np.array(["room_a", "room_b", "room_c"]), 57)
    scores = np.zeros((len(labels), 57), dtype=np.float64)
    scores[np.arange(len(labels)), labels] = 2.0
    wrong = np.arange(0, len(labels), 5)
    scores[wrong, labels[wrong]] = -1.0
    scores[wrong, (labels[wrong] + 1) % 57] = 2.5
    weights = op.training_weights(labels, rooms)
    return scores, labels, rooms, weights


def direct_nll(scores, labels, weights, inverse):
    scaled = scores * inverse
    maxima = scaled.max(axis=1)
    return float(np.sum(weights * (maxima + np.log(np.exp(scaled - maxima[:, None]).sum(axis=1))
                                   - scaled[np.arange(len(labels)), labels])))


class CalibrationTest(unittest.TestCase):
    def test_interior_convex_optimum_and_derivative(self):
        scores, labels, _, weights = data()
        result = op.fit_temperature(scores, labels, weights)
        self.assertEqual(result["boundary"], "interior")
        self.assertEqual(result["iterations"], 80)
        self.assertLess(result["derivative_lower"], 0.0)
        self.assertGreater(result["derivative_upper"], 0.0)
        self.assertAlmostEqual(result["derivative_final"], 0.0, places=13)
        self.assertAlmostEqual(result["nll_after"], direct_nll(scores, labels, weights, result["inverse_temperature"]), places=13)
        self.assertAlmostEqual(result["nll_before_T1"], direct_nll(scores, labels, weights, 1.0), places=13)
        self.assertLessEqual(result["nll_after"], result["nll_before_T1"])
        step = 1e-5
        u = result["inverse_temperature"]
        numerical = (direct_nll(scores, labels, weights, u + step) - direct_nll(scores, labels, weights, u - step)) / (2 * step)
        self.assertAlmostEqual(numerical, result["derivative_final"], places=8)
        np.testing.assert_array_equal(scores.argmax(1), (scores / result["temperature"]).argmax(1))
        shift = np.arange(len(scores), dtype=np.float64)[:, None] * 0.125
        shifted = op.fit_temperature(scores + shift, labels, weights)
        self.assertAlmostEqual(result["inverse_temperature"], shifted["inverse_temperature"], places=12)

    def test_boundary_flat_and_finite_inputs(self):
        scores, labels, _, weights = data()
        perfect = np.zeros_like(scores)
        perfect[np.arange(len(labels)), labels] = 1.0
        hot = op.fit_temperature(perfect, labels, weights)
        self.assertEqual(hot["boundary"], "upper")
        self.assertEqual(hot["inverse_temperature"], 1e4)
        self.assertEqual(hot["iterations"], 0)
        wrong = -perfect
        cold = op.fit_temperature(wrong, labels, weights)
        self.assertEqual(cold["boundary"], "lower")
        self.assertEqual(cold["inverse_temperature"], 1e-4)
        self.assertEqual(cold["iterations"], 0)
        flat = op.fit_temperature(np.zeros_like(scores), labels, weights)
        self.assertEqual(flat["boundary"], "lower")
        self.assertAlmostEqual(flat["nll_after"], np.log(57), places=13)
        bad = scores.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            op.fit_temperature(bad, labels, weights)

    def test_mix_exact_alpha_zero_positive_temperature_and_zero_columns(self):
        scores, labels, _, _ = data()
        p0 = np.zeros_like(scores, dtype=np.float32)
        p0[:, 0] = 1.0
        copied = op.newmix(p0, scores, None, 0.0)
        self.assertEqual(copied.dtype, p0.dtype)
        self.assertEqual(copied.tobytes(), p0.tobytes())
        self.assertFalse(np.shares_memory(copied, p0))
        mixed = op.newmix(p0, scores, 0.0137, 0.2)
        self.assertEqual(mixed.dtype, np.float64)
        self.assertTrue(np.all(mixed[np.arange(len(labels)), labels] > 0))
        np.testing.assert_allclose(mixed.sum(1), 1.0, atol=1e-15)
        self.assertGreater(mixed[1, 1], 0.0)
        with self.assertRaisesRegex(ValueError, "temperature"):
            op.newmix(p0, scores, 0.0, 0.2)

    def test_fixed_grid_refits_only_temperature_and_callback_failure(self):
        scores, labels, rooms, weights = data()
        by_lambda = {0.01: scores.copy(), 0.1: scores.copy() * 2.0, 1.0: scores.copy() * 3.0}
        original = {key: array.copy() for key, array in by_lambda.items()}
        p0 = np.full_like(scores, 1.0 / 57.0)
        events = []
        result = op.calibrate_select(p0, by_lambda, labels, rooms, on_temperature=events.append)
        self.assertEqual(result["temperature_fit_count"], 3)
        self.assertEqual(result["timings"], events)
        self.assertEqual([row["lambda_rel"] for row in events], [0.01, 0.1, 1.0])
        self.assertTrue(all(row["seconds"] >= 0 and row["temperature"] > 0 for row in events))
        self.assertEqual(len(result["grid"]), 13)
        self.assertEqual(set(result["temp_by_lambda"]), {0.01, 0.1, 1.0})
        self.assertGreater(result["improvement"], 1e-12)
        self.assertEqual(result["lambda_rel"], 1.0)
        for row in result["grid"]:
            prob = p0 if row["lambda_rel"] is None else op.newmix(
                p0, by_lambda[row["lambda_rel"]], row["temperature"], row["alpha"])
            self.assertAlmostEqual(op.nll(prob, labels, weights), row["nll"], places=13)
        self.assertAlmostEqual(op.nll(result["oof_prob"], labels, weights), result["selected_nll"], places=13)
        for key in original:
            np.testing.assert_array_equal(by_lambda[key], original[key])
        completed = []
        def fail(event):
            completed.append(event)
            if len(completed) == 2:
                raise RuntimeError("synthetic interruption")
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            op.calibrate_select(p0, by_lambda, labels, rooms, on_temperature=fail)
        self.assertEqual(len(completed), 2)

    def test_grid_tie_canonical_baseline_and_core_proxy(self):
        scores, labels, rooms, weights = data()
        p0 = np.full_like(scores, 1.0 / 57.0, dtype=np.float32)
        flat = {value: np.zeros_like(scores) for value in (0.01, 0.1, 1.0)}
        result = op.calibrate_select(p0, flat, labels, rooms)
        self.assertEqual(result["alpha"], 0.0)
        self.assertIsNone(result["lambda_rel"])
        self.assertIsNone(result["temperature"])
        self.assertEqual(result["oof_prob"].tobytes(), p0.tobytes())
        self.assertFalse(np.shares_memory(result["oof_prob"], p0))
        self.assertTrue(all(summary["boundary"] == "lower" for summary in result["temp_by_lambda"].values()))
        for name in ("make_projection", "projection_sha256", "prepare_support", "fit", "predict_scores",
                     "training_weights", "nll"):
            self.assertIs(getattr(op, name), getattr(op._core, name))
        with self.assertRaises(ValueError):
            op.calibrate_select(p0, {0.01: scores}, labels, rooms)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
