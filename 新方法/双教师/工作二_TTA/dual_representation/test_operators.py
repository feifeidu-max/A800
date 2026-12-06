"""Synthetic CPU-only checks for fixed dual-representation operators."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("dual_representation_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def data():
    labels = np.tile(np.arange(57, dtype=np.int64), 2)
    rooms = np.repeat(np.array(["room_a", "room_b"]), 57)
    raw = np.zeros((len(labels), 57), dtype=np.float64)
    raw[np.arange(len(labels)), labels] = 2.0
    return np.full(raw.shape, 1.0 / 57, dtype=np.float32), raw, labels, rooms


class OperatorsTest(unittest.TestCase):
    def test_grid_control_and_equal_head_tie(self):
        p, scores, labels, rooms = data()
        result = op.select_mixture(p, scores, scores, labels, rooms, 1.0, 1.0)
        expected = {(0.0, None)} | {(a, b) for a in (0.05, 0.1, 0.2, 0.4) for b in (0.0, 1.0, 0.5)}
        self.assertEqual({(r["alpha"], r["beta"]) for r in result["grid"]}, expected)
        self.assertEqual(len(result["grid"]), 13)
        self.assertEqual(len(result["single_grid"]), 9)
        self.assertEqual({(r["alpha"], r["beta"]) for r in result["single_grid"]},
                         {pair for pair in expected if pair[1] != 0.5})
        self.assertEqual(result["mix_tuple"], (0.4, 0.0))
        self.assertEqual(result["single_tuple"], result["mix_tuple"])
        self.assertEqual((result["fit_count"], result["temperature_fit_count"]), (0, 0))
        weights = op.training_weights(labels, rooms)
        for row in result["grid"]:
            prob = op.mix_probability(p, scores, scores, 1.0, 1.0, row["alpha"], row["beta"])
            self.assertEqual(row["nll"], op.nll(prob, labels, weights))
        for name in ("mix", "single"):
            self.assertEqual(result[name + "_nll"], op.nll(result[name + "_oof_prob"], labels, weights))
            self.assertEqual(result[name + "_improvement"], result["baseline_nll"] - result[name + "_nll"])

    def test_exact_source_and_sealed_endpoints(self):
        p, raw, labels, _ = data()
        relu = -raw
        for dtype in (np.float32, np.float64):
            source = p.astype(dtype)
            out = op.mix_probability(source, raw, relu, 0.13, 2.3, 0.0, None)
            self.assertEqual(out.dtype, source.dtype)
            self.assertEqual(out.tobytes(), source.tobytes())
            self.assertFalse(np.shares_memory(out, source))
            for alpha in (0.05, 0.1, 0.2, 0.4):
                for beta, scores, temperature in ((0.0, raw, 0.13), (1.0, relu, 2.3)):
                    actual = op.mix_probability(source, raw, relu, 0.13, 2.3, alpha, beta)
                    sealed = op._core.newmix(source, scores, temperature, alpha)
                    self.assertEqual(actual.tobytes(), sealed.tobytes())
        mixed = op.mix_probability(p, raw, relu, 0.13, 2.3, 0.2, 0.5)
        self.assertEqual(mixed.dtype, np.float64)
        np.testing.assert_allclose(mixed.sum(axis=1), 1.0, rtol=0, atol=2e-16)
        self.assertEqual(mixed.astype(np.float32).argmax(axis=1).shape, labels.shape)
        source = np.zeros((1, 57), dtype=np.float64)
        source[0, 2] = 1.0
        a = np.zeros_like(source)
        b = np.zeros_like(source)
        a[0, 0] = np.log(2.0)
        b[0, 1] = np.log(3.0)
        actual = op.mix_probability(source, a, b, 1.0, 1.0, 0.2, 0.5)
        expected = np.full((1, 57), 0.1 / 58.0 + 0.1 / 59.0)
        expected[0, 0] += 0.1 / 58.0
        expected[0, 1] += 0.2 / 59.0
        expected[0, 2] += 0.8
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)

    def test_ties_and_source_fallback(self):
        p, scores, labels, rooms = data()
        flat = np.zeros_like(scores)
        result = op.select_mixture(p, flat, flat, labels, rooms, 1.0, 1.0)
        self.assertEqual(result["mix_tuple"], (0.0, None))
        self.assertEqual(result["single_tuple"], (0.0, None))
        self.assertEqual(result["mix_oof_prob"].tobytes(), p.tobytes())
        self.assertEqual(result["single_oof_prob"].tobytes(), p.tobytes())
        baseline = 1.0
        source = {"alpha": 0.0, "beta": None, "nll": baseline}
        row = lambda a, b, n: {"alpha": a, "beta": b, "nll": n}
        self.assertIs(op._winner([source, row(0.05, 0.0, baseline - 5e-13)], baseline), source)
        grid = [source, row(0.2, 0.0, 0.5), row(0.1, 0.5, 0.5 + 5e-13),
                row(0.1, 1.0, 0.5 + 5e-13), row(0.1, 0.0, 0.5 + 5e-13)]
        self.assertEqual((op._winner(grid, baseline)["alpha"], op._winner(grid, baseline)["beta"]), (0.1, 0.0))
        self.assertEqual(op._winner(grid[:-1], baseline)["beta"], 1.0)

    def test_class_room_point_weights(self):
        labels = np.concatenate([np.arange(57), np.array([0, 0, 0])]).astype(np.int64)
        rooms = np.array(["a"] * 57 + ["a", "b", "b"])
        weights = op.training_weights(labels, rooms)
        self.assertIs(op.training_weights, op._core.training_weights)
        self.assertIs(op.nll, op._core.nll)
        np.testing.assert_allclose(weights[[0, 57, 58, 59]], np.full(4, 1.0 / (57 * 4)), rtol=0, atol=0)
        self.assertAlmostEqual(weights[1], 1.0 / 57)
        self.assertAlmostEqual(weights.sum(), 1.0)

    def test_invalid_inputs_rejected(self):
        p, raw, labels, rooms = data()
        bad_p = p.copy()
        bad_p[0, 0] = np.nan
        unnormalized = p.copy()
        unnormalized[0, 0] = 0.5
        bad_scores = raw.copy()
        bad_scores[0, 0] = np.inf
        for source, s, t, alpha, beta in (
                (bad_p, raw, 1.0, 0.2, 0.5), (unnormalized, raw, 1.0, 0.2, 0.5),
                (p.astype(np.float16), raw, 1.0, 0.2, 0.5), (p, raw.astype(np.float32), 1.0, 0.2, 0.5),
                (p, bad_scores, 1.0, 0.2, 0.5), (p, raw, 0.0, 0.0, None),
                (p, raw, np.inf, 0.2, 0.0), (p, raw, 1.0, 0.0, 0.0),
                (p, raw, 1.0, 0.2, None), (p, raw, 1.0, 1.1, 0.5)):
            with self.subTest(alpha=alpha, beta=beta, temperature=t), self.assertRaises(ValueError):
                op.mix_probability(source, s, raw, t, 1.0, alpha, beta)
        for invalid_labels in (labels[:-1], np.full_like(labels, 57), labels.astype(np.float64)):
            with self.assertRaises(ValueError):
                op.select_mixture(p, raw, raw, invalid_labels, rooms, 1.0, 1.0)
        with self.assertRaises(ValueError):
            op.select_mixture(p, raw, raw, labels, rooms[:-1], 1.0, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
