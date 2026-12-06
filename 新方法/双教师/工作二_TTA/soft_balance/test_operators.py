"""Four real-NumPy/PyTorch CPU checks using only synthetic inputs."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

spec = importlib.util.spec_from_file_location("soft_balance_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


class SoftBalanceTest(unittest.TestCase):
    def test_balanced_source_has_unit_weights(self):
        q = np.full((7, 57), 1.0 / 57.0, dtype=np.float64)
        result = op.build_weights(q)
        self.assertEqual(set(result), {"pi", "class_weight", "point_weight", "diagnostics"})
        for key, shape in (("pi", (57,)), ("class_weight", (57,)), ("point_weight", (7,))):
            self.assertEqual(result[key].dtype, np.float64)
            self.assertEqual(result[key].shape, shape)
        np.testing.assert_allclose(result["pi"], 1.0 / 57.0, rtol=0, atol=1e-15)
        np.testing.assert_allclose(result["class_weight"], 1.0, rtol=0, atol=0)
        np.testing.assert_allclose(result["point_weight"], 1.0, rtol=0, atol=0)
        self.assertEqual(result["diagnostics"]["point_weight"]["mean"], 1.0)

    def test_minority_soft_weights_fixed_formula_and_normalization(self):
        q = np.zeros((5, 57), dtype=np.float64)
        q[:, 0] = [0.95, 0.8, 0.6, 0.3, 0.1]
        q[:, 1] = 1.0 - q[:, 0]
        q_before = q.copy()
        result = op.build_weights(q)
        pi = q.mean(axis=0)
        a = np.minimum(2.0, np.sqrt((pi.max() + 1e-6) / (pi + 1e-6)))
        r = q @ a
        np.testing.assert_array_equal(q, q_before)
        np.testing.assert_allclose(result["pi"], pi, rtol=0, atol=0)
        np.testing.assert_allclose(result["class_weight"], a, rtol=0, atol=0)
        np.testing.assert_allclose(result["point_weight"], r / r.mean(), rtol=0, atol=0)
        self.assertGreater(result["class_weight"][1], result["class_weight"][0])
        self.assertTrue(np.all((result["class_weight"] >= 1.0) & (result["class_weight"] <= 2.0)))
        self.assertAlmostEqual(float(result["point_weight"].mean()), 1.0, places=15)
        self.assertGreater(result["point_weight"][-1], result["point_weight"][0])
        diagnostics = result["diagnostics"]["point_weight"]
        self.assertEqual(diagnostics["min"], float(result["point_weight"].min()))
        self.assertEqual(diagnostics["max"], float(result["point_weight"].max()))
        self.assertEqual(set(diagnostics["quantiles"]), {"0", "0.25", "0.5", "0.75", "1"})

    def test_missing_classes_zero_support_and_input_validation(self):
        q = np.zeros((4, 57), dtype=np.float32)
        q[:, 5] = 1.0
        original = q.tobytes()
        result = op.build_weights(q)
        self.assertEqual(q.tobytes(), original)
        self.assertEqual(result["pi"][5], 1.0)
        self.assertEqual(np.count_nonzero(result["pi"]), 1)
        self.assertEqual(result["class_weight"][5], 1.0)
        self.assertTrue(np.all(result["class_weight"][np.arange(57) != 5] == 2.0))
        np.testing.assert_array_equal(result["point_weight"], np.ones(4))
        for invalid in (np.zeros((1, 57)), np.zeros((0, 57)), np.ones((2, 56)),
                        np.full((1, 57), np.nan), np.full((1, 57), -0.1)):
            with self.assertRaises(ValueError):
                op.build_weights(invalid)

    def test_unbalanced_fragments_and_norm_proxy_adam(self):
        q = np.zeros((4, 57), dtype=np.float64)
        q[:, 0] = [1.0, 0.9, 0.4, 0.1]
        q[:, 1] = 1.0 - q[:, 0]
        s = op.build_weights(q)["point_weight"]
        indices = [np.array([0, 1, 2], dtype=np.int64),
                   np.array([1], dtype=np.int64),
                   np.array([1, 2, 3], dtype=np.int64)]
        counts = np.array([1, 3, 2, 1], dtype=np.int64)
        weights = op.fragment_weights(indices, counts, s)
        self.assertEqual(len(weights), len(indices))
        for index, weight in zip(indices, weights):
            self.assertEqual(weight.dtype, np.float64)
            np.testing.assert_array_equal(weight, s[index] / (len(s) * counts[index]))
        self.assertAlmostEqual(sum(float(weight.sum()) for weight in weights), 1.0, places=15)
        recovered = np.zeros(len(s), dtype=np.float64)
        for index, weight in zip(indices, weights):
            np.add.at(recovered, index, weight)
        np.testing.assert_allclose(recovered, s / len(s), rtol=0, atol=1e-16)
        self.assertNotAlmostEqual(float(weights[0].sum()), float(weights[1].sum()))
        with self.assertRaisesRegex(ValueError, "counts do not match"):
            op.fragment_weights(indices, np.array([1, 2, 2, 1], dtype=np.int64), s)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            op.fragment_weights(indices, counts, s * 2.0)

        self.assertIs(op.snapshot_model, op._norm_core.snapshot_model)
        self.assertIs(op.restore_model, op._norm_core.restore_model)
        self.assertIs(op.configure, op._norm_core.configure)
        self.assertIs(op.norm_module_counts, op._norm_core.norm_module_counts)
        self.assertIs(op.entropy_weighted, op._norm_core.entropy_weighted)
        self.assertIs(op.state_fingerprint, op._norm_core.state_fingerprint)
        torch.manual_seed(3)
        model = nn.Sequential(nn.BatchNorm1d(3), nn.LayerNorm(3), nn.Linear(3, 2))
        source = op.state_fingerprint(model)
        snapshot = op.snapshot_model(model)
        try:
            names, params = op.configure(model)
            self.assertEqual(names, ["0.weight", "0.bias", "1.weight", "1.bias"])
            self.assertEqual(op.norm_module_counts(model), {"BatchNorm1d": 1, "LayerNorm": 1})
            for rate in (0.0, 0.0005, 0.001):
                optimizer = op.make_optimizer(params, rate)
                self.assertEqual(optimizer.defaults["lr"], rate)
                self.assertEqual(optimizer.param_groups[0]["lr"], rate)
                self.assertEqual(optimizer.defaults["betas"], (0.9, 0.999))
                self.assertEqual(optimizer.defaults["eps"], 1e-8)
                self.assertEqual(optimizer.defaults["weight_decay"], 0.0)
                self.assertFalse(optimizer.state)
                optimizer.zero_grad()
                x = torch.tensor([[1.0, 2.0, 0.3], [0.3, -0.5, 1.0]])
                op.entropy_weighted(model(x), torch.tensor([0.5, 0.5])).backward()
                self.assertGreater(sum(float(p.grad.norm()) for p in params if p.grad is not None), 0.0)
                before = op.state_fingerprint(model)
                optimizer.step()
                after = op.state_fingerprint(model)
                self.assertTrue(optimizer.state)
                self.assertEqual(before["buffers"], after["buffers"])
                self.assertEqual(before["non_norm_parameters"], after["non_norm_parameters"])
                if rate == 0.0:
                    self.assertEqual(before["parameters"], after["parameters"])
                else:
                    self.assertNotEqual(before["parameters"], after["parameters"])
            for bad in (True, 0.01, float("nan")):
                with self.assertRaises(ValueError):
                    op.make_optimizer(params, bad)
        finally:
            op.restore_model(model, snapshot)
        self.assertEqual(source, op.state_fingerprint(model))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
