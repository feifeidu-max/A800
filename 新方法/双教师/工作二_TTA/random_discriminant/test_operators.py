"""Five synthetic CPU-only tests for fixed random-feature ridge operators."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("random_discriminant_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def assets():
    features, labels, rooms = [], [], []
    for cls in range(57):
        for room, count in (("room_a", 2), ("room_b", 1), ("room_c", 1 + cls % 2)):
            for point in range(count):
                x = np.zeros(256, dtype=np.float64)
                x[cls] = 1.0 + 0.2 * point
                x[57] = 0.1 + 0.002 * cls
                x[58] = {"room_a": 0.03, "room_b": 0.1, "room_c": 0.2}[room]
                features.append(x)
                labels.append(cls)
                rooms.append(room)
    return np.stack(features), np.asarray(labels, dtype=np.int64), np.asarray(rooms)


def direct_fit(features, labels, rooms, lam, variant, W):
    h = features if variant == "linear" else features @ W
    if variant == "random_relu":
        h = np.maximum(h, 0.0)
    weight = op.training_weights(labels, rooms)
    y = np.eye(57, dtype=np.float64)[labels]
    gram = h.T @ (weight[:, None] * h)
    rhs = h.T @ (weight[:, None] * y)
    penalty = lam * np.trace(gram) / h.shape[1]
    return np.linalg.solve(gram + penalty * np.eye(h.shape[1]), rhs), penalty


class RandomDiscriminantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.labels, cls.rooms = assets()
        cls.W = op.make_projection()
        cls.support = op.prepare_support(cls.features, cls.labels, cls.rooms, cls.W)

    def test_projection_shared_features_and_rng_independence(self):
        np.random.seed(714)
        state_before = np.random.get_state()
        W = op.make_projection()
        state_after = np.random.get_state()
        np.testing.assert_array_equal(state_before[1], state_after[1])
        self.assertEqual(state_before[2:], state_after[2:])
        self.assertEqual(W.shape, (256, 512))
        self.assertEqual(W.dtype, np.float64)
        np.testing.assert_array_equal(W, np.random.default_rng(42).standard_normal((256, 512)))
        self.assertEqual(op.projection_sha256(W), op.projection_sha256(self.support["W"]))
        x = self.features[:3]
        np.testing.assert_array_equal(op._h_numpy(x, "linear", W), x)
        np.testing.assert_allclose(op._h_numpy(x, "random_linear", W), x @ W, rtol=0, atol=0)
        np.testing.assert_allclose(op._h_numpy(x, "random_relu", W), np.maximum(x @ W, 0), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            op.make_projection(43)

    def test_weighted_ridge_matches_direct_solution(self):
        state = op.fit(self.support, "linear", 0.1)
        expected, penalty = direct_fit(self.features, self.labels, self.rooms, 0.1, "linear", self.W)
        self.assertEqual(state["dim"], 256)
        self.assertIs(state["B"], state["coefficients"])
        self.assertEqual(state["actual_lambda"], state["lambda"])
        self.assertEqual(state["relative_residual"], state["residual"])
        self.assertEqual(state["traincount"], len(self.labels))
        self.assertLessEqual(state["relative_residual"], 1e-8)
        self.assertAlmostEqual(state["actual_lambda"], penalty, places=15)
        np.testing.assert_allclose(state["coefficients"].cpu().numpy(), expected, rtol=1e-10, atol=1e-11)
        scores = op.predict_scores(self.features[:5], state, batch_size=2)
        np.testing.assert_allclose(scores, self.features[:5] @ expected, rtol=1e-10, atol=1e-11)
        self.assertEqual(scores.dtype, np.float64)
        weights = op.training_weights(self.labels, self.rooms)
        np.testing.assert_allclose(np.bincount(self.labels, weights=weights, minlength=57), 1.0 / 57, atol=1e-15)
        relu = op.fit(self.support, "random_relu", 1.0)
        relu_expected, relu_penalty = direct_fit(self.features, self.labels, self.rooms, 1.0, "random_relu", self.W)
        self.assertEqual(relu["dim"], 512)
        self.assertLessEqual(relu["relative_residual"], 1e-8)
        self.assertAlmostEqual(relu["actual_lambda"], relu_penalty, places=12)
        np.testing.assert_allclose(relu["coefficients"].cpu().numpy(), relu_expected, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(op.predict_scores(self.features[:3], relu),
                                   np.maximum(self.features[:3] @ self.W, 0) @ relu_expected,
                                   rtol=1e-10, atol=1e-11)

    def test_whole_room_exclusion_recomputes_weights(self):
        keep = self.rooms != "room_a"
        state = op.fit(self.support, "random_linear", 1.0, exclude_room="room_a")
        expected, penalty = direct_fit(self.features[keep], self.labels[keep], self.rooms[keep],
                                       1.0, "random_linear", self.W)
        self.assertEqual(state["traincount"], int(keep.sum()))
        np.testing.assert_allclose(state["train_weights"], op.training_weights(self.labels[keep], self.rooms[keep]), rtol=0, atol=0)
        np.testing.assert_allclose(state["coefficients"].cpu().numpy(), expected, rtol=1e-10, atol=1e-11)
        self.assertAlmostEqual(state["actual_lambda"], penalty, places=13)
        for room in ("room_b", "room_c"):
            mask = (self.labels[keep] == 1) & (self.rooms[keep] == room)
            self.assertAlmostEqual(float(state["train_weights"][mask].sum()), 1.0 / 114)
        full_weights = op.training_weights(self.labels, self.rooms)
        self.assertFalse(np.allclose(full_weights[keep], state["train_weights"]))

    def test_mixing_alpha_zero_normalization_and_nll(self):
        p = np.zeros((3, 57), dtype=np.float32)
        p[:, :3] = [[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [1.0, 0.0, 0.0]]
        scores = np.zeros((3, 57), dtype=np.float64)
        scores[:, 2] = 2.0
        same = op.mix(p, scores, None, 0.0)
        self.assertEqual(same.dtype, p.dtype)
        self.assertEqual(same.tobytes(), p.tobytes())
        self.assertFalse(np.shares_memory(same, p))
        mixed = op.mix(p, scores, 1.0, 0.2)
        logits = scores - scores.max(axis=1, keepdims=True)
        softmax = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        expected = 0.8 * p.astype(np.float64) + 0.2 * softmax
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(mixed, expected, rtol=0, atol=0)
        self.assertGreater(mixed[0, 2], 0.0)
        np.testing.assert_allclose(mixed.sum(1), 1.0, atol=1e-15)
        p0 = np.full((len(self.labels), 57), 1.0 / 57, dtype=np.float64)
        weight = op.training_weights(self.labels, self.rooms)
        self.assertAlmostEqual(op.nll(p0, self.labels, weight), np.log(57), places=13)
        p0[0, 1] += p0[0, 0]
        p0[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "target probability"):
            op.nll(p0, self.labels, weight)

    def test_selection_grid_oof_ties_callbacks_and_failure(self):
        p0 = np.full((len(self.labels), 57), 1.0 / 57, dtype=np.float64)
        events = []
        result = op.select_hyperparams(self.features, p0, self.labels, self.rooms, self.support,
                                       "linear", batch_size=64, on_solve=events.append)
        self.assertEqual(result["fit_count"], 9)
        self.assertEqual(len(result["timings"]), 9)
        self.assertEqual(events, result["timings"])
        self.assertTrue(all(e["relative_residual"] <= 1e-8 and e["seconds"] >= 0 for e in events))
        self.assertEqual(len(result["grid"]), 37)
        self.assertEqual(set(result["oof_scores"]), {0.01, 0.1, 1.0})
        self.assertIsNone(result["grid"][0]["lambda_rel"])
        self.assertIsNone(result["grid"][0]["temperature"])
        weight = op.training_weights(self.labels, self.rooms)
        for item in result["grid"]:
            prob = (p0 if item["lambda_rel"] is None else
                    op.mix(p0, result["oof_scores"][item["lambda_rel"]], item["temperature"], item["alpha"]))
            self.assertAlmostEqual(op.nll(prob, self.labels, weight), item["nll"], places=14)
        self.assertAlmostEqual(op.nll(result["oof_prob"], self.labels, weight), result["selected_nll"], places=14)
        self.assertGreater(result["improvement"], 1e-12)
        completed = []
        def stop(event):
            completed.append(event)
            if len(completed) == 2:
                raise RuntimeError("synthetic interruption")
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            op.select_hyperparams(self.features, p0, self.labels, self.rooms, self.support, "linear", on_solve=stop)
        self.assertEqual(len(completed), 2)
        flat = np.zeros_like(self.features)
        flat[:, 0] = 1.0
        flat_support = op.prepare_support(flat, self.labels, self.rooms, self.W)
        tie = op.select_hyperparams(flat, p0, self.labels, self.rooms, flat_support, "linear")
        self.assertEqual(tie["alpha"], 0.0)
        self.assertIsNone(tie["lambda_rel"])
        self.assertIsNone(tie["temperature"])
        self.assertEqual(tie["oof_prob"].tobytes(), p0.tobytes())


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
