"""Synthetic CPU tests; run explicitly with Python -I test_operators.py."""
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("shrinkage_operators", str(Path(__file__).with_name("operators.py")))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def data():
    rng = np.random.default_rng(902)
    y = np.tile(np.arange(57, dtype=np.int64), 3)
    r = np.repeat(np.array(["room_a", "room_b", "room_c"]), 57)
    y = np.concatenate((y, np.arange(10, dtype=np.int64)))
    r = np.concatenate((r, np.repeat("room_b", 10)))
    x = rng.normal(size=(len(y), 256)) + y[:, None] * 0.02
    return x, y, r


def reference(x, y, r):
    # Independently average points within each class-room, then rooms within class.
    mu = np.zeros((57, 256), dtype=np.float64)
    sw = np.zeros((256, 256), dtype=np.float64)
    for cls in range(57):
        room_ids = np.unique(r[y == cls])
        for room in room_ids:
            mu[cls] += x[(y == cls) & (r == room)].mean(axis=0) / len(room_ids)
        for room in room_ids:
            delta = x[(y == cls) & (r == room)] - mu[cls]
            sw += (delta.T @ delta) / (57 * len(room_ids) * len(delta))
    return mu, sw, np.trace(sw) / 256


class OperatorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.x, cls.y, cls.r = data()

    def test_oof_fold_statistics_scores_and_solve_count(self):
        x, y, r = self.x, self.y, self.r
        events, checks = [], []
        real_solve = torch.linalg.solve
        with mock.patch.object(torch.linalg, "solve", wraps=real_solve) as solves:
            result = op.fit_oof(x, y, r, on_solve=events.append, check=lambda: checks.append(1))
        self.assertEqual(solves.call_count, 9)
        self.assertEqual(result["fit_count"], 9)
        self.assertEqual(len(events), 9)
        self.assertEqual(len(checks), 12)
        self.assertEqual(result["fold_mu"].shape, (3, 57, 256))
        self.assertEqual(result["fold_residual"].shape, (3, 3))
        self.assertEqual(result["fold_mu"].dtype, np.float64)
        for i, room in enumerate(result["fold_rooms"]):
            keep = r != room
            mu, sw, tau = reference(x[keep], y[keep], r[keep])
            np.testing.assert_allclose(result["fold_mu"][i], mu, rtol=1e-13, atol=1e-13)
            self.assertEqual(result["fold_train_count"][i], keep.sum())
            self.assertAlmostEqual(result["fold_tau"][i], tau, places=13)
            for j, rho in enumerate(op.RHOS):
                system = (1 - rho) * sw + rho * tau * np.eye(256)
                b = np.linalg.solve(system, mu.T)
                bias = -np.sum(mu * b.T, axis=1) / 2
                expected = x[~keep] @ b + bias
                np.testing.assert_allclose(result["scores_by_rho"][rho][~keep], expected, rtol=2e-9, atol=2e-9)
                self.assertLessEqual(result["fold_residual"][i, j], 1e-8)
                self.assertEqual(events[i * 3 + j]["rho"], rho)
                self.assertEqual(events[i * 3 + j]["room"], room)
        altered = x.copy()
        altered[r == "room_a"] += 50
        changed = op.fit_oof(altered, y, r)
        np.testing.assert_array_equal(result["fold_mu"][0], changed["fold_mu"][0])
        self.assertEqual(result["fold_tau"][0], changed["fold_tau"][0])

    def test_final_system_and_isotropic_nearest_mean(self):
        x, y, r = self.x, self.y, self.r
        mu, sw, tau = reference(x, y, r)
        for rho in op.RHOS:
            state = op.fit_final(x, y, r, rho)
            self.assertTrue(state["fitted"])
            self.assertEqual(state["B"].dtype, np.float64)
            np.testing.assert_allclose(state["mu"], mu, rtol=1e-13, atol=1e-13)
            self.assertAlmostEqual(state["tau"], tau, places=13)
            system = (1 - rho) * sw + rho * tau * np.eye(256)
            residual = np.linalg.norm(system @ state["B"] - mu.T) / np.linalg.norm(mu)
            self.assertLessEqual(residual, 1e-8)
            self.assertLessEqual(state["residual"], 1e-8)
            expected_bias = -np.sum(mu * state["B"].T, axis=1) / 2
            np.testing.assert_allclose(state["bias"], expected_bias, rtol=1e-13, atol=1e-13)
            scores = op.predict_scores(x[:17], state, batch_size=4)
            np.testing.assert_allclose(scores, x[:17] @ state["B"] + expected_bias, rtol=1e-13, atol=1e-12)
            self.assertEqual(op.predict_scores(x[:0], state).shape, (0, 57))
            if rho == 1:
                nearest = np.argmin(((x[:17, None, :] - mu[None, :, :]) ** 2).sum(axis=2), axis=1)
                np.testing.assert_array_equal(scores.argmax(axis=1), nearest)

    def test_different_from_no_bias_ridge(self):
        # In one dimension the nearest center to 1.2 is 1, but an unbiased
        # ridge readout chooses the largest positive center, 3.
        y = np.repeat(np.arange(57), 4)
        rooms = np.tile(np.array(["a", "a", "b", "b"]), 57)
        centers = np.concatenate(([1.0, 3.0], -np.arange(1.0, 56.0)))
        x = np.zeros((len(y), 256), dtype=np.float64)
        x[:, 0] = centers[y]
        x[:, 1] = np.tile([-0.1, 0.1, -0.1, 0.1], 57)
        state = op.fit_final(x, y, rooms, 1.0)
        query = np.zeros((1, 256), dtype=np.float64)
        query[0, 0] = 1.2
        self.assertEqual(int(op.predict_scores(query, state).argmax()), 0)
        w = op.calibration.training_weights(y, rooms)
        gram = x.T @ (w[:, None] * x)
        rhs = x.T @ (w[:, None] * np.eye(57)[y])
        ridge = np.linalg.solve(gram + np.eye(256) * (np.trace(gram) / 256), rhs)
        self.assertEqual(int((query @ ridge).argmax()), 1)
        self.assertGreater(state["tau"], 0)

    def test_failure_closed_and_query_validity(self):
        x = np.zeros((5, 256), dtype=np.float64)
        x[1, 0] = 1
        x[2, 0] = np.nan
        x[3, 0] = np.inf
        x[4, 0] = 1e-12
        np.testing.assert_array_equal(op.query_valid(x), [False, True, False, False, True])
        state = op.fit_final(self.x, self.y, self.r, 0.1)
        with self.assertRaises(ValueError):
            op.predict_scores(x, state)
        bad = self.x.copy()
        bad[0] = 0
        with self.assertRaises(ValueError):
            op.fit_oof(bad, self.y, self.r)
        with self.assertRaises(ValueError):
            op.fit_final(self.x[self.y != 0], self.y[self.y != 0], self.r[self.y != 0], 0.1)
        with self.assertRaises(ValueError):
            op.fit_oof(self.x[self.r != "room_c"], self.y[self.r != "room_c"], np.repeat("a", (self.r != "room_c").sum()))
        constant = np.ones_like(self.x)
        with self.assertRaises(ValueError):
            op.fit_final(constant, self.y, self.r, 1.0)
        with self.assertRaises(ValueError):
            op.fit_final(self.x, self.y, self.r, 0.5)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            op.fit_oof(self.x, self.y, self.r, check=lambda: (_ for _ in ()).throw(RuntimeError("interrupted")))

    def test_selection_and_source_copy(self):
        y, r = self.y, self.r
        p0 = np.full((len(y), 57), 1 / 64, dtype=np.float32)
        p0[np.arange(len(y)), y] = 1 / 8
        zeros = {rho: np.zeros((len(y), 57), dtype=np.float64) for rho in op.RHOS}
        events = []
        with mock.patch.object(op.calibration, "fit_temperature", wraps=op.calibration.fit_temperature) as fits:
            result = op.select_support(p0, zeros, y, r, on_temperature=events.append)
        self.assertEqual(fits.call_count, 3)
        self.assertEqual(len(events), 3)
        self.assertEqual(result["temperature_fit_count"], 3)
        self.assertEqual(len(result["grid"]), 13)
        self.assertEqual(len({(row["rho"], row["alpha"]) for row in result["grid"]}), 13)
        self.assertEqual(len(result["variants"]["shrinkage"]["grid"]), 9)
        self.assertEqual(len(result["variants"]["isotropic"]["grid"]), 5)
        self.assertIsNone(result["winner"]["variant"])
        self.assertIsNone(result["winner"]["rho"])
        self.assertIsNone(result["winner"]["temperature"])
        for variant in result["variants"].values():
            self.assertEqual(variant["alpha"], 0)
            self.assertEqual(variant["oof_prob"].dtype, p0.dtype)
            self.assertEqual(variant["oof_prob"].tobytes(), p0.tobytes())
            self.assertFalse(np.shares_memory(variant["oof_prob"], p0))
        scores = {rho: np.zeros((len(y), 57), dtype=np.float64) for rho in op.RHOS}
        for value in scores.values():
            value[np.arange(len(y)), y] = 1
        result = op.select_support(p0, scores, y, r)
        winner = result["winner"]
        self.assertEqual(winner["variant"], "isotropic")
        self.assertEqual(winner["rho"], 1.0)
        local = result["variants"][winner["variant"]]
        for key in ("rho", "temperature", "alpha"):
            self.assertEqual(winner[key], local[key])
        self.assertEqual(winner["nll"], local["selected_nll"])
        self.assertEqual(result["selected_nll"], winner["nll"])

    def test_tie_rules(self):
        source = {"rho": None, "temperature": None, "alpha": 0.0, "nll": 1.0}
        a = {"rho": 0.01, "temperature": 1.0, "alpha": 0.1, "nll": 0.5}
        b = {"rho": 1.0, "temperature": 2.0, "alpha": 0.05, "nll": 0.5 + 5e-13}
        self.assertIs(op._winner([source, a, b], 1.0), b)
        c = dict(b, rho=0.1, nll=0.5)
        self.assertIs(op._winner([source, c, b], 1.0), b)
        tiny = dict(a, nll=1.0 - 5e-13)
        self.assertIs(op._winner([source, tiny], 1.0), source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
