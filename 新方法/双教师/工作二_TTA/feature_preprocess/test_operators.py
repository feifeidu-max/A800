"""CPU synthetic checks for fixed feature preprocessing."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("feature_preprocess_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def data():
    rng = np.random.default_rng(123)
    y = np.tile(np.arange(57, dtype=np.int64), 3)
    rooms = np.repeat(np.array(["room_a", "room_b", "room_c"]), 57)
    # Duplicates change point counts within some class/room groups.
    y = np.concatenate((y, np.arange(12, dtype=np.int64)))
    rooms = np.concatenate((rooms, np.repeat("room_b", 12)))
    x = rng.normal(size=(len(y), 256)) + np.arange(len(y))[:, None] * 0.002
    return x, y, rooms


def weights(y, r):
    w = np.empty(len(y), dtype=np.float64)
    for c in range(57):
        cr = np.unique(r[y == c])
        for room in cr:
            mask = (y == c) & (r == room)
            w[mask] = 1.0 / (57 * len(cr) * mask.sum())
    return w


def reference(x, y, r, variant, lam):
    w = weights(y, r)
    mean = np.sum(w[:, None] * x, axis=0) if variant == "cl2" else np.empty(0)
    z = x - mean if variant == "cl2" else x.copy()
    z /= np.linalg.norm(z, axis=1)[:, None]
    gram = z.T @ (w[:, None] * z)
    rhs = z.T @ (w[:, None] * np.eye(57)[y])
    ridge = lam * np.trace(gram) / 256
    b = np.linalg.solve(gram + ridge * np.eye(256), rhs)
    return mean, b, ridge, gram, rhs


def grid(loss=2.0):
    rows = [{"lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": 1.0}]
    rows.extend({"lambda_rel": lam, "temperature": 2.0, "alpha": alpha, "nll": loss}
                for lam in op.LAMBDAS for alpha in (0.05, 0.1, 0.2, 0.4))
    return {"baseline_nll": 1.0, "grid": rows}


class OperatorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.x, cls.y, cls.r = data()

    def test_oof_fold_weights_mean_systems_and_callbacks(self):
        x, y, r = self.x, self.y, self.r
        for variant in ("l2", "cl2"):
            events, checks = [], []
            result = op.fit_oof(x, y, r, variant, on_solve=events.append, check=lambda: checks.append(1))
            self.assertEqual(result["fit_count"], 9)
            self.assertEqual(len(events), 9)
            self.assertEqual(len(checks), 12)
            self.assertEqual(result["fold_rooms"].dtype.kind, "U")
            self.assertEqual(result["fold_mean"].shape, (3, 256 if variant == "cl2" else 0))
            self.assertEqual(result["fold_train_count"].dtype, np.int64)
            self.assertTrue(np.all(result["fold_residual"] <= 1e-8))
            for i, room in enumerate(result["fold_rooms"]):
                keep = r != room
                self.assertEqual(result["fold_train_count"][i], keep.sum())
                for j, lam in enumerate(op.LAMBDAS):
                    mean, b, ridge, gram, rhs = reference(x[keep], y[keep], r[keep], variant, lam)
                    np.testing.assert_allclose(result["fold_mean"][i], mean, rtol=0, atol=2e-15)
                    self.assertAlmostEqual(result["fold_actual_lambda"][i, j], ridge, places=15)
                    held = x[~keep] - mean if variant == "cl2" else x[~keep].copy()
                    held /= np.linalg.norm(held, axis=1)[:, None]
                    np.testing.assert_allclose(result["scores_by_lambda"][lam][~keep], held @ b, rtol=2e-10, atol=2e-11)
                    residual = np.linalg.norm((gram + ridge * np.eye(256)) @ b - rhs) / np.linalg.norm(rhs)
                    self.assertLess(residual, 1e-8)
                    event = events[3 * i + j]
                    self.assertEqual((event["variant"], event["room"], event["lambda_rel"], event["train_count"]),
                                     (variant, room, lam, int(keep.sum())))
            if variant == "cl2":
                overall = np.sum(x * weights(y, r)[:, None], axis=0)
                self.assertGreater(np.linalg.norm(result["fold_mean"][0] - overall), 0.01)
                altered = x.copy()
                altered[r == "room_a"] += 100
                second = op.fit_oof(altered, y, r, variant)
                np.testing.assert_array_equal(result["fold_mean"][0], second["fold_mean"][0])

    def test_final_and_chunked_prediction(self):
        for variant in ("l2", "cl2"):
            result = op.fit_final(self.x, self.y, self.r, variant, 0.1)
            mean, b, ridge, _, _ = reference(self.x, self.y, self.r, variant, 0.1)
            np.testing.assert_allclose(result["mean"], mean, atol=2e-15)
            np.testing.assert_allclose(result["B"], b, rtol=2e-10, atol=2e-11)
            self.assertAlmostEqual(result["actual_lambda"], ridge, places=15)
            self.assertLessEqual(result["relative_residual"], 1e-8)
            state = {"variant": variant, "B": result["B"], "mean": result["mean"]}
            query = np.tile(self.x[:40], (27, 1))
            z = query - mean if variant == "cl2" else query.copy()
            z /= np.linalg.norm(z, axis=1)[:, None]
            actual = op.predict_scores(query, state)
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_allclose(actual, z @ b, atol=2e-11, rtol=2e-10)
            np.testing.assert_allclose(actual, op.predict_scores(query, state, batch_size=13), atol=1e-14)
            self.assertEqual(op.predict_scores(query[:0], state).shape, (0, 57))

    def test_query_mask_and_support_failure(self):
        empty = np.empty(0, dtype=np.float64)
        mean = np.zeros(256, dtype=np.float64)
        mean[0] = 2.0
        x = np.zeros((6, 256), dtype=np.float64)
        x[1, 0] = 1e-12
        x[2, 0] = 1.01e-12
        x[3] = mean
        x[4, 0] = np.nan
        x[5, 0] = np.inf
        np.testing.assert_array_equal(op.query_valid(x, "raw", empty), [False, True, True, True, False, False])
        np.testing.assert_array_equal(op.query_valid(x, "l2", empty), [False, False, True, True, False, False])
        np.testing.assert_array_equal(op.query_valid(x, "cl2", mean), [False, True, True, False, False, False])
        state = {"variant": "cl2", "mean": mean, "B": np.zeros((256, 57), dtype=np.float64)}
        with self.assertRaises(ValueError):
            op.predict_scores(x, state)
        bad = self.x.copy()
        bad[0] = 0
        with self.assertRaises(ValueError):
            op.fit_oof(bad, self.y, self.r, "l2")
        bad[0, 0] = 1e-12
        with self.assertRaises(ValueError):
            op.fit_oof(bad, self.y, self.r, "l2")
        # A held-out row equal to its train-only mean must fail rather than be dropped.
        bad = self.x.copy()
        keep = self.r != "room_a"
        bad[0] = np.sum(bad[keep] * weights(self.y[keep], self.r[keep])[:, None], axis=0)
        with self.assertRaises(ValueError):
            op.fit_oof(bad, self.y, self.r, "cl2")
        equal = np.ones_like(self.x)
        with self.assertRaises(ValueError):
            op.fit_final(equal, self.y, self.r, "cl2", 0.1)

    def test_global_grid_ties_and_source(self):
        entries = {name: grid() for name in op.VARIANTS}
        result = op.select_global(entries)
        self.assertEqual(len(result["grid"]), 37)
        self.assertEqual(result["winner"], {"variant": None, "lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": 1.0})
        for item in entries.values():
            for row in item["grid"][1:]:
                row["nll"] = 0.5
        result = op.select_global(entries)
        self.assertEqual((result["winner"]["variant"], result["winner"]["lambda_rel"], result["winner"]["alpha"]), ("raw", 1.0, 0.05))
        # The exact minimum may have larger alpha, but ties favor smaller alpha.
        entries["cl2"]["grid"][-1]["nll"] = 0.5 - 5e-13
        result = op.select_global(entries)
        self.assertEqual((result["winner"]["variant"], result["winner"]["lambda_rel"], result["winner"]["alpha"]), ("raw", 1.0, 0.05))
        for item in entries.values():
            for row in item["grid"][1:]:
                row["nll"] = 1.0 - 5e-13
        self.assertIsNone(op.select_global(entries)["winner"]["variant"])
        entries["l2"]["grid"][1]["nll"] = 1.0 - 2e-12
        self.assertEqual(op.select_global(entries)["winner"]["variant"], "l2")
        entries["raw"]["grid"].pop()
        with self.assertRaises(ValueError):
            op.select_global(entries)

    def test_real_calibration_contract_and_interruptions(self):
        y, r = self.y, self.r
        p0 = np.full((len(y), 57), 1 / 57.0)
        scores = {v: np.zeros_like(p0) for v in op.LAMBDAS}
        per_variant = {v: op.calibration.calibrate_select(p0, scores, y, r) for v in op.VARIANTS}
        for entry in per_variant.values():
            del entry["oof_prob"]
        self.assertIsNone(op.select_global(per_variant)["winner"]["variant"])
        callbacks = []
        def fail(event):
            callbacks.append(event)
            raise RuntimeError("stop after real solve")
        with self.assertRaisesRegex(RuntimeError, "stop after real solve"):
            op.fit_oof(self.x, y, r, "l2", on_solve=fail)
        self.assertEqual(len(callbacks), 1)
        with self.assertRaisesRegex(RuntimeError, "check stopped"):
            op.fit_oof(self.x, y, r, "cl2", check=lambda: (_ for _ in ()).throw(RuntimeError("check stopped")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
