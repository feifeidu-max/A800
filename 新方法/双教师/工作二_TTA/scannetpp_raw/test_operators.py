"""Synthetic CPU checks; no real data, checkpoints, GPU or fitting services."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parent.parent
op = load(Path(__file__).with_name("operators.py"), "new_raw_operators")
old = load(ROOT / "random_discriminant" / "operators.py", "reference_ridge")
cal = load(ROOT / "score_calibration" / "operators.py", "reference_calibration")
LAMBDAS = (0.01, 0.1, 1.0)


def assets(classes):
    features, labels, groups = [], [], []
    for cls in range(classes):
        for group, count in (("a", 2), ("b", 1), ("c", 1 + cls % 2)):
            for point in range(count):
                x = np.zeros(256, dtype=np.float64)
                x[cls] = 1.0 + point * 0.2
                x[100] = 0.1 + cls * 0.002
                x[101] = {"a": 0.03, "b": 0.1, "c": 0.2}[group]
                features.append(x)
                labels.append(cls)
                groups.append(group)
    return np.stack(features), np.asarray(labels, dtype=np.int64), np.asarray(groups)


class OperatorsTest(unittest.TestCase):
    def test_30_weights_fold_exclusion_and_systems(self):
        x, y, g = assets(30)
        weights = op.training_weights(y, g, 30)
        np.testing.assert_allclose(np.bincount(y, weights=weights), 1.0 / 30, atol=1e-15)
        for cls in range(30):
            for group in np.unique(g):
                self.assertAlmostEqual(weights[(y == cls) & (g == group)].sum(), 1.0 / 90, places=15)
        events, checks = [], []
        result = op.fit_oof(x, y, g, 30, check=lambda: checks.append(1), on_solve=events.append)
        self.assertEqual(result["fold_groups"], ["a", "b", "c"])
        self.assertEqual(result["fold_count"], 3)
        self.assertEqual(result["fit_count"], 9)
        self.assertEqual(len(events), 9)
        self.assertEqual(len(checks), 12)
        for fold in result["folds"]:
            keep = g != fold["fold_id"]
            self.assertEqual(fold["traincount"], keep.sum())
            self.assertEqual(fold["heldcount"], (~keep).sum())
            self.assertFalse(np.allclose(weights[keep], op.training_weights(y[keep], g[keep], 30)))
            for value in LAMBDAS:
                direct = op.fit_final(x[keep], y[keep], g[keep], 30, value)
                self.assertAlmostEqual(fold["actual_lambda"][value], direct["lambda_abs"], places=15)
                self.assertLessEqual(fold["residual"][value], 1e-8)
                self.assertEqual(result["scores_by_lambda"][value].shape, (len(x), 30))
                np.testing.assert_allclose(result["scores_by_lambda"][value][~keep],
                                           op.predict_scores(x[~keep], direct["B"], batch_size=7), atol=1e-12, rtol=1e-12)
        final = op.fit_final(x, y, g, 30, 0.1)
        self.assertEqual(final["B"].shape, (256, 30))
        self.assertEqual(final["B"].dtype, np.float64)
        self.assertEqual(op.predict_scores(x[:2], final["B"]).dtype, np.float64)
        self.assertEqual(op.predict_scores(x[:0], final["B"]).shape, (0, 30))
        with self.assertRaises(ValueError):
            op.predict_scores(np.zeros((1, 256)), final["B"])

    def test_temperature_endpoints_mix_and_selection(self):
        x, y, g = assets(30)
        w = op.training_weights(y, g, 30)
        perfect = np.zeros((len(y), 30))
        perfect[np.arange(len(y)), y] = 1.0
        self.assertEqual(op.fit_temperature(perfect, y, w)["boundary"], "upper")
        self.assertEqual(op.fit_temperature(-perfect, y, w)["boundary"], "lower")
        s = 2 * perfect
        wrong = np.arange(0, len(y), 5)
        s[wrong, y[wrong]] = -1.0
        s[wrong, (y[wrong] + 1) % 30] = 2.5
        summary = op.fit_temperature(s, y, w)
        self.assertEqual(summary["boundary"], "interior")
        self.assertEqual(summary["iterations"], 80)
        self.assertLess(abs(summary["derivative_final"]), 1e-12)
        p = np.full(s.shape, 1.0 / 30, dtype=np.float32)
        copied = op.mix(p, s, None, 0.0)
        self.assertEqual(copied.tobytes(), p.tobytes())
        self.assertFalse(np.shares_memory(copied, p))
        mixed = op.mix(p, s, summary["temperature"], 0.2)
        self.assertEqual(mixed.dtype, np.float64)
        np.testing.assert_allclose(mixed.sum(axis=1), 1, atol=1e-15)
        arrays = {value: s * (index + 1) for index, value in enumerate(LAMBDAS)}
        selected = op.select_support(p, arrays, y, g, 30)
        self.assertEqual(len(selected["grid"]), 13)
        self.assertEqual(selected["temperature_fit_count"], 3)
        self.assertEqual(selected["lambda_rel"], 1.0)
        flat = op.select_support(p, {v: np.zeros_like(s) for v in LAMBDAS}, y, g, 30)
        self.assertEqual(flat["alpha"], 0)
        self.assertIsNone(flat["lambda_rel"])
        self.assertEqual(flat["oof_prob"].tobytes(), p.tobytes())
        invalid = p.copy()
        invalid[0, y[0]] = 0
        invalid[0, (y[0] + 1) % 30] += p[0, y[0]]
        with self.assertRaisesRegex(ValueError, "target probability"):
            op.select_support(invalid, arrays, y, g, 30)
        invalid[0, 1] = np.nan
        with self.assertRaises(ValueError):
            op.mix(invalid, s, 1.0, 0.2)

    def test_57_full_reference_parity(self):
        x, y, g = assets(57)
        projection = old.make_projection()
        support = old.prepare_support(x, y, g, projection)
        np.testing.assert_array_equal(op.training_weights(y, g, 57), old.training_weights(y, g))
        result = op.fit_oof(x, y, g, 57)
        for fold in result["folds"]:
            held = g == fold["fold_id"]
            for value in LAMBDAS:
                reference = old.fit(support, "linear", value, exclude_room=fold["fold_id"])
                expected = old.predict_scores(x[held], reference)
                np.testing.assert_allclose(result["scores_by_lambda"][value][held], expected, atol=1e-10, rtol=1e-10)
                self.assertAlmostEqual(fold["actual_lambda"][value], reference["actual_lambda"], places=15)
        for value in LAMBDAS:
            new = op.fit_final(x, y, g, 57, value)
            reference = old.fit(support, "linear", value)
            np.testing.assert_allclose(new["B"], reference["B"].numpy(), atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(op.predict_scores(x, new["B"], batch_size=19),
                                       old.predict_scores(x, reference), atol=1e-10, rtol=1e-10)
        p = np.full((len(y), 57), 1.0 / 57)
        newsel = op.select_support(p, result["scores_by_lambda"], y, g, 57)
        refsel = cal.calibrate_select(p, result["scores_by_lambda"], y, g)
        for key in ("lambda_rel", "temperature", "alpha", "baseline_nll", "selected_nll", "improvement", "temperature_fit_count"):
            self.assertEqual(newsel[key], refsel[key])
        np.testing.assert_allclose(newsel["oof_prob"], refsel["oof_prob"], atol=1e-10, rtol=1e-10)
        for newrow, refrow in zip(newsel["grid"], refsel["grid"]):
            self.assertEqual(newrow, refrow)
        for value in LAMBDAS:
            self.assertEqual(newsel["temp_by_lambda"][value], refsel["temp_by_lambda"][value])

    def test_explicit_point_folds_use_physical_group_weights(self):
        x, y, g = assets(30)
        folds = np.zeros(len(y), dtype=np.int64)
        for cls in range(30):
            rows = np.flatnonzero(y == cls)
            folds[rows[::2]] = 1
        result = op.fit_oof(x, y, g, 30, fold_ids=folds)
        self.assertEqual(result["fold_strategy"], "authorized_support_point_split")
        self.assertEqual(result["fold_groups"], [0, 1])
        self.assertEqual(result["fit_count"], 6)
        for fold in result["folds"]:
            keep = folds != fold["fold_id"]
            for value in LAMBDAS:
                reference = op.fit_final(x[keep], y[keep], g[keep], 30, value)
                np.testing.assert_allclose(result["scores_by_lambda"][value][~keep],
                                           op.predict_scores(x[~keep], reference["B"]), atol=1e-12, rtol=1e-12)
                self.assertAlmostEqual(fold["actual_lambda"][value], reference["lambda_abs"], places=15)
        single = np.full(len(g), "single")
        result = op.fit_oof(x, y, single, 30, fold_ids=folds)
        self.assertEqual(result["fit_count"], 6)
        with self.assertRaisesRegex(ValueError, "two groups"):
            op.fit_oof(x, y, single, 30)
        wrong = folds.copy()
        wrong[y == 0] = 0
        with self.assertRaisesRegex(ValueError, "every class"):
            op.fit_oof(x, y, g, 30, fold_ids=wrong)
        with self.assertRaises(ValueError):
            op.fit_oof(x, y, g, 30, fold_ids=folds.astype(float))
        with self.assertRaises(ValueError):
            op.fit_oof(x, y, g, 30, fold_ids=np.zeros_like(folds))

    def test_rejections_and_callback_interrupt(self):
        x, y, g = assets(30)
        with self.assertRaisesRegex(ValueError, "every class"):
            op.training_weights(y[y != 29], g[y != 29], 30)
        keep = ~((y == 29) & (g != "a"))
        with self.assertRaisesRegex(ValueError, "two groups"):
            op.fit_oof(x[keep], y[keep], g[keep], 30)
        for bad in (np.nan, np.inf, 0.0):
            invalid = x.copy()
            invalid[0] = bad
            with self.assertRaises(ValueError):
                op.fit_final(invalid, y, g, 30, 0.1)
        with self.assertRaises(ValueError):
            op.fit_final(x, y, g, 30, 0.2)
        def stop(event):
            raise RuntimeError("interrupt")
        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            op.fit_oof(x, y, g, 30, on_solve=stop)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
