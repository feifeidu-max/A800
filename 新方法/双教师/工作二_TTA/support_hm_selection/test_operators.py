"""Synthetic-only checks for fixed support-HM selection."""
import copy
import hashlib
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

spec = importlib.util.spec_from_file_location("support_hm_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def make_data(kind="random"):
    rng = np.random.default_rng(391)
    y = np.tile(np.arange(57, dtype=np.int64), 3)
    rooms = np.repeat(np.array(["room-a", "room-b", "room-c"]), 57)
    # Unequal class-room multiplicities ensure CM is not a weighted CM.
    y = np.concatenate((y, np.arange(18, dtype=np.int64)))
    rooms = np.concatenate((rooms, np.repeat("room-a", 18)))
    if kind in ("perfect", "rounding"):
        p = np.full((len(y), 57), 1 / 57, dtype=np.float32)
    else:
        p = rng.uniform(0.1, 1.0, size=(len(y), 57))
        p[np.arange(len(y)), y] += rng.uniform(0, 0.9, size=len(y))
        p = (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
    scores = {}
    for v_index, variant in enumerate(op.VARIANTS):
        scores[variant] = {}
        for l_index, lam in enumerate(op.LAMBDAS):
            if kind == "perfect":
                s = np.zeros((len(y), 57), dtype=np.float64)
                s[np.arange(len(y)), y] = 8.0
            elif kind == "rounding":
                s = np.zeros((len(y), 57), dtype=np.float64)
                s[:, 1] = 1e-7
            else:
                s = rng.normal(0, 1, size=(len(y), 57))
                s[np.arange(len(y)), y] += 0.5 + 0.4 * v_index + 0.2 * l_index
            scores[variant][lam] = s
    return p, scores, y, rooms


def old_selection(p, scores, y, rooms, equal_temperature=False):
    weights = op.calibration.training_weights(y, rooms)
    baseline = op.calibration.nll(p, y, weights)
    variants = {}
    for v_index, variant in enumerate(op.VARIANTS):
        grid = [{"lambda_rel": None, "temperature": None, "alpha": 0.0, "nll": baseline}]
        for l_index, lam in enumerate(op.LAMBDAS):
            temperature = 1.0 if equal_temperature else 0.7 + v_index * 0.3 + l_index * 0.2
            for alpha in op.ALPHAS:
                mixed = op.calibration.newmix(p, scores[variant][lam], temperature, alpha)
                grid.append({"lambda_rel": lam, "temperature": temperature, "alpha": alpha,
                             "nll": op.calibration.nll(mixed, y, weights)})
        variants[variant] = {"grid": grid, "baseline_nll": baseline}
    result = op.preprocess.select_global(variants)
    result["variants"] = variants
    return result


def independent_cm(y, pred):
    result = np.zeros((57, 57), dtype=np.int64)
    for actual, predicted in zip(y, pred):
        result[actual, predicted] += 1
    return result


class SupportSelectionTest(unittest.TestCase):
    def test_all_candidates_cm_nll_temperature_and_no_fit(self):
        p, scores, y, rooms = make_data()
        old = old_selection(p, scores, y, rooms)
        with mock.patch.object(op.calibration, "fit_temperature", side_effect=AssertionError("fit temperature")), \
             mock.patch.object(op.calibration, "calibrate_select", side_effect=AssertionError("calibrate")), \
             mock.patch.object(op.preprocess, "fit_oof", side_effect=AssertionError("fit oof")), \
             mock.patch.object(op.preprocess, "fit_final", side_effect=AssertionError("fit final")):
            result = op.select_support(p, scores, y, rooms, old)
        self.assertEqual(result["temperature_fit_count"], 0)
        self.assertEqual(result["oof_fit_count"], 0)
        self.assertEqual(result["candidate_confusion"].shape, (37, 57, 57))
        self.assertEqual(result["candidate_confusion"].dtype, np.int64)
        for index, (row, original) in enumerate(zip(result["grid"], old["grid"])):
            for key in ("variant", "lambda_rel", "temperature", "alpha", "nll"):
                self.assertEqual(row[key], original[key])
            prob = (p if row["variant"] is None else
                    op.calibration.newmix(p, scores[row["variant"]][row["lambda_rel"]],
                                          row["temperature"], row["alpha"]))
            pred = np.argmax(prob.astype(np.float32), axis=1).astype(np.uint8)
            cm = independent_cm(y, pred)
            np.testing.assert_array_equal(result["candidate_confusion"][index], cm)
            self.assertEqual(result["candidate_prediction_sha256"][index], hashlib.sha256(pred.tobytes()).hexdigest())
            self.assertEqual(row["support_metrics"], op.metrics(cm))
        chosen = result["grid"].index(result["winner"])
        self.assertEqual(result["selected_metrics"], op.metrics(result["candidate_confusion"][chosen]))
        self.assertEqual(result["source_metrics"], result["grid"][0]["support_metrics"])
        self.assertEqual(result["hm_prob"].dtype, np.float32)
        self.assertEqual(hashlib.sha256(result["hm_prob"].argmax(axis=1).astype(np.uint8).tobytes()).hexdigest(),
                         result["candidate_prediction_sha256"][chosen])
        self.assertAlmostEqual(result["improvement_hm"], result["selected_metrics"]["hm"] - result["source_metrics"]["hm"])
        # Pointwise NLL and task HM can rank candidates differently.
        rows = result["grid"]
        self.assertTrue(any(a["nll"] < b["nll"] - 1e-10 and
                            a["support_metrics"]["hm"] < b["support_metrics"]["hm"] - 1e-10
                            for a in rows for b in rows))

    def test_union_zero_and_cm_orientation(self):
        cm = np.zeros((57, 57), dtype=np.int64)
        cm[0, 0] = 3
        cm[0, 12] = 1
        cm[12, 12] = 2
        expected_base = 100 * (3 / 4) / 12
        expected_novel = 100 * (2 / 3) / 45
        result = op.metrics(cm)
        self.assertAlmostEqual(result["base_iou"], expected_base)
        self.assertAlmostEqual(result["novel_iou"], expected_novel)
        self.assertAlmostEqual(result["hm"], 2 * expected_base * expected_novel / (expected_base + expected_novel))
        self.assertAlmostEqual(result["accuracy"], 100 * 5 / 6)
        self.assertEqual(op.metrics(np.zeros((57, 57), dtype=np.int64))["hm"], 0)
        with self.assertRaises(ValueError):
            op.metrics(cm.astype(float))

    def test_fp32_argmax_and_source_tie_fallback(self):
        p, scores, y, rooms = make_data("rounding")
        old = old_selection(p, scores, y, rooms, equal_temperature=True)
        mixed = op.calibration.newmix(p, scores["raw"][0.01], 1.0, 0.05)
        self.assertTrue(np.all(mixed.argmax(axis=1) == 1))
        self.assertTrue(np.all(mixed.astype(np.float32).argmax(axis=1) == 0))
        result = op.select_support(p, scores, y, rooms, old)
        self.assertIsNone(result["winner"]["variant"])
        np.testing.assert_array_equal(result["hm_prob"], p)
        np.testing.assert_array_equal(result["candidate_confusion"][1], independent_cm(y, np.zeros(len(y), dtype=np.uint8)))

    def test_variant_priority_then_alpha_then_lambda(self):
        p, scores, y, rooms = make_data("perfect")
        old = old_selection(p, scores, y, rooms, equal_temperature=True)
        result = op.select_support(p, scores, y, rooms, old)
        self.assertGreater(result["improvement_hm"], 0)
        self.assertEqual((result["winner"]["variant"], result["winner"]["alpha"], result["winner"]["lambda_rel"]),
                         ("raw", 0.05, 1.0))
        self.assertAlmostEqual(result["selected_metrics"]["hm"], 100.0)

    def test_reject_tamper_and_invalid_support(self):
        p, scores, y, rooms = make_data()
        old = old_selection(p, scores, y, rooms)
        bad = copy.deepcopy(old)
        bad["grid"][1]["nll"] += 1e-4
        bad["variants"]["raw"]["grid"][1]["nll"] += 1e-4
        with self.assertRaisesRegex(ValueError, "NLL"):
            op.select_support(p, scores, y, rooms, bad)
        bad = copy.deepcopy(old)
        bad["grid"][1]["temperature"] *= 2
        with self.assertRaisesRegex(ValueError, "temperature"):
            op.select_support(p, scores, y, rooms, bad)
        bad = copy.deepcopy(old)
        bad["grid"][1] = bad["grid"][2].copy()
        with self.assertRaises(ValueError):
            op.select_support(p, scores, y, rooms, bad)
        bad_rooms = rooms.copy()
        bad_rooms[y == 0] = "room-a"
        with self.assertRaises(ValueError):
            op.select_support(p, scores, y, bad_rooms, old)
        with self.assertRaises(ValueError):
            op.select_support(p[y != 0], {v: {l: a[y != 0] for l, a in group.items()}
                              for v, group in scores.items()}, y[y != 0], rooms[y != 0], old)
        p_bad = p.copy()
        p_bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            op.select_support(p_bad, scores, y, rooms, old)
        scores_bad = {v: dict(group) for v, group in scores.items()}
        scores_bad["l2"][0.1] = scores_bad["l2"][0.1].copy()
        scores_bad["l2"][0.1][0, 0] = np.inf
        with self.assertRaises(ValueError):
            op.select_support(p, scores_bad, y, rooms, old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
