"""CPU-only tests for equal-budget teacher selection."""

import copy
import json
import random
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import matched_teacher_selection as selector


def fixture():
    return {
        "semantic_labels": np.array([2, 2, 3, 4, 2, 3, 2, 2, 2, 2, 2, -1, 2, 0, 2, 2]),
        "instance_labels": np.array([2, 3, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, -1, 2, 2, 2]),
        "instance_valid": np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1]),
        "input_segment": np.array([-1] * 8 + [0, -1, -1, -1, -1, -1, 5, -2]),
        "native_mask": np.array([1] * 9 + [0] + [1] * 6),
        "source_ids": np.array(["s1"] * 6 + ["s2"] * 2 + ["s1"] * 8),
        "point_ids": np.arange(16),
        "instance_ids": np.array([0, 0, 1, 1, 2, 3, 0, 1, -1, -1, -1, 7, -1, 5, -1, -1]),
        "num_classes": 6,
        "num_base": 2,
        "per_source_class_cap": 2,
        "per_instance_class_cap": 1,
    }


class MatchedTeacherTests(unittest.TestCase):
    def test_matching_protection_and_disclosure(self):
        args = fixture()
        anchors, report = selector.select_matched_teacher_anchors(**args)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["quota_scope"], "post_transform_native_gate_common_teacher_pool")
        self.assertEqual(report["common_pool_size"], 9)
        self.assertEqual(report["native_unlabeled_pool_size"], 12)
        common = ((args["native_mask"] == 1) & (args["input_segment"] == -1)
                  & (args["semantic_labels"] >= 0) & (args["instance_valid"] == 1)
                  & (args["instance_labels"] >= 0))
        for mode, output in anchors.items():
            self.assertEqual(output.dtype, np.int16)
            self.assertTrue(np.all(output[~common] == -1))
            self.assertTrue(np.all((output == -1) | ((output >= 2) & (output < 6))))
            predicted = args["instance_labels"] if mode == "instance" else args["semantic_labels"]
            np.testing.assert_array_equal(output[output >= 0], predicted[output >= 0])
        selected = anchors["consensus"] >= 0
        np.testing.assert_array_equal(args["semantic_labels"][selected], args["instance_labels"][selected])
        for row in report["strata"]:
            for mode, output in anchors.items():
                count = np.count_nonzero((args["source_ids"] == row["source_id"]) & (output == row["label"]))
                self.assertEqual(count, row["quota"])
                self.assertLessEqual(row["quota"], row["after_caps"][mode])
                self.assertLessEqual(row["after_caps"][mode], row["before_caps"][mode])
        rows = {(r["source_id"], r["label"]): r for r in report["strata"]}
        self.assertEqual(rows[("s1", 2)]["before_caps"], {"semantic": 3, "instance": 5, "consensus": 2})
        self.assertEqual(rows[("s1", 4)]["quota"], 0)
        self.assertEqual(rows[("s1", 5)]["before_caps"], dict.fromkeys(anchors, 0))
        self.assertIn({"source_id": "s1", "label": 4}, report["unmatched_strata"])
        self.assertIn({"source_id": "s1", "label": 5}, report["unmatched_strata"])
        self.assertEqual(report["mode_totals"]["semantic"]["selected"],
                         report["mode_totals"]["instance"]["selected"])

    def test_reordering_and_irrelevant_point_ids(self):
        args = fixture()
        args["point_ids"] = args["point_ids"].astype(object)
        args["point_ids"][8:13] = [None, -1, -1, None, -1]
        anchors, report = selector.select_matched_teacher_anchors(**args)
        permutation = np.random.default_rng(7).permutation(len(args["point_ids"]))
        permuted = {key: value[permutation] if isinstance(value, np.ndarray) else value
                    for key, value in args.items()}
        reordered, reordered_report = selector.select_matched_teacher_anchors(**permuted)
        self.assertEqual(report, reordered_report)
        for mode in anchors:
            np.testing.assert_array_equal(anchors[mode][permutation], reordered[mode])

    def test_seed_is_local_and_deterministic(self):
        n = 100
        args = dict(semantic_labels=np.full(n, 2), instance_labels=np.full(n, 2),
                    instance_valid=np.ones(n, dtype=bool), input_segment=np.full(n, -1),
                    native_mask=np.ones(n, dtype=bool), source_ids=np.full(n, 9),
                    point_ids=np.arange(n), instance_ids=np.arange(n), num_classes=3, num_base=2,
                    per_source_class_cap=5)
        np_state, py_state = np.random.get_state(), random.getstate()
        first, _ = selector.select_matched_teacher_anchors(**args, seed=11)
        same, _ = selector.select_matched_teacher_anchors(**args, seed=11)
        different, _ = selector.select_matched_teacher_anchors(**args, seed=12)
        current = np.random.get_state()
        self.assertEqual(np_state[0], current[0])
        np.testing.assert_array_equal(np_state[1], current[1])
        self.assertEqual(np_state[2:], current[2:])
        self.assertEqual(py_state, random.getstate())
        for mode in first:
            np.testing.assert_array_equal(first[mode], same[mode])
            self.assertFalse(np.array_equal(first[mode], different[mode]))

    def test_hash_ties_and_instance_and_source_caps(self):
        point_ids = np.array([5, 2, 4, 1, 3, 0, 7, 6])
        groups = np.array([1, 1, 1, 2, 2, 3, 4, 4])
        args = dict(semantic_labels=np.full(8, 2), instance_labels=np.full(8, 2),
                    instance_valid=np.ones(8, dtype=bool), input_segment=np.full(8, -1),
                    native_mask=np.ones(8, dtype=bool), source_ids=np.full(8, "x"),
                    point_ids=point_ids, instance_ids=groups, num_classes=3, num_base=2,
                    per_source_class_cap=3, per_instance_class_cap=1)
        digest = SimpleNamespace(digest=lambda: bytes(32))
        with mock.patch.object(selector.hashlib, "sha256", return_value=digest):
            anchors, report = selector.select_matched_teacher_anchors(**args)
            permutation = np.array([7, 3, 2, 1, 4, 5, 0, 6])
            shuffled = {k: v[permutation] if isinstance(v, np.ndarray) else v for k, v in args.items()}
            reordered, _ = selector.select_matched_teacher_anchors(**shuffled)
        for mode, output in anchors.items():
            self.assertEqual(set(point_ids[output >= 0]), {0, 1, 2})
            np.testing.assert_array_equal(output[permutation], reordered[mode])
        self.assertEqual(report["strata"][0]["before_caps"]["semantic"], 8)
        self.assertEqual(report["strata"][0]["after_caps"]["semantic"], 3)

        args.update(semantic_labels=np.array([2, 2, 3, 3] * 2),
                    instance_labels=np.array([2, 2, 3, 3] * 2),
                    source_ids=np.array(["a"] * 4 + ["b"] * 4),
                    point_ids=np.array([0, 1, 2, 3] * 2), instance_ids=np.zeros(8, dtype=int),
                    num_classes=4)
        anchors, report = selector.select_matched_teacher_anchors(**args)
        self.assertEqual([row["quota"] for row in report["strata"]], [1, 1, 1, 1])
        for output in anchors.values():
            self.assertEqual(np.count_nonzero(output >= 0), 4)

    def test_no_common_coverage_and_zero_caps(self):
        args = dict(semantic_labels=np.array([-1, 2, 2]), instance_labels=np.array([2, -1, 2]),
                    instance_valid=np.array([1, 1, 0]), input_segment=np.full(3, -1),
                    native_mask=np.ones(3, dtype=int), source_ids=np.array(["a", "a", "b"]),
                    point_ids=np.array([-1, -1, -1]), instance_ids=np.array([0, -1, -1]),
                    num_classes=5, num_base=2)
        anchors, report = selector.select_matched_teacher_anchors(**args)
        self.assertEqual(report["common_pool_size"], 0)
        self.assertEqual(len(report["strata"]), 6)
        self.assertEqual(len(report["unmatched_strata"]), 6)
        self.assertTrue(all(row["quota"] == 0 for row in report["strata"]))
        self.assertTrue(all(np.all(output == -1) for output in anchors.values()))
        for cap in ("per_source_class_cap", "per_instance_class_cap"):
            args = fixture()
            args[cap] = 0
            anchors, report = selector.select_matched_teacher_anchors(**args)
            self.assertTrue(all(row["quota"] == 0 for row in report["strata"]))
            self.assertTrue(all(np.all(output == -1) for output in anchors.values()))

    def test_disagreement_does_not_create_consensus_votes(self):
        args = dict(semantic_labels=np.array([2, 3]), instance_labels=np.array([3, 2]),
                    instance_valid=np.ones(2, dtype=bool), input_segment=np.full(2, -1),
                    native_mask=np.ones(2, dtype=bool), source_ids=np.array(["s", "s"]),
                    point_ids=np.array([0, 1]), instance_ids=np.array([0, 1]),
                    num_classes=4, num_base=2)
        anchors, report = selector.select_matched_teacher_anchors(**args)
        self.assertEqual(report["common_pool_size"], 2)
        for row in report["strata"]:
            self.assertEqual(row["before_caps"], {"semantic": 1, "instance": 1, "consensus": 0})
            self.assertEqual(row["quota"], 0)
        self.assertEqual(len(report["unmatched_strata"]), 2)
        self.assertTrue(all(np.all(output == -1) for output in anchors.values()))

    def test_invalid_shapes_labels_masks_ids_and_options(self):
        original = fixture()
        arrays = [key for key, value in original.items() if isinstance(value, np.ndarray)]
        for key in arrays:
            args = copy.deepcopy(original)
            args[key] = args[key][:-1]
            with self.subTest(shape=key), self.assertRaises(ValueError):
                selector.select_matched_teacher_anchors(**args)
        bad_values = [
            ("semantic_labels", 0, -2), ("semantic_labels", 0, 6),
            ("instance_labels", 0, -2), ("instance_labels", 0, 6),
            ("instance_valid", 0, 2), ("native_mask", 0, 2),
            ("point_ids", 0, -1), ("instance_ids", 0, -1), ("instance_ids", 11, -1),
            ("instance_ids", 8, -2),
        ]
        for key, index, value in bad_values:
            args = copy.deepcopy(original)
            args[key][index] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                selector.select_matched_teacher_anchors(**args)
        for source in (None, "", "  ", float("nan")):
            args = copy.deepcopy(original)
            args["source_ids"] = args["source_ids"].astype(object)
            args["source_ids"][0] = source
            with self.subTest(source=source), self.assertRaises(ValueError):
                selector.select_matched_teacher_anchors(**args)
        args = copy.deepcopy(original)
        args["instance_ids"] = args["instance_ids"].astype(object)
        args["instance_ids"][0] = None
        with self.assertRaises(ValueError):
            selector.select_matched_teacher_anchors(**args)
        args = copy.deepcopy(original)
        args["point_ids"][1] = args["point_ids"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            selector.select_matched_teacher_anchors(**args)
        for key, value in (("num_classes", 0), ("num_classes", 32769), ("num_base", 7),
                           ("per_source_class_cap", -1), ("per_instance_class_cap", -1),
                           ("seed", 1.5)):
            args = copy.deepcopy(original)
            args[key] = value
            with self.subTest(option=key), self.assertRaises(ValueError):
                selector.select_matched_teacher_anchors(**args)

    def test_mixed_source_types_and_int16_boundary(self):
        args = dict(semantic_labels=np.array([32767, 32767], dtype=np.int16),
                    instance_labels=np.array([32767, 32767], dtype=np.int16),
                    instance_valid=np.ones(2, dtype=bool), input_segment=np.full(2, -1),
                    native_mask=np.ones(2, dtype=bool), source_ids=np.array([1, "1"], dtype=object),
                    point_ids=np.zeros(2, dtype=int), instance_ids=np.zeros(2, dtype=int),
                    num_classes=32768, num_base=32767)
        anchors, report = selector.select_matched_teacher_anchors(**args)
        self.assertEqual([row["source_id"] for row in report["strata"]], [1, "1"])
        for output in anchors.values():
            np.testing.assert_array_equal(output, [32767, 32767])


if __name__ == "__main__":
    unittest.main()
