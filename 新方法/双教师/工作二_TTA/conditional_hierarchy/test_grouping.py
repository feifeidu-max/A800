"""Synthetic-only tests: no asset bank, model, GPU, or remote access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

_spec = importlib.util.spec_from_file_location("n12_grouping", Path(__file__).with_name("grouping.py"))
grouping = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grouping)


def expected_zero_groups():
    return [list(range(0, 10)), list(range(10, 20)), list(range(20, 30)),
            list(range(30, 39)), list(range(39, 48)), list(range(48, 57))]


def reference_objective(w, groups):
    value = np.float64(0)
    for group in groups:
        for i, u in enumerate(group):
            for v in group[i + 1:]:
                value = np.float64(value + w[u, v])
    return float(value)


class GroupingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = np.repeat(np.arange(57), np.arange(1, 58))
        rng = np.random.default_rng(123)
        lower = np.tril(rng.integers(0, 33, (57, 57)), -1)
        cls.w = (lower + lower.T).astype(np.float64) / 64
        cls.main = grouping.source_confusion_groups(cls.w, cls.labels)

    def test_capacities_bijection_and_canonical_order(self):
        result = self.main
        self.assertEqual(list(map(len, result["groups"])), [10, 10, 10, 9, 9, 9])
        self.assertEqual(sorted(result["inverse"]), list(range(57)))
        for c in range(57):
            self.assertEqual(result["inverse"][result["pi"][c]], c)
        for group in result["groups"]:
            self.assertEqual(group, sorted(group))
        for lo, hi in [(0, 3), (3, 6)]:
            self.assertEqual(result["groups"][lo:hi], sorted(result["groups"][lo:hi]))
        json.dumps(result, allow_nan=False)

    def test_determinism_strict_swaps_and_local_optimum(self):
        self.assertEqual(self.main, grouping.source_confusion_groups(self.w, self.labels))
        self.assertGreater(self.main["swaps"], 0)
        self.assertEqual(self.main["objective"], reference_objective(self.w, self.main["groups"]))
        groups = self.main["groups"]
        for a in range(6):
            for b in range(a + 1, 6):
                for u in groups[a]:
                    for v in groups[b]:
                        trial = [g.copy() for g in groups]
                        trial[a][trial[a].index(u)] = v
                        trial[b][trial[b].index(v)] = u
                        trial = grouping._canon(trial)
                        self.assertLessEqual(reference_objective(self.w, trial), self.main["objective"])

    def test_exact_ties_and_all_zero(self):
        result = grouping.source_confusion_groups(np.zeros((57, 57)), self.labels)
        self.assertEqual(result["groups"], expected_zero_groups())
        self.assertEqual(result["objective"], 0.0)
        self.assertEqual(result["swaps"], 0)
        uniform = np.ones((57, 57)) - np.eye(57)
        result = grouping.source_confusion_groups(uniform, self.labels)
        self.assertEqual(result["groups"], expected_zero_groups())
        self.assertEqual(result["objective"], 243.0)
        self.assertEqual(result["swaps"], 0)

    def test_known_edges_recover_planted_groups(self):
        permutation = [(17 * c) % 57 for c in range(57)]
        planted, start = [], 0
        for cap in grouping.CAPACITIES:
            planted.append(sorted(permutation[start:start + cap]))
            start += cap
        w = np.zeros((57, 57))
        for group in planted:
            for u in group:
                for v in group:
                    if u != v:
                        w[u, v] = 1.0
        result = grouping.source_confusion_groups(w, self.labels)
        self.assertEqual({tuple(g) for g in result["groups"]}, {tuple(g) for g in planted})
        self.assertEqual(result["objective"], 243.0)

    def test_trainroom_weighting_and_zero_offdiag(self):
        p = np.eye(57)
        p[0] = 0.0
        p[0, [0, 1]] = [0.2, 0.8]
        extra = np.zeros((3, 57))
        extra[:, [0, 2]] = [0.4, 0.6]
        p = np.vstack([p, extra])
        labels = np.r_[np.arange(57), [0, 0, 0]]
        rooms = np.r_[np.zeros(57, dtype=int), [1, 1, 1]]
        w = grouping.build_confusion_graph(p, labels, rooms)
        expected = np.zeros((57, 57))
        expected[0, 1] = expected[1, 0] = (0.4 / 0.7) / 2
        expected[0, 2] = expected[2, 0] = (0.3 / 0.7) / 2
        np.testing.assert_allclose(w, expected, rtol=0, atol=1e-15)
        duplicated = grouping.build_confusion_graph(
            np.vstack([p, extra]), np.r_[labels, [0, 0, 0]], np.r_[rooms, [1, 1, 1]])
        np.testing.assert_allclose(duplicated, expected, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(grouping.build_confusion_graph(
            np.eye(57), np.arange(57), np.arange(57)), np.zeros((57, 57)))

    def test_hash_cost_rule_exact_string_and_label_mapping(self):
        all_controls = []
        counts = np.bincount(self.labels)
        for j in range(128):
            order = sorted(range(57), key=lambda c: (
                hashlib.sha256(("N12-hash-v1|j=%03d|c=%02d" % (j, c)).encode("utf-8")).digest(), c))
            groups, start = [], 0
            for cap in (10, 10, 10, 9, 9, 9):
                groups.append(sorted(order[start:start + cap]))
                start += cap
            groups = sorted(groups[:3]) + sorted(groups[3:])
            control = grouping.hash_groups(self.labels, j)
            self.assertEqual(control["groups"], groups)
            self.assertIsNone(control["objective"])
            leaf_rows = [sum(int(counts[c]) for c in g) for g in groups]
            self.assertEqual(control["Kcounts"], {"leaf_rows": leaf_rows, "K": sum(n*n for n in leaf_rows)})
            all_controls.append(control)
        target = self.main["Kcounts"]["K"]
        expected_j = min(range(128), key=lambda j: (abs(all_controls[j]["Kcounts"]["K"] - target), j))
        matched = grouping.matched_hash_control(self.labels, self.main)
        self.assertEqual(matched, all_controls[expected_j])
        self.assertEqual(grouping.hash_groups(self.labels)["hashidx"], 0)
        equal_labels = np.arange(57)
        self.assertEqual(grouping.matched_hash_control(equal_labels, self.main)["hashidx"], 0)
        inverse, pi = np.array(matched["inverse"]), np.array(matched["pi"])
        probabilities = np.arange(3 * 57).reshape(3, 57)
        np.testing.assert_array_equal(probabilities[:, inverse][:, pi], probabilities)
        np.testing.assert_array_equal(inverse[pi[self.labels]], self.labels)
        json.dumps(matched, allow_nan=False)

    def test_invalid_training_context_rejected(self):
        for bad in [np.arange(56), np.arange(57, dtype=float), np.arange(1, 58)]:
            with self.assertRaises(ValueError):
                grouping.hash_groups(bad)
        with self.assertRaises(ValueError):
            grouping.build_confusion_graph(np.eye(57), np.arange(57), np.arange(56))
        with self.assertRaises(ValueError):
            grouping.build_confusion_graph(np.full((57, 57), np.nan), np.arange(57), np.arange(57))
        with self.assertRaises(ValueError):
            grouping.source_confusion_groups(np.triu(np.ones((57, 57)), 1), self.labels)
        with self.assertRaises(ValueError):
            grouping.hash_groups(self.labels, 128)


if __name__ == "__main__":
    unittest.main(verbosity=2)
