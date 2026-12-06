#!/usr/bin/env python3
"""Bounded synthetic CPU tests; no scene input, model, GPU or environment edits."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import unittest
from unittest import mock

import numpy as np


spec = importlib.util.spec_from_file_location(
    "n8_neighbors", Path(__file__).with_name("neighbors.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def windows(sizes):
    result = []
    assignment = []
    start = 0
    for number, size in enumerate(sizes):
        result.append(np.arange(start, start + size, dtype=np.int64))
        assignment.extend([number] * size)
        start += size
    return result, np.asarray(assignment, dtype=np.int64)


def brute(coords, window_ids, query_window, scope, seed=None):
    # Per-query synthetic oracle: never allocates an N-by-N distance array.
    xyz = np.array(coords, dtype=np.float64, copy=True)
    if seed is not None:
        rng = np.random.Generator(np.random.PCG64(seed))
        permutation = list(range(len(xyz)))
        for i in range(len(xyz) - 1, 0, -1):
            j = int(rng.integers(0, i))
            permutation[i], permutation[j] = permutation[j], permutation[i]
        xyz = xyz[permutation]
    k = min(64, min(len(set(value.tolist())) for value in window_ids))
    expected = np.empty((len(xyz), k), dtype=np.int32)
    for query in range(len(xyz)):
        candidates = (range(len(xyz)) if scope == "global" else
                      set(window_ids[int(query_window[query])].tolist()))
        ordered = sorted((int(value) for value in candidates if value != query),
                         key=lambda token: (sum(float(d) * float(d)
                                                for d in xyz[token] - xyz[query]), token))
        expected[query] = [query] + ordered[:k - 1]
    return expected


class NeighborTests(unittest.TestCase):
    def check_neighbors(self, actual, expected):
        self.assertEqual(actual.dtype, np.dtype(np.int32))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[:, 0], np.arange(len(actual)))
        for row in actual:
            self.assertEqual(len(set(row.tolist())), len(row))

    def test_01_fixed_interface_cpu_only_python38(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("pointops", sys.modules)
        for name in ("neighbors.py", "test_neighbors.py"):
            ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"),
                      feature_version=(3, 8))
        self.assertEqual((m.MAX_K, m.QUERY_CHUNK, m.MAX_CHUNK_CANDIDATES,
                          m.WORKERS, m.LEAFSIZE), (64, 512, 2097152, 4, 16))

    def test_02_small_n_including_one_and_common_degree(self):
        for n in (1, 2, 7, 63, 64, 65):
            xyz = np.column_stack((np.arange(n), np.zeros((n, 2)))).astype(np.float32)
            w, q = windows([n])
            self.assertEqual(m.common_k(w, q), min(64, n))
            for scope in ("global", "window"):
                result, diag = m.build_neighbors(xyz, w, q, scope=scope)
                self.check_neighbors(result, brute(xyz, w, q, scope))
                self.assertEqual(diag["effective_k"], min(64, n))
                self.assertEqual(diag["cross_window_fraction"], 0.0)
                self.assertEqual(diag["not_in_actual_window_fraction"], 0.0)
                json.dumps(diag, allow_nan=False)
        np.testing.assert_array_equal(m.sattolo_permutation(1, 5), [0])
        for scope in ("global", "window"):
            result, diag = m.build_neighbors(
                np.zeros((1, 3)), [np.array([0])], np.array([0]), scope=scope, seed=5)
            self.check_neighbors(result, np.array([[0]], dtype=np.int32))
            self.assertTrue(diag["shuffle"]["singleton_identity"])
            self.assertEqual(diag["shuffle"]["mapping_sha256"],
                             hashlib.sha256(np.array([0], dtype=np.int64).tobytes()).hexdigest())
            self.assertEqual(diag["shuffle"]["seed"], 5)

    def test_03_random_global_window_and_shuffled_match_oracle(self):
        rng = np.random.default_rng(18)
        xyz = rng.normal(size=(151, 3)).astype(np.float32)
        w, q = windows([76, 75])
        for scope in ("global", "window"):
            for seed in (None, 109):
                actual, diag = m.build_neighbors(xyz, w, q, scope=scope, seed=seed, k=64)
                self.check_neighbors(actual, brute(xyz, w, q, scope, seed))
                self.assertEqual(diag["points"], 151)
                self.assertEqual(diag["query_points"], 151)
                self.assertEqual(diag["coordinates_shuffled"], seed is not None)
                if scope == "window":
                    self.assertEqual(diag["not_in_actual_window_count"], 0)

    def test_04_coincident_self_forced_and_boundary_tie_token_order(self):
        xyz = np.zeros((90, 3), dtype=np.float32)
        w, q = windows([90])
        actual, diag = m.build_neighbors(xyz, w, q)
        self.check_neighbors(actual, brute(xyz, w, q, "global"))
        self.assertEqual(diag["boundary_tie_queries"], 90)
        self.assertEqual(diag["coincident_queries"], 90)
        self.assertEqual(diag["candidate_total"], 90 * 90)
        self.assertEqual(diag["max_candidates_per_query"], 90)
        self.assertGreater(diag["self_added_to_candidates"], -1)
        # Last token is guaranteed self-first even when all 89 other tokens tie.
        np.testing.assert_array_equal(actual[-1], [89] + list(range(63)))

    def test_05_equidistant_shell_cutoff_is_not_initial_query_order(self):
        axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                         [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
        xyz = np.concatenate((np.zeros((1, 3)), np.tile(axes, (15, 1))))
        w, q = windows([len(xyz)])
        actual, diag = m.build_neighbors(xyz, w, q)
        self.check_neighbors(actual, brute(xyz, w, q, "global"))
        np.testing.assert_array_equal(actual[0], np.arange(64))
        self.assertGreater(diag["boundary_tie_queries"], 0)
        self.assertGreater(diag["equal_distance_queries"], 0)

    def test_06_padded_tail_membership_differs_from_query_window_label(self):
        # Source tail borrows token 2 from window 0.  It is not a tail query,
        # but it remains a valid member/key of actual tail window 1.
        xyz = np.column_stack((np.arange(6), np.zeros((6, 2)))).astype(np.float32)
        w = [np.array([0, 1, 2, 3, 3]), np.array([2, 4, 5, 2])]
        q = np.array([0, 0, 0, 0, 1, 1])
        self.assertEqual(m.common_k(w, q), 3)
        actual, diag = m.build_neighbors(xyz, w, q, scope="window")
        self.check_neighbors(actual, brute(xyz, w, q, "window"))
        self.assertEqual(diag["actual_window_sizes"], [4, 3])
        self.assertEqual(diag["padded_window_sizes"], [5, 4])
        self.assertEqual(diag["query_points"], 6)
        self.assertGreater(diag["cross_window_count"], 0)
        self.assertEqual(diag["not_in_actual_window_count"], 0)
        self.assertEqual(diag["not_in_actual_window_fraction_without_self"], 0.0)
        global_rows, global_diag = m.build_neighbors(xyz, w, q, scope="global")
        self.assertEqual(global_rows.shape, actual.shape)
        expected_cross = 0
        expected_outside = 0
        for token, row in enumerate(global_rows):
            expected_cross += sum(int(q[value] != q[token]) for value in row)
            expected_outside += sum(int(value not in set(w[q[token]].tolist())) for value in row)
        self.assertEqual(global_diag["cross_window_count"], expected_cross)
        self.assertEqual(global_diag["not_in_actual_window_count"], expected_outside)
        self.assertAlmostEqual(global_diag["not_in_actual_window_fraction"],
                               expected_outside / global_rows.size)

    def test_07_seed_sattolo_exact_cycle_and_global_rng_unchanged(self):
        np_before = np.random.get_state()
        python_before = random.getstate()
        expected_seed = int.from_bytes(hashlib.sha256(
            b"20261107|N8|geometry_shuffle|scene0392_00|17").digest()[:8], "big")
        self.assertEqual(m.geometry_shuffle_seed("scene0392_00", 17), expected_seed)
        for n in (2, 3, 67):
            result = m.sattolo_permutation(n, expected_seed)
            rng = np.random.Generator(np.random.PCG64(expected_seed))
            expected = list(range(n))
            for i in range(n - 1, 0, -1):
                j = int(rng.integers(0, i))
                expected[i], expected[j] = expected[j], expected[i]
            np.testing.assert_array_equal(result, expected)
            self.assertTrue(np.all(result != np.arange(n)))
            token = 0
            seen = set()
            for _ in range(n):
                self.assertNotIn(token, seen)
                seen.add(token)
                token = int(result[token])
            self.assertEqual(token, 0)
            self.assertEqual(len(seen), n)
        xyz = np.arange(201, dtype=np.float32).reshape(67, 3)
        w, q = windows([67])
        first, first_diag = m.build_neighbors(xyz, w, q, seed=expected_seed)
        second, second_diag = m.build_neighbors(xyz, w, q, seed=expected_seed)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first_diag["shuffle"], second_diag["shuffle"])
        self.assertEqual(first_diag["shuffle"]["mapping_sha256"],
                         hashlib.sha256(m.sattolo_permutation(67, expected_seed).tobytes()).hexdigest())
        after = np.random.get_state()
        self.assertEqual(np_before[0], after[0])
        np.testing.assert_array_equal(np_before[1], after[1])
        self.assertEqual(np_before[2:], after[2:])
        self.assertEqual(python_before, random.getstate())

    def test_08_noncontiguous_input_copy_and_readonly_tree_geometry(self):
        xyz = np.arange(270, dtype=np.float32).reshape(45, 6)[:, ::2]
        before = xyz.tobytes()
        xyz.setflags(write=False)
        w, q = windows([45])
        window_before = [value.tobytes() for value in w]
        q_before = q.tobytes()
        original_tree = m.cKDTree
        calls = []
        def checked_tree(data, **kwargs):
            calls.append(kwargs)
            self.assertEqual(data.dtype, np.dtype(np.float64))
            self.assertTrue(data.flags.c_contiguous)
            self.assertFalse(data.flags.writeable)
            self.assertFalse(np.shares_memory(data, xyz))
            return original_tree(data, **kwargs)
        with mock.patch.object(m, "cKDTree", side_effect=checked_tree):
            result, diag = m.build_neighbors(xyz, w, q, seed=31)
        self.check_neighbors(result, brute(xyz, w, q, "global", 31))
        self.assertEqual(xyz.tobytes(), before)
        self.assertEqual(window_before, [value.tobytes() for value in w])
        self.assertEqual(q.tobytes(), q_before)
        self.assertEqual(calls, [dict(leafsize=16, compact_nodes=True,
                                     copy_data=False, balanced_tree=True, boxsize=None)])
        self.assertEqual(diag["input_coord_dtype"], "float32")

    def test_09_query_chunk512_and_fixed_exact_workers(self):
        xyz = np.column_stack((np.arange(520), np.zeros((520, 2)))).astype(np.float32)
        w, q = windows([520])
        original_tree = m.cKDTree
        seen_query = []
        seen_ball = []
        class CheckedTree:
            def __init__(self, *args, **kwargs):
                self.tree = original_tree(*args, **kwargs)
            def query(self, data, **kwargs):
                seen_query.append((len(data), kwargs))
                return self.tree.query(data, **kwargs)
            def query_ball_point(self, data, radii, **kwargs):
                seen_ball.append((len(data), kwargs))
                return self.tree.query_ball_point(data, radii, **kwargs)
        with mock.patch.object(m, "cKDTree", CheckedTree):
            result, diag = m.build_neighbors(xyz, w, q)
        self.check_neighbors(result, brute(xyz, w, q, "global"))
        self.assertEqual([value[0] for value in seen_query], [512, 8])
        self.assertEqual(diag["query_chunks"], 2)
        for _, kwargs in seen_query:
            self.assertEqual(kwargs, dict(k=65, eps=0, p=2, workers=4))
        self.assertEqual(len(seen_ball), 4)
        for _, kwargs in seen_ball:
            self.assertEqual((kwargs["eps"], kwargs["p"], kwargs["workers"]), (0, 2, 4))

    def test_10_candidate_budget_fails_before_materialization(self):
        # 4097 coincident references * 512 queries = 2,097,664 > 2,097,152.
        xyz = np.zeros((4097, 3), dtype=np.float32)
        w, q = windows([4097])
        original_tree = m.cKDTree
        ball_calls = []
        class CheckedTree:
            def __init__(self, *args, **kwargs):
                self.tree = original_tree(*args, **kwargs)
            def query(self, *args, **kwargs):
                return self.tree.query(*args, **kwargs)
            def query_ball_point(self, *args, **kwargs):
                ball_calls.append(kwargs.get("return_length", False))
                return self.tree.query_ball_point(*args, **kwargs)
        with mock.patch.object(m, "cKDTree", CheckedTree):
            with self.assertRaisesRegex(m.BudgetError, "ball preallocation"):
                m.build_neighbors(xyz, w, q)
        self.assertEqual(ball_calls, [True])

    def test_11_probe_missing_from_boundary_ball_is_failure(self):
        xyz = np.arange(18, dtype=np.float32).reshape(6, 3)
        w, q = windows([6])
        original_tree = m.cKDTree
        class OmittedBall:
            def __init__(self, *args, **kwargs):
                self.tree = original_tree(*args, **kwargs)
            def query(self, *args, **kwargs):
                return self.tree.query(*args, **kwargs)
            def query_ball_point(self, *args, **kwargs):
                result = self.tree.query_ball_point(*args, **kwargs)
                if kwargs.get("return_length"):
                    return result - 1
                return [value[:-1] for value in result]
        with mock.patch.object(m, "cKDTree", OmittedBall):
            with self.assertRaisesRegex(ValueError, "initial probe missing from ball"):
                m.build_neighbors(xyz, w, q)

    def test_12_reject_invalid_input_and_degree_changes(self):
        xyz = np.zeros((3, 3), dtype=np.float32)
        w, q = windows([3])
        cases = [
            (xyz[:0], [], np.empty(0, dtype=np.int64), {}),
            (xyz[:, :2], w, q, {}),
            (xyz.astype(complex), w, q, {}),
            (xyz, [np.array([0, 1])], q, {}),
            (xyz, [np.array([0, 1, 3])], q, {}),
            (xyz, [np.array([0., 1., 2.])], q, {}),
            (xyz, w, np.array([0, 0, 1]), {}),
            (xyz, w, q.astype(float), {}),
            (xyz, w, q, dict(scope="approximate")),
            (xyz, w, q, dict(k=2)),
            (xyz, w, q, dict(k=True)),
            (xyz, w, q, dict(seed=-1)),
            (xyz, w, q, dict(seed=True)),
        ]
        for value in (np.nan, np.inf, -np.inf):
            bad = xyz.copy()
            bad[0, 0] = value
            cases.append((bad, w, q, {}))
        for data, members, assignment, kwargs in cases:
            with self.subTest(kwargs=kwargs, shape=data.shape):
                with self.assertRaises(ValueError):
                    m.build_neighbors(data, members, assignment, **kwargs)
        for limit in (0, 63, 65, True):
            with self.assertRaises(ValueError):
                m.common_k(w, q, max_k=limit)
        for size in (0, True):
            with self.assertRaises(ValueError):
                m.sattolo_permutation(size, 7)
        with self.assertRaises(ValueError):
            m.geometry_shuffle_seed("", 0)
        with self.assertRaises(ValueError):
            m.geometry_shuffle_seed("scene0001_00", -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
