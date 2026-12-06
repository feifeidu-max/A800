"""CPU checks for joint_solver; only synthetic authorized support labels.

Run: python joint_inference/test_joint_solver.py
Benchmark: python joint_inference/test_joint_solver.py --benchmark --points 100000
No query ground truth, GPU launch, file output, pytest or SciPy is required.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import time
import unittest
from unittest import mock

import numpy as np

from joint_solver import (
    ARMS, _energy, _initial_matching, _matched_labels, _relation_tensor,
    _settings, _solve, _x_sweep, infer_variants, optimal_probabilities, relation_cost,
)


def make_case(n=24, m=24, c=3, seed=4):
    rng = np.random.RandomState(seed)
    coord = rng.uniform(0.02, 0.75, (n, 3)).astype(np.float32)
    feature = rng.normal(size=(n, 256)).astype(np.float32)
    prob = rng.dirichlet(np.ones(c), size=n).astype(np.float32)
    memory = {
        "feat": rng.normal(size=(m, 256)).astype(np.float32),
        "coord": rng.uniform(0.02, 0.75, (m, 3)).astype(np.float32),
        "label": np.arange(m, dtype=np.int64) % c,
        "patch": np.arange(m, dtype=np.int32) // 6,
        "scene": np.asarray(["s%d" % (j // 12) for j in range(m)]),
    }
    return coord, feature, prob, memory


def structured_case():
    # Unique features fix the candidate correspondences; unequal distances make
    # a within-patch coordinate permutation observable in the relation energy.
    coord = np.asarray([[.025, .02, .02], [.165, .02, .02], [.385, .02, .02]], dtype=np.float64)
    feature = np.zeros((3, 256), dtype=np.float32)
    feature[np.arange(3), np.arange(3)] = 1.0
    prob = np.tile([.7, .3], (3, 1))
    memory = {"feat": feature.copy(), "coord": coord.copy(),
              "label": np.ones(3, dtype=np.int64), "patch": np.zeros(3, dtype=np.int32),
              "scene": np.full(3, "authorized_support")}
    settings = {"top_candidates": 1, "lambda": .1, "kappa": .6, "gamma": .4,
                "patch_radius": .12, "graph_radius": .5, "debug": True, "shuffle_seed": 3}
    return coord, feature, prob, memory, settings


class SolverTests(unittest.TestCase):
    def test_baseline_subset_and_no_gt_interface(self):
        args = make_case()
        result = infer_variants(*args, {"arms": ["baseline"]})
        self.assertEqual(set(result["predictions"]), {"baseline"})
        np.testing.assert_array_equal(result["predictions"]["baseline"], args[2].argmax(axis=1))
        self.assertNotIn("gt", inspect.signature(infer_variants).parameters)
        self.assertEqual(result["predictions"]["baseline"].dtype, np.int64)

    def test_inputs_unchanged_and_json_safe(self):
        coord, feature, prob, memory = make_case()
        before = [x.copy() for x in (coord, feature, prob)]
        mem_before = {k: v.copy() for k, v in memory.items()}
        for x in (coord, feature, prob, *memory.values()):
            x.flags.writeable = False
        result = infer_variants(coord, feature, prob, memory, {"debug": True, "kappa": 1.0})
        for after, original in zip((coord, feature, prob), before):
            np.testing.assert_array_equal(after, original)
        for key in memory:
            np.testing.assert_array_equal(memory[key], mem_before[key])
        for arm in ARMS:
            self.assertEqual(result["predictions"][arm].shape, (len(coord),))
            self.assertEqual(result["predictions"][arm].dtype, np.int64)
            diag = result["diagnostics"][arm]
            self.assertEqual(diag["accept_points"] + diag["null_points"], len(coord))
            mask = result["accept_masks"][arm]
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, (len(coord),))
            self.assertEqual(int(mask.sum()), diag["accept_points"])
            if arm == "baseline":
                self.assertFalse(mask.any())
            self.assertGreaterEqual(result["timings"][arm], 0)
        json.dumps({k: result[k] for k in ("diagnostics", "checks", "timings")}, allow_nan=False)

    def test_all_null_exact_identity_including_auxiliary_probabilities(self):
        args = make_case(n=21)
        # Zero entries test identity bypass, independent of numerical p0 clipping.
        args[2][0] = [0.0, 1.0, 0.0]
        result = infer_variants(*args, {"kappa": 0.0, "debug": True})
        for arm in ARMS:
            np.testing.assert_array_equal(result["predictions"][arm], args[2].argmax(axis=1))
            self.assertEqual(result["diagnostics"][arm]["accept_points"], 0)
            self.assertFalse(result["accept_masks"][arm].any())
            for window in result["diagnostics"][arm].get("windows", []):
                self.assertEqual(window["assignment"], [-1] * len(window["assignment"]))
                self.assertEqual(window["P"], window["p0"])

    def test_empty_memory_empty_query_and_missing_classes(self):
        args = make_case(m=0)
        result = infer_variants(*args, {})
        for arm in ARMS:
            np.testing.assert_array_equal(result["predictions"][arm], args[2].argmax(axis=1))
            self.assertFalse(result["accept_masks"][arm].any())
        empty = infer_variants(*make_case(n=0), {})
        self.assertTrue(all(len(pred) == 0 for pred in empty["predictions"].values()))
        self.assertTrue(all(mask.shape == (0,) and mask.dtype == np.bool_
                            for mask in empty["accept_masks"].values()))
        coord, feature, prob, memory = make_case(c=6)
        memory["label"][:] = 0
        result = infer_variants(coord, feature, prob, memory, {"debug": True})
        for w in result["diagnostics"]["joint"]["windows"]:
            self.assertEqual(np.asarray(w["P"]).shape[1], 6)
            self.assertTrue(np.all(np.asarray(w["P"]) > 0))

    def test_conditional_p_scalar_optimum_and_other_class_ratios(self):
        p0 = np.asarray([[.1, .2, .7], [.8, .1, .1], [.3, .4, .3]])
        labels = np.asarray([0, 1, -1])
        lam, eps = .6, 1e-8
        p = optimal_probabilities(p0, labels, lam, eps)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-14)
        np.testing.assert_array_equal(p[2], p0[2])
        for r in (0, 1):
            y = labels[r]
            q, t = p0[r, y], p[r, y]
            derivative = np.log(t * (1 - q) / (q * (1 - t))) - lam / (t + eps)
            self.assertAlmostEqual(derivative, 0.0, places=10)
            self.assertGreater(t, q)
            rest = [c for c in range(3) if c != y]
            self.assertAlmostEqual(p[r, rest[0]] / p[r, rest[1]],
                                   p0[r, rest[0]] / p0[r, rest[1]], places=12)
            grid = np.linspace(q, .999999, 20001)
            values = grid * np.log(grid / q) + (1 - grid) * np.log((1 - grid) / (1 - q)) - lam * np.log(grid + eps)
            optimum = t * np.log(t / q) + (1 - t) * np.log((1 - t) / (1 - q)) - lam * np.log(t + eps)
            self.assertLessEqual(optimum, values.min() + 1e-12)
        np.testing.assert_array_equal(optimal_probabilities(p0, labels, 0), p0)

    def test_geometric_cost_cross_patch_and_null(self):
        costs = relation_cost(.2, np.asarray([.2, .4, 30.]), np.asarray([True, True, False]), .2)
        np.testing.assert_allclose(costs, [0., 1., 1.], atol=1e-14)
        coord, feature, prob, memory, cfg = structured_case()
        mem = {"coord": memory["coord"], "patch": memory["patch"]}
        pair = np.asarray([[0, 1]])
        rho = _relation_tensor(pair, np.asarray([.14]), np.asarray([[0], [1]]), mem, _settings(cfg))
        self.assertAlmostEqual(rho[0, 0, 0], 0.0)
        np.testing.assert_array_equal(rho[0, 1], [0., 0.])
        np.testing.assert_array_equal(rho[0, :, 1], [0., 0.])
        mem["patch"] = np.asarray([0, 1, 0])
        self.assertEqual(_relation_tensor(pair, np.asarray([.14]), np.asarray([[0], [1]]), mem, _settings(cfg))[0, 0, 0], 1.0)

    def test_energy_formula_and_normalization(self):
        cfg = _settings({"lambda": .5, "gamma": .3, "kappa": .8})
        p0 = np.asarray([[.6, .4], [.2, .8]])
        p = np.asarray([[.7, .3], [.2, .8]])
        a = np.asarray([.25, .75])
        cand, dist = np.asarray([[0], [1]]), np.asarray([[.1], [.2]])
        mem = {"label": np.asarray([0, 1])}
        pair, weight = np.asarray([[0, 1]]), np.asarray([.7])
        rho = np.zeros((1, 2, 2)); rho[0, 0, 0] = .4
        state = np.asarray([0, 0])
        energy = _energy(p, state, p0, cand, dist, a, pair, weight, rho, mem, cfg, .3)
        expected = np.sum(a[:, None] * p * np.log(p / p0)) - .5 * (.25 * np.log(.7 + 1e-8) + .75 * np.log(.8 + 1e-8)) + .25 * .1 + .75 * .2 + .3 * .4
        self.assertAlmostEqual(energy["total"], expected, places=14)
        state[1] = 1
        energy = _energy(p, state, p0, cand, dist, a, pair, weight, rho, mem, cfg, .3)
        self.assertEqual(energy["relation"], 0.0)
        self.assertAlmostEqual(energy["null"], .75 * .8)

    def test_strong_fixed_uses_label_cost_same_budget_no_feedback(self):
        cfg = _settings({"lambda": .6, "gamma": 0., "kappa": 2., "debug": True})
        p0 = np.asarray([[.8, .2]])
        cand = np.asarray([[0, 1]])
        memory = {"label": np.asarray([0, 1]), "feat": np.zeros((2, 256)), "patch": np.asarray([0, 0])}
        pair, weight, rho = np.empty((0, 2), dtype=int), np.empty(0), np.empty((0, 3, 3))
        a = np.ones(1)
        # Both searches finish at support 0 under P0. At d=.65 the initial
        # support 1 has BETTER profiled energy, so final-only selection fails.
        for feature_cost, expected_assignment, expected_profile in ((.35, 0, 1), (.65, 1, 0)):
            with self.subTest(feature_cost=feature_cost):
                dist = np.asarray([[feature_cost, 0.]])
                module = inspect.getmodule(_solve)
                with mock.patch.object(module, "_x_sweep", wraps=_x_sweep) as sweep_spy, \
                     mock.patch.object(module, "optimal_probabilities", wraps=optimal_probabilities) as p_spy:
                    _, _, fixed = _solve(p0, cand, dist, a, pair, weight, rho, memory, cfg, "fixed")
                    self.assertEqual(sweep_spy.call_count, cfg["max_rounds"] * cfg["x_sweeps"])
                    self.assertEqual(p_spy.call_count, cfg["max_rounds"] + 1)
                    for call in sweep_spy.call_args_list:
                        np.testing.assert_array_equal(call[0][0], p0)
                _, _, joint = _solve(p0, cand, dist, a, pair, weight, rho, memory, cfg, "joint")
                self.assertTrue(fixed["P_fixed_during_X"])
                self.assertEqual(fixed["initial_assignment"], [1])
                self.assertEqual(fixed["assignment"], [expected_assignment])
                self.assertEqual(fixed["selected_profile"], expected_profile)
                self.assertEqual(fixed["x_sweeps"], joint["x_sweeps"])
                self.assertEqual(len(fixed["fixed_p_history"]), cfg["max_rounds"] + 1)
                self.assertTrue(np.all(np.diff(fixed["fixed_p_history"]) <= 0))
                state = _initial_matching(cand, dist, a, cfg, 2)
                states = [state.copy()]
                for r in range(cfg["max_rounds"]):
                    for sweep in range(cfg["x_sweeps"]):
                        state, _ = _x_sweep(p0, state, cand, dist, a, pair, weight, rho,
                                            memory, cfg, 0., bool((r + sweep) % 2))
                    states.append(state.copy())
                self.assertEqual(cand[np.arange(1), state].tolist(), [0])
                self.assertEqual(fixed["profiled_assignments"],
                                 [cand[np.arange(1), s].tolist() for s in states])
                profile_values = []
                for s in states:
                    candidate_p = optimal_probabilities(p0, _matched_labels(s, cand, memory), .6)
                    profile_values.append(_energy(candidate_p, s, p0, cand, dist, a, pair,
                                                  weight, rho, memory, cfg, 0.)["total"])
                np.testing.assert_allclose([e["total"] for e in fixed["profiled_energies"]], profile_values)
                self.assertAlmostEqual(fixed["initial_energy"]["total"], profile_values[0])
                np.testing.assert_allclose(fixed["history"][:-1], np.minimum.accumulate(profile_values))
                self.assertAlmostEqual(fixed["final_energy"]["total"], min(profile_values + [cfg["kappa"]]))
                self.assertTrue(all(fixed["final_energy"]["total"] <= v + 1e-12 for v in profile_values))
                np.testing.assert_allclose(fixed["P"], optimal_probabilities(p0, np.asarray([expected_assignment]), .6))
                if feature_cost == .35:
                    self.assertNotEqual(fixed["assignment"], joint["assignment"])

    def test_capacity_and_monotone_full_energy(self):
        coord, feature, prob, memory = make_case(n=70, m=2, c=2)
        coord[:, 0] = np.linspace(.002, .79, len(coord))
        feature[:] = memory["feat"][0]
        settings = {"region_size": .01, "kappa": 3., "gamma": .9, "debug": True,
                    "support_capacity": 1, "max_nodes_per_window": 16}
        result = infer_variants(coord, feature, prob, memory, settings)
        for arm in ("no_structure", "fixed", "joint", "shuffled"):
            diag = result["diagnostics"][arm]
            self.assertEqual(diag["capacity_violations"], 0)
            self.assertLessEqual(diag["max_support_usage"], 1)
            self.assertLessEqual(diag["energy"]["max_step_increase"], 1e-12)
            self.assertLessEqual(diag["energy"]["final_sum"], diag["energy"]["initial_sum"] + 1e-12)
            self.assertLessEqual(diag["energy"]["final_sum"], diag["energy"]["all_null_sum"] + 1e-12)
            for w in diag["windows"]:
                ids = [x for x in w["assignment"] if x >= 0]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertLessEqual(len(w["assignment"]), 16)
                if arm == "fixed":
                    self.assertTrue(diag["P_fixed_during_X"])
                    self.assertTrue(w["P_fixed_during_X"])
                    profiles = [e["total"] for e in w["profiled_energies"]]
                    self.assertEqual(len(profiles), 4)
                    self.assertLessEqual(w["final_energy"]["total"], min(profiles) + 1e-12)
                    np.testing.assert_allclose(w["history"][:-1], np.minimum.accumulate(profiles))
                    self.assertEqual(w["initial_energy"], w["profiled_energies"][0])
                    self.assertTrue(np.all(np.diff(w["fixed_p_history"]) <= 0))
        self.assertTrue(result["checks"]["all_energy_checks_pass"])
        self.assertTrue(result["checks"]["all_capacity_checks_pass"])

    def test_query_permutation_inverse_and_half_open_windows(self):
        coord, feature, prob, memory = make_case(n=80)
        coord[:4, 0] = [-.8, 0., .8, 1.6]
        cfg = {"debug": True, "kappa": 1., "region_size": .2, "max_nodes_per_window": 7}
        result = infer_variants(coord, feature, prob, memory, cfg)
        perm = np.random.RandomState(11).permutation(len(coord))
        permuted = infer_variants(coord[perm], feature[perm], prob[perm], memory, cfg)
        for arm in ARMS:
            np.testing.assert_array_equal(result["predictions"][arm], permuted["predictions"][arm][np.argsort(perm)])
            np.testing.assert_array_equal(result["accept_masks"][arm], permuted["accept_masks"][arm][np.argsort(perm)])
        self.assertEqual(result["checks"]["candidate_hash"], permuted["checks"]["candidate_hash"])
        self.assertEqual(len(result["checks"]["region_inverse"]), len(coord))
        self.assertGreater(result["checks"]["split_windows"], 0)
        self.assertEqual(result["checks"]["region_keys"], permuted["checks"]["region_keys"])

    def test_candidate_includes_original_top1_when_available(self):
        args = make_case(n=9, m=20, c=3)
        result = infer_variants(*args, {"top_candidates": 2, "debug": True, "arms": ["joint"]})
        self.assertEqual(result["checks"]["top1_class_available"], result["checks"]["num_regions"])
        self.assertEqual(result["checks"]["top1_class_available"], result["checks"]["top1_class_in_candidates"])

    def test_shuffle_changes_relation_with_fixed_features_and_candidates(self):
        coord, feature, prob, memory, settings = structured_case()
        result = infer_variants(coord, feature, prob, memory, settings)
        joint, shuffled = result["diagnostics"]["joint"], result["diagnostics"]["shuffled"]
        self.assertGreater(result["checks"]["shuffle_changed_nodes"], 0)
        self.assertEqual(joint["candidate_hash"], shuffled["candidate_hash"])
        self.assertAlmostEqual(joint["energy"]["relation_sum"], 0.0, places=12)
        self.assertGreater(shuffled["windows"][0]["initial_energy"]["relation"], .01)
        self.assertGreater(shuffled["energy"]["final_sum"], joint["energy"]["final_sum"])
        self.assertNotEqual(shuffled["windows"][0]["assignment"], joint["windows"][0]["assignment"])

    def test_joint_updates_x_and_general_capacity(self):
        args = make_case(n=80, m=48)
        result = infer_variants(*args, {"arms": ["fixed", "joint"], "kappa": 1., "gamma": 1.5})
        self.assertGreater(result["diagnostics"]["joint"]["x_moves"], 0)
        self.assertEqual(result["diagnostics"]["joint"]["x_sweeps_per_window"],
                         result["diagnostics"]["fixed"]["x_sweeps_per_window"])
        coord, feature, prob, memory = make_case(n=8, m=2, c=2)
        coord[:, 0] = np.arange(8) * .09 + .01
        repeated = infer_variants(coord, feature, prob, memory,
                                  {"arms": ["joint"], "region_size": .01, "lambda": 0.,
                                   "gamma": 0., "kappa": 10., "support_capacity": 2})
        diag = repeated["diagnostics"]["joint"]
        self.assertEqual(diag["max_support_usage"], 2)
        self.assertEqual(diag["accept_regions"], 4)
        self.assertEqual(diag["capacity_violations"], 0)

    def test_protocol_validation_and_python38_syntax(self):
        for settings in ({"max_rounds": 4}, {"support_capacity": 0}, {"lambda": -1}, {"top_candidates": 0}, {"arms": ["invalid"]}):
            with self.assertRaises(ValueError):
                infer_variants(*make_case(), settings)
        args = make_case()
        args[3]["label"][0] = 999
        with self.assertRaises(ValueError):
            infer_variants(*args, {})
        ast.parse(inspect.getsource(inspect.getmodule(infer_variants)), feature_version=(3, 8))


def benchmark(points=100000):
    rng = np.random.RandomState(52)
    # A 10m x 10m floor: 10k possible .1m cells, realistic surface sparsity.
    coord = np.zeros((points, 3), dtype=np.float32)
    coord[:, :2] = rng.uniform(0., 10., (points, 2))
    coord[:, 2] = rng.uniform(0.01, .08, points)
    feature = rng.normal(size=(points, 256)).astype(np.float32)
    prob = rng.dirichlet(np.ones(30), size=points).astype(np.float32)
    m = 30 * 8 * 16
    memory = {
        "feat": rng.normal(size=(m, 256)).astype(np.float32),
        "coord": rng.uniform(0., .5, (m, 3)).astype(np.float32),
        "label": np.repeat(np.arange(30, dtype=np.int64), 8 * 16),
        "patch": np.arange(m, dtype=np.int32) // 16,
        "scene": np.asarray(["scene%d" % (i // 128) for i in range(m)]),
    }
    started = time.perf_counter()
    result = infer_variants(coord, feature, prob, memory, {})
    report = {"points": points, "memory_nodes": m, "num_regions": result["checks"]["num_regions"],
              "windows": result["checks"]["num_windows"], "wall_seconds": time.perf_counter() - started,
              "timings": result["timings"], "preprocessing": result["checks"]["preprocessing_seconds"],
              "geometry_seconds": result["checks"]["geometry_seconds"],
              "solve_seconds": {a: d.get("timing_seconds", {}).get("solve", 0) for a, d in result["diagnostics"].items()},
              "accept_points": {a: d["accept_points"] for a, d in result["diagnostics"].items()},
              "energy_checks": result["checks"]["all_energy_checks_pass"],
              "capacity_checks": result["checks"]["all_capacity_checks_pass"]}
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--points", type=int, default=100000)
    arguments, rest = parser.parse_known_args()
    if arguments.benchmark:
        benchmark(arguments.points)
    else:
        unittest.main(argv=[__file__] + rest, verbosity=2)
