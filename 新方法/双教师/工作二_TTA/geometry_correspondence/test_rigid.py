#!/usr/bin/env python3
"""N9 bounded CPU synthetic fixtures; no scene data/model/GPU access."""
import ast
import importlib.util
import json
from pathlib import Path
import random
import sys
import unittest
from unittest import mock

import numpy as np


spec = importlib.util.spec_from_file_location("n9_rigid", Path(__file__).with_name("rigid.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    coords = np.array([[0., 0., 0.], [.18, 0., .03], [-.14, .08, -.04],
                       [.02, -.18, .02], [.04, .03, .20], [-.05, -.06, -.18]])
    normals = np.random.default_rng(22).normal(size=coords.shape)
    return coords, normals


def rotation():
    axis = np.array([.3, -.7, .2])
    axis /= np.linalg.norm(axis)
    skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]],
                     [-axis[1], axis[0], 0.]])
    angle = .71
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


class RigidTests(unittest.TestCase):
    def test_01_cpu_python38_and_main_line_budget(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("open3d", sys.modules)
        for name in ("rigid.py", "test_rigid.py"):
            text = Path(__file__).with_name(name).read_text(encoding="utf-8")
            ast.parse(text, feature_version=(3, 8))
            if name == "rigid.py":
                self.assertLessEqual(len(text.splitlines()), 350)
        self.assertEqual((m.RADIUS, m.MAX_CONTEXT, m.MIN_CONTEXT, m.BINS), (.3, 32, 5, 8))

    def test_02_exact_rigid_rotation_translation_and_fixed_pairs(self):
        source, normals = fixture()
        r, t = rotation(), np.array([1.2, -.4, 2.])
        query = source @ r.T + t
        result = m.validate_pair(query, normals @ r.T, source, normals)
        self.assertTrue(result["eligible"], result)
        self.assertTrue(result["main_pass"], result)
        self.assertTrue(result["control_pass"])
        self.assertEqual(result["fitpairs"], [[1, 1], [2, 2], [3, 3]])
        self.assertEqual(result["validpairs"], [[4, 4], [5, 5], [0, 0]])
        self.assertEqual(len(result["contextpairs"]), 5)
        np.testing.assert_allclose(result["R"], r, atol=1e-13)
        np.testing.assert_allclose(result["t"], t, atol=1e-13)
        self.assertAlmostEqual(result["detR"], 1.0)
        self.assertEqual(result["scale"], 1.0)
        self.assertLess(max(result["residuals"]), 1e-13)
        self.assertEqual(result["descriptor_match_score"], 1.0)
        json.dumps(result, allow_nan=False)

    def test_03_normal_sign_and_scale_invariance_two_L1_histograms(self):
        coords, normals = fixture()
        baseline = m.describe_patch(coords, normals)
        scales = np.array([-2., 8., -.1, -19., .08, 3.])[:, None]
        changed = m.describe_patch(coords, normals * scales)
        np.testing.assert_array_equal(baseline, changed)
        self.assertEqual(baseline.shape, (6, 16))
        np.testing.assert_allclose(baseline[:, :8].sum(axis=1), 1.)
        np.testing.assert_allclose(baseline[:, 8:].sum(axis=1), 1.)
        result = m.validate_pair(coords, normals * scales, coords, normals)
        self.assertTrue(result["main_pass"], result)
        self.assertEqual(result["descriptor_match_score"], 1.)

    def test_04_descriptor_excludes_self_and_greedy_lex_ties(self):
        coords = np.array([[0., 0., 0.], [.075, 0., 0.]])
        normal = np.array([[0., 0., 1.], [0., 0., -2.]])
        expected = np.zeros((2, 16))
        expected[:, 1] = 1.
        expected[:, -1] = 1.
        np.testing.assert_array_equal(m.describe_patch(coords, normal), expected)
        pairs, costs = m._match(np.zeros((7, 16)), np.zeros((8, 16)))
        np.testing.assert_array_equal(pairs, np.column_stack((np.arange(1, 6), np.arange(1, 6))))
        self.assertEqual(costs, [0.] * 5)
        self.assertFalse(np.any(pairs == 0))

    def test_05_center_is_verification_only_no_refit(self):
        source, normals = fixture()
        query = source.copy()
        query[0] += np.array([.12, 0., 0.])
        pairs = np.column_stack((np.arange(1, 6), np.arange(1, 6)))
        with mock.patch.object(m, "_match", return_value=(pairs, [0.] * 5)):
            result = m.validate_pair(query, normals, source, normals)
        self.assertTrue(result["eligible"], result)
        self.assertFalse(result["main_pass"], result)
        self.assertTrue(result["control_pass"])
        self.assertNotIn(0, np.array(result["fitpairs"]).ravel())
        np.testing.assert_allclose(result["R"], np.eye(3), atol=1e-13)
        np.testing.assert_allclose(result["t"], 0., atol=1e-13)
        self.assertAlmostEqual(result["residuals"][-1], .12)

    def test_06_wrong_extra_pair_rejected_without_selection_retry(self):
        source, normals = fixture()
        query = source.copy()
        query[4] += np.array([.09, 0., 0.])
        pairs = np.column_stack((np.arange(1, 6), np.arange(1, 6)))
        with mock.patch.object(m, "_match", return_value=(pairs, [0.] * 5)) as matcher:
            result = m.validate_pair(query, normals, source, normals)
        matcher.assert_called_once()
        self.assertTrue(result["eligible"], result)
        self.assertTrue(result["control_pass"])
        self.assertFalse(result["main_pass"], result)
        self.assertEqual(result["reason"], "heldout_residual_exceeds_0.04m")
        self.assertEqual(len(result["residuals"]), 3)
        self.assertAlmostEqual(result["residuals"][0], .09)
        np.testing.assert_allclose(result["R"], np.eye(3), atol=1e-13)
        np.testing.assert_allclose(result["t"], 0., atol=1e-13)

    def test_07_planar_patch_common_qualification_abstains(self):
        coords, normals = fixture()
        coords[:, 2] = 0.
        result = m.validate_pair(coords, normals, coords, normals)
        self.assertFalse(result["eligible"])
        self.assertFalse(result["main_pass"])
        self.assertFalse(result["control_pass"])
        self.assertEqual(result["reason"], "insufficient_nonplanar_verification")
        self.assertIsNone(result["R"])

    def test_08_reflection_cannot_pass_proper_rotation_heldout(self):
        source, normals = fixture()
        reflection = np.diag([-1., 1., 1.])
        result = m.validate_pair(source @ reflection.T, normals @ reflection.T, source, normals)
        self.assertTrue(result["eligible"], result)
        self.assertFalse(result["main_pass"], result)
        self.assertTrue(result["control_pass"])
        self.assertAlmostEqual(result["detR"], 1., places=13)
        self.assertGreater(max(result["residuals"]), .04)

    def test_09_near_collinear_triangle_abstains_on_either_side(self):
        source, normals = fixture()
        bad = source.copy()
        bad[1:4] = [[-.1, 0., 0.], [.1, 0., 0.], [.0, 1e-5, 0.]]
        pairs = np.column_stack((np.arange(1, 6), np.arange(1, 6)))
        for query, support in ((bad, source), (source, bad)):
            with mock.patch.object(m, "_match", return_value=(pairs, [0.] * 5)):
                result = m.validate_pair(query, normals, support, normals)
            self.assertFalse(result["eligible"])
            self.assertFalse(result["main_pass"])
            self.assertFalse(result["control_pass"])
            self.assertEqual(result["reason"], "degenerate_fit_triangle")

    def test_10_determinism_rng_and_input_identity(self):
        coords, normals = fixture()
        coords.setflags(write=False)
        normals.setflags(write=False)
        before = coords.tobytes(), normals.tobytes()
        np_state, py_state = np.random.get_state(), random.getstate()
        result = m.validate_pair(coords, normals, coords, normals)
        for _ in range(4):
            self.assertEqual(result, m.validate_pair(coords, normals, coords, normals))
        self.assertEqual(before, (coords.tobytes(), normals.tobytes()))
        after = np.random.get_state()
        self.assertEqual(np_state[0], after[0])
        np.testing.assert_array_equal(np_state[1], after[1])
        self.assertEqual(np_state[2:], after[2:])
        self.assertEqual(py_state, random.getstate())

    def test_11_bad_patch_and_insufficient_context_abstain(self):
        coords, normals = fixture()
        cases = [(coords[:5], normals[:5], coords, normals),
                 (np.zeros((34, 3)), np.ones((34, 3)), coords, normals),
                 (coords, np.zeros_like(normals), coords, normals),
                 (coords, normals[:3], coords, normals),
                 (coords.astype(complex), normals, coords, normals)]
        bad = coords.copy()
        bad[2, 1] = np.nan
        cases.append((bad, normals, coords, normals))
        bad = coords.copy()
        bad[4] = [1., 0., 0.]
        cases.append((bad, normals, coords, normals))
        for values in cases:
            result = m.validate_pair(*values)
            self.assertFalse(result["eligible"], result)
            self.assertFalse(result["main_pass"])
            self.assertFalse(result["control_pass"])
            self.assertNotEqual(result["reason"], "unvalidated")
            json.dumps(result, allow_nan=False)


    def test_12_cached_descriptors_exact_full_dict_equivalence(self):
        source, normals = fixture()
        r, t = rotation(), np.array([.7, -.2, 1.])
        query, qnormal = source @ r.T + t, normals @ r.T
        for qxyz, qnorm in ((query, qnormal), (source @ np.diag([-1., 1., 1.]),
                                                   normals @ np.diag([-1., 1., 1.]))):
            qdesc = m.describe_patch(qxyz, qnorm)
            sdesc = m.describe_patch(source, normals)
            before = qdesc.tobytes(), sdesc.tobytes()
            qdesc.setflags(write=False)
            sdesc.setflags(write=False)
            expected = m.validate_pair(qxyz, qnorm, source, normals)
            self.assertEqual(expected, m.validate_pair(qxyz, qnorm, source, normals,
                                                      qdescriptor=qdesc, sdescriptor=sdesc))
            self.assertEqual(expected, m.validate_pair(qxyz, qnorm, source, normals,
                                                      qdescriptor=qdesc))
            self.assertEqual(expected, m.validate_pair(qxyz, qnorm, source, normals,
                                                      sdescriptor=sdesc))
            self.assertEqual(before, (qdesc.tobytes(), sdesc.tobytes()))

    def test_13_cached_descriptor_bad_shape_nonfinite_and_normals_rejected(self):
        coords, normals = fixture()
        valid = m.describe_patch(coords, normals)
        malformed = [valid[:, :15], valid[:-1], valid[:, :, None], valid.astype(complex)]
        for value in (np.nan, np.inf, -np.inf):
            bad = valid.copy()
            bad[0, 0] = value
            malformed.append(bad)
        for bad in malformed:
            for keyword in ("qdescriptor", "sdescriptor"):
                result = m.validate_pair(coords, normals, coords, normals, **{keyword: bad})
                self.assertFalse(result["eligible"], result)
                self.assertFalse(result["main_pass"])
                self.assertFalse(result["control_pass"])
                self.assertTrue(result["reason"].startswith("invalid_patch"))
        for badnorm in (np.zeros_like(normals), normals[:2]):
            result = m.validate_pair(coords, badnorm, coords, normals,
                                     qdescriptor=valid, sdescriptor=valid)
            self.assertFalse(result["eligible"], result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
