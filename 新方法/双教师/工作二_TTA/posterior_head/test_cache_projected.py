#!/usr/bin/env python3
"""Bounded synthetic CPU tests; no real scenes, model, checkpoint or GPU."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
spec = importlib.util.spec_from_file_location("n11_projected", Path(__file__).with_name("cache_projected.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def fixture(visits=3):
    rng = np.random.default_rng(51)
    basis = dict(base=np.eye(256, dtype=np.float64)[:2], novel=np.eye(256, dtype=np.float64)[:90])
    base = np.zeros((visits, 12, 256), np.float32)
    novel = np.zeros((visits, 45, 256), np.float32)
    base[:, :, :2] = rng.uniform(.01, 2., size=(visits, 12, 2))
    novel[:, :, :90] = rng.uniform(.01, 2., size=(visits, 45, 90))
    weights = dict(base=rng.normal(size=(1, 256)).astype(np.float32), novel=rng.normal(size=(1, 256)).astype(np.float32))
    logits = np.concatenate((base.astype(np.float64) @ weights["base"][0], novel.astype(np.float64) @ weights["novel"][0]), axis=1).astype(np.float32)
    return base, novel, logits, basis, weights


def fixture_code(name):
    local = Path(__file__).with_name(name)
    return local if local.is_file() else Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_posterior_head_20261107/code_v1") / name


def smoke_module():
    return m.load_module(fixture_code("smoke_capture.py"), "_fixture_projected_smoke", m.SMOKE_SHA)


class ProjectedTests(unittest.TestCase):
    def test_01_only_cpu_imports_fixed_budget_line_count_and_schema(self):
        self.assertNotIn("torch", sys.modules); self.assertNotIn("pointcept", sys.modules)
        for name in ("cache_projected.py", "test_cache_projected.py"):
            text = Path(__file__).with_name(name).read_text(encoding="utf-8")
            ast.parse(text, feature_version=(3, 8))
            if name == "cache_projected.py": self.assertLessEqual(len(text.splitlines()), 350)
        self.assertEqual(m.BUDGET, 600)
        self.assertEqual(m.SCENES, ("scene0152_02", "scene0078_02"))
        self.assertEqual(len(m.NPZ_KEYS), 12); self.assertEqual(len(m.ROOT_FILES) + 2 * 3, 11)
        self.assertEqual(m.sha(fixture_code("smoke_capture.py")), m.SMOKE_SHA)
        self.assertEqual(m.sha(fixture_code("adapter.py")), m.ADAPTER_SHA)

    def test_02_projected_storage_float32_source_weight_and_eta0_parity(self):
        base, novel, logits, basis, weights = fixture()
        before = [x.tobytes() for x in (base, novel, logits)]
        arrays, report = m.project_hidden(base, novel, logits, basis, weights)
        self.assertEqual(arrays["projected_base"].shape, (3, 12, 2))
        self.assertEqual(arrays["projected_novel"].shape, (3, 45, 90))
        for kind in ("base", "novel"):
            self.assertEqual(arrays["projected_" + kind].dtype, np.float32)
            self.assertEqual(report[kind]["actual_to_span_normresidual_max"], 0.)
            self.assertEqual(report[kind]["parameter_radius"], 10.)
        self.assertTrue(report["eta0_exact"])
        self.assertTrue(report["actual_source_weight"]["passed"])
        self.assertTrue(report["quantized_projected_source_weight"]["passed"])
        self.assertEqual(sum(x.nbytes for x in arrays.values()), 3 * 16296)
        self.assertEqual(before, [x.tobytes() for x in (base, novel, logits)])
        json.dumps(report, allow_nan=False)

    def test_03_dense_basis_quantization_and_residual_diagnostics(self):
        base, novel, _, _, weights = fixture(2); rng = np.random.default_rng(19)
        basis = {kind: np.linalg.qr(rng.normal(size=(256, rank)))[0].T.copy() for kind, rank in (("base", 2), ("novel", 90))}
        base = (rng.normal(size=(2, 12, 2)) @ basis["base"]).astype(np.float32)
        novel = (rng.normal(size=(2, 45, 90)) @ basis["novel"]).astype(np.float32)
        logits = np.concatenate((base.astype(np.float64) @ weights["base"][0], novel.astype(np.float64) @ weights["novel"][0]), axis=1).astype(np.float32)
        arrays, result = m.project_hidden(base, novel, logits, basis, weights)
        for kind, hidden in (("base", base), ("novel", novel)):
            coefficients = hidden.astype(np.float64) @ basis[kind].T
            residue = np.linalg.norm(hidden - coefficients @ basis[kind], axis=-1).max()
            quant = np.linalg.norm(coefficients - arrays["projected_" + kind], axis=-1).max()
            self.assertEqual(result[kind]["actual_to_span_normresidual_max"], float(residue))
            self.assertEqual(result[kind]["quantization_logit_error_bound_at_radius10"], float(quant) * 10)
            self.assertAlmostEqual(result[kind]["residual_logit_error_bound_at_radius10"], float(residue) * 10)

    def test_04_missing_source_weight_direction_cannot_pass_projection(self):
        base, novel, _, basis, weights = fixture(1)
        base[:] = 0; novel[:] = 0
        base[0, :, 5] = np.arange(1, 13)
        weights["base"][:] = 0; weights["base"][0, 5] = 1
        logits = np.concatenate((base @ weights["base"][0], novel @ weights["novel"][0]), axis=1)
        with self.assertRaisesRegex(ValueError, "projected float32 back-source parity"):
            m.project_hidden(base, novel, logits, basis, weights)

    def test_05_empty_selected_fragment_and_invalid_hidden(self):
        arrays, result = m.project_hidden(*fixture(0))
        self.assertEqual(arrays["projected_base"].shape, (0, 12, 2))
        self.assertEqual(arrays["projected_novel"].shape, (0, 45, 90))
        self.assertTrue(result["eta0_exact"])
        values = list(fixture())
        values[0] = values[0].astype(np.float64)
        with self.assertRaisesRegex(ValueError, "actual hidden schema"): m.project_hidden(*values)
        values = list(fixture()); values[1][0, 2, 4] = np.nan
        with self.assertRaisesRegex(ValueError, "actual hidden schema"): m.project_hidden(*values)

    def test_06_parity_argmax_softmax_and_elementwise_gates(self):
        expected = np.zeros((1, 57), np.float32); changed = expected.copy(); changed[0, 1] = 1e-6
        with self.assertRaisesRegex(ValueError, "parity failed"): m.logit_parity(changed, expected)
        expected[0, :2] = 10; changed = expected.copy(); changed[0, 0] += 8e-5
        with self.assertRaisesRegex(ValueError, "parity failed"): m.logit_parity(changed, expected)
        with self.assertRaisesRegex(ValueError, "schema/finite"): m.logit_parity(np.full((1, 57), np.nan), expected)

    def test_07_basis_fixed_sha_shape_and_orthonormal(self):
        basis = fixture()[3]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def write(b):
                with (folder / "span_arrays.npz").open("wb") as f: np.savez(f, **{kind + "_basis": value for kind, value in b.items()})
                (folder / "span_report.json").write_text(json.dumps(dict(status="completed", arrays_sha256=m.ARRAY_SHA)))
            write(basis); bindings = []
            actual = m.load_basis(folder, lambda path, digest: bindings.append((path.name, digest)))
            self.assertEqual(bindings, [("span_arrays.npz", m.ARRAY_SHA), ("span_report.json", m.REPORT_SHA)])
            for kind in basis: np.testing.assert_array_equal(actual[kind], basis[kind])
            broken = {key: value.copy() for key, value in basis.items()}; broken["base"][0] *= 2
            write(broken)
            with self.assertRaisesRegex(ValueError, "orthonormal"): m.load_basis(folder, lambda *args: None)
            broken = dict(base=basis["base"][:1], novel=basis["novel"]); write(broken)
            with self.assertRaisesRegex(ValueError, "dtype/shape"): m.load_basis(folder, lambda *args: None)

    def test_08_fixed_scene_roles_and_no_full_mode(self):
        rows = [dict(scene="scene0152_02", raw_points=424636, bank_rows=list(range(32))),
                dict(scene="scene0078_02", raw_points=85615, bank_rows=list(range(379))),
                dict(scene="scene9999_99", raw_points=424636, bank_rows=list(range(379)))]
        class Helper:
            @staticmethod
            def plan_rows(identity, manifest): return rows
        self.assertEqual([x["scene"] for x in m.scene_plan({}, {}, Helper)], list(m.SCENES))
        args = ["--" + key for key in ()]
        for key in ("bank-dir", "source-helper", "adapter", "smoke-helper", "basis-dir", "out-dir"): args += ["--" + key, "/fixture/" + key]
        with self.assertRaisesRegex(ValueError, "full stage"):
            m.main(args + ["--stage", "full"])

    def test_09_original_identity_and_aggregate_reuse(self):
        smoke = smoke_module(); ids = np.array([2, 0], np.int64)
        index = np.array([1, 0, 2], np.int64); raw, local, bank = smoke.intersection(index, ids)
        np.testing.assert_array_equal(index[local], ids[bank]); np.testing.assert_array_equal(raw, [0, 2])
        prob = np.arange(3 * 57, dtype=np.float32).reshape(3, 57) + 1; prob /= prob.sum(1, keepdims=True)
        expected, report = smoke.selected_aggregate(prob.copy(), np.ones(3, np.int32), prob[ids].copy(), np.ones(2, np.int32), ids)
        oracle = prob / prob.sum(1, keepdims=True)
        np.testing.assert_array_equal(expected, oracle[ids]); self.assertTrue(report["passed"])
        with self.assertRaisesRegex(ValueError, "non-placeholder"): smoke.check_placeholder(dict(segment=np.array([0, -1])))

    def test_10_scene_fields_dtype_and_uncompressed_npz_roundtrip(self):
        projected, _ = m.project_hidden(*fixture(2))
        arrays = dict(**projected, source_logits=fixture(2)[2], bank_row_index=np.array([8, 9], np.int64), fragment_index=np.array([0, 1], np.int32),
                      point_id=np.array([2, 3], np.int64), local_index=np.array([1, 4], np.int64), visit_count=np.ones(2, np.int32),
                      selected_bank_row_index=np.array([8, 9], np.int64), selected_point_id=np.array([2, 3], np.int64), selected_visit_count=np.ones(2, np.int32),
                      source_prob=np.ones((2, 57), np.float32) / 57)
        self.assertEqual(set(arrays), m.NPZ_KEYS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projected.npz"
            with path.open("xb") as f: np.savez(f, **arrays)
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z.files), m.NPZ_KEYS)
                for key, value in arrays.items(): np.testing.assert_array_equal(z[key], value)


if __name__ == "__main__": unittest.main(verbosity=2)
