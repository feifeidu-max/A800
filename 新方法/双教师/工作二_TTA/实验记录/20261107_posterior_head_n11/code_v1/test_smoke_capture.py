#!/usr/bin/env python3
"""Bounded NumPy CPU fixtures for N11 worker; no model/data/GPU/runtime changes."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock
import numpy as np
spec = importlib.util.spec_from_file_location("n11_smoke", Path(__file__).with_name("smoke_capture.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class Tensor:
    def __init__(self, value): self.value = np.asarray(value, dtype=np.float32)
    @property
    def shape(self): return self.value.shape
    @property
    def ndim(self): return self.value.ndim
    @property
    def dtype(self): return np.dtype(np.float32)
    def __len__(self): return len(self.value)
    def __sub__(self, other): return Tensor(self.value - other.value)
    def __ne__(self, other): return Tensor(self.value != other.value)
    def abs(self): return Tensor(np.abs(self.value))
    def max(self): return self.value.max()
    def sum(self): return self.value.sum()
    def argmax(self, axis): return Tensor(self.value.argmax(axis))


class TorchFixture:
    float32 = np.dtype(np.float32)
    @staticmethod
    def isfinite(value): return np.isfinite(value.value)
    @staticmethod
    def allclose(a, b, **kwargs): return np.allclose(a.value, b.value, **kwargs)
    @staticmethod
    def softmax(value, axis):
        data = value.value - value.value.max(axis=axis, keepdims=True)
        exp = np.exp(data); return Tensor(exp / exp.sum(axis=axis, keepdims=True))


class SmokeTests(unittest.TestCase):
    def test_01_fixed_cpu_import_and_code_budget(self):
        self.assertNotIn("torch", sys.modules); self.assertNotIn("pointcept", sys.modules)
        for filename in ("smoke_capture.py", "test_smoke_capture.py"):
            text = Path(__file__).with_name(filename).read_text(encoding="utf-8")
            ast.parse(text, feature_version=(3, 8))
            if filename == "smoke_capture.py": self.assertLessEqual(len(text.splitlines()), 300)
        self.assertEqual(len(m.FILES), 6)
        self.assertEqual(m.sha(Path(__file__).with_name("adapter.py")), m.ADAPTER_SHA)
        helper = Path(__file__).parents[1] / "native_semantics/cache_source.py"
        if not helper.is_file():
            helper = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107/code/cache_source.py")
        self.assertEqual(m.sha(helper), m.HELPER_SHA)

    def test_02_intersection_unsorted_raw_and_bank_preserves_id(self):
        index = np.array([5, 1, 7, 3], np.int64); ids = np.array([3, 5, 0], np.int64)
        raw, local, bank = m.intersection(index, ids)
        np.testing.assert_array_equal(raw, [3, 5])
        np.testing.assert_array_equal(index[local], raw); np.testing.assert_array_equal(ids[bank], raw)
        empty = m.intersection(index, np.array([0], np.int64))
        self.assertTrue(all(x.shape == (0,) and x.dtype == np.int64 for x in empty))
        with self.assertRaisesRegex(ValueError, "duplicate"): m.intersection(np.array([1, 1]), ids)

    def test_03_selected_all_fragment_sum_normalization_exact(self):
        full = np.zeros((5, 57), np.float32); count = np.zeros(5, np.int32)
        ids = np.array([4, 1], np.int64); selected = np.zeros((2, 57), np.float32); visits = np.zeros(2, np.int32)
        rng = np.random.default_rng(5)
        for index in (np.array([3, 1, 0]), np.array([4, 2, 1]), np.array([2, 0, 4])):
            logits = rng.normal(size=(3, 57)).astype(np.float32)
            prob = np.exp(logits - logits.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
            _, local, bank = m.intersection(index, ids)
            full[index] += prob; count[index] += 1
            selected[bank] += prob[local]; visits[bank] += 1
        expected, report = m.selected_aggregate(full, count, selected, visits, ids)
        np.testing.assert_array_equal(expected, selected)
        self.assertTrue(report["passed"]); self.assertEqual(report["maxabs"], 0.)
        self.assertEqual(visits.tolist(), [2, 2])
        broken = count.copy(); broken[3] = 0
        with self.assertRaisesRegex(ValueError, "coverage"):
            m.selected_aggregate(full.copy(), broken, selected.copy(), visits, ids)
        with self.assertRaisesRegex(ValueError, "differs"):
            m.selected_aggregate(full.copy(), count, np.roll(selected, 1, axis=1), visits, ids)

    def test_04_placeholder_removed_and_nonidentity_mapping_rejected(self):
        item = dict(segment=np.full(5, -1), origin_segment=np.full(5, -1), inverse=None)
        self.assertEqual(m.check_placeholder(item), 5); self.assertNotIn("segment", item); self.assertNotIn("origin_segment", item)
        for data in (dict(segment=np.array([-1, 0])), dict(segment=np.full(2, -1), origin_segment=np.array([-1, 3])),
                     dict(segment=np.full(2, -1), inverse=np.array([1, 0]))):
            with self.assertRaises(ValueError): m.check_placeholder(data)

    def test_05_three_fixed_parity_gates_and_empty_selection(self):
        torch = TorchFixture(); expected = Tensor(np.zeros((2, 57)))
        self.assertTrue(m.parity(torch, expected, Tensor(expected.value.copy()))["passed"])
        self.assertTrue(m.parity(torch, Tensor(np.zeros((0, 57))), Tensor(np.zeros((0, 57))))["passed"])
        tie = np.zeros((1, 57), np.float32); changed = tie.copy(); changed[0, 1] = 1e-6
        with self.assertRaisesRegex(ValueError, "hard"): m.parity(torch, Tensor(tie), Tensor(changed))
        large = np.zeros((1, 57), np.float32); large[0, :2] = 10.
        changed = large.copy(); changed[0, 0] += 8e-5
        with self.assertRaisesRegex(ValueError, "hard"): m.parity(torch, Tensor(large), Tensor(changed))
        with self.assertRaisesRegex(ValueError, "hard"): m.parity(torch, expected, Tensor(np.ones((2, 57)) * .001))
        nonfinite = expected.value.copy(); nonfinite[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"): m.parity(torch, expected, Tensor(nonfinite))

    def test_06_fresh_cli_budget_and_failure_three_terminal_files(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}):
            root = Path(tmp); out = root / "attempt"
            args = ["--bank-dir", str(root / "bank"), "--source-helper", str(root / "helper.py"), "--adapter", str(root / "adapter.py"), "--out-dir", str(out)]
            with self.assertRaisesRegex(ValueError, "180"): m.main(args + ["--wall-seconds", "179"])
            with mock.patch.object(m, "execute", side_effect=ValueError("fixture capture failure")):
                self.assertEqual(m.main(args + ["--wall-seconds", "180"]), 1)
            for name in ("summary.json", "run.json", "progress.json"):
                state = json.loads((out / name).read_text(encoding="utf-8"))
                self.assertEqual(state["status"], "failed"); self.assertFalse(state["smoke_passed"]); self.assertFalse(state["completed"])
                self.assertIn("fixture capture failure", state["error"])
            with self.assertRaisesRegex(ValueError, "fresh"): m.main(args + ["--wall-seconds", "180"])

    def test_07_success_only_after_three_writes_and_late_deadline_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); terminal = m.Terminal(out, 10)
            terminal.progress("fixture", 0, 1)
            terminal.finish(dict(engineering_only=True, accuracy_evaluated=False))
            self.assertTrue(terminal.success_verified)
            for name in ("summary.json", "run.json", "progress.json"):
                self.assertTrue(json.loads((out / name).read_text())["smoke_passed"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); terminal = m.Terminal(out, .02); original = m.write_json
            def slow(path, value):
                original(path, value)
                if path.name == "progress.json" and value.get("status") == "completed": time.sleep(.03)
            with mock.patch.object(m, "write_json", side_effect=slow):
                with self.assertRaises(m.BudgetExceeded): terminal.finish({})
            self.assertFalse(terminal.success_verified)
            terminal.fail("budget_exhausted", "fixture late completion")
            for name in ("summary.json", "run.json", "progress.json"):
                self.assertFalse(json.loads((out / name).read_text())["smoke_passed"])

    def test_08_watchdog_exit_even_terminal_write_fails_and_parity_flush_survives(self):
        with tempfile.TemporaryDirectory() as tmp:
            terminal = m.Terminal(Path(tmp), 10)
            with mock.patch.object(m, "write_json", side_effect=OSError("disk fixture")), mock.patch.object(m.os, "_exit", side_effect=RuntimeError("exit2")) as exit_fn:
                with self.assertRaisesRegex(RuntimeError, "exit2"): terminal.expire()
            exit_fn.assert_called_once_with(2)
            terminal = m.Terminal(Path(tmp), 10)
            terminal.publish("parity.json", dict(fragments=[dict(fragment_index=0, N=5, M=0, status="source_started")], passed=False))
            terminal.fail("failed", "fixture incomplete fragment")
            proof = json.loads((Path(tmp) / "parity.json").read_text())
            self.assertEqual(proof["fragments"][0]["status"], "source_started")
            self.assertFalse(proof["passed"])


    def test_09_fail_attempts_all_three_terminal_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            terminal = m.Terminal(Path(tmp), 10); original = m.write_json; tried = []
            def first_fails(path, value):
                tried.append(path.name)
                if path.name == "summary.json": raise OSError("first receipt fixture")
                original(path, value)
            with mock.patch.object(m, "write_json", side_effect=first_fails):
                terminal.fail("failed", "capture fixture")
            self.assertEqual(tried, ["summary.json", "run.json", "progress.json"])
            self.assertEqual(len(terminal.state["terminal_write_errors"]), 1)
            for name in ("run.json", "progress.json"):
                saved = json.loads((Path(tmp) / name).read_text())
                self.assertFalse(saved["smoke_passed"]); self.assertFalse(saved["completed"])

    def test_10_explicit_feature_io_import_without_extractor_registry(self):
        fake = type("Extractor", (), {"__module__": "_unregistered_source_fixture"})()
        self.assertNotIn(type(fake).__module__, sys.modules)
        path = Path(__file__).parents[1] / "joint_inference/feature_io.py"
        if not path.is_file():
            path = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/code/feature_io.py")
        io = m.module(path, "_fixture_explicit_feature_io", "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360")
        self.assertEqual(io.stable_seed(20261106, "train", "scene0000_00"), io.stable_seed(20261106, "train", "scene0000_00"))
        with self.assertRaisesRegex(ValueError, "forbidden"):
            io.query_model_input(dict(segment=np.array([-1])))
        source = Path(m.__file__).read_text(encoding="utf-8")
        self.assertNotIn("sys.modules[type(extractor).__module__]", source)
        self.assertIn('module(helper.EXTRACTOR, "_n11_feature_io", helper.EXTRACTOR_SHA)', source)


if __name__ == "__main__": unittest.main(verbosity=2)
