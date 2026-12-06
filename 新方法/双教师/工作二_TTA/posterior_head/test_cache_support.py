#!/usr/bin/env python3
"""N11-C bounded CPU fixtures: gates, reuse, coverage and resources; no GPU/data."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
spec = importlib.util.spec_from_file_location("n11_support", Path(__file__).with_name("cache_support.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen(name, folder):
    local = Path(__file__).with_name(name)
    return local if local.is_file() else Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_posterior_head_20261107") / folder / name


def projected():
    path = frozen("cache_projected.py", "code_projected_v1")
    need_sha = digest(path); assert need_sha == m.PROJECTED_SHA
    spec = importlib.util.spec_from_file_location("_fixture_C_projected", path)
    p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p); return p


def gate_fixture(root, p):
    helper = SimpleNamespace(MODEL_SHA="model", SEED=20261106, CONFIG_SHA="cfg", CHECKPOINT_SHA="ckpt", EXTRACTOR_SHA="extractor", BANK_SHA="bank", CONTROL_SHA="control")
    def write(name, value):
        path = root / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8"); return digest(path)
    write("runtime.json", dict(source_model_state="model", seed=20261106, basis_arrays_sha256=p.ARRAY_SHA, basis_report_sha256=p.REPORT_SHA))
    write("state.json", dict(model_before="model", model_after="model", rng_backend_before={"rng": 1}, rng_backend_after={"rng": 1}))
    hashes = [p.SMOKE_SHA, p.HELPER_SHA, p.ADAPTER_SHA, "cfg", "ckpt", "extractor", "bank", "control"]
    write("input_identity.json", dict(input_sha256={str(i): value for i, value in enumerate(hashes)}))
    for name in sorted(m.expected_files(p.SCENES, p.ROOT_FILES) - {"runtime.json", "state.json", "input_identity.json"}): write(name, {"fixture": name})
    files = {name: digest(root / name) for name in m.expected_files(p.SCENES, p.ROOT_FILES)}
    seal_sha = write("seal.json", dict(files=files))
    summary_sha = write("summary.json", dict(engineering_cache_passed=True, completed=True, labels_read=False, seal_sha256=seal_sha, artifact_sha256=files))
    old = "C:\\audited\\different\\B"; old_basis = "C:\\audited\\basis"
    verified = {old + "\\" + name.replace("/", "\\"): value for name, value in dict(files, **{"summary.json": summary_sha, "seal.json": seal_sha}).items()}
    verified.update({old_basis + "\\span_arrays.npz": p.ARRAY_SHA, old_basis + "\\span_report.json": p.REPORT_SHA})
    audit = dict(passed=True, summary_sha256=summary_sha, seal_sha256=seal_sha, verifier_sha256=m.VERIFIER_SHA,
                 scenes={scene: {} for scene in p.SCENES}, verified_sha256=verified, out_dir=old, basis_dir=old_basis)
    audit_sha = write("audit.json", audit)
    return helper, audit, dict(SUMMARY_SHA=summary_sha, SEAL_SHA=seal_sha, AUDIT_SHA=audit_sha)


class SupportTests(unittest.TestCase):
    def test_01_frozen_cpu_import_line_budget_and_716_files(self):
        self.assertNotIn("torch", sys.modules); self.assertNotIn("pointcept", sys.modules)
        for name in ("cache_support.py", "test_cache_support.py"):
            text = Path(__file__).with_name(name).read_text(encoding="utf-8")
            ast.parse(text, feature_version=(3, 8))
            if name == "cache_support.py": self.assertLessEqual(len(text.splitlines()), 250)
        p = projected()
        scenes = ["scene%04d_00" % i for i in range(237)]
        self.assertEqual(len(m.expected_files(scenes, p.ROOT_FILES)), 716)
        self.assertEqual((m.BUDGET, m.MAX_NPZ_BYTES, m.MIN_FREE_BYTES), (3600, 3 * 1024**3, 8 * 1024**3))
        self.assertNotIn("monkeypatch", Path(m.__file__).read_text(encoding="utf-8"))

    def test_02_engineering_gate_binds_exact_audit_and_cross_platform_paths(self):
        p = projected()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); helper, audit, constants = gate_fixture(root, p)
            def bind(path, expected=None):
                actual = digest(path)
                if expected is not None: m.need(actual == expected, "fixture SHA mismatch")
                return actual
            with mock.patch.multiple(m, **constants):
                result = m.engineering_gate(root, root / "audit.json", p, helper, bind)
                self.assertTrue(result[2]["passed"])
                self.assertNotEqual(result[2]["out_dir"], str(root))
                bad = dict(audit, passed=False); (root / "audit.json").write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, "SHA"):
                    m.engineering_gate(root, root / "audit.json", p, helper, bind)
            for key, value, expected in (("passed", False, "independent B audit"), ("verifier_sha256", "other", "independent B audit"),
                                         ("summary_sha256", "other", "independent B audit"), ("scenes", {}, "scenes/labels")):
                changed = dict(audit); changed[key] = value
                (root / "audit.json").write_text(json.dumps(changed)); modified = dict(constants, AUDIT_SHA=digest(root / "audit.json"))
                with mock.patch.multiple(m, **modified), self.assertRaisesRegex(ValueError, expected):
                    m.engineering_gate(root, root / "audit.json", p, helper, bind)
            changed = dict(audit, verified_sha256=dict(audit["verified_sha256"]))
            changed["verified_sha256"][audit["out_dir"] + "\\summary.json"] = "other"
            (root / "audit.json").write_text(json.dumps(changed))
            with mock.patch.multiple(m, **dict(constants, AUDIT_SHA=digest(root / "audit.json"))), self.assertRaisesRegex(ValueError, "artifact identity"):
                m.engineering_gate(root, root / "audit.json", p, helper, bind)

    def test_03_resource_gate_counts_all_npz_and_checks_startup_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / "scenes/x").mkdir(parents=True)
            (root / "head.npz").write_bytes(b"12345"); (root / "scenes/x/projected.npz").write_bytes(b"1234567")
            (root / "other.json").write_bytes(b"unrelated")
            self.assertEqual(m.resource_gate(root), 12)
            with mock.patch.object(m, "MAX_NPZ_BYTES", 11), self.assertRaisesRegex(ValueError, "3GiB"):
                m.resource_gate(root)
            self.assertEqual((root / "scenes/x/projected.npz").stat().st_size, 7)
            with mock.patch.object(m.shutil, "disk_usage", return_value=SimpleNamespace(free=m.MIN_FREE_BYTES-1)), self.assertRaisesRegex(ValueError, "8GiB"):
                m.resource_gate(root, startup=True)
            with mock.patch.object(m.shutil, "disk_usage", return_value=SimpleNamespace(free=m.MIN_FREE_BYTES)):
                self.assertEqual(m.resource_gate(root, startup=True), 12)

    def test_04_reuse_copy_exact_hash_never_overwrites_or_edits_old(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / "B/parity.json"; source.parent.mkdir()
            source.write_bytes(b'{"old_producer":true}'); expected = digest(source)
            out = root / "C"; out.mkdir(); target = out / "scenes/scene0152_02/parity.json"
            p = SimpleNamespace(sha=digest)
            m.copy_verified(source, target, expected, p, out)
            self.assertEqual(digest(source), digest(target)); self.assertEqual(digest(source), expected)
            with self.assertRaisesRegex(ValueError, "destination"):
                m.copy_verified(source, target, expected, p, out)
            with self.assertRaisesRegex(ValueError, "source changed"):
                m.copy_verified(source, out / "other.json", "wrong", p, out)
            self.assertFalse((out / "other.json").exists())

    def test_05_head_basis_bytes_and_dtypes_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "basis.npz"; values = {"base_basis": np.eye(3, dtype=np.float64)}
            np.savez(path, **values); m.equal_arrays(path, values)
            with self.assertRaisesRegex(ValueError, "fields"):
                m.equal_arrays(path, {"other": values["base_basis"]})
            with self.assertRaisesRegex(ValueError, "bytes"):
                m.equal_arrays(path, {"base_basis": values["base_basis"].astype(np.float32)})
            wrong = values["base_basis"].copy(); wrong[1, 1] = -1
            with self.assertRaisesRegex(ValueError, "bytes"):
                m.equal_arrays(path, {"base_basis": wrong})

    def test_06_authorized_rows_point_ids_and_visit_counts(self):
        p = projected(); row = dict(bank_rows=[2, 0]); identity = dict(point_id=np.array([8, 9, 4], np.int64))
        arrays = {key: np.empty((0,), np.float32) for key in p.NPZ_KEYS}
        arrays.update(selected_bank_row_index=np.array([2, 0], np.int64), selected_point_id=np.array([4, 8], np.int64),
                      selected_visit_count=np.array([2, 1], np.int32), bank_row_index=np.array([2, 0, 2], np.int64), point_id=np.array([4, 8, 4], np.int64))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projected.npz"
            np.savez(path, **arrays); self.assertEqual(m.check_rows(path, row, identity, p.NPZ_KEYS), [2, 0])
            for key, bad, reason in (("selected_bank_row_index", np.array([0, 2], np.int64), "identity/visits"),
                                     ("selected_visit_count", np.array([1, 1], np.int32), "count mismatch"),
                                     ("bank_row_index", np.array([2, 1, 2], np.int64), "authorization"),
                                     ("point_id", np.array([4, 9, 4], np.int64), "identity/count")):
                changed = dict(arrays); changed[key] = bad; np.savez(path, **changed)
                with self.assertRaisesRegex(ValueError, reason): m.check_rows(path, row, identity, p.NPZ_KEYS)

    def test_07_cli_no_budget_override_and_fresh_output(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}):
            root = Path(tmp); args = []
            for key in ("bank-dir", "source-helper", "adapter", "smoke-helper", "basis-dir", "projected-helper", "engineering-dir", "engineering-audit"):
                args += ["--" + key, str(root / key)]
            out = root / "out"; out.mkdir(); (out / "keep.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "fresh OUT"):
                m.main(args + ["--out-dir", str(out)])
            with self.assertRaises(SystemExit):
                with mock.patch("sys.stderr"): m.main(args + ["--out-dir", str(root / "fresh"), "--wall-seconds", "3601"])
            self.assertTrue((out / "keep.json").is_file())


if __name__ == "__main__": unittest.main(verbosity=2)
