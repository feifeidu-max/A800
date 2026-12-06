#!/usr/bin/env python3
"""CPU-only dispatch gate fixture. Linux fcntl required; no worker or GPU launch.
All paths/data are temporary. Never imports the source extractor or Torch.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

DISPATCH_SHA = "467ea64a3368e0065b534f52920464bf8ffe1816dad776e4034fd6be8fd497af"
DISPATCH = Path(__file__).resolve().with_name("dispatch_source_cache.py")
if hashlib.sha256(DISPATCH.read_bytes()).hexdigest() != DISPATCH_SHA:
    raise RuntimeError("Gate fixture requires the reviewed dispatch SHA")
spec = importlib.util.spec_from_file_location("n7_dispatch_gate_fixture", DISPATCH)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


class SourceDispatchGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "native"
        self.selective = Path(temporary.name) / "selective"
        fixed = {}
        for name in ("bank/manifest.json", "bank/control_memory.npz", "dev/run.json"):
            path = self.selective / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("synthetic identity only: " + name).encode())
            fixed[name] = d.sha(path)
        code = self.root / "code"
        code.mkdir(parents=True)
        for name in ("cache_source.py", "test_cache_source.py", "dispatch_source_cache.py"):
            (code / name).write_bytes(b"# Hash-only fixture, never imported or run.\n")
        self.smoke = self.root / "runs/smoke_attempt2"
        self.seal = self.smoke / "output_seal.json"
        self.summary = self.smoke / "summary.json"
        write(self.seal, {"artifacts": {"fixture": "known"}})
        write(self.summary, {"status": "completed", "smoke_passed": True,
                             "output_seal_sha256": d.sha(self.seal)})
        self.audit_path = self.root / "runs/audits/matched.json"
        self.audit = {"passed": True, "smoke_out": str(self.smoke),
                      "summary_sha256": d.sha(self.summary),
                      "output_seal_sha256": d.sha(self.seal)}
        write(self.audit_path, self.audit)
        patches = (mock.patch.object(d, "ROOT", self.root),
                   mock.patch.object(d, "SELECTIVE", self.selective),
                   mock.patch.object(d, "FIXED", fixed),
                   mock.patch.object(d.subprocess, "Popen", side_effect=AssertionError("No process launch allowed")))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def specification(self):
        # Calls only the pure launch-spec/gate function, never dispatch main().
        return d.specification(attempt=1, smoke_attempt=2, audit_name="matched.json")

    def test_matching_passed_audit_binds_all_current_evidence(self):
        result = self.specification()
        expected = {str(path): d.sha(path) for path in (self.summary, self.seal, self.audit_path)}
        self.assertEqual(result["smoke_evidence_sha256"], expected)
        self.assertEqual(result["smoke_attempt"], 2)
        self.assertFalse(result["automatic_next_stage"])
        self.assertNotIn("torch", sys.modules)
        d.subprocess.Popen.assert_not_called()

    def test_missing_and_wrong_smoke_summary_seal_are_all_rejected(self):
        wrong = {"smoke_out": str(self.root / "runs/smoke_attempt1"),
                 "summary_sha256": "0" * 64, "output_seal_sha256": "0" * 64}
        for field in wrong:
            for mode in ("missing", "wrong"):
                with self.subTest(field=field, mode=mode):
                    value = copy.deepcopy(self.audit)
                    if mode == "missing":
                        del value[field]
                    else:
                        value[field] = wrong[field]
                    write(self.audit_path, value)
                    with self.assertRaisesRegex(RuntimeError, "audit belongs to different outputs"):
                        self.specification()
        d.subprocess.Popen.assert_not_called()

    def test_nonpassed_audit_cannot_release_gate(self):
        for mode in ("missing", False, 1):
            with self.subTest(passed=mode):
                value = copy.deepcopy(self.audit)
                if mode == "missing":
                    del value["passed"]
                else:
                    value["passed"] = mode
                write(self.audit_path, value)
                with self.assertRaisesRegex(RuntimeError, "independent audit must pass"):
                    self.specification()
        d.subprocess.Popen.assert_not_called()

    def test_failed_smoke_cannot_release_even_with_matching_passed_audit(self):
        write(self.summary, {"status": "failed", "smoke_passed": False,
                             "output_seal_sha256": d.sha(self.seal)})
        self.audit["summary_sha256"] = d.sha(self.summary)
        write(self.audit_path, self.audit)
        with self.assertRaisesRegex(RuntimeError, "N7-A must pass"):
            self.specification()
        d.subprocess.Popen.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
