"""Check the reservation boundary and fail-closed experiment gates."""

from datetime import timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("run_reserved", Path(__file__).with_name("run_reserved.py"))
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class QueueTests(unittest.TestCase):
    def queue(self, root):
        script = root / "repo/ext_train/probe.py"
        script.parent.mkdir(parents=True)
        script.write_text("raise RuntimeError('test must never launch this')\n", encoding="utf-8")
        gate = root / "gate.json"
        gate.write_text(json.dumps({"complete": True, "query_or_val_gt_used": False}), encoding="utf-8")
        q = {"schema": "pdcat_reserved_queue_v1", "reservation_id": 12, "gpu": 2,
             "start_utc8": "2026-11-26 00:00", "end_utc8": "2026-11-28 00:00",
             "ready": True, "stages": [{"id": "probe", "kind": "teacher_export",
             "command": [str(root / "env_pointcept/bin/python"), "-I", str(script)],
             "script_sha256": RUNNER.digest(script),
             "gates": [{"path": str(gate), "sha256": RUNNER.digest(gate)}]}]}
        return q, script, gate

    def test_lease_end_is_exclusive(self):
        q = {"reservation_id": 12, "gpu": 2, "start_utc8": "2026-11-26 00:00",
             "end_utc8": "2026-11-28 00:00"}
        row = {"id": 12, "user": "duqifei", "gpus": [2], "status": "pending",
               "start": q["start_utc8"], "end": q["end_utc8"]}
        start, end = RUNNER.clock(q["start_utc8"]), RUNNER.clock(q["end_utc8"])
        self.assertFalse(RUNNER.lease_covers([row], q, start - timedelta(seconds=1)))
        self.assertTrue(RUNNER.lease_covers([row], q, start))
        self.assertFalse(RUNNER.lease_covers([row], q, end))
        row["status"] = "cancelled"
        self.assertFalse(RUNNER.lease_covers([row], q, start))
        row.update(status="active", gpus=[7])
        self.assertFalse(RUNNER.lease_covers([row], q, start))

    def test_gpu0_uses_its_own_lease_and_waits_for_1400_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, _ = self.queue(root)
            q.update(reservation_id=14, gpu=0, start_utc8="2026-11-26 12:00")
            self.assertEqual(RUNNER.validate_queue(q, root), q)
            agreed = RUNNER.clock("2026-11-26 14:00")
            self.assertEqual(RUNNER.execution_start(q), agreed)
            row = {"id": 14, "user": "duqifei", "gpus": [0], "status": "pending",
                   "start": q["start_utc8"], "end": q["end_utc8"]}
            earlier = RUNNER.clock("2026-11-26 13:50")
            self.assertTrue(RUNNER.lease_covers([row], q, earlier))
            self.assertLess(earlier, RUNNER.execution_start(q))
            q["not_before_utc8"] = "2026-11-26 13:59"
            with self.assertRaisesRegex(ValueError, "agreed handoff"):
                RUNNER.validate_queue(q, root)

    def test_cannot_select_an_unapproved_or_mismatched_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, _ = self.queue(root)
            for reservation_id, gpu in ((12, 0), (14, 2), (15, 0), (12, 7)):
                q.update(reservation_id=reservation_id, gpu=gpu)
                with self.subTest(reservation_id=reservation_id, gpu=gpu), self.assertRaisesRegex(ValueError, "authorized"):
                    RUNNER.validate_queue(q, root)

    def test_teacher_preparation_does_not_authorize_training(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, _ = self.queue(root)
            self.assertEqual(RUNNER.validate_queue(q, root), q)
            q["stages"][0]["kind"] = "training"
            with self.assertRaisesRegex(ValueError, "full training-readiness"):
                RUNNER.validate_queue(q, root)

    def test_script_or_gate_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, script, gate = self.queue(root)
            script.write_text("pass\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stage source has changed"):
                RUNNER.validate_queue(q, root)
            q["stages"][0]["script_sha256"] = RUNNER.digest(script)
            gate.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "gate has changed"):
                RUNNER.validate_queue(q, root)

    def test_query_labels_or_incomplete_inputs_block_execution(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, gate = self.queue(root)
            for proof in ({"complete": False, "query_or_val_gt_used": False},
                          {"complete": True, "query_or_val_gt_used": True},
                          {"complete": True}):
                gate.write_text(json.dumps(proof), encoding="utf-8")
                q["stages"][0]["gates"][0]["sha256"] = RUNNER.digest(gate)
                with self.assertRaisesRegex(ValueError, "incomplete or uses query"):
                    RUNNER.validate_queue(q, root)

    def test_empty_and_unready_queues_are_not_completion(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, _ = self.queue(root)
            q["stages"] = []
            with self.assertRaisesRegex(ValueError, "real commands"):
                RUNNER.validate_queue(q, root)
            q["ready"] = False
            self.assertFalse(RUNNER.validate_queue(q, root)["ready"])

    def test_stage_log_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, _ = self.queue(root)
            q["stages"][0]["id"] = "../other_run"
            with self.assertRaisesRegex(ValueError, "filename-safe"):
                RUNNER.validate_queue(q, root)

    def test_queue_cannot_extend_lease(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q, _, _ = self.queue(root)
            q["end_utc8"] = "2026-11-29 00:00"
            with self.assertRaisesRegex(ValueError, "cannot extend"):
                RUNNER.validate_queue(q, root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
