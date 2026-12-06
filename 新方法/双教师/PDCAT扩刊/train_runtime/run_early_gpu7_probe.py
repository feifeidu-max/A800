"""Use only the user's existing GPU-7 window for a bounded input probe."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_reserved import BASE, REPO, UTC8, book, clock, digest, lease_covers, stop_child


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    now = datetime.now(UTC8)
    lease = {"reservation_id": 5, "gpu": 7, "start_utc8": "2026-11-25 00:00",
             "end_utc8": "2026-11-26 00:00"}
    require(lease_covers(book("mine").get("reservations", []), lease, now),
            "the existing GPU-7 reservation no longer covers this probe")
    devices = book("gpus")
    row = next((r for r in devices.get("gpus", []) if r.get("gpu") == 7), None)
    require(devices.get("stale") is False and row is not None and row.get("process_count") == 0,
            "GPU 7 is occupied or its status is stale")
    queue_path = BASE / "p0/teacher_queue_r1.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    stage = next(s for s in queue["stages"] if s["id"] == "teacher_p0_sc200_k1_r2_rev1")
    for item in stage["gates"]:
        require(digest(item["path"]) == item["sha256"], "teacher preparation gate changed")
        proof = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
        require(proof.get("complete") is True and proof.get("query_or_val_gt_used") is False,
                "input preparation gate is incomplete")
    cmd = list(stage["command"])
    require(digest(cmd[2]) == stage["script_sha256"], "teacher probe source changed")
    # Keep the original queued four-setting checks; this is a separate early diagnostic.
    output = BASE / "teacher_evidence/early_gpu7_sc200_k1_r2"
    require(not output.exists(), "the early probe already exists; reconcile it before another launch")
    cmd[cmd.index("--out-dir") + 1] = str(output)
    cmd[cmd.index("--scene-limit") + 1] = "1"
    end = clock(lease["end_utc8"])
    stop_at = min(end - timedelta(minutes=6), now + timedelta(minutes=15))
    require((stop_at - now).total_seconds() >= 60, "too little reserved time remains")
    state_path = BASE / "logs/early_gpu7_probe_state.json"
    log_path = BASE / "logs/early_gpu7_probe.log"
    require(not state_path.exists() and not log_path.exists(), "early probe needs reconciliation")
    state = {"schema": "pdcat_early_gpu_input_probe_v1", "gpu": 7, "reservation_id": 5,
             "start_utc8": now.isoformat(), "stop_by_utc8": stop_at.isoformat(),
             "lease_end_utc8": end.isoformat(), "scope": "teacher_input_probe_only",
             "parameter_training_started": False, "output": str(output), "status": "starting"}

    def save():
        temp = state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temp.replace(state_path)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "7"
    env["PDCAT_CLIP_CACHE"] = str(BASE / "assets/clip")
    env["PDCAT_GPU_DEADLINE_UTC8"] = end.isoformat()
    child = None
    save()
    try:
        with log_path.open("x", encoding="utf-8") as out:
            child = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=out,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status="running", pid=child.pid)
            save()
            print(json.dumps(state), flush=True)
            next_check = time.monotonic() + 60
            while child.poll() is None:
                if datetime.now(UTC8) >= stop_at:
                    stop_child(child, grace_seconds=10)
                    state["status"] = "reserved_time_limit"
                    break
                if time.monotonic() >= next_check:
                    next_check = time.monotonic() + 60
                    if not lease_covers(book("mine").get("reservations", []), lease, datetime.now(UTC8)):
                        stop_child(child, grace_seconds=10)
                        state["status"] = "reservation_no_longer_usable"
                        break
                time.sleep(5)
        if state["status"] == "running":
            state["status"] = "short_probe_completed" if child.returncode == 0 else "probe_failed"
        state["returncode"] = child.returncode
        state["finished_utc8"] = datetime.now(UTC8).isoformat()
        save()
        print(json.dumps(state), flush=True)
        return 0 if state["status"] == "short_probe_completed" else 1
    finally:
        if child is not None and child.poll() is None:
            stop_child(child, grace_seconds=10)


if __name__ == "__main__":
    raise SystemExit(main())
