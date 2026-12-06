"""Execute an explicitly ready experiment queue inside one GPU reservation."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

UTC8 = timezone(timedelta(hours=8))
BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
PYTHON = BASE / "env_pointcept/bin/python"
REPO = BASE / "repo"
RESERVATIONS = {
    12: {"gpu": 2, "start_utc8": "2026-11-26 00:00", "end_utc8": "2026-11-28 00:00",
         "not_before_utc8": "2026-11-26 00:00"},
    14: {"gpu": 0, "start_utc8": "2026-11-26 12:00", "end_utc8": "2026-11-28 00:00",
         "not_before_utc8": "2026-11-26 14:00"},
}


def clock(value):
    return datetime.strptime(value, "%Y-%m-%d %H:%M").replace(tzinfo=UTC8)


def lease_covers(reservations, wanted, now):
    for row in reservations:
        if row.get("id") != wanted["reservation_id"]:
            continue
        if row.get("gpus") != [wanted["gpu"]] or row.get("user") != "duqifei":
            return False
        if row.get("status") not in {"pending", "active", "confirmed", "approved"}:
            return False
        return (clock(row["start"]) <= now < clock(row["end"])
                and row["start"] == wanted["start_utc8"]
                and row["end"] == wanted["end_utc8"])
    return False


def digest(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def within(path, root):
    path = path.resolve(strict=True)
    try:
        path.relative_to(root.resolve(strict=True))
    except ValueError:
        raise ValueError("queue path escapes isolated experiment root")
    return path


def execution_start(queue):
    approved = RESERVATIONS.get(queue.get("reservation_id"))
    if approved is None or queue.get("gpu") != approved["gpu"]:
        raise ValueError("queue does not match an authorized reservation")
    if (queue["start_utc8"], queue["end_utc8"]) != (approved["start_utc8"], approved["end_utc8"]):
        raise ValueError("queue cannot extend the booked window")
    agreed = clock(approved["not_before_utc8"])
    declared = clock(queue.get("not_before_utc8", approved["not_before_utc8"]))
    if declared < agreed or declared >= clock(queue["end_utc8"]):
        raise ValueError("queue cannot start before the agreed handoff")
    return declared


def validate_queue(queue, base=BASE):
    if queue.get("schema") != "pdcat_reserved_queue_v1":
        raise ValueError("unknown queue schema")
    execution_start(queue)
    if clock(queue["start_utc8"]) >= clock(queue["end_utc8"]):
        raise ValueError("invalid reservation interval")
    if not isinstance(queue.get("ready"), bool):
        raise ValueError("queue must explicitly declare readiness")
    stages = queue.get("stages")
    if not isinstance(stages, list):
        raise ValueError("missing stages")
    if queue["ready"] and not stages:
        raise ValueError("a ready queue must contain real commands")
    ids = set()
    for stage in stages:
        if (not isinstance(stage.get("id"), str)
                or re.fullmatch(r"[A-Za-z0-9_-]+", stage["id"]) is None
                or stage["id"] in ids):
            raise ValueError("stage IDs must be unique filename-safe identifiers")
        ids.add(stage["id"])
        if stage.get("kind") not in {"teacher_export", "training", "cpu_preparation"}:
            raise ValueError("unsupported stage kind")
        cmd = stage.get("command", [])
        if not cmd or cmd[0] != str(base / "env_pointcept/bin/python"):
            raise ValueError("queue must use the isolated Python")
        if len(cmd) < 3 or cmd[1] != "-I":
            raise ValueError("isolated interpreter mode is mandatory")
        script = within(Path(cmd[2]), base / "repo/ext_train")
        if script.suffix != ".py" or digest(script) != stage.get("script_sha256"):
            raise ValueError("stage source has changed")
        if not isinstance(stage.get("gates"), list) or not stage["gates"]:
            raise ValueError("every stage needs explicit input gates")
        for item in stage["gates"]:
            path = within(Path(item["path"]), base)
            if digest(path) != item["sha256"]:
                raise ValueError("gate has changed")
            proof = json.loads(path.read_text(encoding="utf-8"))
            if proof.get("complete") is not True or proof.get("query_or_val_gt_used") is not False:
                raise ValueError("input gate is incomplete or uses query labels")
            if stage["kind"] == "training" and proof.get("training_ready") is not True:
                raise ValueError("training requires a full training-readiness gate")
    return queue


def book(operation):
    result = subprocess.run([str(Path.home() / ".local/bin/gpu-book"), operation],
                            check=True, capture_output=True, text=True, timeout=15)
    data = json.loads(result.stdout)
    if data.get("ok") is not True:
        raise RuntimeError("reservation service did not confirm query")
    return data


def write_state(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def stop_child(child, grace_seconds=180):
    if child.poll() is not None:
        return
    try:
        if os.getpgid(child.pid) != child.pid:
            raise RuntimeError("refusing to signal an unrelated process group")
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait(timeout=15)
        return
    try:
        child.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=15)


def interrupted(signum, frame):
    raise KeyboardInterrupt("reservation controller interrupted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    within(args.queue, BASE)
    if args.state.parent.resolve() != (BASE / "logs").resolve():
        raise ValueError("state must be in the isolated log directory")
    queue = validate_queue(json.loads(args.queue.read_text(encoding="utf-8")))
    state = {"schema": "pdcat_reserved_queue_state_v1", "training_started": False,
             "completed_stages": [], "reservation_id": queue["reservation_id"], "gpu": queue["gpu"],
             "stages_total": len(queue["stages"]), "scope": queue.get("scope", "")}
    if args.state.exists():
        old = json.loads(args.state.read_text(encoding="utf-8"))
        if old.get("status") in {"completed", "preparation_completed", "stage_failed", "lease_finished", "interrupted"}:
            raise ValueError("a terminal queue requires a new explicit run state")
        raise ValueError("existing state needs reconciliation, not duplicate launch")
    child = None
    last_status = None
    signal.signal(signal.SIGTERM, interrupted)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupted)
    try:
        while True:
            queue = json.loads(args.queue.read_text(encoding="utf-8"))
            now = datetime.now(UTC8)
            end = clock(queue["end_utc8"])
            state["updated_utc8"] = now.isoformat()
            if now >= end - timedelta(minutes=5):
                state["status"] = "lease_finished"
                write_state(args.state, state)
                return 0
            if queue.get("ready") is not True:
                status = "waiting_for_verified_inputs"
            elif now < execution_start(queue):
                status = "waiting_for_agreed_handoff"
            else:
                validate_queue(queue)
                if not lease_covers(book("mine").get("reservations", []), queue, now):
                    status = "reservation_not_currently_usable"
                else:
                    devices = book("gpus")
                    row = next((g for g in devices.get("gpus", []) if g.get("gpu") == queue["gpu"]), None)
                    if devices.get("stale") is not False or row is None or row.get("process_count") != 0:
                        status = "waiting_for_unoccupied_reserved_gpu"
                    else:
                        stages = [s for s in queue["stages"] if s["id"] not in state["completed_stages"]]
                        if not stages:
                            state["status"] = ("completed" if state["training_started"]
                                               else "preparation_completed")
                            write_state(args.state, state)
                            return 0
                        stage = stages[0]
                        env = dict(os.environ)
                        env["CUDA_VISIBLE_DEVICES"] = str(queue["gpu"]) if stage["kind"] != "cpu_preparation" else ""
                        env["PDCAT_CLIP_CACHE"] = str(BASE / "assets/clip")
                        env["PDCAT_GPU_DEADLINE_UTC8"] = end.isoformat()
                        log = BASE / "logs" / (stage["id"] + ".log")
                        state.update(status="stage_running", stage=stage["id"], log=str(log),
                                     progress=stage.get("progress", {}))
                        state["training_started"] |= stage["kind"] == "training"
                        write_state(args.state, state)
                        with log.open("x", encoding="utf-8") as out:
                            child = subprocess.Popen(stage["command"], cwd=str(REPO), env=env,
                                                     stdout=out, stderr=subprocess.STDOUT,
                                                     start_new_session=True)
                            state["pid"] = child.pid
                            write_state(args.state, state)
                            next_lease_check = time.monotonic() + 60
                            lease_errors = 0
                            while child.poll() is None:
                                if datetime.now(UTC8) >= end - timedelta(minutes=5):
                                    stop_child(child)
                                    state["status"] = "lease_finished"
                                    write_state(args.state, state)
                                    return 0
                                if time.monotonic() >= next_lease_check:
                                    next_lease_check = time.monotonic() + 60
                                    try:
                                        current = book("mine").get("reservations", [])
                                    except (subprocess.SubprocessError, OSError, ValueError, RuntimeError):
                                        lease_errors += 1
                                        valid_lease = lease_errors < 3
                                    else:
                                        lease_errors = 0
                                        valid_lease = lease_covers(current, queue, datetime.now(UTC8))
                                    if not valid_lease:
                                        stop_child(child)
                                        state["status"] = "reservation_no_longer_usable"
                                        write_state(args.state, state)
                                        return 1
                                    state["updated_utc8"] = datetime.now(UTC8).isoformat()
                                    write_state(args.state, state)
                                time.sleep(10)
                        if child.returncode != 0:
                            state.update(status="stage_failed", returncode=child.returncode)
                            write_state(args.state, state)
                            return child.returncode or 1
                        state["completed_stages"].append(stage["id"])
                        child = None
                        continue
            state["status"] = status
            write_state(args.state, state)
            if status != last_status:
                print(json.dumps({"status": status, "utc8": now.isoformat()}), flush=True)
                last_status = status
            time.sleep(20)
    except BaseException:
        if child is not None:
            stop_child(child)
        state["status"] = "interrupted"
        write_state(args.state, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
