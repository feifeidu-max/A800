#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REMOTE_ROOT = "/duqifei/duqifei/fewshot"
REMOTE_CWD = "/duqifei/duqifei/fewshot"
REMOTE_OUT_DIR = "/duqifei/duqifei/fewshot/outputs/meta_router/active_5ep20ep"
SSH_HOST = "800"
REMOTE_LOCK_DIR = "/duqifei/duqifei/fewshot/outputs/meta_router/active_5ep20ep/locks"
LOCAL_GPU_LAUNCH_LOCK_DIR = ROOT / "outputs" / "meta_router" / "active_5ep20ep" / "local_gpu_launch_locks"
LOCAL_PLAN_SYNC_LOCK_DIR = ROOT / "outputs" / "meta_router" / "active_5ep20ep" / "local_plan_sync_locks"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    last_err: Exception | None = None
    for _ in range(10):
        try:
            return pd.read_csv(path)
        except PermissionError as exc:
            last_err = exc
            time.sleep(1)
    if last_err is not None:
        raise last_err
    return pd.read_csv(path)


def ensure_local_copy(local_path: Path, remote_path: str) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_name(local_path.name + f".tmp.{os.getpid()}")
    proc = subprocess.run(
        ["scp", f"{SSH_HOST}:{remote_path}", str(tmp_path)],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise RuntimeError(proc.stderr or proc.stdout or f"scp failed: {remote_path}")
    os.replace(tmp_path, local_path)


def remote_wrap(command: str) -> str:
    return f"cd {REMOTE_CWD} && {command}"


def run_remote(command: str) -> int:
    proc = subprocess.run(["ssh", SSH_HOST, remote_wrap(command)], text=True)
    return proc.returncode


def launch_remote_bg(command: str, name: str, local_dir: Path) -> tuple[int, str]:
    local_dir.mkdir(parents=True, exist_ok=True)
    local_script = local_dir / f"{name}.sh"
    with local_script.open("w", encoding="utf-8", newline="\n") as f:
        f.write("#!/usr/bin/env bash\n")
        f.write("set -e\n")
        f.write(command)
        f.write("\n")
    remote_script = f"/tmp/{name}.sh"
    remote_log = f"{REMOTE_OUT_DIR}/logs/{name}.nohup.log"

    scp = subprocess.run(
        ["scp", str(local_script), f"{SSH_HOST}:{remote_script}"],
        text=True,
        capture_output=True,
    )
    if scp.returncode != 0:
        return scp.returncode, remote_log

    launch = (
        f"mkdir -p {REMOTE_OUT_DIR}/logs && chmod +x {remote_script} && "
        f"nohup bash {remote_script} > {remote_log} 2>&1 < /dev/null & echo $!"
    )
    proc = subprocess.run(["ssh", SSH_HOST, launch], text=True, capture_output=True)
    return proc.returncode, remote_log


def run_local(command: str, cwd: Path) -> int:
    proc = subprocess.run(command, cwd=str(cwd), shell=True, text=True)
    return proc.returncode


def run_local_capture(command: str, cwd: Path) -> tuple[int, str, str]:
    proc = subprocess.run(command, cwd=str(cwd), shell=True, text=True, capture_output=True)
    return proc.returncode, proc.stdout, proc.stderr


def has_real_gpu_load(gpu: int) -> bool:
    cmd = [
        "ssh",
        SSH_HOST,
        (
            "nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
            f"--format=csv,noheader,nounits --id={gpu}"
        ),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            mem = int(parts[1])
            util = int(parts[2])
        except ValueError:
            continue
        if mem > 1024 or util > 5:
            return True
    return False


def wait_for_gpu_load(gpu: int, timeout_s: int = 180) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        if has_real_gpu_load(gpu):
            return True
        time.sleep(5)
    return False


def count_remote_train_procs(gpu: int) -> int:
    cmd = f"""python - <<'PY'
import subprocess
gpu = {gpu}
proc = subprocess.run(['ps', '-eo', 'pid=,cmd='], text=True, capture_output=True, check=False)
count = 0
if proc.returncode == 0:
    for line in proc.stdout.splitlines():
        if f' --gpu {{gpu}} ' in f' {{line}} ' and 'python scripts/auto_resume_train.py ' in line:
            count += 1
print(count)
PY"""
    proc = subprocess.run(["ssh", SSH_HOST, cmd], text=True, capture_output=True)
    if proc.returncode != 0:
        return 0
    try:
        return int(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return 0


def wait_for_gpu_slot_available(gpu: int, max_train_procs: int = 2, timeout_s: int = 7200) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        if count_remote_train_procs(gpu) < max_train_procs:
            return True
        time.sleep(10)
    return False


@contextmanager
def hold_local_gpu_launch_lock(gpu: int, slot: str, timeout_s: int = 7200):
    LOCAL_GPU_LAUNCH_LOCK_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = LOCAL_GPU_LAUNCH_LOCK_DIR / f"gpu{gpu}.lock"
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"{slot}\n")
            break
        except FileExistsError:
            if time.time() - start >= timeout_s:
                raise TimeoutError(f"timed out waiting for local launch lock on gpu{gpu}")
            time.sleep(2)
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def hold_local_named_lock(lock_dir: Path, name: str, owner: str, timeout_s: int = 7200):
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{name}.lock"
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"{owner}\n")
            break
        except FileExistsError:
            if time.time() - start >= timeout_s:
                raise TimeoutError(f"timed out waiting for local named lock {name}")
            time.sleep(1)
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def remote_file_exists(path_str: str) -> bool:
    proc = subprocess.run(
        ["ssh", SSH_HOST, f"test -e '{path_str}'"],
        text=True,
        capture_output=True,
    )
    return proc.returncode == 0


def remote_file_nonempty(path_str: str) -> bool:
    proc = subprocess.run(
        ["ssh", SSH_HOST, f"test -s '{path_str}'"],
        text=True,
        capture_output=True,
    )
    return proc.returncode == 0


def wait_for_remote_artifact(path_str: str, timeout_s: int = 180) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        if remote_file_exists(path_str):
            return True
        time.sleep(5)
    return False


def wait_for_remote_progress(path_str: str, timeout_s: int = 180) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        if remote_file_nonempty(path_str):
            return True
        time.sleep(5)
    return False


def remote_file_mtime(path_str: str) -> float | None:
    remote_py = f"""
from pathlib import Path
path = Path({path_str!r})
if path.exists():
    print(path.stat().st_mtime)
"""
    proc = subprocess.run(
        ["ssh", SSH_HOST, f"python - <<'PY'\n{remote_py}\nPY"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip()
    if not text:
        return None
    try:
        return float(text.splitlines()[-1].strip())
    except ValueError:
        return None


def inspect_remote_task(exp_name: str, log_path: str, ckpt_path: str, gpu: int) -> dict[str, Any]:
    remote_py = f"""
import json
import os
import subprocess
import time

exp_name = {exp_name!r}
log_path = {log_path!r}
ckpt_path = {ckpt_path!r}
gpu = {gpu!r}

def run(cmd):
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

ckpt_exists = os.path.isfile(ckpt_path)
log_exists = os.path.exists(log_path)
log_nonempty = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
log_mtime_age_s = None
log_tail = ""
if os.path.exists(log_path):
    log_mtime_age_s = max(0.0, time.time() - os.path.getmtime(log_path))
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        log_tail = text[-4000:]
    except OSError:
        log_tail = ""

ps_rc, ps_out, _ = run(["ps", "-eo", "pid=,etimes=,cmd="])
proc_lines = []
wrapper_pids = []
if ps_rc == 0:
    for line in ps_out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        cmd = parts[2].strip()
        if exp_name and exp_name in cmd and cmd.startswith("python scripts/auto_resume_train.py "):
            proc_lines.append(line.strip())
            try:
                wrapper_pids.append(int(parts[0]))
            except ValueError:
                pass

child_lines = []
for pid in wrapper_pids:
    child_rc, child_out, _ = run(["pgrep", "-a", "-P", str(pid)])
    if child_rc == 0 and child_out:
        for line in child_out.splitlines():
            child_lines.append(line.strip())

worker_active = any(
    (" tools/train.py " in (" " + child_line + " ")) or (" tools/test.py " in (" " + child_line + " "))
    for child_line in child_lines
)

gpu_load = False
gpu_rows = []
gpu_rc, gpu_out, _ = run([
    "nvidia-smi",
    f"--id={{gpu}}",
    "--query-gpu=index,memory.used,utilization.gpu",
    "--format=csv,noheader,nounits",
])
if gpu_rc == 0:
    for row in gpu_out.splitlines():
        parts = [x.strip() for x in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            mem = int(parts[1])
            util = int(parts[2])
        except ValueError:
            continue
        gpu_rows.append({{"index": idx, "memory_mb": mem, "util": util}})
        if mem > 1024 or util > 5:
            gpu_load = True

print(json.dumps({{
    "exp_name": exp_name,
    "ckpt_exists": ckpt_exists,
    "log_exists": log_exists,
    "log_nonempty": log_nonempty,
    "log_mtime_age_s": log_mtime_age_s,
    "has_final_result": "Final Result:" in log_tail,
    "proc_lines": proc_lines,
    "proc_active": bool(proc_lines),
    "child_lines": child_lines,
    "worker_active": worker_active,
    "gpu": gpu,
    "gpu_load": gpu_load,
    "gpu_rows": gpu_rows,
    "completed": ckpt_exists and ("Final Result:" in log_tail) and (not worker_active),
}}))
"""
    proc = subprocess.run(
        ["ssh", SSH_HOST, f"python - <<'PY'\n{remote_py}\nPY"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        return {
            "exp_name": exp_name,
            "ckpt_exists": False,
            "log_exists": False,
            "log_nonempty": False,
            "log_mtime_age_s": None,
            "proc_lines": [],
            "proc_active": False,
            "child_lines": [],
            "worker_active": False,
            "gpu": gpu,
            "gpu_load": False,
            "gpu_rows": [],
            "inspect_error": proc.stderr or proc.stdout or f"ssh rc={proc.returncode}",
        }
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {
            "exp_name": exp_name,
            "ckpt_exists": False,
            "log_exists": False,
            "log_nonempty": False,
            "log_mtime_age_s": None,
            "proc_lines": [],
            "proc_active": False,
            "child_lines": [],
            "worker_active": False,
            "gpu": gpu,
            "gpu_load": False,
            "gpu_rows": [],
            "inspect_error": proc.stdout[:500],
        }


def task_has_live_progress(task_state: dict[str, Any], max_log_age_s: int = 180) -> bool:
    age = task_state.get("log_mtime_age_s")
    recent_log = isinstance(age, (int, float)) and age <= max_log_age_s
    if task_state.get("worker_active"):
        return True
    if task_state.get("proc_active") and recent_log:
        return True
    if recent_log and task_state.get("log_nonempty") and task_state.get("ckpt_exists"):
        return True
    return False


def task_is_complete(task_state: dict[str, Any]) -> bool:
    return bool(task_state.get("completed"))


def wait_for_task_start(
    *,
    gpu: int,
    exp_name: str,
    log_path: str,
    ckpt_path: str,
    baseline_log_mtime: float | None,
    timeout_s: int = 240,
) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        state = inspect_remote_task(exp_name, log_path, ckpt_path, gpu)
        log_advanced = False
        age = state.get("log_mtime_age_s")
        if isinstance(age, (int, float)):
            current_mtime = time.time() - age
            if baseline_log_mtime is None or current_mtime > baseline_log_mtime + 1e-6:
                log_advanced = True
        # Only treat live experiment-specific evidence as a real start.
        # A stale checkpoint from an earlier attempt must not make the caller
        # enter a blocking wait when the GPU is already idle.
        if (
            state.get("worker_active")
            or state.get("proc_active")
            or state.get("gpu_load")
            or log_advanced
        ):
            return True
        time.sleep(5)
    return False


def wait_reported_stopped(wait_stdout: str, wait_stderr: str) -> bool:
    text = f"{wait_stdout}\n{wait_stderr}"
    stopped_markers = (
        "state=stopped",
        "remote experiment is inactive",
        "remote experiment is no longer active",
    )
    return any(marker in text for marker in stopped_markers)


def wait_until_task_settles(
    *,
    gpu: int,
    cwd: Path,
    exp_name: str,
    log_path: str,
    ckpt_path: str,
    slot_log: Path,
    log_payload: dict[str, Any],
    max_rounds: int = 4,
) -> tuple[int, dict[str, Any]]:
    last_state: dict[str, Any] = {}
    timeout_like_codes = {3, 120}
    for round_idx in range(1, max_rounds + 1):
        wait_rc, wait_stdout, wait_stderr = run_wait(gpu, cwd, exp_name)
        state = inspect_remote_task(exp_name, log_path, ckpt_path, gpu)
        state["wait_rc"] = wait_rc
        state["wait_round"] = round_idx
        state["wait_reported_stopped"] = wait_reported_stopped(wait_stdout, wait_stderr)
        append_jsonl(slot_log, {**log_payload, "event": "wait_postcheck", "task_state": state})
        if state.get("completed"):
            return 0, state
        if state["wait_reported_stopped"]:
            state["inactive_after_wait_reported_stopped"] = True
            return 2, state
        if wait_rc in timeout_like_codes and task_has_live_progress(state):
            time.sleep(10)
            last_state = state
            continue
        if wait_rc in timeout_like_codes and not task_has_live_progress(state):
            state["inactive_after_wait_timeout"] = True
            return 2, state
        if wait_rc != 0:
            return wait_rc, state
        if not task_has_live_progress(state):
            return 2, state
        time.sleep(10)
        last_state = state
    if task_has_live_progress(last_state):
        return 3, last_state
    return 2, last_state


def wait_on_existing_task(
    *,
    gpu: int,
    cwd: Path,
    exp_name: str,
    log_path: str,
    ckpt_path: str,
    slot_log: Path,
    log_payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    return wait_until_task_settles(
        gpu=gpu,
        cwd=cwd,
        exp_name=exp_name,
        log_path=log_path,
        ckpt_path=ckpt_path,
        slot_log=slot_log,
        log_payload=log_payload,
    )


def wait_on_existing_until_resolved(
    *,
    gpu: int,
    cwd: Path,
    exp_name: str,
    log_path: str,
    ckpt_path: str,
    slot_log: Path,
    log_payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    while True:
        wait_rc, state = wait_on_existing_task(
            gpu=gpu,
            cwd=cwd,
            exp_name=exp_name,
            log_path=log_path,
            ckpt_path=ckpt_path,
            slot_log=slot_log,
            log_payload=log_payload,
        )
        if wait_rc == 0:
            return wait_rc, state
        if wait_rc in (3, 120) and task_has_live_progress(state):
            time.sleep(30)
            continue
        return wait_rc, state


def wait_until_resolved_after_start(
    *,
    gpu: int,
    cwd: Path,
    exp_name: str,
    log_path: str,
    ckpt_path: str,
    slot_log: Path,
    log_payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Keep ownership of a started task until it completes or clearly stops."""
    return wait_on_existing_until_resolved(
        gpu=gpu,
        cwd=cwd,
        exp_name=exp_name,
        log_path=log_path,
        ckpt_path=ckpt_path,
        slot_log=slot_log,
        log_payload=log_payload,
    )


def run_wait(gpu: int, cwd: Path, exp_name: str) -> tuple[int, str, str]:
    cmd = (
        f"{sys.executable} scripts/wait_remote_experiment.py "
        f"--tag {exp_name} "
        f"--host {SSH_HOST} --root {REMOTE_ROOT} --gpu-ids {gpu} "
        "--interval 60 --idle-confirmations 1 "
        "--gpu-idle-exits --gpu-load-blocks --oom-exits --stopped-exits "
        "--require-seen-gpu-active --require-train-log-progress --timeout 180"
    )
    return run_local_capture(cmd, cwd)


def path_exists(path_str: str) -> bool:
    proc = subprocess.run(
        ["ssh", SSH_HOST, f"test -f '{path_str}'"],
        text=True,
        capture_output=True,
    )
    return proc.returncode == 0


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def remote_claim_lock(exp_name: str, slot: str) -> bool:
    safe = exp_name.replace("/", "_").replace(" ", "_")
    remote_py = f"""
import json
from pathlib import Path

lock_dir = Path({REMOTE_LOCK_DIR!r})
lock_dir.mkdir(parents=True, exist_ok=True)
path = lock_dir / {safe!r}
if path.exists():
    owner = path.read_text(encoding='utf-8', errors='ignore').strip()
    print(json.dumps({{"claimed": owner == {slot!r}, "owner": owner}}))
else:
    path.write_text({slot!r}, encoding='utf-8')
    print(json.dumps({{"claimed": True, "owner": {slot!r}}}))
"""
    proc = subprocess.run(["ssh", SSH_HOST, f"python - <<'PY'\n{remote_py}\nPY"], text=True, capture_output=True)
    if proc.returncode != 0:
        return False
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return False
    return bool(data.get("claimed"))


def remote_release_lock(exp_name: str) -> None:
    safe = exp_name.replace("/", "_").replace(" ", "_")
    subprocess.run(
        ["ssh", SSH_HOST, f"rm -f '{REMOTE_LOCK_DIR}/{safe}'"],
        text=True,
        capture_output=True,
    )


def recover_stale_lock(exp_name: str, slot: str, slot_log: Path, payload: dict[str, Any]) -> bool:
    remote_release_lock(exp_name)
    reclaimed = remote_claim_lock(exp_name, slot)
    append_jsonl(slot_log, {**payload, "event": "stale_lock_recovered", "exp_name": exp_name, "reclaimed": reclaimed})
    return reclaimed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--slot", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    cwd = root
    with hold_local_named_lock(LOCAL_PLAN_SYNC_LOCK_DIR, "runtime_plan_sync", args.slot):
        ensure_local_copy(out_dir / "completion_runtime_plan.csv", f"{REMOTE_OUT_DIR}/completion_runtime_plan.csv")
        ensure_local_copy(out_dir / "reference_runtime_plan.csv", f"{REMOTE_OUT_DIR}/reference_runtime_plan.csv")
    runtime = read_csv(out_dir / "completion_runtime_plan.csv")
    refs = read_csv(out_dir / "reference_runtime_plan.csv")

    slot_runtime = runtime[runtime["schedule_slot"].astype(str) == args.slot].copy()
    slot_refs = refs[refs["schedule_slot"].astype(str) == args.slot].copy()
    if args.limit > 0:
        slot_runtime = slot_runtime.head(args.limit)

    slot_log = out_dir / "logs" / f"{args.slot}_completion.jsonl"
    local_launch_dir = out_dir / "logs" / "launch_scripts"
    done_refs: set[tuple[str, str]] = set()

    for _, ref in slot_refs.iterrows():
        key = (str(ref["dataset"]), str(ref["split"]))
        if key in done_refs:
            continue
        done_refs.add(key)
        ref_weight = str(ref["reference_weight"])
        ref_log = str(ref["reference_log"])
        ref_exp_name = str(ref["reference_exp_name"])
        gpu = int(ref["gpu"])
        if remote_file_exists(ref_log) or path_exists(ref_weight):
            ref_state = inspect_remote_task(ref_exp_name, ref_log, ref_weight, gpu)
            append_jsonl(slot_log, {"event": "reference_resume_inspect", "slot": args.slot, "dataset": key[0], "split": key[1], "task_state": ref_state})
            if task_is_complete(ref_state):
                remote_release_lock(ref_exp_name)
                append_jsonl(slot_log, {"event": "reference_exists", "slot": args.slot, "dataset": key[0], "split": key[1]})
                continue
            if task_has_live_progress(ref_state):
                append_jsonl(slot_log, {"event": "reference_resume_wait", "slot": args.slot, "dataset": key[0], "split": key[1], "reference_log": ref_log})
                wait_rc, _ = wait_until_resolved_after_start(
                    gpu=gpu,
                    cwd=cwd,
                    exp_name=ref_exp_name,
                    log_path=ref_log,
                    ckpt_path=ref_weight,
                    slot_log=slot_log,
                    log_payload={"slot": args.slot, "dataset": key[0], "split": key[1], "resume": True},
                )
                append_jsonl(slot_log, {"event": "reference_wait_done", "slot": args.slot, "dataset": key[0], "split": key[1], "wait_rc": wait_rc, "resume": True})
                if wait_rc == 0:
                    remote_release_lock(ref_exp_name)
                    continue
                remote_release_lock(ref_exp_name)
                if wait_rc not in (2, 3):
                    return wait_rc
        if not remote_claim_lock(ref_exp_name, args.slot):
            append_jsonl(slot_log, {"event": "reference_lock_busy", "slot": args.slot, "dataset": key[0], "split": key[1], "exp_name": ref_exp_name})
            wait_rc, _ = wait_on_existing_until_resolved(
                gpu=gpu,
                cwd=cwd,
                exp_name=ref_exp_name,
                log_path=ref_log,
                ckpt_path=ref_weight,
                slot_log=slot_log,
                log_payload={"slot": args.slot, "dataset": key[0], "split": key[1], "resume": True, "wait_existing": True},
            )
            append_jsonl(slot_log, {"event": "reference_wait_existing_done", "slot": args.slot, "dataset": key[0], "split": key[1], "wait_rc": wait_rc})
            if wait_rc == 0:
                remote_release_lock(ref_exp_name)
                continue
            if wait_rc == 2:
                if not recover_stale_lock(
                    ref_exp_name,
                    args.slot,
                    slot_log,
                    {"slot": args.slot, "dataset": key[0], "split": key[1]},
                ):
                    continue
            else:
                return wait_rc
        try:
            with hold_local_gpu_launch_lock(gpu, args.slot):
                if not wait_for_gpu_slot_available(gpu):
                    remote_release_lock(ref_exp_name)
                    append_jsonl(slot_log, {"event": "reference_gpu_slot_timeout", "slot": args.slot, "dataset": key[0], "split": key[1], "gpu": gpu})
                    return 1
                baseline_log_mtime = remote_file_mtime(ref_log)
                rc, remote_log = launch_remote_bg(str(ref["reference_short5_cmd"]), f"{args.slot}_{key[0]}_{key[1]}_ref_short5", local_launch_dir)
        except TimeoutError:
            remote_release_lock(ref_exp_name)
            append_jsonl(slot_log, {"event": "reference_local_launch_lock_timeout", "slot": args.slot, "dataset": key[0], "split": key[1], "gpu": gpu})
            return 1
        append_jsonl(slot_log, {"event": "reference_launch", "slot": args.slot, "dataset": key[0], "split": key[1], "rc": rc, "remote_log": remote_log})
        if rc != 0:
            remote_release_lock(ref_exp_name)
            append_jsonl(slot_log, {"event": "reference_launch_failed", "slot": args.slot, "dataset": key[0], "split": key[1]})
            return 1
        if not wait_for_task_start(
            gpu=gpu,
            exp_name=ref_exp_name,
            log_path=ref_log,
            ckpt_path=ref_weight,
            baseline_log_mtime=baseline_log_mtime,
            timeout_s=240,
        ):
            remote_release_lock(ref_exp_name)
            append_jsonl(slot_log, {"event": "reference_failed_to_load_gpu", "slot": args.slot, "dataset": key[0], "split": key[1]})
            return 1
        wait_rc, _ = wait_until_resolved_after_start(
            gpu=gpu,
            cwd=cwd,
            exp_name=ref_exp_name,
            log_path=ref_log,
            ckpt_path=ref_weight,
            slot_log=slot_log,
            log_payload={"slot": args.slot, "dataset": key[0], "split": key[1], "resume": False},
        )
        if wait_rc == 0:
            remote_release_lock(ref_exp_name)
        append_jsonl(slot_log, {"event": "reference_wait_done", "slot": args.slot, "dataset": key[0], "split": key[1], "wait_rc": wait_rc})
        if wait_rc != 0:
            remote_release_lock(ref_exp_name)
            return wait_rc

    for _, row in slot_runtime.iterrows():
        gpu = int(row["recommended_gpu"])
        candidate_id = str(row["candidate_id"])
        candidate_ckpt = str(row["candidate_short5_weight"])
        candidate_log = str(row["candidate_short5_log"])
        reference_ckpt = str(row["reference_short5_weight"])
        diag_json = str(row["pair_diag_json"])
        candidate_exp_name = str(row["candidate_short5_exp_name"])
        full_exp_name = str(row["candidate_full20_exp_name"])

        candidate_state = None
        if remote_file_exists(candidate_log) or path_exists(candidate_ckpt):
            candidate_state = inspect_remote_task(candidate_exp_name, candidate_log, candidate_ckpt, gpu)
            append_jsonl(slot_log, {"event": "candidate_short5_resume_inspect", "slot": args.slot, "candidate_id": candidate_id, "task_state": candidate_state})
            if task_is_complete(candidate_state):
                remote_release_lock(candidate_exp_name)
                candidate_state = None
            elif task_has_live_progress(candidate_state):
                append_jsonl(slot_log, {"event": "candidate_short5_resume_wait", "slot": args.slot, "candidate_id": candidate_id, "candidate_log": candidate_log})
                wait_rc, _ = wait_until_resolved_after_start(
                    gpu=gpu,
                    cwd=cwd,
                    exp_name=candidate_exp_name,
                    log_path=candidate_log,
                    ckpt_path=candidate_ckpt,
                    slot_log=slot_log,
                    log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5", "resume": True},
                )
                append_jsonl(slot_log, {"event": "candidate_short5_wait_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc, "resume": True})
                if wait_rc != 0:
                    remote_release_lock(candidate_exp_name)
                    continue
                candidate_state = inspect_remote_task(candidate_exp_name, candidate_log, candidate_ckpt, gpu)
                if task_is_complete(candidate_state):
                    remote_release_lock(candidate_exp_name)
                    candidate_state = None
                else:
                    continue
            else:
                candidate_state = None

        if candidate_state is not None or not path_exists(candidate_ckpt):
            if remote_file_exists(candidate_log):
                cand_state = inspect_remote_task(candidate_exp_name, candidate_log, candidate_ckpt, gpu)
                if not task_is_complete(cand_state) and not task_has_live_progress(cand_state):
                    if not remote_claim_lock(candidate_exp_name, args.slot):
                        append_jsonl(slot_log, {"event": "candidate_short5_lock_busy", "slot": args.slot, "candidate_id": candidate_id, "exp_name": candidate_exp_name})
                        wait_rc, _ = wait_on_existing_until_resolved(
                            gpu=gpu,
                            cwd=cwd,
                            exp_name=candidate_exp_name,
                            log_path=candidate_log,
                            ckpt_path=candidate_ckpt,
                            slot_log=slot_log,
                            log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5", "resume": True, "wait_existing": True},
                    )
                        append_jsonl(slot_log, {"event": "candidate_short5_wait_existing_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc})
                        if wait_rc == 0:
                            remote_release_lock(candidate_exp_name)
                            continue
                        if wait_rc == 2:
                            if not recover_stale_lock(
                                candidate_exp_name,
                                args.slot,
                                slot_log,
                                {"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5"},
                            ):
                                continue
                        else:
                            continue
                    try:
                        with hold_local_gpu_launch_lock(gpu, args.slot):
                            if not wait_for_gpu_slot_available(gpu):
                                remote_release_lock(candidate_exp_name)
                                append_jsonl(slot_log, {"event": "candidate_short5_gpu_slot_timeout", "slot": args.slot, "candidate_id": candidate_id, "gpu": gpu, "relaunch": True})
                                continue
                            baseline_log_mtime = remote_file_mtime(candidate_log)
                            rc, remote_log = launch_remote_bg(str(row["candidate_short5_cmd"]), f"{args.slot}_{candidate_id}_short5", local_launch_dir)
                    except TimeoutError:
                        remote_release_lock(candidate_exp_name)
                        append_jsonl(slot_log, {"event": "candidate_short5_local_launch_lock_timeout", "slot": args.slot, "candidate_id": candidate_id, "gpu": gpu, "relaunch": True})
                        continue
                    append_jsonl(slot_log, {"event": "candidate_short5_launch", "slot": args.slot, "candidate_id": candidate_id, "rc": rc, "remote_log": remote_log, "relaunch": True})
                    if rc != 0:
                        remote_release_lock(candidate_exp_name)
                        append_jsonl(slot_log, {"event": "candidate_short5_launch_failed", "slot": args.slot, "candidate_id": candidate_id})
                        continue
                    if not wait_for_task_start(
                        gpu=gpu,
                        exp_name=candidate_exp_name,
                        log_path=candidate_log,
                        ckpt_path=candidate_ckpt,
                        baseline_log_mtime=baseline_log_mtime,
                        timeout_s=240,
                    ):
                        remote_release_lock(candidate_exp_name)
                        append_jsonl(slot_log, {"event": "candidate_short5_failed_to_load_gpu", "slot": args.slot, "candidate_id": candidate_id})
                        continue
                    wait_rc, _ = wait_until_resolved_after_start(
                        gpu=gpu,
                        cwd=cwd,
                        exp_name=candidate_exp_name,
                        log_path=candidate_log,
                        ckpt_path=candidate_ckpt,
                        slot_log=slot_log,
                        log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5", "resume": False},
                    )
                    if wait_rc == 0:
                        remote_release_lock(candidate_exp_name)
                    append_jsonl(slot_log, {"event": "candidate_short5_wait_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc})
                    if wait_rc != 0:
                        remote_release_lock(candidate_exp_name)
                        continue
            else:
                if not remote_claim_lock(candidate_exp_name, args.slot):
                    append_jsonl(slot_log, {"event": "candidate_short5_lock_busy", "slot": args.slot, "candidate_id": candidate_id, "exp_name": candidate_exp_name})
                    wait_rc, _ = wait_on_existing_until_resolved(
                        gpu=gpu,
                        cwd=cwd,
                        exp_name=candidate_exp_name,
                        log_path=candidate_log,
                        ckpt_path=candidate_ckpt,
                        slot_log=slot_log,
                        log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5", "resume": True, "wait_existing": True},
                    )
                    append_jsonl(slot_log, {"event": "candidate_short5_wait_existing_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc})
                    if wait_rc == 0:
                        remote_release_lock(candidate_exp_name)
                        continue
                    if wait_rc == 2:
                        if not recover_stale_lock(
                            candidate_exp_name,
                            args.slot,
                            slot_log,
                            {"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5"},
                        ):
                            continue
                    else:
                        continue
                try:
                    with hold_local_gpu_launch_lock(gpu, args.slot):
                        if not wait_for_gpu_slot_available(gpu):
                            remote_release_lock(candidate_exp_name)
                            append_jsonl(slot_log, {"event": "candidate_short5_gpu_slot_timeout", "slot": args.slot, "candidate_id": candidate_id, "gpu": gpu})
                            continue
                        baseline_log_mtime = remote_file_mtime(candidate_log)
                        rc, remote_log = launch_remote_bg(str(row["candidate_short5_cmd"]), f"{args.slot}_{candidate_id}_short5", local_launch_dir)
                except TimeoutError:
                    remote_release_lock(candidate_exp_name)
                    append_jsonl(slot_log, {"event": "candidate_short5_local_launch_lock_timeout", "slot": args.slot, "candidate_id": candidate_id, "gpu": gpu})
                    continue
                append_jsonl(slot_log, {"event": "candidate_short5_launch", "slot": args.slot, "candidate_id": candidate_id, "rc": rc, "remote_log": remote_log})
                if rc != 0:
                    remote_release_lock(candidate_exp_name)
                    append_jsonl(slot_log, {"event": "candidate_short5_launch_failed", "slot": args.slot, "candidate_id": candidate_id})
                    continue
                if not wait_for_task_start(
                    gpu=gpu,
                    exp_name=candidate_exp_name,
                    log_path=candidate_log,
                    ckpt_path=candidate_ckpt,
                    baseline_log_mtime=baseline_log_mtime,
                    timeout_s=240,
                ):
                    remote_release_lock(candidate_exp_name)
                    append_jsonl(slot_log, {"event": "candidate_short5_failed_to_load_gpu", "slot": args.slot, "candidate_id": candidate_id})
                    continue
                wait_rc, _ = wait_until_resolved_after_start(
                    gpu=gpu,
                    cwd=cwd,
                    exp_name=candidate_exp_name,
                    log_path=candidate_log,
                    ckpt_path=candidate_ckpt,
                    slot_log=slot_log,
                    log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_short5", "resume": False},
                )
                if wait_rc == 0:
                    remote_release_lock(candidate_exp_name)
                append_jsonl(slot_log, {"event": "candidate_short5_wait_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc})
                if wait_rc != 0:
                    remote_release_lock(candidate_exp_name)
                    continue

        diag_rc = run_remote(str(row["pair_diag_cmd"]))
        append_jsonl(slot_log, {"event": "pair_diag_done", "slot": args.slot, "candidate_id": candidate_id, "rc": diag_rc})
        if diag_rc != 0 or not path_exists(diag_json):
            continue

        merge_cmd = (
            "python tools/meta_router/merge_active_5ep_pair_diag.py "
            f"--root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR} "
            f"--candidate-id {candidate_id} --diag-json {diag_json} "
            f"--candidate-ckpt {candidate_ckpt} --reference-ckpt {reference_ckpt} "
            f"--run-status {'reconstructed_5ep_backfill20' if str(row['task_kind']) == 'short5_backfill_only' else 'running'}"
        )
        merge_rc = run_remote(merge_cmd)
        append_jsonl(slot_log, {"event": "pair_diag_merged", "slot": args.slot, "candidate_id": candidate_id, "rc": merge_rc})

        if str(row["task_kind"]) == "full_chain":
            full_ckpt = str(row["candidate_full20_weight"])
            full_log = str(row["candidate_full20_log"])
            full_state = None
            if remote_file_exists(full_log) or path_exists(full_ckpt):
                full_state = inspect_remote_task(full_exp_name, full_log, full_ckpt, gpu)
                append_jsonl(slot_log, {"event": "candidate_full20_resume_inspect", "slot": args.slot, "candidate_id": candidate_id, "task_state": full_state})
                if task_is_complete(full_state):
                    full_state = None
                elif task_has_live_progress(full_state):
                    append_jsonl(slot_log, {"event": "candidate_full20_resume_wait", "slot": args.slot, "candidate_id": candidate_id, "candidate_log": full_log})
                    wait_rc, _ = wait_until_resolved_after_start(
                        gpu=gpu,
                        cwd=cwd,
                        exp_name=full_exp_name,
                        log_path=full_log,
                        ckpt_path=full_ckpt,
                        slot_log=slot_log,
                        log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_full20", "resume": True},
                    )
                    append_jsonl(slot_log, {"event": "candidate_full20_wait_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc, "resume": True})
                    if wait_rc != 0:
                        continue
                    full_state = inspect_remote_task(full_exp_name, full_log, full_ckpt, gpu)
                    if task_is_complete(full_state):
                        full_state = None
                    else:
                        continue
                else:
                    full_state = None

            if full_state is not None or not path_exists(full_ckpt):
                if remote_file_exists(full_log):
                    full_state = inspect_remote_task(full_exp_name, full_log, full_ckpt, gpu)
                    if not task_is_complete(full_state) and task_has_live_progress(full_state):
                        append_jsonl(slot_log, {"event": "candidate_full20_resume_wait", "slot": args.slot, "candidate_id": candidate_id, "candidate_log": full_log})
                        wait_rc, _ = wait_until_resolved_after_start(
                            gpu=gpu,
                            cwd=cwd,
                            exp_name=full_exp_name,
                            log_path=full_log,
                            ckpt_path=full_ckpt,
                            slot_log=slot_log,
                            log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_full20", "resume": True},
                        )
                        append_jsonl(slot_log, {"event": "candidate_full20_wait_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc, "resume": True})
                        if wait_rc != 0:
                            continue
                else:
                    if not remote_claim_lock(full_exp_name, args.slot):
                        append_jsonl(slot_log, {"event": "candidate_full20_lock_busy", "slot": args.slot, "candidate_id": candidate_id, "exp_name": full_exp_name})
                        wait_rc, _ = wait_on_existing_until_resolved(
                            gpu=gpu,
                            cwd=cwd,
                            exp_name=full_exp_name,
                            log_path=full_log,
                            ckpt_path=full_ckpt,
                            slot_log=slot_log,
                            log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_full20", "resume": True, "wait_existing": True},
                        )
                        append_jsonl(slot_log, {"event": "candidate_full20_wait_existing_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc})
                        if wait_rc == 0:
                            remote_release_lock(full_exp_name)
                            continue
                        if wait_rc == 2:
                            if not recover_stale_lock(
                                full_exp_name,
                                args.slot,
                                slot_log,
                                {"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_full20"},
                            ):
                                continue
                        else:
                            continue
                    try:
                        with hold_local_gpu_launch_lock(gpu, args.slot):
                            if not wait_for_gpu_slot_available(gpu):
                                remote_release_lock(full_exp_name)
                                append_jsonl(slot_log, {"event": "candidate_full20_gpu_slot_timeout", "slot": args.slot, "candidate_id": candidate_id, "gpu": gpu})
                                continue
                            baseline_log_mtime = remote_file_mtime(full_log)
                            rc, remote_log = launch_remote_bg(str(row["candidate_full20_cmd"]), f"{args.slot}_{candidate_id}_full20", local_launch_dir)
                    except TimeoutError:
                        remote_release_lock(full_exp_name)
                        append_jsonl(slot_log, {"event": "candidate_full20_local_launch_lock_timeout", "slot": args.slot, "candidate_id": candidate_id, "gpu": gpu})
                        continue
                    append_jsonl(slot_log, {"event": "candidate_full20_launch", "slot": args.slot, "candidate_id": candidate_id, "rc": rc, "remote_log": remote_log})
                    if rc != 0:
                        remote_release_lock(full_exp_name)
                        append_jsonl(slot_log, {"event": "candidate_full20_launch_failed", "slot": args.slot, "candidate_id": candidate_id})
                        continue
                    if not wait_for_task_start(
                        gpu=gpu,
                        exp_name=full_exp_name,
                        log_path=full_log,
                        ckpt_path=full_ckpt,
                        baseline_log_mtime=baseline_log_mtime,
                        timeout_s=300,
                    ):
                        remote_release_lock(full_exp_name)
                        append_jsonl(slot_log, {"event": "candidate_full20_failed_to_load_gpu", "slot": args.slot, "candidate_id": candidate_id})
                        continue
                    wait_rc, _ = wait_until_resolved_after_start(
                        gpu=gpu,
                        cwd=cwd,
                        exp_name=full_exp_name,
                        log_path=full_log,
                        ckpt_path=full_ckpt,
                        slot_log=slot_log,
                        log_payload={"slot": args.slot, "candidate_id": candidate_id, "task": "candidate_full20", "resume": False},
                    )
                    if wait_rc == 0:
                        remote_release_lock(full_exp_name)
                    append_jsonl(slot_log, {"event": "candidate_full20_wait_done", "slot": args.slot, "candidate_id": candidate_id, "wait_rc": wait_rc})
                    if wait_rc != 0:
                        continue

            finalize_cmd = (
                "python tools/meta_router/complete_active_5ep20ep_dataset.py "
                f"--root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR}"
            )
            fin_rc = run_remote(finalize_cmd)
            append_jsonl(slot_log, {"event": "records_updated", "slot": args.slot, "candidate_id": candidate_id, "rc": fin_rc})
        else:
            finalize_cmd = (
                "python tools/meta_router/complete_active_5ep20ep_dataset.py "
                f"--root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR}"
            )
            fin_rc = run_remote(finalize_cmd)
            append_jsonl(slot_log, {"event": "records_updated", "slot": args.slot, "candidate_id": candidate_id, "rc": fin_rc})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
