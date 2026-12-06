#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


LOCAL_ROOT = Path(__file__).resolve().parents[1]
SSH_HOST = "800"
REMOTE_ROOT = "/duqifei/duqifei/fewshot"
REMOTE_REPO = f"{REMOTE_ROOT}/gfs-vl-rcpl-incremental-exp"
REMOTE_PY = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
RUN_TAG = "plan31_strict_20260705"


@dataclass(frozen=True)
class CandidateTask:
    candidate_id: str
    pool_id: str
    dataset: str
    shot: int
    split: str
    family: str
    config: str
    seed: int
    short5_ckpt: str
    gpu: int
    exp_name: str
    full20_ckpt: str
    train_log: str


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run(cmd: list[str], *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def ssh(command: str, *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return run(["ssh", SSH_HOST, command], timeout=timeout)


def q(value: str | int) -> str:
    return shlex.quote(str(value))


def remote_file_exists(path: str) -> bool:
    proc = ssh(f"test -f {q(path)}", timeout=30)
    return proc.returncode == 0


def remote_any_file_exists(paths: list[str]) -> str:
    for path in paths:
        if path and remote_file_exists(path):
            return path
    return ""


def remote_log_has_final_eval(path: str) -> bool:
    if not path:
        return False
    proc = ssh(f"test -f {q(path)} && grep -q 'Eval result: Final' {q(path)}", timeout=30)
    return proc.returncode == 0


def remote_any_log_has_final_eval(paths: list[str]) -> str:
    for path in paths:
        if path and remote_log_has_final_eval(path):
            return path
    return ""


def equivalent_strict_full20_dirs(task: CandidateTask) -> list[str]:
    base = f"{REMOTE_REPO}/exp/{task.dataset}"
    names = [
        f"strict_active200_full20_{task.candidate_id}_attempt01_bs12_chunk32768",
        f"strict_active200_full20_{task.candidate_id}__strictrep01_attempt01_bs12_chunk32768",
        f"strict_active200_full20_{task.candidate_id}__k5rep01_attempt01_bs12_chunk32768",
        f"{task.exp_name}_attempt01_bs12_chunk32768",
    ]
    return [f"{base}/{name}" for name in names]


def equivalent_strict_full20_ckpts(task: CandidateTask) -> list[str]:
    return [f"{path}/model/{task.split}_model_last.pth" for path in equivalent_strict_full20_dirs(task)]


def equivalent_strict_full20_logs(task: CandidateTask) -> list[str]:
    logs: list[str] = []
    for path in equivalent_strict_full20_dirs(task):
        logs.extend([f"{path}/train.log", f"{path}/test.log"])
    return logs


def equivalent_running_process(task: CandidateTask) -> str:
    pattern = task.candidate_id
    proc = ssh(
        "ps -eo pid=,ppid=,stat=,etime=,cmd= | "
        f"grep -F {q(pattern)} | "
        "grep -E 'tools/train.py|auto_resume_train.py|tools/test.py' | "
        "grep -v grep | head -1",
        timeout=30,
    )
    return proc.stdout.strip()


def read_remote_tail(path: str, max_lines: int = 120) -> str:
    proc = ssh(f"tail -n {int(max_lines)} {q(path)} 2>/dev/null || true", timeout=30)
    return proc.stdout


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def exp_attempt_dir(task: CandidateTask) -> str:
    return f"{REMOTE_REPO}/exp/{task.dataset}/{task.exp_name}_attempt01_bs12_chunk32768"


def build_train_cmd(task: CandidateTask) -> str:
    parts: list[str] = [
        f"CUDA_VISIBLE_DEVICES={task.gpu}",
        "python",
        "scripts/auto_resume_train.py",
        "--dataset",
        task.dataset,
        "--config",
        task.config,
        "--exp-name",
        task.exp_name,
        "--gpu",
        str(task.gpu),
        "--num-gpus",
        "1",
        "--python",
        REMOTE_PY,
        "--bs-list",
        "12",
        "--resume-from",
        task.short5_ckpt,
        "--regis",
        task.split,
        "--option",
        f"regis_train_list=[{task.split}]",
        "--option",
        f"backbone_weight={REMOTE_ROOT}/exp/{task.dataset}/ptv3_bk/model/model_best.pth",
        "--option",
        "epoch=20",
        "--option",
        "eval_epoch=20",
        "--option",
        "batch_size=12",
        "--option",
        "batch_size_val=1",
        "--option",
        "batch_size_test=1",
        "--option",
        "num_worker=0",
        "--option",
        f"seed={task.seed}",
        "--poll-seconds",
        "30",
        "--max-attempts",
        "1",
        "--no-auto-speedup-on-idle",
        "--no-epoch-rebatch",
        "--rcpl-chunk-list",
        "32768",
    ]
    return f"cd {q(REMOTE_REPO)} && " + " ".join(q(part) for part in parts)


def launch_remote_task(task: CandidateTask, out_dir: Path) -> tuple[int, str, str]:
    remote_log = f"{REMOTE_ROOT}/outputs/plan31_strict_continuation_20260705/logs/{task.exp_name}.nohup.log"
    remote_script = f"/tmp/{task.exp_name}.sh"
    local_script = out_dir / "launch_scripts" / f"{task.exp_name}.sh"
    local_script.parent.mkdir(parents=True, exist_ok=True)
    local_script.write_text(
        "#!/usr/bin/env bash\nset -e\n" + build_train_cmd(task) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    scp = run(["scp", str(local_script), f"{SSH_HOST}:{remote_script}"], timeout=60)
    if scp.returncode != 0:
        return scp.returncode, remote_log, scp.stderr or scp.stdout
    py = (
        "import os, subprocess; "
        f"os.makedirs({remote_log.rsplit('/', 1)[0]!r}, exist_ok=True); "
        f"os.chmod({remote_script!r}, 0o755); "
        f"out=open({remote_log!r}, 'ab', buffering=0); "
        f"p=subprocess.Popen(['bash', {remote_script!r}], stdin=subprocess.DEVNULL, "
        "stdout=out, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True); "
        "print(p.pid, flush=True)"
    )
    proc = ssh(f"python3 -c {q(py)}", timeout=30)
    return proc.returncode, remote_log, (proc.stdout or proc.stderr).strip()


def gpu_state(gpu: int) -> dict[str, Any]:
    proc = ssh(
        "nvidia-smi "
        f"--id={gpu} "
        "--query-gpu=index,memory.used,memory.total,utilization.gpu "
        "--format=csv,noheader,nounits",
        timeout=30,
    )
    if proc.returncode != 0:
        return {"gpu": gpu, "error": proc.stderr or proc.stdout}
    line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return {"gpu": gpu, "raw": line}
    return {
        "gpu": int(parts[0]),
        "memory_used_mb": int(parts[1]),
        "memory_total_mb": int(parts[2]),
        "utilization_gpu": int(parts[3]),
    }


def has_gpu_load(gpu: int) -> bool:
    state = gpu_state(gpu)
    return int(state.get("memory_used_mb", 0)) > 1024 or int(state.get("utilization_gpu", 0)) > 5


def train_log_has_progress(task: CandidateTask) -> bool:
    tail = read_remote_tail(task.train_log, 200)
    markers = ("Start Training", "Train: [", "Val result:", "Eval result:", "End Training")
    return any(marker in tail for marker in markers)


def wait_for_real_start(task: CandidateTask, events: Path, timeout_s: int = 900) -> bool:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        gpu = gpu_state(task.gpu)
        progress = train_log_has_progress(task)
        loaded = has_gpu_load(task.gpu)
        append_jsonl(
            events,
            {
                "time": now_iso(),
                "event": "startup_probe",
                "candidate_id": task.candidate_id,
                "exp_name": task.exp_name,
                "gpu": gpu,
                "train_log_progress": progress,
                "gpu_loaded": loaded,
            },
        )
        if progress and loaded:
            return True
        time.sleep(30)
    return False


def wait_remote(task: CandidateTask, out_dir: Path) -> int:
    wait_log = out_dir / "wait_logs" / f"{task.exp_name}.wait.log"
    wait_log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/wait_remote_experiment.py",
        "--host",
        SSH_HOST,
        "--root",
        REMOTE_ROOT,
        "--repo",
        REMOTE_REPO,
        "--tag",
        task.exp_name,
        "--gpu-ids",
        str(task.gpu),
        "--interval",
        "60",
        "--idle-confirmations",
        "1",
        "--gpu-idle-exits",
        "--gpu-load-blocks",
        "--oom-exits",
        "--stopped-exits",
        "--require-seen-gpu-active",
        "--require-train-log-progress",
        "--timeout",
        "0",
    ]
    with wait_log.open("w", encoding="utf-8", errors="replace") as f:
        proc = subprocess.run(
            cmd,
            cwd=str(LOCAL_ROOT),
            text=True,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    return proc.returncode


def parse_latest_metric(task: CandidateTask) -> dict[str, Any]:
    tail = read_remote_tail(task.train_log, 500)
    metric_line = ""
    for line in tail.splitlines():
        if "Val result:" in line or "Eval result: Final" in line:
            metric_line = line.strip()
    return {
        "metric_line": metric_line,
        "ckpt_exists": remote_file_exists(task.full20_ckpt),
        "train_log_tail": tail[-4000:],
    }


def worker(gpu: int, tasks: list[CandidateTask], out_dir: Path) -> None:
    events = out_dir / "events.jsonl"
    for task in tasks:
        append_jsonl(
            events,
            {
                "time": now_iso(),
                "event": "task_precheck",
                "candidate_id": task.candidate_id,
                "pool_id": task.pool_id,
                "dataset": task.dataset,
                "shot": task.shot,
                "split": task.split,
                "family": task.family,
                "gpu": task.gpu,
                "batch_size": 12,
                "config": task.config,
                "short5_ckpt": task.short5_ckpt,
                "short5_ckpt_exists": remote_file_exists(task.short5_ckpt),
                "full20_ckpt": task.full20_ckpt,
            },
        )
        if not remote_file_exists(task.short5_ckpt):
            append_jsonl(
                events,
                {
                    "time": now_iso(),
                    "event": "task_skipped_missing_short5",
                    "candidate_id": task.candidate_id,
                    "short5_ckpt": task.short5_ckpt,
                },
            )
            continue
        equivalent_ckpt = remote_any_file_exists(equivalent_strict_full20_ckpts(task))
        equivalent_eval_log = remote_any_log_has_final_eval(equivalent_strict_full20_logs(task))
        if equivalent_ckpt and equivalent_eval_log:
            append_jsonl(
                events,
                {
                    "time": now_iso(),
                    "event": "task_skip_existing_equivalent_strict_eval",
                    "candidate_id": task.candidate_id,
                    "equivalent_ckpt": equivalent_ckpt,
                    "equivalent_eval_log": equivalent_eval_log,
                },
            )
            continue
        if remote_file_exists(task.full20_ckpt):
            append_jsonl(
                events,
                {
                    "time": now_iso(),
                    "event": "task_skip_existing_strict_ckpt",
                    "candidate_id": task.candidate_id,
                    "full20_ckpt": task.full20_ckpt,
                },
            )
            continue
        running_line = equivalent_running_process(task)
        if running_line:
            append_jsonl(
                events,
                {
                    "time": now_iso(),
                    "event": "task_skip_equivalent_running",
                    "candidate_id": task.candidate_id,
                    "running_line": running_line,
                },
            )
            continue
        launch_rc, remote_log, launch_msg = launch_remote_task(task, out_dir)
        append_jsonl(
            events,
            {
                "time": now_iso(),
                "event": "task_launched",
                "candidate_id": task.candidate_id,
                "exp_name": task.exp_name,
                "gpu": gpu,
                "launch_rc": launch_rc,
                "remote_nohup_log": remote_log,
                "launch_msg": launch_msg,
            },
        )
        if launch_rc != 0:
            continue
        if not wait_for_real_start(task, events):
            append_jsonl(
                events,
                {
                    "time": now_iso(),
                    "event": "task_failed_to_start",
                    "candidate_id": task.candidate_id,
                    "exp_name": task.exp_name,
                    "gpu": gpu,
                    "gpu_state": gpu_state(gpu),
                    "remote_log_tail": read_remote_tail(remote_log, 120),
                    "train_log_tail": read_remote_tail(task.train_log, 120),
                },
            )
            continue
        append_jsonl(
            events,
            {
                "time": now_iso(),
                "event": "task_real_start_confirmed",
                "candidate_id": task.candidate_id,
                "exp_name": task.exp_name,
                "gpu": gpu,
                "gpu_state": gpu_state(gpu),
            },
        )
        wait_rc = wait_remote(task, out_dir)
        metric = parse_latest_metric(task)
        append_jsonl(
            events,
            {
                "time": now_iso(),
                "event": "task_wait_finished",
                "candidate_id": task.candidate_id,
                "exp_name": task.exp_name,
                "gpu": gpu,
                "wait_rc": wait_rc,
                **metric,
            },
        )


def load_tasks(args: argparse.Namespace) -> list[CandidateTask]:
    clean_path = LOCAL_ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "paired_5ep20ep_records_clean_remote_20260705.csv"
    meta_path = LOCAL_ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "meta_candidates_augmented_remote_20260705.csv"
    clean = pd.read_csv(clean_path)
    meta = pd.read_csv(meta_path)
    meta = meta[["candidate_id", "seed"]].drop_duplicates("candidate_id")
    frame = clean.merge(meta, on="candidate_id", how="left")

    if args.stage == "p1":
        pools = {"k5_scannet200_regis1", "k5_scannetpp_regis1"}
    elif args.stage == "p2_5shot":
        pools = {
            pool
            for pool in frame["pool_id"].astype(str).unique()
            if pool.startswith("k5_scannet200_") or pool.startswith("k5_scannetpp_")
        }
    else:
        pools = set(args.pools.split(","))

    frame = frame[frame["pool_id"].astype(str).isin(pools)].copy()
    if args.strict_only:
        frame = frame[frame["strict_active_pair"].astype(str) != "1"].copy()
    if args.candidate_ids.strip():
        keep = {item.strip() for item in args.candidate_ids.split(",") if item.strip()}
        frame = frame[frame["candidate_id"].astype(str).isin(keep)].copy()
    frame = frame.sort_values(["pool_id", "candidate_id"]).reset_index(drop=True)
    if args.limit > 0:
        frame = frame.head(args.limit)

    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    tasks: list[CandidateTask] = []
    for idx, row in frame.iterrows():
        dataset = str(row["dataset"])
        split = str(row["split"])
        candidate_id = str(row["candidate_id"])
        exp_name = f"{RUN_TAG}_{candidate_id}_full20"
        full20_ckpt = (
            f"{REMOTE_REPO}/exp/{dataset}/{exp_name}_attempt01_bs12_chunk32768/"
            f"model/{split}_model_last.pth"
        )
        train_log = (
            f"{REMOTE_REPO}/exp/{dataset}/{exp_name}_attempt01_bs12_chunk32768/"
            "train.log"
        )
        seed = int(float(row["seed"])) if pd.notna(row.get("seed")) else 59520000 + idx
        tasks.append(
            CandidateTask(
                candidate_id=candidate_id,
                pool_id=str(row["pool_id"]),
                dataset=dataset,
                shot=int(float(row["shot"])),
                split=split,
                family=str(row["family"]),
                config=str(row["config"]),
                seed=seed,
                short5_ckpt=str(row["checkpoint_5ep_path"]),
                gpu=gpus[idx % len(gpus)],
                exp_name=exp_name,
                full20_ckpt=full20_ckpt,
                train_log=train_log,
            )
        )
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["p1", "p2_5shot", "custom"], default="p1")
    parser.add_argument("--pools", default="")
    parser.add_argument("--gpus", default="4,5,6,7")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--candidate-ids", default="", help="comma-separated candidate ids to run")
    parser.add_argument("--strict-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=LOCAL_ROOT / "outputs" / "plan31_strict_continuation_20260705",
    )
    args = parser.parse_args()

    tasks = load_tasks(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = [
        {
            "candidate_id": task.candidate_id,
            "pool_id": task.pool_id,
            "dataset": task.dataset,
            "shot": task.shot,
            "split": task.split,
            "family": task.family,
            "config": task.config,
            "seed": task.seed,
            "gpu": task.gpu,
            "batch_size": 12,
            "exp_name": task.exp_name,
            "short5_ckpt": task.short5_ckpt,
            "full20_ckpt": task.full20_ckpt,
            "train_log": task.train_log,
            "command": build_train_cmd(task),
        }
        for task in tasks
    ]
    write_csv(args.out_dir / f"manifest_{args.stage}.csv", manifest_rows)
    append_jsonl(
        args.out_dir / "events.jsonl",
        {
            "time": now_iso(),
            "event": "run_started",
            "stage": args.stage,
            "task_count": len(tasks),
            "gpus": args.gpus,
            "strict_only": args.strict_only,
            "note": "LiBRA/LFER method is frozen; this run only backfills strict training evidence.",
        },
    )

    by_gpu: dict[int, list[CandidateTask]] = {}
    for task in tasks:
        by_gpu.setdefault(task.gpu, []).append(task)

    thread_errors: list[dict[str, Any]] = []

    def worker_guard(gpu: int, gpu_tasks: list[CandidateTask]) -> None:
        try:
            worker(gpu, gpu_tasks, args.out_dir)
        except Exception as exc:
            payload = {
                "time": now_iso(),
                "event": "worker_exception",
                "gpu": gpu,
                "error": repr(exc),
            }
            thread_errors.append(payload)
            append_jsonl(args.out_dir / "events.jsonl", payload)

    threads = [
        threading.Thread(target=worker_guard, args=(gpu, gpu_tasks), daemon=False)
        for gpu, gpu_tasks in sorted(by_gpu.items())
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    append_jsonl(
        args.out_dir / "events.jsonl",
        {"time": now_iso(), "event": "run_finished", "stage": args.stage},
    )
    if thread_errors:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
