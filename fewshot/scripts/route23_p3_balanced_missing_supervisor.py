#!/usr/bin/env python3
from __future__ import annotations

import csv
import glob
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR = Path("/duqifei/duqifei/fewshot/logs/route23_p3_balanced_missing")
TAG = "route23_p3_balanced_missing_gpu67_20260601_run1"
GPU_ACTIVE_TIMEOUT_SECONDS = 600
GPU_ACTIVE_MEMORY_MB = 1024
GPU_ACTIVE_UTIL_PERCENT = 5

CONFIG_NAME = "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1"

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "DefaultCPUAllocator: can't allocate memory",
)


@dataclass(frozen=True)
class Task:
    dataset: str
    regis: str
    gpu: int

    @property
    def candidate(self) -> str:
        return "expand125_bgcap1"

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_upr_ai095_nbmix_fgtight_{self.candidate}_{self.regis}_{TAG}_bs12"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def label(self) -> str:
        return f"{self.dataset}_{self.regis}_{self.candidate}_gpu{self.gpu}"

    @property
    def backbone_weight(self) -> str:
        return f"/duqifei/duqifei/fewshot/exp/{self.dataset}/ptv3_bk/model/model_best.pth"

    @property
    def checkpoint(self) -> Path:
        state_checkpoint = self.final_checkpoint_from_state()
        if state_checkpoint is not None:
            return state_checkpoint
        attempt = self.latest_attempt_dir()
        if attempt is not None:
            return attempt / "model" / f"{self.regis}_model_last.pth"
        return self.exp_dir / "model" / f"{self.regis}_model_last.pth"

    def latest_attempt_dir(self) -> Path | None:
        matches = sorted(Path(path) for path in glob.glob(str(REPO / "exp" / self.dataset / f"{self.exp_name}_attempt*")))
        return matches[-1] if matches else None

    def final_checkpoint_from_state(self) -> Path | None:
        try:
            payload = json.loads((self.exp_dir / "supervisor_state.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        checkpoint = payload.get("final_checkpoint")
        if checkpoint and Path(checkpoint).is_file():
            return Path(checkpoint)
        attempts = payload.get("attempts") or []
        if attempts:
            attempt_dir = attempts[-1].get("attempt_dir")
            if attempt_dir:
                path = Path(attempt_dir) / "model" / f"{self.regis}_model_last.pth"
                if path.is_file():
                    return path
        return None

    def final_log_candidates(self) -> list[Path]:
        paths = [self.exp_dir / "test.log", self.exp_dir / "train.log"]
        attempt = self.latest_attempt_dir()
        if attempt is not None:
            paths.extend([attempt / "test.log", attempt / "train.log", attempt / "supervisor_train.out"])
        return paths


TASKS = [
    Task("scannet200", "regis3", 6),
    Task("scannetpp", "regis2", 6),
    Task("scannet200", "regis4", 7),
    Task("scannetpp", "regis4", 7),
]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_tail(path: Path, limit: int = 200000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > limit:
                f.seek(size - limit)
            return f.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    for path in paths:
        text = read_tail(path)
        for pattern in OOM_PATTERNS:
            if pattern in text:
                return True, path, pattern
    return False, None, ""


def task_log_paths(task: Task, out_path: Path) -> list[Path]:
    paths = [out_path, task.exp_dir / "supervisor.log", task.exp_dir / "train.log", task.exp_dir / "test.log"]
    for attempt_dir in glob.glob(str(REPO / "exp" / task.dataset / f"{task.exp_name}_attempt*")):
        attempt = Path(attempt_dir)
        paths.extend([attempt / "supervisor_train.out", attempt / "train.log", attempt / "test.log"])
    return paths


def gpu_snapshot(gpu_ids: set[int]) -> dict[int, dict[str, int]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={','.join(str(gpu) for gpu in sorted(gpu_ids))}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=10,
    )
    rows: dict[int, dict[str, int]] = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {"memory_used_mb": int(parts[1]), "utilization_gpu": int(parts[2])}
        except ValueError:
            pass
    return rows


def active_gpus(gpu_ids: set[int]) -> set[int]:
    rows = gpu_snapshot(gpu_ids)
    return {
        gpu
        for gpu, row in rows.items()
        if row["memory_used_mb"] > GPU_ACTIVE_MEMORY_MB or row["utilization_gpu"] >= GPU_ACTIVE_UTIL_PERCENT
    }


def final_metric(path: Path) -> tuple[float, float, float, float] | None:
    text = read_tail(path, 500000)
    matches = re.findall(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)",
        text,
    )
    if not matches:
        return None
    return tuple(float(x) for x in matches[-1])


def task_final_metric(task: Task) -> tuple[float, float, float, float] | None:
    for path in task.final_log_candidates():
        metric = final_metric(path)
        if metric is not None:
            return metric
    return None


def spawn(cmd: list[str], out_path: Path, env: dict[str, str] | None = None) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = out_path.open("w", encoding="utf-8", buffering=1)
    child_env = os.environ.copy()
    if env:
        child_env.update(env)
    log(f"launch: {' '.join(cmd)} > {out_path}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdout=f,
        stderr=subprocess.STDOUT,
        text=True,
        env=child_env,
        start_new_session=True,
    )
    proc._route23_out_file = f  # type: ignore[attr-defined]
    return proc


def close_proc(proc: subprocess.Popen) -> None:
    f = getattr(proc, "_route23_out_file", None)
    if f is not None:
        try:
            f.close()
        except OSError:
            pass


def kill_all(procs: dict[Task, subprocess.Popen]) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
    time.sleep(5)
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass


def train_cmd(task: Task) -> list[str]:
    return [
        PYTHON,
        "scripts/auto_resume_train.py",
        "--dataset",
        task.dataset,
        "--config",
        CONFIG_NAME,
        "--exp-name",
        task.exp_name,
        "--gpu",
        str(task.gpu),
        "--num-gpus",
        "1",
        "--python",
        PYTHON,
        "--regis",
        task.regis,
        "--option",
        f"regis_train_list=[{task.regis}]",
        "--option",
        f"backbone_weight={task.backbone_weight}",
        "--poll-seconds",
        "30",
        "--max-attempts",
        "1",
        "--no-auto-speedup-on-idle",
        "--no-epoch-rebatch",
        "--rcpl-chunk-list",
        "32768",
    ]


def eval_cmd(task: Task) -> list[str]:
    return [
        PYTHON,
        "tools/test.py",
        "--config-file",
        str(task.exp_dir / "config.py"),
        "--num-gpus",
        "1",
        "--options",
        f"save_path=./exp/{task.dataset}/{task.exp_name}",
        f"weight=./exp/{task.dataset}/{task.exp_name}/model/{task.regis}_model_last.pth",
        "batch_size_val=1",
        "batch_size_test=1",
    ]


def monitor(procs: dict[Task, subprocess.Popen], phase: str, out_paths: dict[Task, Path]) -> int:
    required_gpus = {task.gpu for task in procs}
    seen_gpu_active = False
    active_deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS
    while True:
        found, path, pattern = has_oom([path for task, out in out_paths.items() for path in task_log_paths(task, out)])
        if found:
            log(f"OOM detected during {phase}: pattern={pattern!r} path={path}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 90

        running = [task.label for task, proc in procs.items() if proc.poll() is None]
        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (0, None)]
        if failed:
            for task, rc in failed:
                log(f"{phase} failed task={task.label} rc={rc}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 1
        if not running:
            for proc in procs.values():
                close_proc(proc)
            return 0

        active = active_gpus(required_gpus)
        if not seen_gpu_active:
            if required_gpus.issubset(active):
                seen_gpu_active = True
                log(f"{phase} gpu-active-confirmed gpus={','.join(str(g) for g in sorted(active))}")
            elif time.monotonic() >= active_deadline:
                log(f"{phase} no real GPU load observed within {GPU_ACTIVE_TIMEOUT_SECONDS}s required={sorted(required_gpus)} active={sorted(active)}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            else:
                log(f"{phase} waiting-for-gpu-load running={len(running)} required={sorted(required_gpus)} active={sorted(active)}")
                time.sleep(30)
                continue

        log(f"{phase} running={len(running)} {' '.join(running)}")
        time.sleep(60)


def run_train() -> int:
    log(f"train start tasks={','.join(t.label for t in TASKS)}")
    procs: dict[Task, subprocess.Popen] = {}
    outs: dict[Task, Path] = {}
    for task in TASKS:
        metric = task_final_metric(task)
        if metric and task.checkpoint.is_file():
            log(f"skip completed train/eval task={task.label} metric={metric}")
            continue
        out = LOG_DIR / f"{task.label}.train.out"
        procs[task] = spawn(train_cmd(task), out)
        outs[task] = out
    return monitor(procs, "train", outs) if procs else 0


def run_eval() -> int:
    log("eval start")
    procs: dict[Task, subprocess.Popen] = {}
    outs: dict[Task, Path] = {}
    for task in TASKS:
        metric = task_final_metric(task)
        if metric:
            log(f"skip completed eval task={task.label} metric={metric}")
            continue
        if not task.checkpoint.is_file():
            log(f"missing checkpoint before eval task={task.label} checkpoint={task.checkpoint}")
            return 2
        out = LOG_DIR / f"{task.label}.eval.out"
        procs[task] = spawn(eval_cmd(task), out, env={"CUDA_VISIBLE_DEVICES": str(task.gpu)})
        outs[task] = out
    return monitor(procs, "eval", outs) if procs else 0


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = task_final_metric(task)
        rows.append(
            {
                "dataset": task.dataset,
                "split": task.regis,
                "candidate": task.candidate,
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "status": "ok" if metric else "missing_final",
            }
        )
    csv_path = LOG_DIR / f"route23_p3_balanced_missing_results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "split", "candidate", "mIoU", "Base", "Novel", "HM", "status"])
        writer.writeheader()
        writer.writerows(rows)
    summary_path = LOG_DIR / f"summary_{TAG}.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"Route23 P3 balanced missing {TAG}\n")
        for row in rows:
            f.write(
                f"{row['dataset']} {row['split']} {row['candidate']} "
                f"mIoU={row['mIoU']} Base={row['Base']} Novel={row['Novel']} HM={row['HM']} status={row['status']}\n"
            )
    log(f"summary written {summary_path}")
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"start tag={TAG}")
    rc = run_train()
    if rc != 0:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    rc = run_eval()
    if rc != 0:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    rc = summarize()
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    log(f"finish rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
