#!/usr/bin/env python3
from __future__ import annotations

import csv
import glob
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR = Path("/duqifei/duqifei/fewshot/logs/route48_k1_support_balanced_probe")
TAG = "route48_k1_support_balanced_probe_p1_20260603_run1"

TRAIN_ACTIVE_MEMORY_MB = 8000
TRAIN_ACTIVE_UTIL_PERCENT = 20
EVAL_ACTIVE_MEMORY_MB = 1024
EVAL_ACTIVE_UTIL_PERCENT = 5
ACTIVE_CONFIRMATIONS = 2
GPU_ACTIVE_TIMEOUT_SECONDS = 900

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "DefaultCPUAllocator: can't allocate memory",
    "out of memory",
)


@dataclass(frozen=True)
class Task:
    dataset: str
    regis: str
    candidate: str
    config_name: str
    gpu: int
    reference_hm: float
    paper_hm: float

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.candidate}_{self.regis}_{TAG}_ep15_bs12"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def label(self) -> str:
        return f"{self.dataset}_{self.regis}_{self.candidate}_gpu{self.gpu}"

    @property
    def backbone_weight(self) -> str:
        return f"/duqifei/duqifei/fewshot/exp/{self.dataset}/ptv3_bk/model/model_best.pth"

    def latest_attempt_dir(self) -> Path | None:
        matches = sorted(Path(path) for path in glob.glob(str(REPO / "exp" / self.dataset / f"{self.exp_name}_attempt*")))
        return matches[-1] if matches else None

    @property
    def checkpoint(self) -> Path:
        attempt = self.latest_attempt_dir()
        if attempt is not None:
            path = attempt / "model" / f"{self.regis}_model_last.pth"
            if path.is_file():
                return path
        return self.exp_dir / "model" / f"{self.regis}_model_last.pth"

    def log_candidates(self) -> list[Path]:
        paths = [self.exp_dir / "test.log", self.exp_dir / "train.log", self.exp_dir / "supervisor.log"]
        attempt = self.latest_attempt_dir()
        if attempt is not None:
            paths.extend([attempt / "test.log", attempt / "train.log", attempt / "supervisor_train.out"])
        return paths


TASKS = [
    Task(
        dataset="scannet200",
        regis="regis4",
        candidate="upr_ai095_sbal_fgtight_expand125_bgcap2",
        config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand125_bgcap2",
        gpu=6,
        reference_hm=0.3874,
        paper_hm=0.4092,
    ),
    Task(
        dataset="scannetpp",
        regis="regis1",
        candidate="upr_ai095_sbal_fgtight_expand1375_bgcap2",
        config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2",
        gpu=7,
        reference_hm=0.3184,
        paper_hm=0.2947,
    ),
]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_tail(path: Path, limit: int = 300000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def final_metric(path: Path) -> tuple[float, float, float, float] | None:
    matches = re.findall(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)",
        read_tail(path, 800000),
    )
    if not matches:
        return None
    return tuple(float(item) for item in matches[-1])


def task_final_metric(task: Task) -> tuple[float, float, float, float] | None:
    for path in task.log_candidates():
        metric = final_metric(path)
        if metric is not None:
            return metric
    return None


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    for path in paths:
        text = read_tail(path, 500000)
        for pattern in OOM_PATTERNS:
            if pattern in text:
                return True, path, pattern
    return False, None, ""


def gpu_rows(gpu_ids: set[int]) -> dict[int, dict[str, int | str]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={','.join(str(gpu) for gpu in sorted(gpu_ids))}",
                "--query-gpu=index,uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
    except Exception:
        return {}
    rows: dict[int, dict[str, int | str]] = {}
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            rows[int(parts[0])] = {
                "uuid": parts[1],
                "memory_used_mb": int(parts[2]),
                "utilization_gpu": int(parts[3]),
            }
        except ValueError:
            continue
    return rows


def compute_apps() -> str:
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        ).stdout.strip()
    except Exception:
        return ""


def active_gpus(gpu_ids: set[int], *, phase: str) -> set[int]:
    memory_threshold = TRAIN_ACTIVE_MEMORY_MB if phase == "train" else EVAL_ACTIVE_MEMORY_MB
    util_threshold = TRAIN_ACTIVE_UTIL_PERCENT if phase == "train" else EVAL_ACTIVE_UTIL_PERCENT
    active = set()
    for gpu, row in gpu_rows(gpu_ids).items():
        if int(row["memory_used_mb"]) >= memory_threshold or int(row["utilization_gpu"]) >= util_threshold:
            active.add(gpu)
    return active


def spawn(cmd: list[str], out_path: Path, env: dict[str, str] | None = None) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    child_env = os.environ.copy()
    if env:
        child_env.update(env)
    log(f"launch: {' '.join(cmd)} > {out_path}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=child_env,
        start_new_session=True,
    )
    proc._route48_out_file = handle  # type: ignore[attr-defined]
    return proc


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route48_out_file", None)
    if handle is not None:
        try:
            handle.close()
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
        task.config_name,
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
        "--option",
        "epoch=15",
        "--option",
        "eval_epoch=15",
        "--option",
        "batch_size=12",
        "--option",
        "batch_size_val=1",
        "--option",
        "batch_size_test=1",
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
        f"weight={task.checkpoint}",
        "batch_size_val=1",
        "batch_size_test=1",
    ]


def monitor(procs: dict[Task, subprocess.Popen], phase: str, out_paths: dict[Task, Path]) -> int:
    required = {task.gpu for task in procs}
    confirmations = 0
    deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS
    while True:
        found, path, pattern = has_oom([p for task, out in out_paths.items() for p in [out, *task.log_candidates()]])
        if found:
            log(f"OOM detected during {phase}: pattern={pattern!r} path={path}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 90

        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                log(f"{phase} failed task={task.label} rc={rc}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 1

        running = [task for task, proc in procs.items() if proc.poll() is None]
        if not running:
            for proc in procs.values():
                close_proc(proc)
            return 0

        rows = gpu_rows(required)
        active = active_gpus(required, phase=phase)
        if confirmations < ACTIVE_CONFIRMATIONS:
            if required.issubset(active):
                confirmations += 1
                log(
                    f"{phase} gpu-active-confirmation {confirmations}/{ACTIVE_CONFIRMATIONS} "
                    f"rows={rows} compute_apps={compute_apps()}"
                )
                time.sleep(15)
                continue
            if time.monotonic() >= deadline:
                log(
                    f"{phase} no real GPU load observed required={sorted(required)} "
                    f"active={sorted(active)} rows={rows} compute_apps={compute_apps()}"
                )
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            log(
                f"{phase} waiting-for-gpu-load running={len(running)} "
                f"required={sorted(required)} active={sorted(active)} rows={rows}"
            )
            time.sleep(30)
            continue

        log(f"{phase} running={len(running)} {' '.join(task.label for task in running)} rows={rows}")
        time.sleep(60)


def run_train() -> int:
    log(f"train start tasks={','.join(task.label for task in TASKS)}")
    procs: dict[Task, subprocess.Popen] = {}
    outs: dict[Task, Path] = {}
    for task in TASKS:
        metric = task_final_metric(task)
        if metric and task.checkpoint.is_file():
            log(f"skip completed train task={task.label} metric={metric}")
            continue
        out_path = LOG_DIR / f"{task.label}.train.out"
        procs[task] = spawn(train_cmd(task), out_path)
        outs[task] = out_path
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
        out_path = LOG_DIR / f"{task.label}.eval.out"
        procs[task] = spawn(eval_cmd(task), out_path, env={"CUDA_VISIBLE_DEVICES": str(task.gpu)})
        outs[task] = out_path
    return monitor(procs, "eval", outs) if procs else 0


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = task_final_metric(task)
        rows.append(
            {
                "tag": TAG,
                "dataset": task.dataset,
                "split": task.regis,
                "candidate": task.candidate,
                "reference_HM": f"{task.reference_hm:.4f}",
                "paper_HM": f"{task.paper_hm:.4f}",
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "delta_HM_vs_reference": f"{metric[3] - task.reference_hm:+.4f}" if metric else "",
                "delta_HM_vs_paper": f"{metric[3] - task.paper_hm:+.4f}" if metric else "",
                "status": "ok" if metric else "missing_final",
            }
        )
    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = LOG_DIR / f"summary_{TAG}.txt"
    lines = [f"Route48 k1 support-balanced NB-Mix sentinel probe {TAG}"]
    for row in rows:
        lines.append(
            "{dataset} {split} {candidate}: mIoU={mIoU} Base={Base} Novel={Novel} "
            "HM={HM} refHM={reference_HM} dRef={delta_HM_vs_reference} "
            "paperHM={paper_HM} dPaper={delta_HM_vs_paper} status={status}".format(**row)
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"summary written {summary_path}")
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"start tag={TAG} ep15 bs12 tasks={len(TASKS)}")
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
