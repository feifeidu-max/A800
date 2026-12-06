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
LOG_DIR = Path("/duqifei/duqifei/fewshot/logs/route49_lowtail_init5_budget_gate")
TAG = "route49_lowtail_init5_budget_gate_p1_20260603_run1"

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

FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)


@dataclass(frozen=True)
class Task:
    wave: str
    dataset: str
    regis: str
    candidate: str
    config_name: str
    gpu: int
    init_checkpoint: str
    seed: int
    ep15_hm: float
    current_best_hm: float
    paper_hm: float

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.candidate}_{self.regis}_{TAG}_{self.wave}_init5_bs12"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def label(self) -> str:
        return f"{self.wave}_{self.dataset}_{self.regis}_{self.candidate}_gpu{self.gpu}"

    @property
    def backbone_weight(self) -> str:
        return f"/duqifei/duqifei/fewshot/exp/{self.dataset}/ptv3_bk/model/model_best.pth"

    @property
    def checkpoint(self) -> Path:
        state_path = self.exp_dir / "supervisor_state.json"
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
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
        matches = sorted(Path(path) for path in glob.glob(str(REPO / "exp" / self.dataset / f"{self.exp_name}_attempt*")))
        if matches:
            path = matches[-1] / "model" / f"{self.regis}_model_last.pth"
            if path.is_file():
                return path
        return self.exp_dir / "model" / f"{self.regis}_model_last.pth"

    @property
    def config_path(self) -> Path:
        state_path = self.exp_dir / "supervisor_state.json"
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        attempts = payload.get("attempts") or []
        if attempts:
            config_file = attempts[-1].get("config_file")
            if config_file:
                path = REPO / config_file
                if path.is_file():
                    return path
            attempt_dir = attempts[-1].get("attempt_dir")
            if attempt_dir:
                path = Path(attempt_dir) / "config.py"
                if path.is_file():
                    return path
        return self.exp_dir / "config.py"

    def log_candidates(self) -> list[Path]:
        paths = [self.exp_dir / "train.log", self.exp_dir / "test.log", self.exp_dir / "supervisor.log"]
        for attempt in sorted((REPO / "exp" / self.dataset).glob(f"{self.exp_name}_attempt*")):
            paths.extend([attempt / "train.log", attempt / "test.log", attempt / "supervisor_train.out"])
        return paths


TASKS = [
    Task(
        wave="nbmix",
        dataset="scannet200",
        regis="regis4",
        candidate="upr_ai095_nbmix_fgtight_expand125_bgcap2",
        config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
        gpu=6,
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
            "scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis4_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis4_model_last.pth"
        ),
        seed=59546064,
        ep15_hm=0.3847,
        current_best_hm=0.3877,
        paper_hm=0.4092,
    ),
    Task(
        wave="nbmix",
        dataset="scannetpp",
        regis="regis1",
        candidate="upr_ai095_nbmix_fgtight_expand1375_bgcap2",
        config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2",
        gpu=7,
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
            "scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis1_model_last.pth"
        ),
        seed=59132051,
        ep15_hm=0.3184,
        current_best_hm=0.3184,
        paper_hm=0.2947,
    ),
    Task(
        wave="sbal",
        dataset="scannet200",
        regis="regis4",
        candidate="upr_ai095_sbal_fgtight_expand125_bgcap2",
        config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand125_bgcap2",
        gpu=6,
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
            "scannet200_k1_upr_ai095_sbal_fgtight_expand125_bgcap2_regis4_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis4_model_last.pth"
        ),
        seed=17715001,
        ep15_hm=0.3873,
        current_best_hm=0.3877,
        paper_hm=0.4092,
    ),
    Task(
        wave="sbal",
        dataset="scannetpp",
        regis="regis1",
        candidate="upr_ai095_sbal_fgtight_expand1375_bgcap2",
        config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2",
        gpu=7,
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
            "scannetpp_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2_regis1_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis1_model_last.pth"
        ),
        seed=17699548,
        ep15_hm=0.3133,
        current_best_hm=0.3184,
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
    matches = FINAL_RE.findall(read_tail(path, 900000))
    if not matches:
        return None
    return tuple(float(value) for value in matches[-1])


def task_metric(task: Task) -> tuple[float, float, float, float] | None:
    for path in [task.exp_dir / "test.log", task.exp_dir / "train.log", *task.log_candidates()]:
        metric = final_metric(path)
        if metric is not None:
            return metric
    return None


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    for path in paths:
        text = read_tail(path, 500000).lower()
        for pattern in OOM_PATTERNS:
            if pattern.lower() in text:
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
    proc._route49_out_file = handle  # type: ignore[attr-defined]
    return proc


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route49_out_file", None)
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
        "--bs-list",
        "12",
        "--regis",
        task.regis,
        "--init-from",
        task.init_checkpoint,
        "--option",
        f"regis_train_list=[{task.regis}]",
        "--option",
        f"backbone_weight={task.backbone_weight}",
        "--option",
        "epoch=5",
        "--option",
        "eval_epoch=5",
        "--option",
        "batch_size=12",
        "--option",
        "batch_size_val=1",
        "--option",
        "batch_size_test=1",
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


def eval_cmd(task: Task) -> list[str]:
    return [
        PYTHON,
        "tools/test.py",
        "--config-file",
        str(task.config_path.relative_to(REPO)),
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
        paths = []
        for task, out_path in out_paths.items():
            paths.append(out_path)
            paths.extend(task.log_candidates())
        found, path, pattern = has_oom(paths)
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
                    f"required={sorted(required)} rows={rows} compute_apps={compute_apps()}"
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


def run_train(tasks: list[Task]) -> int:
    log(f"train start wave={tasks[0].wave} tasks={','.join(task.label for task in tasks)}")
    procs: dict[Task, subprocess.Popen] = {}
    outs: dict[Task, Path] = {}
    for task in tasks:
        if not Path(task.init_checkpoint).is_file():
            log(f"missing init checkpoint task={task.label} checkpoint={task.init_checkpoint}")
            return 2
        metric = task_metric(task)
        if metric and task.checkpoint.is_file():
            log(f"skip completed train task={task.label} metric={metric}")
            continue
        out_path = LOG_DIR / f"{task.label}.train.out"
        procs[task] = spawn(train_cmd(task), out_path, env={"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": str(task.gpu)})
        outs[task] = out_path
    return monitor(procs, "train", outs) if procs else 0


def run_eval(tasks: list[Task]) -> int:
    log(f"eval start wave={tasks[0].wave}")
    procs: dict[Task, subprocess.Popen] = {}
    outs: dict[Task, Path] = {}
    for task in tasks:
        metric = task_metric(task)
        if metric:
            log(f"skip completed eval task={task.label} metric={metric}")
            continue
        if not task.checkpoint.is_file():
            log(f"missing checkpoint before eval task={task.label} checkpoint={task.checkpoint}")
            return 2
        out_path = LOG_DIR / f"{task.label}.eval.out"
        procs[task] = spawn(eval_cmd(task), out_path, env={"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": str(task.gpu)})
        outs[task] = out_path
    return monitor(procs, "eval", outs) if procs else 0


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = task_metric(task)
        rows.append(
            {
                "tag": TAG,
                "wave": task.wave,
                "dataset": task.dataset,
                "split": task.regis,
                "candidate": task.candidate,
                "seed": task.seed,
                "batch_size": 12,
                "gpu": task.gpu,
                "ep15_HM": f"{task.ep15_hm:.4f}",
                "current_best_HM": f"{task.current_best_hm:.4f}",
                "paper_HM": f"{task.paper_hm:.4f}",
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "delta_HM_vs_ep15": f"{metric[3] - task.ep15_hm:+.4f}" if metric else "",
                "delta_HM_vs_current_best": f"{metric[3] - task.current_best_hm:+.4f}" if metric else "",
                "delta_HM_vs_paper": f"{metric[3] - task.paper_hm:+.4f}" if metric else "",
                "checkpoint": str(task.checkpoint),
                "init_checkpoint": task.init_checkpoint,
                "status": "ok" if metric else "missing_final",
            }
        )
    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"Route49 low-tail init5 budget-gate probe {TAG}"]
    for row in rows:
        lines.append(
            "{wave} {dataset} {split} {candidate}: HM={HM} ep15={ep15_HM} "
            "dEp15={delta_HM_vs_ep15} currentBest={current_best_HM} "
            "dCurrent={delta_HM_vs_current_best} paper={paper_HM} dPaper={delta_HM_vs_paper} "
            "Base={Base} Novel={Novel} status={status}".format(**row)
        )
    summary_path = LOG_DIR / f"summary_{TAG}.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"summary written {summary_path}")
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "tag": TAG,
        "method": "LFER-aware ACIL-inspired init5 budget gate",
        "batch_size": 12,
        "gpu_ids": [6, 7],
        "purpose": (
            "Test whether ep15 candidate states can be reheated with a small weight-only "
            "5-epoch budget for low-tail ScanNet200, while using ScanNet++ regis1 as a "
            "negative-control protection case. This converts ACIL's recursive update idea "
            "into selective training-budget allocation rather than direct analytic-head deployment."
        ),
        "load_guard": {
            "train_memory_mb": TRAIN_ACTIVE_MEMORY_MB,
            "train_util_percent": TRAIN_ACTIVE_UTIL_PERCENT,
            "eval_memory_mb": EVAL_ACTIVE_MEMORY_MB,
            "eval_util_percent": EVAL_ACTIVE_UTIL_PERCENT,
            "confirmations": ACTIVE_CONFIRMATIONS,
        },
        "tasks": [task.__dict__ for task in TASKS],
    }
    (LOG_DIR / f"manifest_{TAG}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"start tag={TAG} batch_size=12 waves={sorted({task.wave for task in TASKS})}")
    for wave in ["nbmix", "sbal"]:
        tasks = [task for task in TASKS if task.wave == wave]
        rc = run_train(tasks)
        if rc != 0:
            (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
            return rc
        rc = run_eval(tasks)
        if rc != 0:
            (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
            return rc
    rc = summarize()
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    log(f"finish rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
