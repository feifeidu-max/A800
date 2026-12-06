#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG_LOG_DIR = Path(os.environ.get("ROUTE54_DIAG_LOG_DIR", ROOT / "logs" / "route54_blind_lowtail_diag"))
LOG_DIR = Path(os.environ.get("ROUTE54_TRAIN_LOG_DIR", ROOT / "logs" / "route54_blind_lowtail_train"))
TAG = os.environ.get("ROUTE54_TRAIN_TAG", "route54_blind_lowtail_train_p1_20260603_run1")
DIAG_TAG = os.environ.get("ROUTE54_DIAG_TAG", "route54_blind_lowtail_diag_p1_20260603_run1")
PID_DIR = LOG_DIR / f"pids_{TAG}"

TRAIN_ACTIVE_MEMORY_MB = 8000
TRAIN_ACTIVE_UTIL_PERCENT = 20
EVAL_ACTIVE_MEMORY_MB = 1024
EVAL_ACTIVE_UTIL_PERCENT = 5
GPU_ACTIVE_TIMEOUT_SECONDS = 900
ACTIVE_CONFIRMATIONS = 2

FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)
OOM_PATTERNS = [
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "out of memory",
]


def allowed_gpus() -> set[int]:
    raw = os.environ.get("ROUTE_ALLOWED_GPUS", "6,7")
    values = {int(item.strip()) for item in raw.split(",") if item.strip()}
    hard_allowed = {4, 5, 6, 7}
    if not values:
        raise ValueError("ROUTE_ALLOWED_GPUS selected no GPUs")
    if not values.issubset(hard_allowed):
        raise ValueError(f"ROUTE_ALLOWED_GPUS must be a subset of {sorted(hard_allowed)}, got {sorted(values)}")
    return values


@dataclass(frozen=True)
class TrainTask:
    candidate_id: str
    screen_decision: str
    dataset: str
    split: str
    family: str
    candidate: str
    train_config_name: str
    init_checkpoint: str
    seed: int
    gpu: int
    screen_score: str
    rank_by_frozen_score: int
    pass_count: int
    pool_size: int

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.candidate}_{self.split}_{TAG}_{self.candidate_id}_init5_bs12"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def label(self) -> str:
        return f"{self.candidate_id}_{self.dataset}_{self.split}_gpu{self.gpu}"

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
                path = Path(attempt_dir) / "model" / f"{self.split}_model_last.pth"
                if path.is_file():
                    return path
        matches = sorted((REPO / "exp" / self.dataset).glob(f"{self.exp_name}_attempt*"))
        if matches:
            path = matches[-1] / "model" / f"{self.split}_model_last.pth"
            if path.is_file():
                return path
        return self.exp_dir / "model" / f"{self.split}_model_last.pth"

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


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_tail(path: Path, limit: int = 900000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def final_metric(path: Path) -> tuple[float, float, float, float] | None:
    matches = FINAL_RE.findall(read_tail(path))
    if not matches:
        return None
    return tuple(float(value) for value in matches[-1])


def task_metric(task: TrainTask) -> tuple[float, float, float, float] | None:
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


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=20).stdout.strip()
    except Exception:
        return ""


def gpu_rows(gpu_ids: set[int]) -> dict[int, dict[str, int]]:
    out = run(
        [
            "nvidia-smi",
            f"--id={','.join(str(gpu) for gpu in sorted(gpu_ids))}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: dict[int, dict[str, int]] = {}
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {"memory_used_mb": int(parts[1]), "utilization_gpu": int(parts[2])}
        except ValueError:
            pass
    return rows


def active_gpus(gpu_ids: set[int], phase: str) -> set[int]:
    memory = TRAIN_ACTIVE_MEMORY_MB if phase == "train" else EVAL_ACTIVE_MEMORY_MB
    util = TRAIN_ACTIVE_UTIL_PERCENT if phase == "train" else EVAL_ACTIVE_UTIL_PERCENT
    active = set()
    for gpu, row in gpu_rows(gpu_ids).items():
        if row["memory_used_mb"] >= memory or row["utilization_gpu"] >= util:
            active.add(gpu)
    return active


def locked_rows() -> list[dict[str, str]]:
    path = DIAG_LOG_DIR / f"locked_training_plan_{DIAG_TAG}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_tasks(
    include_decisions: set[str],
    max_tasks: int = 0,
    candidate_ids: set[str] | None = None,
) -> list[TrainTask]:
    tasks = []
    for row in locked_rows():
        screen_decision = row.get("screen_decision", "")
        if screen_decision not in include_decisions:
            continue
        if candidate_ids is not None and row.get("candidate_id") not in candidate_ids:
            continue
        gpu = int(row["gpu_id"])
        allowed = allowed_gpus()
        if gpu not in allowed:
            raise ValueError(f"forbidden gpu_id={gpu} in locked row {row.get('candidate_id')}; allowed={sorted(allowed)}")
        tasks.append(
            TrainTask(
                candidate_id=row["candidate_id"],
                screen_decision=screen_decision,
                dataset=row["dataset"],
                split=row["split"],
                family=row["family"],
                candidate=row["candidate"],
                train_config_name=row["train_config_name"],
                init_checkpoint=row["init_checkpoint"],
                seed=int(row["seed"]),
                gpu=gpu,
                screen_score=row["screen_score"],
                rank_by_frozen_score=int(row["rank_by_frozen_score"]),
                pass_count=int(row["pass_count"]),
                pool_size=int(row["pool_size"]),
            )
        )
    if max_tasks > 0:
        tasks = tasks[:max_tasks]
    return tasks


def train_cmd(task: TrainTask) -> list[str]:
    return [
        PYTHON,
        "scripts/auto_resume_train.py",
        "--dataset",
        task.dataset,
        "--config",
        task.train_config_name,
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
        task.split,
        "--init-from",
        task.init_checkpoint,
        "--option",
        f"regis_train_list=[{task.split}]",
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


def eval_cmd(task: TrainTask) -> list[str]:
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


def spawn(cmd: list[str], out_path: Path, task: TrainTask) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(task.gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "."
    log(f"launch {task.candidate_id} gpu={task.gpu}: {' '.join(cmd)} > {out_path}")
    proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=handle, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    proc._route54_out_file = handle  # type: ignore[attr-defined]
    return proc


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route54_out_file", None)
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass


def kill_all(procs: dict[TrainTask, subprocess.Popen]) -> None:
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


def monitor(procs: dict[TrainTask, subprocess.Popen], phase: str, outs: dict[TrainTask, Path]) -> int:
    required = {task.gpu for task in procs}
    confirmations = 0
    deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS
    while True:
        paths = []
        for task, out_path in outs.items():
            paths.append(out_path)
            paths.extend(task.log_candidates())
        found, path, pattern = has_oom(paths)
        if found:
            log(f"OOM detected during {phase}: path={path} pattern={pattern}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 90
        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                log(f"{phase} failed task={task.candidate_id} rc={rc}")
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
        active = active_gpus(required, phase)
        if confirmations < ACTIVE_CONFIRMATIONS:
            if required.issubset(active):
                confirmations += 1
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"{phase} gpu-active-confirmation {confirmations}/{ACTIVE_CONFIRMATIONS} rows={rows}")
                time.sleep(15)
                continue
            if time.monotonic() >= deadline:
                log(f"{phase} no real GPU load observed required={sorted(required)} active={sorted(active)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            log(f"{phase} waiting-for-gpu-load running={len(running)} rows={rows}")
            time.sleep(30)
            continue
        log(f"{phase} running={len(running)} {' '.join(task.candidate_id for task in running)} rows={rows}")
        time.sleep(60)


def run_train(tasks: list[TrainTask]) -> int:
    procs: dict[TrainTask, subprocess.Popen] = {}
    outs: dict[TrainTask, Path] = {}
    for task in tasks:
        if not Path(task.init_checkpoint).is_file():
            log(f"missing init checkpoint {task.candidate_id}: {task.init_checkpoint}")
            return 2
        metric = task_metric(task)
        if metric and task.checkpoint.is_file():
            log(f"skip completed train task={task.candidate_id} metric={metric}")
            continue
        out = LOG_DIR / f"{task.label}.train.out"
        procs[task] = spawn(train_cmd(task), out, task)
        outs[task] = out
    return monitor(procs, "train", outs) if procs else 0


def run_eval(tasks: list[TrainTask]) -> int:
    procs: dict[TrainTask, subprocess.Popen] = {}
    outs: dict[TrainTask, Path] = {}
    for task in tasks:
        metric = task_metric(task)
        if metric:
            log(f"skip completed eval task={task.candidate_id} metric={metric}")
            continue
        if not task.checkpoint.is_file():
            log(f"missing checkpoint before eval {task.candidate_id}: {task.checkpoint}")
            return 2
        out = LOG_DIR / f"{task.label}.eval.out"
        procs[task] = spawn(eval_cmd(task), out, task)
        outs[task] = out
    return monitor(procs, "eval", outs) if procs else 0


def wave_tasks(tasks: list[TrainTask]) -> list[list[TrainTask]]:
    queues: dict[int, list[TrainTask]] = {}
    for task in tasks:
        queues.setdefault(task.gpu, []).append(task)
    waves: list[list[TrainTask]] = []
    while any(queues.values()):
        wave: list[TrainTask] = []
        for gpu in sorted(queues):
            if queues[gpu]:
                wave.append(queues[gpu].pop(0))
        waves.append(wave)
    return waves


def run_train_waves(tasks: list[TrainTask]) -> int:
    for idx, wave in enumerate(wave_tasks(tasks), start=1):
        log(f"start train wave={idx} tasks={','.join(task.candidate_id for task in wave)}")
        rc = run_train(wave)
        if rc:
            return rc
    return 0


def run_eval_waves(tasks: list[TrainTask]) -> int:
    for idx, wave in enumerate(wave_tasks(tasks), start=1):
        log(f"start eval wave={idx} tasks={','.join(task.candidate_id for task in wave)}")
        rc = run_eval(wave)
        if rc:
            return rc
    return 0


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(tasks: list[TrainTask]) -> int:
    locked_by_id = {row["candidate_id"]: row for row in locked_rows()}
    rows = []
    for task in tasks:
        metric = task_metric(task)
        locked = locked_by_id.get(task.candidate_id, {})
        rows.append(
            {
                "tag": TAG,
                "diag_tag": DIAG_TAG,
                "candidate_id": task.candidate_id,
                "screen_decision": task.screen_decision,
                "dataset": task.dataset,
                "split": task.split,
                "family": task.family,
                "candidate": task.candidate,
                "gpu": task.gpu,
                "batch_size": 12,
                "seed": task.seed,
                "rank_by_frozen_score": task.rank_by_frozen_score,
                "screen_score": task.screen_score,
                "pass_count": task.pass_count,
                "pool_size": task.pool_size,
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "checkpoint": str(task.checkpoint),
                "init_checkpoint": task.init_checkpoint,
                "status": "ok" if metric else "missing_final",
                "decision_locked_before_training": locked.get("decision_locked_before_training", "True"),
            }
        )
    write_csv(LOG_DIR / f"results_{TAG}.csv", rows)
    lines = [
        f"Route54 blind screened continuation {TAG}",
        f"diagnostic_tag={DIAG_TAG}",
        "Final HM is audit-only and was unavailable to locked screening.",
    ]
    for row in rows:
        lines.append(
            "{dataset} {split} {candidate_id} decision={screen_decision} family={family} HM={HM} Base={Base} Novel={Novel} "
            "score={screen_score} status={status}".format(**row)
        )
    (LOG_DIR / f"summary_{TAG}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def main() -> int:
    global DIAG_TAG
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag-tag", default=DIAG_TAG)
    parser.add_argument(
        "--include-decisions",
        default="train",
        help="Comma-separated locked screening decisions to execute, e.g. train or reject.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="Optional cap after filtering; 0 runs all matching tasks.",
    )
    parser.add_argument(
        "--candidate-ids",
        default="",
        help="Optional comma-separated candidate_id allow-list for audit subsets.",
    )
    parser.add_argument(
        "--training-purpose",
        default="",
        help="Manifest label, for example selected_blind_candidates or rejected_candidate_audit.",
    )
    args = parser.parse_args()
    DIAG_TAG = args.diag_tag

    include_decisions = {item.strip() for item in args.include_decisions.split(",") if item.strip()}
    if not include_decisions:
        raise ValueError("--include-decisions must not be empty")
    candidate_ids = {item.strip() for item in args.candidate_ids.split(",") if item.strip()}
    tasks = load_tasks(include_decisions, args.max_tasks, candidate_ids or None)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    (PID_DIR / "supervisor.pid").write_text(str(os.getpid()), encoding="utf-8")
    manifest = {
        "tag": TAG,
        "diag_tag": DIAG_TAG,
        "method": "LiBRA-3D Route54 blind screened continuation",
        "training_purpose": args.training_purpose
        or ("selected_blind_candidates" if include_decisions == {"train"} else "rejected_candidate_audit"),
        "include_decisions": sorted(include_decisions),
        "candidate_id_allowlist": sorted(candidate_ids),
        "gpu_ids": sorted({task.gpu for task in tasks}),
        "batch_size": 12,
        "forbidden_inputs_for_screening": ["HM", "IoU", "query labels", "test labels", "dataset id", "split id"],
        "screening_locked_before_training": True,
        "locked_screening_path": str(DIAG_LOG_DIR / f"locked_screening_{DIAG_TAG}.csv"),
        "locked_training_plan_path": str(DIAG_LOG_DIR / f"locked_training_plan_{DIAG_TAG}.csv"),
        "scheduler": "one train/eval process per GPU at a time",
        "tasks": [asdict(task) for task in tasks],
    }
    (LOG_DIR / f"manifest_{TAG}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not tasks:
        log(f"no train tasks matching include_decisions={sorted(include_decisions)}")
        (LOG_DIR / f"done_{TAG}.status").write_text("0", encoding="utf-8")
        summarize(tasks)
        return 0
    log(f"start tag={TAG} diag_tag={DIAG_TAG} tasks={len(tasks)}")
    rc = run_train_waves(tasks)
    if rc:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    rc = run_eval_waves(tasks)
    if rc:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    rc = summarize(tasks)
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
