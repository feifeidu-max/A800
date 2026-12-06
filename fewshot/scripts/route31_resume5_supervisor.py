#!/usr/bin/env python3
from __future__ import annotations

import csv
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
LOG_DIR = Path(os.environ.get("ROUTE31_LOG_DIR", "/duqifei/duqifei/fewshot/logs/route31_resume5"))
TAG = os.environ.get("ROUTE31_TAG", "route31_bcs_ep15_resume20_regis1_gpu67_20260602_run1")
MODE = os.environ.get("ROUTE31_MODE", "resume20").strip()
TARGET_EPOCH = int(os.environ.get("ROUTE31_TARGET_EPOCH", "20"))
GPU_ACTIVE_TIMEOUT_SECONDS = 600
GPU_ACTIVE_MEMORY_MB = 1024
GPU_ACTIVE_UTIL_PERCENT = 5

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "out of memory",
)


@dataclass(frozen=True)
class Task:
    dataset: str
    config: str
    candidate: str
    full_epoch_hm: float
    full_epoch_train_log: str
    ep15_hm: float
    ep15_wall_seconds: float
    resume_checkpoint: str
    gpu: int
    seed: int
    regis: str = "regis1"

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.candidate}_{self.regis}_{TAG}_bs12"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def label(self) -> str:
        return f"{self.dataset}_{self.regis}_{self.candidate}_resume20_gpu{self.gpu}"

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
        paths = [
            self.exp_dir / "train.log",
            self.exp_dir / "test.log",
            self.exp_dir / "supervisor.log",
        ]
        for attempt in sorted((REPO / "exp" / self.dataset).glob(f"{self.exp_name}_attempt*")):
            paths.extend([attempt / "train.log", attempt / "test.log", attempt / "supervisor_train.out"])
        return paths


CANDIDATE_TASKS = {
    "bcs_best": [
        Task(
            dataset="scannet200",
            config="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
            candidate="upr_ai095_nbmix_fgtight_expand125_bgcap2",
            full_epoch_hm=0.4136,
            full_epoch_train_log=(
                "exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis1_"
                "route22_p2b_nbmix_k1_regis1_gpu67_20260531_run1_bs12/train.log"
            ),
            ep15_hm=0.3999,
            ep15_wall_seconds=2599.0,
            resume_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis1_"
                "route30_short15_refseed_bcs_regis1_gpu67_20260602_run1_ep15_bs12_attempt01_bs12_chunk32768/"
                "model/regis1_model_last.pth"
            ),
            gpu=6,
            seed=36500898,
        ),
        Task(
            dataset="scannetpp",
            config="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2",
            candidate="upr_ai095_nbmix_fgtight_expand1375_bgcap2",
            full_epoch_hm=0.3144,
            full_epoch_train_log=(
                "exp/scannetpp/"
                "scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
                "route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/train.log"
            ),
            ep15_hm=0.3125,
            ep15_wall_seconds=1619.0,
            resume_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
                "scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
                "route30_short15_refseed_bcs_regis1_gpu67_20260602_run1_ep15_bs12_attempt01_bs12_chunk32768/"
                "model/regis1_model_last.pth"
            ),
            gpu=7,
            seed=8158481,
        ),
    ],
    "fgtight": [
        Task(
            dataset="scannet200",
            config="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight",
            candidate="upr_ai095_nbmix_fgtight",
            full_epoch_hm=0.4062,
            full_epoch_train_log=(
                "exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_regis1_"
                "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/train.log"
            ),
            ep15_hm=0.3987,
            ep15_wall_seconds=2607.0,
            resume_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_regis1_"
                "route30_fgtight_short15_refseed_regis1_gpu67_20260602_run1_ep15_bs12_attempt01_bs12_chunk32768/"
                "model/regis1_model_last.pth"
            ),
            gpu=6,
            seed=25706760,
        ),
        Task(
            dataset="scannetpp",
            config="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight",
            candidate="upr_ai095_nbmix_fgtight",
            full_epoch_hm=0.2942,
            full_epoch_train_log=(
                "exp/scannetpp/"
                "scannetpp_k1_upr_ai095_nbmix_fgtight_regis1_"
                "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/train.log"
            ),
            ep15_hm=0.2888,
            ep15_wall_seconds=1633.0,
            resume_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
                "scannetpp_k1_upr_ai095_nbmix_fgtight_regis1_"
                "route30_fgtight_short15_refseed_regis1_gpu67_20260602_run1_ep15_bs12_attempt01_bs12_chunk32768/"
                "model/regis1_model_last.pth"
            ),
            gpu=7,
            seed=25777407,
        ),
    ],
    "blks1": [
        Task(
            dataset="scannet200",
            config="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_blks1",
            candidate="upr_ai095_nbmix_fgtight_blks1",
            full_epoch_hm=0.3918,
            full_epoch_train_log=(
                "exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_blks1_regis1_"
                "route22_p2_nbmix_k1_regis1_gpu67_20260531_run1_bs12/train.log"
            ),
            ep15_hm=0.3846,
            ep15_wall_seconds=2438.0,
            resume_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_blks1_regis1_"
                "route30_blks1_short15_refseed_regis1_gpu67_20260602_run1_ep15_bs12_attempt01_bs12_chunk32768/"
                "model/regis1_model_last.pth"
            ),
            gpu=6,
            seed=3106050,
        ),
        Task(
            dataset="scannetpp",
            config="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_blks1",
            candidate="upr_ai095_nbmix_fgtight_blks1",
            full_epoch_hm=0.2903,
            full_epoch_train_log=(
                "exp/scannetpp/"
                "scannetpp_k1_upr_ai095_nbmix_fgtight_blks1_regis1_"
                "route22_p2_nbmix_k1_regis1_gpu67_20260531_run1_bs12/train.log"
            ),
            ep15_hm=0.2870,
            ep15_wall_seconds=1592.0,
            resume_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
                "scannetpp_k1_upr_ai095_nbmix_fgtight_blks1_regis1_"
                "route30_blks1_short15_refseed_regis1_gpu67_20260602_run1_ep15_bs12_attempt01_bs12_chunk32768/"
                "model/regis1_model_last.pth"
            ),
            gpu=7,
            seed=3290632,
        ),
    ],
}

TASK_GROUP = os.environ.get("ROUTE31_TASK_GROUP", "bcs_best")
if TASK_GROUP not in CANDIDATE_TASKS:
    raise ValueError(f"unknown ROUTE31_TASK_GROUP={TASK_GROUP!r}; choices={sorted(CANDIDATE_TASKS)}")
TASKS = CANDIDATE_TASKS[TASK_GROUP]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_tail(path: Path, limit: int = 200000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def read_head(path: Path, limit: int = 200000) -> str:
    try:
        with path.open("rb") as handle:
            return handle.read(limit).decode("utf-8", errors="ignore")
    except OSError:
        return ""


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    for path in paths:
        text = read_tail(path, 200000)
        lower = text.lower()
        for pattern in OOM_PATTERNS:
            if pattern.lower() in lower:
                return True, path, pattern
    return False, None, ""


def final_metric_from_text(text: str) -> tuple[float, float, float, float] | None:
    matches = re.findall(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)",
        text,
    )
    if not matches:
        return None
    return tuple(float(value) for value in matches[-1])


def final_metric(task: Task) -> tuple[float, float, float, float] | None:
    for path in task.log_candidates():
        metric = final_metric_from_text(read_tail(path, 800000))
        if metric is not None:
            return metric
    return None


def test_metric(task: Task) -> tuple[float, float, float, float] | None:
    path = task.exp_dir / "test.log"
    if not path.is_file():
        return None
    return final_metric_from_text(read_tail(path, 800000))


def start_time_from_log(path: Path) -> float | None:
    text = read_head(path, 200000)
    match = re.search(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),", text)
    if not match:
        return None
    try:
        return time.mktime(time.strptime(match.group(1), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return None


def end_time_from_log(path: Path) -> float | None:
    text = read_tail(path, 800000)
    matches = re.findall(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),", text)
    if not matches:
        return None
    try:
        return time.mktime(time.strptime(matches[-1], "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return None


def wall_seconds(path: Path) -> float | None:
    start = start_time_from_log(path)
    end = end_time_from_log(path)
    if start is None or end is None or end < start:
        return None
    return end - start


def gpu_snapshot(gpu_ids: set[int]) -> dict[int, dict[str, int]]:
    try:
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
    except Exception:
        return {}
    rows: dict[int, dict[str, int]] = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {
                "memory_used_mb": int(parts[1]),
                "utilization_gpu": int(parts[2]),
            }
        except ValueError:
            continue
    return rows


def active_gpus(gpu_ids: set[int]) -> set[int]:
    active = set()
    for gpu, row in gpu_snapshot(gpu_ids).items():
        if row["memory_used_mb"] > GPU_ACTIVE_MEMORY_MB or row["utilization_gpu"] >= GPU_ACTIVE_UTIL_PERCENT:
            active.add(gpu)
    return active


def spawn(cmd: list[str], out_path: Path, env: dict[str, str]) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    child_env = os.environ.copy()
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
    proc._route31_out_file = handle  # type: ignore[attr-defined]
    return proc


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route31_out_file", None)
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
    cmd = [
        PYTHON,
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
        PYTHON,
        "--bs-list",
        "12",
        "--regis",
        task.regis,
    ]
    if MODE == "init5":
        cmd.extend(["--init-from", task.resume_checkpoint])
    else:
        cmd.extend(["--resume-from", task.resume_checkpoint])
    cmd.extend([
        "--option",
        f"regis_train_list=[{task.regis}]",
        "--option",
        f"backbone_weight={task.backbone_weight}",
        "--option",
        f"epoch={TARGET_EPOCH}",
        "--option",
        f"eval_epoch={TARGET_EPOCH}",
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
    ])
    return cmd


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
    required_gpus = {task.gpu for task in procs}
    seen_load = False
    active_deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS
    while True:
        paths: list[Path] = []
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

        running = [task.label for task, proc in procs.items() if proc.poll() is None]
        if not running:
            for proc in procs.values():
                close_proc(proc)
            return 0

        if not seen_load:
            active = active_gpus(required_gpus)
            rows = gpu_snapshot(required_gpus)
            if required_gpus.issubset(active):
                seen_load = True
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"{phase} gpu-active-confirmed rows={rows}")
            elif time.monotonic() >= active_deadline:
                log(f"{phase} no real GPU load observed required={sorted(required_gpus)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            else:
                log(f"{phase} waiting-for-gpu-load running={len(running)} rows={rows}")
                time.sleep(30)
                continue

        log(f"{phase} running={len(running)} {' '.join(running)}")
        time.sleep(60)


def run_train() -> int:
    procs: dict[Task, subprocess.Popen] = {}
    out_paths: dict[Task, Path] = {}
    for task in TASKS:
        if not Path(task.resume_checkpoint).is_file():
            log(f"missing resume checkpoint task={task.label} checkpoint={task.resume_checkpoint}")
            return 2
        state_path = task.exp_dir / "supervisor_state.json"
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if payload.get("status") == "success" and task.checkpoint.is_file():
            log(f"skip completed train task={task.label} checkpoint={task.checkpoint}")
            continue
        out_path = LOG_DIR / f"{task.label}.train.out"
        procs[task] = spawn(train_cmd(task), out_path, env={"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": str(task.gpu)})
        out_paths[task] = out_path
    if not procs:
        return 0
    return monitor(procs, "train", out_paths)


def run_eval() -> int:
    procs: dict[Task, subprocess.Popen] = {}
    out_paths: dict[Task, Path] = {}
    for task in TASKS:
        if not task.checkpoint.is_file():
            log(f"missing checkpoint before eval task={task.label} checkpoint={task.checkpoint}")
            return 2
        metric = test_metric(task)
        if metric is not None:
            log(f"skip completed eval task={task.label} metric={metric}")
            continue
        out_path = LOG_DIR / f"{task.label}.eval.out"
        procs[task] = spawn(eval_cmd(task), out_path, env={"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": str(task.gpu)})
        out_paths[task] = out_path
    if not procs:
        return 0
    return monitor(procs, "eval", out_paths)


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = test_metric(task) or final_metric(task)
        attempt_logs = sorted((REPO / "exp" / task.dataset).glob(f"{task.exp_name}_attempt*/train.log"))
        train_log = attempt_logs[-1] if attempt_logs else task.exp_dir / "train.log"
        adapt_wall = wall_seconds(train_log)
        full_wall = wall_seconds(REPO / task.full_epoch_train_log)
        status = "ok" if metric is not None else "missing_final"
        hm = metric[3] if metric else None
        total_wall = task.ep15_wall_seconds + (adapt_wall or 0.0)
        rows.append(
            {
                "tag": TAG,
                "task_group": TASK_GROUP,
                "mode": MODE,
                "target_epoch": TARGET_EPOCH,
                "dataset": task.dataset,
                "split": task.regis,
                "candidate": task.candidate,
                "batch_size": 12,
                "gpu": task.gpu,
                "ep15_HM": f"{task.ep15_hm:.4f}",
                "adapt_mIoU": f"{metric[0]:.4f}" if metric else "",
                "adapt_Base": f"{metric[1]:.4f}" if metric else "",
                "adapt_Novel": f"{metric[2]:.4f}" if metric else "",
                "adapt_HM": f"{hm:.4f}" if hm is not None else "",
                "full20_HM": f"{task.full_epoch_hm:.4f}",
                "delta_adapt_vs_full20_HM": f"{hm - task.full_epoch_hm:+.4f}" if hm is not None else "",
                "delta_adapt_vs_ep15_HM": f"{hm - task.ep15_hm:+.4f}" if hm is not None else "",
                "adapt_wall_seconds": f"{adapt_wall:.1f}" if adapt_wall is not None else "",
                "ep15_wall_seconds": f"{task.ep15_wall_seconds:.1f}",
                "total_ep15_plus_adapt_wall_seconds": f"{total_wall:.1f}" if adapt_wall is not None else "",
                "full20_wall_seconds": f"{full_wall:.1f}" if full_wall is not None else "",
                "adapt_wall_ratio": f"{adapt_wall / full_wall:.3f}" if adapt_wall and full_wall else "",
                "total_wall_ratio": f"{total_wall / full_wall:.3f}" if adapt_wall and full_wall else "",
                "checkpoint": str(task.checkpoint),
                "resume_from": task.resume_checkpoint,
                "train_log": str(train_log),
                "test_log": str(task.exp_dir / "test.log"),
                "status": status,
            }
        )

    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"Route31 ep15-to-20 recursive budget audit {TAG}"]
    for row in rows:
        lines.append(
            "{dataset} {split} {candidate}: ep15={ep15_HM} adapt={adapt_HM} full20={full20_HM} "
            "delta_full={delta_adapt_vs_full20_HM} delta_ep15={delta_adapt_vs_ep15_HM} "
            "adapt_wall={adapt_wall_seconds}s total_wall_ratio={total_wall_ratio} status={status}".format(**row)
        )
    text = "\n".join(lines) + "\n"
    (LOG_DIR / f"summary_{TAG}.txt").write_text(text, encoding="utf-8")
    log(f"summary written {LOG_DIR / f'summary_{TAG}.txt'}")
    print(text)
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"manifest_{TAG}.json").write_text(
        json.dumps(
            {
                "tag": TAG,
                "mode": MODE,
                "target_epoch": TARGET_EPOCH,
                "batch_size": 12,
                "gpu_ids": [6, 7],
                "acil_mapping": (
                    "Use ep15 as the low-cost recursive candidate state, then adapt only "
                    "the ep15-selected top candidate with a small extra budget. MODE=resume20 "
                    "restores optimizer/scheduler state; MODE=init5 uses weight-only initialization "
                    "to diagnose whether scheduler resume or continued BP causes calibration drift."
                ),
                "tasks": [task.__dict__ for task in TASKS],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"start tag={TAG} batch_size=12 tasks={len(TASKS)}")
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
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
