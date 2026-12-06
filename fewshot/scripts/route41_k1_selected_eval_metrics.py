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
LOG_DIR = Path(os.environ.get("ROUTE41_LOG_DIR", "/duqifei/duqifei/fewshot/logs/route41_k1_selected_eval_metrics"))
TAG = os.environ.get("ROUTE41_TAG", "route41_k1_selected_eval_metrics_20260602_run1")

GPU_ACTIVE_TIMEOUT_SECONDS = 360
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
    split: str
    method: str
    config: str
    weight: str
    hm_audit: float
    gpu: int

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.method}_{self.split}_{TAG}_bs12_evalonly"

    @property
    def save_path(self) -> str:
        return f"./exp/{self.dataset}/{self.exp_name}"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def test_log(self) -> Path:
        return self.exp_dir / "test.log"

    @property
    def label(self) -> str:
        return f"{self.dataset}_{self.split}_{self.method}_gpu{self.gpu}"


TASKS = [
    Task(
        dataset="scannet200",
        split="regis4",
        method="expand125_bgcap1",
        hm_audit=0.3871,
        gpu=6,
        config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth"
        ),
    ),
    Task(
        dataset="scannetpp",
        split="regis3",
        method="expand125_bgcap1",
        hm_audit=0.3567,
        gpu=7,
        config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth"
        ),
    ),
    Task(
        dataset="scannet200",
        split="regis5",
        method="expand125_bgcap1",
        hm_audit=0.4043,
        gpu=6,
        config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth"
        ),
    ),
    Task(
        dataset="scannetpp",
        split="regis4",
        method="expand125_bgcap1",
        hm_audit=0.2733,
        gpu=7,
        config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth"
        ),
    ),
]


FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)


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


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    for path in paths:
        text = read_tail(path, 400000).lower()
        for pattern in OOM_PATTERNS:
            if pattern.lower() in text:
                return True, path, pattern
    return False, None, ""


def gpu_snapshot(gpu_ids: set[int]) -> dict[int, dict[str, int]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={','.join(str(gpu) for gpu in sorted(gpu_ids))}",
                "--query-gpu=index,memory.used,utilization.gpu",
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
    rows: dict[int, dict[str, int]] = {}
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {"memory_used_mb": int(parts[1]), "utilization_gpu": int(parts[2])}
        except ValueError:
            continue
    return rows


def active_gpus(gpu_ids: set[int]) -> set[int]:
    active = set()
    for gpu, row in gpu_snapshot(gpu_ids).items():
        if row["memory_used_mb"] > GPU_ACTIVE_MEMORY_MB or row["utilization_gpu"] >= GPU_ACTIVE_UTIL_PERCENT:
            active.add(gpu)
    return active


def eval_cmd(task: Task) -> list[str]:
    return [
        PYTHON,
        "tools/test.py",
        "--config-file",
        task.config,
        "--num-gpus",
        "1",
        "--options",
        f"save_path={task.save_path}",
        f"weight={REPO / task.weight}",
        "batch_size_val=1",
        "batch_size_test=1",
    ]


def spawn(task: Task) -> tuple[subprocess.Popen, Path]:
    out_path = LOG_DIR / f"{task.label}.eval.out"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    env.update({"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": str(task.gpu)})
    cmd = eval_cmd(task)
    log(f"launch: {' '.join(cmd)} > {out_path}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    proc._route41_out_file = handle  # type: ignore[attr-defined]
    return proc, out_path


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route41_out_file", None)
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
    time.sleep(3)
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass


def run_wave(tasks: list[Task]) -> int:
    procs: dict[Task, subprocess.Popen] = {}
    out_paths: dict[Task, Path] = {}
    for task in tasks:
        if final_metric(task.test_log):
            log(f"skip completed eval task={task.label} metric={final_metric(task.test_log)}")
            continue
        for rel in [task.config, task.weight]:
            if not (REPO / rel).is_file():
                log(f"missing required file task={task.label} path={REPO / rel}")
                return 2
        proc, out_path = spawn(task)
        procs[task] = proc
        out_paths[task] = out_path

    if not procs:
        return 0

    required = {task.gpu for task in procs}
    seen_load = False
    deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS

    while True:
        paths = list(out_paths.values()) + [task.test_log for task in procs]
        found, path, pattern = has_oom(paths)
        if found:
            log(f"OOM detected pattern={pattern!r} path={path}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 90

        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                log(f"eval failed task={task.label} rc={rc}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 1

        running = [task for task, proc in procs.items() if proc.poll() is None]
        if not running:
            for proc in procs.values():
                close_proc(proc)
            return 0

        if not seen_load:
            rows = gpu_snapshot(required)
            active = active_gpus(required)
            if required.issubset(active):
                seen_load = True
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"eval gpu-active-confirmed rows={rows}")
            elif time.monotonic() >= deadline:
                log(f"eval no real GPU load observed required={sorted(required)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            else:
                log(f"eval waiting-for-gpu-load running={len(running)} rows={rows}")
                time.sleep(10)
                continue

        log(f"eval running={len(running)} {' '.join(task.label for task in running)}")
        time.sleep(45)


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = final_metric(task.test_log)
        status = "ok" if metric is not None else "missing_final"
        rows.append(
            {
                "tag": TAG,
                "dataset": task.dataset,
                "split": task.split,
                "method": task.method,
                "gpu": task.gpu,
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "hm_audit": f"{task.hm_audit:.4f}",
                "delta_HM_vs_audit": f"{metric[3] - task.hm_audit:+.4f}" if metric else "",
                "config": task.config,
                "weight": task.weight,
                "test_log": str(task.test_log),
                "status": status,
            }
        )

    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"Route41 k1 selected eval metrics {TAG}"]
    for row in rows:
        lines.append(
            "{dataset} {split} {method}: mIoU={mIoU} Base={Base} Novel={Novel} "
            "HM={HM} audit={hm_audit} delta={delta_HM_vs_audit} status={status}".format(**row)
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
                "purpose": "eval-only fill-in of missing full mIoU/Base/Novel/HM for selected k1 ULFR actions",
                "gpu_ids": [6, 7],
                "batch_size_training": "unchanged; no training in this script",
                "tasks": [task.__dict__ for task in TASKS],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"start tag={TAG} eval-only tasks={len(TASKS)}")
    waves = [TASKS[:2], TASKS[2:]]
    for index, wave in enumerate(waves, start=1):
        log(f"start wave={index} tasks={[task.label for task in wave]}")
        rc = run_wave(wave)
        if rc != 0:
            (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
            return rc
    rc = summarize()
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
