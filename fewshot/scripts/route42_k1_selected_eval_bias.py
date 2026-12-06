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
LOG_DIR = Path(os.environ.get("ROUTE42_LOG_DIR", "/duqifei/duqifei/fewshot/logs/route42_k1_selected_eval_bias"))
BIAS = float(os.environ.get("ROUTE42_BIAS", "0.05"))
TAG = os.environ.get("ROUTE42_TAG", f"route42_k1_selected_bias_p{str(BIAS).replace('.', 'p')}_20260602_run1")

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

PAPER = {
    "scannet200": {"mIoU": 0.3745, "Base": 0.6848, "Novel": 0.2918, "HM": 0.4092},
    "scannetpp": {"mIoU": 0.3621, "Base": 0.6139, "Novel": 0.1942, "HM": 0.2947},
}


@dataclass(frozen=True)
class Task:
    dataset: str
    split: str
    method: str
    config: str
    weight: str
    current_mIoU: float
    current_Base: float
    current_Novel: float
    current_HM: float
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
        "scannet200",
        "regis1",
        "expand125_bgcap2",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis1_route22_p2b_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis1_route22_p2b_nbmix_k1_regis1_gpu67_20260531_run1_bs12/model/regis1_model_last.pth",
        0.3794,
        0.7040,
        0.2928,
        0.4136,
        6,
    ),
    Task(
        "scannetpp",
        "regis1",
        "expand1375_bgcap2",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/model/regis1_model_last.pth",
        0.3836,
        0.6476,
        0.2076,
        0.3144,
        7,
    ),
    Task(
        "scannet200",
        "regis2",
        "fgtight",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis2_model_last.pth",
        0.3781,
        0.6953,
        0.2935,
        0.4128,
        6,
    ),
    Task(
        "scannetpp",
        "regis2",
        "fgtight",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis2_model_last.pth",
        0.3558,
        0.6327,
        0.1712,
        0.2695,
        7,
    ),
    Task(
        "scannet200",
        "regis3",
        "BaseCW_0p50",
        "exp/scannet200/scannet200_k1_rccs_guard_regis3_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12/config.py",
        "exp/scannet200/scannet200_k1_rccs_guard_regis3_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12/model/regis3_model_last.pth",
        0.3691,
        0.6754,
        0.2874,
        0.4032,
        6,
    ),
    Task(
        "scannetpp",
        "regis3",
        "expand125_bgcap1",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth",
        0.4039,
        0.6412,
        0.2457,
        0.3553,
        7,
    ),
    Task(
        "scannet200",
        "regis4",
        "expand125_bgcap1",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth",
        0.3586,
        0.7007,
        0.2674,
        0.3871,
        6,
    ),
    Task(
        "scannetpp",
        "regis4",
        "expand125_bgcap1",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth",
        0.3481,
        0.6066,
        0.1757,
        0.2725,
        7,
    ),
    Task(
        "scannet200",
        "regis5",
        "expand125_bgcap1",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth",
        0.3706,
        0.6967,
        0.2837,
        0.4032,
        6,
    ),
    Task(
        "scannetpp",
        "regis5",
        "fgtight",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis5_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis5_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis5_model_last.pth",
        0.3660,
        0.6347,
        0.1868,
        0.2887,
        7,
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
        f"eval_novel_logit_bias={BIAS}",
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
    proc._route42_out_file = handle  # type: ignore[attr-defined]
    return proc, out_path


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route42_out_file", None)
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = final_metric(task.test_log)
        status = "ok" if metric is not None else "missing_final"
        rows.append(
            {
                "tag": TAG,
                "bias": BIAS,
                "dataset": task.dataset,
                "split": task.split,
                "method": task.method,
                "gpu": task.gpu,
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "current_mIoU": f"{task.current_mIoU:.4f}",
                "current_Base": f"{task.current_Base:.4f}",
                "current_Novel": f"{task.current_Novel:.4f}",
                "current_HM": f"{task.current_HM:.4f}",
                "delta_mIoU_vs_current": f"{metric[0] - task.current_mIoU:+.4f}" if metric else "",
                "delta_Base_vs_current": f"{metric[1] - task.current_Base:+.4f}" if metric else "",
                "delta_Novel_vs_current": f"{metric[2] - task.current_Novel:+.4f}" if metric else "",
                "delta_HM_vs_current": f"{metric[3] - task.current_HM:+.4f}" if metric else "",
                "test_log": str(task.test_log),
                "status": status,
            }
        )

    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for dataset in sorted({task.dataset for task in TASKS}):
        ds = [row for row in rows if row["dataset"] == dataset and row["status"] == "ok"]
        metrics = {
            metric: mean([float(row[metric]) for row in ds])
            for metric in ["mIoU", "Base", "Novel", "HM"]
        }
        current = {
            metric: mean([float(row[f"current_{metric}"]) for row in ds])
            for metric in ["mIoU", "Base", "Novel", "HM"]
        }
        out = {"tag": TAG, "bias": BIAS, "dataset": dataset, "n": len(ds)}
        for metric in ["mIoU", "Base", "Novel", "HM"]:
            out[metric] = metrics[metric]
            out[f"current_{metric}"] = current[metric]
            out[f"delta_{metric}_vs_current"] = metrics[metric] - current[metric]
            out[f"delta_{metric}_vs_paper"] = metrics[metric] - PAPER[dataset][metric]
        out["all_four_positive_vs_paper"] = all(out[f"delta_{metric}_vs_paper"] > 0 for metric in ["mIoU", "Base", "Novel", "HM"])
        summary_rows.append(out)

    summary_csv = LOG_DIR / f"summary_table_{TAG}.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = list(summary_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    lines = [f"Route42 k1 selected eval-only novel bias {TAG} bias={BIAS:+.3f}"]
    for row in summary_rows:
        lines.append(
            "{dataset}: mIoU={mIoU:.4f} Base={Base:.4f} Novel={Novel:.4f} HM={HM:.4f} "
            "delta_paper=({delta_mIoU_vs_paper:+.4f},{delta_Base_vs_paper:+.4f},"
            "{delta_Novel_vs_paper:+.4f},{delta_HM_vs_paper:+.4f}) "
            "all_pos={all_four_positive_vs_paper}".format(**row)
        )
    lines.append("Per split:")
    for row in rows:
        lines.append(
            "{dataset} {split} {method}: mIoU={mIoU} Base={Base} Novel={Novel} HM={HM} "
            "dHM={delta_HM_vs_current} status={status}".format(**row)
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
                "bias": BIAS,
                "purpose": (
                    "eval-only novel-floor calibration over current k1 LFER selected actions; "
                    "no training and no batch-size change"
                ),
                "gpu_ids": [6, 7],
                "tasks": [task.__dict__ for task in TASKS],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"start tag={TAG} bias={BIAS:+.3f} eval-only tasks={len(TASKS)}")
    waves = [TASKS[i : i + 2] for i in range(0, len(TASKS), 2)]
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
