#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
TAG = os.environ.get("ROUTE47_TAG", "route47_k1_lowtail_bias_probe_20260603_run1")
LOG_DIR = Path(os.environ.get("ROUTE47_LOG_DIR", "/duqifei/duqifei/fewshot/logs/route47_k1_lowtail_bias_probe"))
BIASES = [
    float(part.strip())
    for part in os.environ.get("ROUTE47_BIASES", "0.10,0.15").split(",")
    if part.strip()
]

GPU_ACTIVE_TIMEOUT_SECONDS = 420
GPU_ACTIVE_MEMORY_MB = 8000
GPU_ACTIVE_UTIL_PERCENT = 20

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "out of memory",
)

PAPER = {
    "scannet200": {"mIoU": 0.3745, "Base": 0.6848, "Novel": 0.2918, "HM": 0.4092},
    "scannetpp": {"mIoU": 0.3621, "Base": 0.6139, "Novel": 0.1942, "HM": 0.2947},
}


@dataclass(frozen=True)
class BaseTask:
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


@dataclass(frozen=True)
class EvalTask:
    base: BaseTask
    bias: float

    @property
    def dataset(self) -> str:
        return self.base.dataset

    @property
    def split(self) -> str:
        return self.base.split

    @property
    def method(self) -> str:
        return self.base.method

    @property
    def gpu(self) -> int:
        return self.base.gpu

    @property
    def bias_name(self) -> str:
        sign = "p" if self.bias >= 0 else "m"
        return sign + f"{abs(self.bias):.3f}".replace(".", "p")

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.method}_{self.split}_{TAG}_{self.bias_name}_bs12_evalonly"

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
        return f"{self.dataset}_{self.split}_{self.method}_{self.bias_name}_gpu{self.gpu}"


BASE_TASKS = [
    # ScanNet200 low-tail: candidate pool oracle is still below paper mainly
    # because regis4/regis5 novel IoU is low while base stays high.
    BaseTask(
        dataset="scannet200",
        split="regis4",
        method="fgtight",
        config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_"
            "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py"
        ),
        weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_"
            "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis4_model_last.pth"
        ),
        current_mIoU=0.3590,
        current_Base=0.7021,
        current_Novel=0.2675,
        current_HM=0.3874,
        gpu=6,
    ),
    BaseTask(
        dataset="scannet200",
        split="regis4",
        method="expand125_bgcap1",
        config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth"
        ),
        current_mIoU=0.3586,
        current_Base=0.7007,
        current_Novel=0.2674,
        current_HM=0.3871,
        gpu=6,
    ),
    BaseTask(
        dataset="scannet200",
        split="regis5",
        method="expand125_bgcap1",
        config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth"
        ),
        current_mIoU=0.3706,
        current_Base=0.6967,
        current_Novel=0.2837,
        current_HM=0.4032,
        gpu=6,
    ),
    # ScanNet++ sentinels: preserve the bright 1-shot gain while testing whether
    # stronger novel calibration would damage cross-dataset behavior.
    BaseTask(
        dataset="scannetpp",
        split="regis1",
        method="expand1375_bgcap2",
        config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
            "route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py"
        ),
        weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
            "route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/model/regis1_model_last.pth"
        ),
        current_mIoU=0.3836,
        current_Base=0.6476,
        current_Novel=0.2076,
        current_HM=0.3144,
        gpu=7,
    ),
    BaseTask(
        dataset="scannetpp",
        split="regis3",
        method="expand125_bgcap1",
        config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_"
            "route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth"
        ),
        current_mIoU=0.4039,
        current_Base=0.6412,
        current_Novel=0.2457,
        current_HM=0.3553,
        gpu=7,
    ),
    BaseTask(
        dataset="scannetpp",
        split="regis4",
        method="expand125_bgcap1",
        config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_"
            "route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth"
        ),
        current_mIoU=0.3481,
        current_Base=0.6066,
        current_Novel=0.1757,
        current_HM=0.2725,
        gpu=7,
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
        text = read_tail(path, 500000).lower()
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


def eval_cmd(task: EvalTask) -> list[str]:
    return [
        PYTHON,
        "tools/test.py",
        "--config-file",
        task.base.config,
        "--num-gpus",
        "1",
        "--options",
        f"save_path={task.save_path}",
        f"weight={REPO / task.base.weight}",
        f"eval_novel_logit_bias={task.bias}",
        "batch_size_val=1",
        "batch_size_test=1",
    ]


def spawn(task: EvalTask) -> tuple[subprocess.Popen, Path]:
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
    proc._route47_out_file = handle  # type: ignore[attr-defined]
    return proc, out_path


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route47_out_file", None)
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass


def kill_all(procs: dict[EvalTask, subprocess.Popen]) -> None:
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


def run_wave(tasks: list[EvalTask]) -> int:
    procs: dict[EvalTask, subprocess.Popen] = {}
    out_paths: dict[EvalTask, Path] = {}
    for task in tasks:
        if final_metric(task.test_log):
            log(f"skip completed eval task={task.label} metric={final_metric(task.test_log)}")
            continue
        for rel in [task.base.config, task.base.weight]:
            if not (REPO / rel).is_file():
                log(f"missing required file task={task.label} path={REPO / rel}")
                return 2
        proc, out_path = spawn(task)
        procs[task] = proc
        out_paths[task] = out_path

    if not procs:
        return 0

    required = {task.gpu for task in procs}
    confirmations = 0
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

        rows = gpu_snapshot(required)
        active = active_gpus(required)
        if required.issubset(active):
            confirmations += 1
            if confirmations == 2:
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"eval gpu-active-confirmed confirmations=2 rows={rows}")
        elif confirmations < 2:
            confirmations = 0
            if time.monotonic() >= deadline:
                log(f"eval no real GPU load observed required={sorted(required)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            log(f"eval waiting-for-gpu-load running={len(running)} rows={rows}")
            time.sleep(15)
            continue

        log(f"eval running={len(running)} {' '.join(task.label for task in running)} rows={rows}")
        time.sleep(45)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def all_tasks() -> list[EvalTask]:
    return [EvalTask(base=base, bias=bias) for bias in BIASES for base in BASE_TASKS]


def schedule(tasks: list[EvalTask]) -> list[list[EvalTask]]:
    waves: list[list[EvalTask]] = []
    queue = list(tasks)
    while queue:
        used: set[int] = set()
        wave: list[EvalTask] = []
        remaining: list[EvalTask] = []
        for task in queue:
            if task.gpu not in used:
                wave.append(task)
                used.add(task.gpu)
            else:
                remaining.append(task)
        waves.append(wave)
        queue = remaining
    return waves


def summarize(tasks: list[EvalTask]) -> int:
    rows = []
    for task in tasks:
        metric = final_metric(task.test_log)
        status = "ok" if metric is not None else "missing_final"
        row = {
            "tag": TAG,
            "bias": f"{task.bias:.3f}",
            "dataset": task.dataset,
            "split": task.split,
            "method": task.method,
            "gpu": task.gpu,
            "mIoU": f"{metric[0]:.4f}" if metric else "",
            "Base": f"{metric[1]:.4f}" if metric else "",
            "Novel": f"{metric[2]:.4f}" if metric else "",
            "HM": f"{metric[3]:.4f}" if metric else "",
            "current_mIoU": f"{task.base.current_mIoU:.4f}",
            "current_Base": f"{task.base.current_Base:.4f}",
            "current_Novel": f"{task.base.current_Novel:.4f}",
            "current_HM": f"{task.base.current_HM:.4f}",
            "delta_mIoU_vs_current": f"{metric[0] - task.base.current_mIoU:+.4f}" if metric else "",
            "delta_Base_vs_current": f"{metric[1] - task.base.current_Base:+.4f}" if metric else "",
            "delta_Novel_vs_current": f"{metric[2] - task.base.current_Novel:+.4f}" if metric else "",
            "delta_HM_vs_current": f"{metric[3] - task.base.current_HM:+.4f}" if metric else "",
            "delta_HM_vs_paper": f"{metric[3] - PAPER[task.dataset]['HM']:+.4f}" if metric else "",
            "test_log": str(task.test_log),
            "status": status,
        }
        rows.append(row)

    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_rows = []
    for key in sorted({(row["dataset"], row["split"]) for row in rows}):
        candidates = [
            row for row in rows
            if (row["dataset"], row["split"]) == key and row["status"] == "ok"
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: float(row["HM"]))
        best_rows.append(best)

    best_csv = LOG_DIR / f"best_by_split_{TAG}.csv"
    with best_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(best_rows)

    lines = [f"Route47 k1 low-tail eval-only bias probe {TAG} biases={','.join(f'{b:+.3f}' for b in BIASES)}"]
    for row in rows:
        lines.append(
            "{dataset} {split} {method} bias={bias}: HM={HM} "
            "dHM_current={delta_HM_vs_current} dHM_paper={delta_HM_vs_paper} "
            "Base={Base} Novel={Novel} status={status}".format(**row)
        )
    lines.append("Best per split among probed biases/candidates:")
    for row in best_rows:
        lines.append(
            "{dataset} {split}: {method} bias={bias} HM={HM} "
            "dHM_current={delta_HM_vs_current} dHM_paper={delta_HM_vs_paper}".format(**row)
        )

    summary_path = LOG_DIR / f"summary_{TAG}.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"summary written {summary_path}")

    missing = [row for row in rows if row["status"] != "ok"]
    return 3 if missing else 0


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tasks = all_tasks()
    log(f"start tag={TAG} biases={BIASES} eval_tasks={len(tasks)}")
    for idx, wave in enumerate(schedule(tasks), start=1):
        log(f"wave {idx} tasks={','.join(task.label for task in wave)}")
        rc = run_wave(wave)
        if rc != 0:
            log(f"wave {idx} failed rc={rc}")
            (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
            return rc

    rc = summarize(tasks)
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    log(f"finish rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
