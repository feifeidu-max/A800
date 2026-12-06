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


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR = Path(os.environ.get("ROUTE58_LOG_DIR", ROOT / "logs" / "route58_main1shot_seed_stability"))
TAG = os.environ.get("ROUTE58_TAG", "route58_main1shot_seed_stability_20260606_run1")
SEEDS = [int(x) for x in os.environ.get("ROUTE58_SEEDS", "580061,580062,580063").split(",")]
TASKS_PER_GPU = int(os.environ.get("ROUTE58_TASKS_PER_GPU", "2"))
ALLOWED_GPUS = {6, 7}

GPU_ACTIVE_TIMEOUT_SECONDS = 900
GPU_ACTIVE_MEMORY_MB = 1024
GPU_ACTIVE_UTIL_PERCENT = 5

FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)
VAL_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
)
OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "out of memory",
)


@dataclass(frozen=True)
class Task:
    dataset: str
    split: str
    method: str
    family: str
    config: str
    seed: int
    gpu: int

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.method}_{self.split}_{TAG}_seed{self.seed}_bs12"

    @property
    def save_path(self) -> str:
        return f"exp/{self.dataset}/{self.exp_name}"

    @property
    def exp_dir(self) -> Path:
        return REPO / self.save_path

    @property
    def checkpoint(self) -> Path:
        return self.exp_dir / "model" / f"{self.split}_model_last.pth"

    @property
    def train_log(self) -> Path:
        return self.exp_dir / "train.log"

    @property
    def test_log(self) -> Path:
        return self.exp_dir / "test.log"

    @property
    def label(self) -> str:
        return f"{self.dataset}_{self.split}_{self.method}_seed{self.seed}_gpu{self.gpu}"


def build_tasks() -> list[Task]:
    rows: list[Task] = []
    specs = [
        (
            "scannet200",
            "regis1",
            "baseline_original",
            "Clean GFS-VL baseline",
            "configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1.py",
            6,
        ),
        (
            "scannet200",
            "regis1",
            "libra_expand125_bgcap2",
            "LiBRA routed expansion+cap",
            "configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2.py",
            6,
        ),
        (
            "scannetpp",
            "regis1",
            "baseline_original",
            "Clean GFS-VL baseline",
            "configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k1.py",
            7,
        ),
        (
            "scannetpp",
            "regis1",
            "libra_expand1375_bgcap2",
            "LiBRA routed expansion+cap",
            "configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2.py",
            7,
        ),
    ]
    for seed in SEEDS:
        for dataset, split, method, family, config, gpu in specs:
            if gpu not in ALLOWED_GPUS:
                raise ValueError(f"forbidden gpu={gpu}")
            rows.append(Task(dataset, split, method, family, config, seed, gpu))
    return rows


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_tail(path: Path, limit: int = 600000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def metric_from_log(path: Path) -> tuple[float, float, float, float] | None:
    text = read_tail(path, 1200000)
    matches = FINAL_RE.findall(text)
    if matches:
        return tuple(float(x) for x in matches[-1])
    matches = VAL_RE.findall(text)
    if matches:
        m = matches[-1]
        return float(m[0]), float(m[1]), float(m[2]), float(m[3])
    return None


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
                f"--id={','.join(str(g) for g in sorted(gpu_ids))}",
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
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {"memory_used_mb": int(parts[1]), "utilization_gpu": int(parts[2])}
        except ValueError:
            continue
    return rows


def active_gpus(gpu_ids: set[int]) -> set[int]:
    active: set[int] = set()
    for gpu, row in gpu_snapshot(gpu_ids).items():
        if row["memory_used_mb"] > GPU_ACTIVE_MEMORY_MB or row["utilization_gpu"] >= GPU_ACTIVE_UTIL_PERCENT:
            active.add(gpu)
    return active


def train_cmd(task: Task) -> list[str]:
    return [
        PYTHON,
        "tools/train.py",
        "--config-file",
        task.config,
        "--num-gpus",
        "1",
        "--options",
        f"save_path={task.save_path}",
        f"backbone_weight={ROOT / 'exp' / task.dataset / 'ptv3_bk' / 'model' / 'model_best.pth'}",
        f"regis_train_list=[{task.split}]",
        "batch_size=12",
        "test_pred_on_cpu=True",
        "batch_size_val=1",
        "batch_size_test=1",
        "epoch=20",
        "eval_epoch=20",
        f"seed={task.seed}",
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
        f"save_path={task.save_path}",
        f"weight={task.checkpoint}",
        "test_pred_on_cpu=True",
        "batch_size_test=1",
    ]


def spawn(cmd: list[str], task: Task, stage: str) -> tuple[subprocess.Popen, Path]:
    out_path = LOG_DIR / f"{task.label}.{stage}.out"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": str(task.gpu)})
    log(f"{stage} launch task={task.label} cmd={' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    proc._route58_out_file = handle  # type: ignore[attr-defined]
    return proc, out_path


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route58_out_file", None)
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


def run_wave(tasks: list[Task], stage: str) -> int:
    procs: dict[Task, subprocess.Popen] = {}
    out_paths: dict[Task, Path] = {}
    for task in tasks:
        if stage == "train" and task.checkpoint.is_file() and metric_from_log(task.train_log):
            log(f"train skip completed task={task.label}")
            continue
        if stage == "eval" and metric_from_log(task.test_log):
            log(f"eval skip completed task={task.label}")
            continue
        if stage == "eval" and not task.checkpoint.is_file():
            log(f"eval missing checkpoint task={task.label} checkpoint={task.checkpoint}")
            return 2
        cmd = train_cmd(task) if stage == "train" else eval_cmd(task)
        proc, out_path = spawn(cmd, task, stage)
        procs[task] = proc
        out_paths[task] = out_path

    if not procs:
        return 0

    required = {task.gpu for task in procs}
    seen_load = False
    deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS

    while True:
        scan_paths = list(out_paths.values()) + [t.train_log for t in procs] + [t.test_log for t in procs]
        found, path, pattern = has_oom(scan_paths)
        if found:
            log(f"OOM detected stage={stage} pattern={pattern!r} path={path}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 90

        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                log(f"{stage} failed task={task.label} rc={rc}")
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
        if not seen_load:
            active = active_gpus(required)
            if required.issubset(active):
                seen_load = True
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"{stage} gpu-active-confirmed rows={rows}")
            elif time.monotonic() >= deadline:
                log(f"{stage} no real GPU load observed required={sorted(required)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            else:
                log(f"{stage} waiting-for-gpu-load running={len(running)} rows={rows}")
                time.sleep(15)
                continue

        log(f"{stage} running={len(running)} labels={' '.join(t.label for t in running)} rows={rows}")
        time.sleep(60)


def run_all(tasks: list[Task]) -> int:
    # The concurrency limit is a scheduler setting, not a training hyperparameter.
    # Use TASKS_PER_GPU=1 when the default dataloader worker count would exceed
    # shared-memory limits under two same-GPU jobs.
    for seed in SEEDS:
        seed_tasks = [t for t in tasks if t.seed == seed]
        for stage in ("train", "eval"):
            remaining = list(seed_tasks)
            wave_idx = 0
            while remaining:
                slots = {gpu: 0 for gpu in ALLOWED_GPUS}
                wave: list[Task] = []
                next_remaining: list[Task] = []
                for task in remaining:
                    if slots[task.gpu] < TASKS_PER_GPU:
                        wave.append(task)
                        slots[task.gpu] += 1
                    else:
                        next_remaining.append(task)
                wave_idx += 1
                log(
                    f"{stage} seed={seed} wave={wave_idx} "
                    f"tasks_per_gpu={TASKS_PER_GPU} labels={' '.join(t.label for t in wave)}"
                )
                rc = run_wave(wave, stage)
                if rc:
                    return rc
                remaining = next_remaining
    return 0


def summarize(tasks: list[Task]) -> int:
    rows: list[dict[str, str]] = []
    for task in tasks:
        metric = metric_from_log(task.test_log)
        status = "ok" if metric else "missing_final"
        rows.append(
            {
                "tag": TAG,
                "dataset": task.dataset,
                "split": task.split,
                "seed": str(task.seed),
                "method": task.method,
                "family": task.family,
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "config": task.config,
                "batch_size": "12",
                "epoch": "20",
                "eval_epoch": "20",
                "gpu": str(task.gpu),
                "test_log": str(task.test_log),
                "status": status,
            }
        )
    result_path = LOG_DIR / f"results_{TAG}.csv"
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    paired: list[dict[str, str]] = []
    for dataset in sorted({t.dataset for t in tasks}):
        for seed in SEEDS:
            ds_rows = [r for r in rows if r["dataset"] == dataset and r["seed"] == str(seed)]
            base = next((r for r in ds_rows if r["method"] == "baseline_original"), None)
            libra = next((r for r in ds_rows if r["method"] != "baseline_original"), None)
            if base and libra and base["HM"] and libra["HM"]:
                delta = float(libra["HM"]) - float(base["HM"])
                paired.append(
                    {
                        "dataset": dataset,
                        "split": "regis1",
                        "seed": str(seed),
                        "baseline_HM": base["HM"],
                        "libra_HM": libra["HM"],
                        "delta_HM": f"{delta:+.4f}",
                    }
                )
    paired_path = LOG_DIR / f"paired_{TAG}.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0].keys()) if paired else ["dataset", "split", "seed", "baseline_HM", "libra_HM", "delta_HM"])
        writer.writeheader()
        writer.writerows(paired)

    summary_rows: list[dict[str, str]] = []
    for dataset in sorted({r["dataset"] for r in paired}):
        vals = [float(r["delta_HM"].replace("+", "")) for r in paired if r["dataset"] == dataset]
        base_vals = [float(r["baseline_HM"]) for r in paired if r["dataset"] == dataset]
        libra_vals = [float(r["libra_HM"]) for r in paired if r["dataset"] == dataset]
        if not vals:
            continue
        def mean(xs: list[float]) -> float:
            return sum(xs) / len(xs)
        def sample_std(xs: list[float]) -> float:
            if len(xs) < 2:
                return 0.0
            m = mean(xs)
            return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
        summary_rows.append(
            {
                "dataset": dataset,
                "split": "regis1",
                "seeds": str(len(vals)),
                "baseline_HM_mean": f"{mean(base_vals):.4f}",
                "baseline_HM_std": f"{sample_std(base_vals):.4f}",
                "libra_HM_mean": f"{mean(libra_vals):.4f}",
                "libra_HM_std": f"{sample_std(libra_vals):.4f}",
                "paired_delta_HM_mean": f"{mean(vals):+.4f}",
                "paired_delta_HM_std": f"{sample_std(vals):.4f}",
                "positive_seeds": str(sum(1 for v in vals if v > 0)),
            }
        )
    summary_path = LOG_DIR / f"summary_table_{TAG}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()) if summary_rows else ["dataset", "split", "seeds", "baseline_HM_mean", "baseline_HM_std", "libra_HM_mean", "libra_HM_std", "paired_delta_HM_mean", "paired_delta_HM_std", "positive_seeds"])
        writer.writeheader()
        writer.writerows(summary_rows)

    with (LOG_DIR / f"summary_{TAG}.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"{TAG}\n")
        handle.write("Main 1-shot full-training seed stability audit; representative routed regis1 split.\n")
        handle.write(
            f"GPU policy: only GPU6/7, up to {TASKS_PER_GPU} concurrent task(s) per GPU. "
            "Batch size and per-epoch training parameters unchanged; only top-level seed varies.\n"
        )
        handle.write(f"results={result_path}\npaired={paired_path}\nsummary_table={summary_path}\n")
        for row in summary_rows:
            handle.write(
                f"{row['dataset']} {row['split']} n={row['seeds']} "
                f"baseline={row['baseline_HM_mean']}+-{row['baseline_HM_std']} "
                f"libra={row['libra_HM_mean']}+-{row['libra_HM_std']} "
                f"delta={row['paired_delta_HM_mean']}+-{row['paired_delta_HM_std']} "
                f"positive={row['positive_seeds']}/{row['seeds']}\n"
            )

    missing = [r for r in rows if r["status"] != "ok"]
    return 1 if missing else 0


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"supervisor_{TAG}.out").write_text("", encoding="utf-8")
    done = LOG_DIR / f"done_{TAG}.status"
    if done.exists():
        done.unlink()
    tasks = build_tasks()
    log(f"start tag={TAG} seeds={SEEDS} tasks={len(tasks)} allowed_gpus={sorted(ALLOWED_GPUS)} tasks_per_gpu={TASKS_PER_GPU}")
    rc = run_all(tasks)
    if rc == 0:
        rc = summarize(tasks)
    done.write_text(f"{rc}\n", encoding="utf-8")
    log(f"finish tag={TAG} rc={rc} done={done}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
