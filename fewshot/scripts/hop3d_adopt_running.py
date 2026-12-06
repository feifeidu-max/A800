#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "HOP3D"
OUT = ROOT / "results" / "hop3d_libra_compare_20260626"
LOGS = OUT / "logs"

RUN_ID = "hop3d_formal_scannet200_k5_regis1_w_orth_0p1_bs8fallback_gpu4567_orig_20260626"
CANDIDATE = "w_orth_0p1_bs8fallback_gpu4567_orig"
CONFIG_NAME = "codex_formal_phase2_scannet200_k5_regis1_worth0p1_bs8feasible"
EXP_NAME = "codex_formal_phase2_scannet200_k5_regis1_w_orth_0p1_bs8fallback_gpu4567_orig_20260626"
GPU = "4,5,6,7"
NUM_GPUS = 4
DATASET = "scannet200"
SHOT = 5
SPLIT = "regis1"
W_ORTH = "0.1"

LOG_PATH = LOGS / f"{RUN_ID}.train.out"
PID_PATH = LOGS / f"{RUN_ID}.pid"
START_PATH = LOGS / f"{RUN_ID}.start"
END_PATH = LOGS / f"{RUN_ID}.end"
EXIT_PATH = LOGS / f"{RUN_ID}.exit"
WATCHDOG_LOG = LOGS / f"{RUN_ID}.adopt_watchdog.log"

OOM_PAT = re.compile(
    r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemory|out of memory|CUBLAS_STATUS_ALLOC_FAILED",
    re.I,
)
ERROR_PAT = re.compile(r"Traceback \(most recent call last\)|RuntimeError:|Killed", re.I)
ITER_PAT = re.compile(r"Train:\s*\[(\d+)/(\d+)\]\[(\d+)/(\d+)\]")
FINAL_PATTERNS = [
    re.compile(
        r"Eval result: Final mIoU/Base_IoU/Novel_IoU/HM_IoU\s+([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
    ),
    re.compile(
        r"Val result: mIoU/Base_IoU/Novel_IoU/HM_IoU\s+([0-9.]+)/([0-9.]+)/([0-9.]+)"
    ),
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    WATCHDOG_LOG.parent.mkdir(parents=True, exist_ok=True)
    with WATCHDOG_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{utc()} {msg}\n")


def read_text(path: Path, limit: int | None = None) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    return data[-limit:] if limit and len(data) > limit else data


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_pid() -> int:
    try:
        return int(PID_PATH.read_text(encoding="utf-8").strip())
    except Exception:
        return 0


def latest_iter(text: str) -> tuple[int, int, int, int] | None:
    matches = list(ITER_PAT.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    return tuple(int(m.group(i)) for i in range(1, 5))


def parse_metrics(text: str) -> tuple[float, float, float, float] | None:
    for pat in FINAL_PATTERNS:
        matches = list(pat.finditer(text))
        if matches:
            vals = tuple(float(x) for x in matches[-1].groups())
            if len(vals) == 3:
                miou, base, novel = vals
                hm = 2 * base * novel / (base + novel) if base + novel else 0.0
                return miou, base, novel, hm
            return vals
    return None


def append_csv(path: Path, header: list[str], row: list[object]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)


def gpu_state() -> str:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            GPU,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.stdout.strip()


def start_time() -> float:
    try:
        return datetime.fromisoformat(START_PATH.read_text(encoding="utf-8").strip()).timestamp()
    except Exception:
        return time.time()


def command_str() -> str:
    return (
        f"ADOPTED_ORPHANED_RUN CUDA_VISIBLE_DEVICES={GPU} "
        f"sh scripts/train.sh -p /duqifei/duqifei/.conda/envs/pointcept/bin/python "
        f"-d {DATASET} -c {CONFIG_NAME} -n {EXP_NAME} -g {NUM_GPUS}"
    )


def finalize(status: str, exit_value: str, metrics: tuple[float, float, float, float] | None) -> int:
    end_iso = utc()
    END_PATH.write_text(end_iso, encoding="utf-8")
    EXIT_PATH.write_text(exit_value, encoding="utf-8")
    started = start_time()
    elapsed = max(0.0, time.time() - started)
    gpu_hours = elapsed * NUM_GPUS / 3600.0
    ckpt = REPO / "exp" / DATASET / EXP_NAME / "model" / f"{SPLIT}_model_last.pth"
    if not ckpt.exists():
        ckpt = REPO / "exp" / DATASET / EXP_NAME / "model" / "model_last.pth"
    start_iso = START_PATH.read_text(encoding="utf-8").strip() if START_PATH.exists() else ""
    pid = get_pid()

    append_csv(
        OUT / "run_manifest_formal.csv",
        [
            "run_id",
            "method",
            "dataset",
            "shot",
            "split",
            "candidate",
            "phase",
            "command",
            "pid",
            "gpu",
            "start_time_utc",
            "end_time_utc",
            "elapsed_seconds",
            "exit_code",
            "status",
            "checkpoint",
            "log",
            "reused_or_new",
            "deployable_or_analysis",
            "notes",
        ],
        [
            RUN_ID,
            "HOP3D",
            DATASET,
            SHOT,
            SPLIT,
            CANDIDATE,
            "phase2_train_eval",
            command_str(),
            pid,
            GPU,
            start_iso,
            end_iso,
            f"{elapsed:.3f}",
            exit_value,
            status,
            str(ckpt),
            str(LOG_PATH),
            "new",
            "analysis",
            f"adopted orphaned runner; w_orth={W_ORTH}; bs8 fallback on GPU {GPU}",
        ],
    )
    append_csv(
        OUT / "gpu_hours_formal.csv",
        [
            "run_id",
            "method",
            "dataset",
            "shot",
            "split",
            "candidate",
            "phase",
            "gpu_count",
            "elapsed_seconds",
            "gpu_hours",
            "source",
        ],
        [
            RUN_ID,
            "HOP3D",
            DATASET,
            SHOT,
            SPLIT,
            CANDIDATE,
            "phase2_train_eval",
            NUM_GPUS,
            f"{elapsed:.3f}",
            f"{gpu_hours:.6f}",
            str(LOG_PATH),
        ],
    )
    if metrics:
        miou, base, novel, hm = metrics
        append_csv(
            OUT / "metrics_per_candidate_formal.csv",
            [
                "run_id",
                "method",
                "dataset",
                "shot",
                "split",
                "candidate",
                "mIoU",
                "base_mIoU",
                "novel_mIoU",
                "HM",
                "metric_source",
                "deployable_or_analysis",
            ],
            [
                RUN_ID,
                "HOP3D",
                DATASET,
                SHOT,
                SPLIT,
                CANDIDATE,
                miou,
                base,
                novel,
                hm,
                str(LOG_PATH),
                "analysis",
            ],
        )
    log(f"finalized status={status} exit={exit_value} metrics={metrics}")
    return 0 if exit_value == "0" else 1


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    log("watchdog_started")
    while True:
        pid = get_pid()
        text = read_text(LOG_PATH, 500000)
        metrics = parse_metrics(text)
        it = latest_iter(text)
        if OOM_PAT.search(text):
            return finalize("failed_oom", "oom", metrics)
        if pid and pid_alive(pid):
            log(f"running pid={pid} iter={it} gpu={gpu_state()}")
            time.sleep(300)
            continue
        if metrics:
            return finalize("success", "0", metrics)
        if ERROR_PAT.search(text):
            return finalize("failed_error", "error_no_final_metrics", None)
        log(f"process_absent_waiting_for_log_flush pid={pid} iter={it}")
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
