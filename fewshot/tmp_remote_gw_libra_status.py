#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
OUT = ROOT / "results" / "gw_ptv3_libra_compare_20260627"
LOG_DIR = OUT / "logs"
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)
TRAIN_RE = re.compile(r"Train: \[(\d+)/(\d+)\]\[(\d+)/(\d+)\].*?loss: ([0-9.]+)")
ERR_PATTERNS = ["cuda out of memory", "outofmemoryerror", "traceback", "runtimeerror"]


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def tail(path: Path, limit: int = 500000) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    return data[-limit:]


def pid_alive(pid: str) -> bool:
    pid = str(pid).strip()
    if not pid:
        return False
    return bool(run(["ps", "-p", pid, "-o", "pid="]).stdout.strip())


def pid_from_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def gpu_rows() -> list[dict[str, int]]:
    proc = run(
        [
            "nvidia-smi",
            "--id=4,5,6,7",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    rows = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                rows.append(
                    {
                        "gpu": int(parts[0]),
                        "mem_mb": int(parts[1]),
                        "total_mb": int(parts[2]),
                        "util": int(parts[3]),
                    }
                )
            except ValueError:
                pass
    return rows


def gw_status(dataset: str, shot: int, run_date: str) -> list[dict[str, object]]:
    rows = []
    for h in [100, 150, 180, 250, 400]:
        tag = f"gwptv3_{dataset}_k{shot}_regis1_H{h}_full_{run_date}_run1"
        exp_log = REPO / "exp" / dataset / tag / "train.log"
        out_log = LOG_DIR / f"{tag}.train.out"
        pid = pid_from_file(LOG_DIR / f"{tag}.pid")
        text = tail(exp_log) + "\n" + tail(out_log, 100000)
        finals = FINAL_RE.findall(text)
        trains = TRAIN_RE.findall(text)
        errors = [p for p in ERR_PATTERNS if p in text.lower()]
        rows.append(
            {
                "tag": tag,
                "H": h,
                "pid": pid,
                "alive": pid_alive(pid),
                "log_exists": exp_log.is_file(),
                "last_train": trains[-1] if trains else None,
                "final": finals[-1] if finals else None,
                "errors": errors,
                "mtime": time.strftime("%F %T", time.localtime(exp_log.stat().st_mtime))
                if exp_log.is_file()
                else "",
            }
        )
    return rows


def process_status(names: list[str]) -> list[dict[str, str]]:
    proc = run(["ps", "-eo", "pid=,stat=,etime=,cmd="])
    out = []
    for line in proc.stdout.splitlines():
        if any(name in line for name in names):
            parts = line.strip().split(None, 3)
            if len(parts) == 4:
                out.append({"pid": parts[0], "stat": parts[1], "etime": parts[2], "cmd": parts[3]})
    return out


def main() -> int:
    payload = {
        "checked_at": time.strftime("%F %T"),
        "gpu": gpu_rows(),
        "gw_scannetpp_k5": gw_status("scannetpp", 5, "20260630"),
        "gw_scannetpp_k1": gw_status("scannetpp", 1, "20260630"),
        "supervisors": process_status(
            [
                "supervise_scannetpp_k5_h400_20260630.py",
                "after_k5_start_remaining_20260630.py",
                "orchestrate_remaining_gw_libra_20260630.py",
                "libra3d_gwptv3_formal_regis1_protocol.py",
            ]
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
