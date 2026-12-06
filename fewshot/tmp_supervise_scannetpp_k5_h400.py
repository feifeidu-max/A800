#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
DATASET = "scannetpp"
SHOT = 5
SPLIT = "regis1"
RUN_DATE = "20260630"
FIRST_WAVE = [100, 150, 180, 250]
TARGET_H = 400


def sh(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def alive_pid_file(h: int) -> bool:
    pid_path = Path(
        f"/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/logs/"
        f"gwptv3_{DATASET}_k{SHOT}_{SPLIT}_H{h}_full_{RUN_DATE}_run1.pid"
    )
    if not pid_path.is_file():
        return False
    pid = pid_path.read_text(encoding="utf-8", errors="ignore").strip()
    return bool(pid and sh(["ps", "-p", pid, "-o", "pid="]).stdout.strip())


def metric_done(h: int) -> bool:
    log = REPO / "exp" / DATASET / f"gwptv3_{DATASET}_k{SHOT}_{SPLIT}_H{h}_full_{RUN_DATE}_run1" / "train.log"
    if not log.is_file():
        return False
    text = log.read_text(encoding="utf-8", errors="ignore")[-200000:]
    return "Eval result: Final" in text


def main() -> int:
    while True:
        if metric_done(TARGET_H):
            print("H400 already completed")
            return 0
        if alive_pid_file(TARGET_H):
            print("H400 already running")
            return 0
        if all((not alive_pid_file(h)) and metric_done(h) for h in FIRST_WAVE):
            break
        print(time.strftime("%F %T"), "waiting for first wave before H400")
        time.sleep(300)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
    cmd = [
        "python",
        "scripts/launch_gwptv3_formal_setting.py",
        "--dataset",
        DATASET,
        "--shot",
        str(SHOT),
        "--split",
        SPLIT,
        "--run-date",
        RUN_DATE,
    ]
    print(time.strftime("%F %T"), "launching resume script for H400")
    return subprocess.run(cmd, cwd=str(REPO), env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
