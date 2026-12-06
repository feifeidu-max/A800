#!/usr/bin/env python3
from __future__ import annotations

import glob
import os
import subprocess


TAG = "route28_ahr_p1_ridge_anchor_20260602_run1"
LOG_DIR = "/duqifei/duqifei/fewshot/logs/route28_ahr_p1_zero_bp"


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, text=True, capture_output=True, check=False).stdout


def main() -> int:
    print("--- procs ---")
    ps = run(["ps", "-eo", "pid=,ppid=,stat=,cmd="])
    count = 0
    for line in ps.splitlines():
        if TAG in line or "route28_ahr_p1_zero_bp.py" in line:
            print(line)
            count += 1
    print(f"process_count={count}")

    print("--- gpu ---")
    print(
        run(
            [
                "nvidia-smi",
                "--id=6,7",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        ).strip()
    )

    print("--- logs ---")
    for path in sorted(glob.glob(os.path.join(LOG_DIR, f"*{TAG}*"))):
        print(f"{path}\t{os.path.getsize(path)}")
        if path.endswith((".out", ".txt", ".status", ".json")):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                    lines = handle.read().splitlines()
                for line in lines[-8:]:
                    print(f"  {line}")
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
