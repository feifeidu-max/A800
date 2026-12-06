#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import time
from pathlib import Path


REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
DATASET = "scannetpp"
SHOT = 5
SPLIT = "regis1"
RUN_DATE = "20260630"
H_GRID = [100, 150, 180, 250, 400]
ORCH = "scripts/orchestrate_remaining_gw_libra_20260630.py"


def metric_done(h: int) -> bool:
    log = REPO / "exp" / DATASET / f"gwptv3_{DATASET}_k{SHOT}_{SPLIT}_H{h}_full_{RUN_DATE}_run1" / "train.log"
    if not log.is_file():
        return False
    return "Eval result: Final" in log.read_text(encoding="utf-8", errors="ignore")[-500000:]


def main() -> int:
    while True:
        done = {h: metric_done(h) for h in H_GRID}
        print(time.strftime("%F %T"), "wait k5 GW complete", done, flush=True)
        if all(done.values()):
            break
        time.sleep(600)
    print(time.strftime("%F %T"), "starting remaining orchestrator", flush=True)
    return subprocess.run(["python", ORCH], cwd=str(REPO)).returncode


if __name__ == "__main__":
    raise SystemExit(main())
