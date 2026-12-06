#!/usr/bin/env python3
from __future__ import annotations

import csv
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


OUT = Path("/duqifei/duqifei/fewshot/results/hop3d_libra_compare_20260626")
LOGS = OUT / "logs"
RUNNER = OUT / "hop3d_run_one.py"
CURRENT = "w_orth_0p1_bs8fallback_gpu4567_orig"
CANDIDATES = [
    ("w_orth_0_bs8fallback_gpu4567_orig", "codex_formal_phase2_scannet200_k5_regis1_worth0_bs8feasible", "0"),
    ("w_orth_0p5_bs8fallback_gpu4567_orig", "codex_formal_phase2_scannet200_k5_regis1_worth0p5_bs8feasible", "0.5"),
    ("w_orth_2_bs8fallback_gpu4567_orig", "codex_formal_phase2_scannet200_k5_regis1_worth2_bs8feasible", "2"),
    ("w_orth_10_bs8fallback_gpu4567_orig", "codex_formal_phase2_scannet200_k5_regis1_worth10_bs8feasible", "10"),
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=False, **kwargs)


def pgrep(pattern: str) -> list[str]:
    proc = run(["bash", "-lc", f"ps -eo pid=,cmd= | grep {pattern!r} | grep -v grep | awk '{{print $1}}'"])
    return [x for x in proc.stdout.split() if x.strip()]


def current_done_success() -> bool:
    exit_path = LOGS / f"hop3d_formal_scannet200_k5_regis1_{CURRENT}_20260626.exit"
    if not exit_path.exists():
        return False
    return exit_path.read_text(encoding="utf-8", errors="ignore").strip() == "0"


def append_status(row: list[object]) -> None:
    path = OUT / "hop3d_remaining_chain_status.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "event", "candidate", "exit_code", "notes"])
        w.writerow(row)


def main() -> int:
    append_status([utc(), "chain_started", "", "", "waiting for current default candidate"])
    while pgrep(CURRENT):
        append_status([utc(), "waiting_current", CURRENT, "", "current HOP3D candidate still running"])
        time.sleep(300)
    if not current_done_success():
        append_status([utc(), "current_not_success", CURRENT, "", "chain stops because default candidate did not finish successfully"])
        return 2
    append_status([utc(), "current_success", CURRENT, 0, "starting remaining candidates"])

    for candidate, config_name, worth in CANDIDATES:
        if pgrep("codex_formal_phase2") or pgrep("hop3d_run_one.py --candidate"):
            append_status([utc(), "blocked_existing_hop3d_process", candidate, "", "unexpected HOP3D process exists"])
            return 3
        cmd = [
            "python",
            str(RUNNER),
            "--candidate",
            candidate,
            "--config-name",
            config_name,
            "--w-orth",
            worth,
            "--gpu",
            "4,5,6,7",
            "--num-gpus",
            "4",
            "--wait",
            "--poll",
            "180",
        ]
        append_status([utc(), "launch", candidate, "", " ".join(cmd)])
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
        (LOGS / f"chain_{candidate}.stdout").write_text(proc.stdout, encoding="utf-8")
        (LOGS / f"chain_{candidate}.stderr").write_text(proc.stderr, encoding="utf-8")
        append_status([utc(), "finished", candidate, proc.returncode, "runner returned"])
        if proc.returncode != 0:
            append_status([utc(), "chain_stopped_on_failure", candidate, proc.returncode, "see chain stdout/stderr and train log"])
            return proc.returncode
    append_status([utc(), "chain_completed", "", 0, "all remaining candidates finished"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
