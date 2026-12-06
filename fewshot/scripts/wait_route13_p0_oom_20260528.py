#!/usr/bin/env python3
"""Wait for the route13 P0 supervisor while detecting real OOM lines.

This is intentionally tied to the supervisor done marker. GPU idleness is only
reported, not treated as completion, because eval-only diagnostics have short
CPU-only apply phases between seeds.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
)


def ssh(host: str, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", host, command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="800")
    parser.add_argument("--root", default="/duqifei/duqifei/fewshot")
    parser.add_argument("--tag", default="route13_p0_lowquery_even_b12_seeds_20260529_31_20260528")
    parser.add_argument(
        "--log-dir",
        default="/duqifei/duqifei/fewshot/logs/offline_router_analysis/route13_p0_lowquery_even_b12_20260528",
    )
    parser.add_argument(
        "--diag-dir",
        default="/duqifei/duqifei/fewshot/logs/offline_router_analysis/label_free_router_diag_lowquery_even_b12",
    )
    parser.add_argument("--interval", type=int, default=20)
    args = parser.parse_args()

    done = f"{args.log_dir}/done_{args.tag}.status"
    pid_file = f"{args.log_dir}/pids_{args.tag}/supervisor.pid"
    oom_regex = "|".join(pattern.replace(".", r"\.") for pattern in OOM_PATTERNS)

    while True:
        cmd = f"""
set -u
DONE={shell_quote(done)}
PID_FILE={shell_quote(pid_file)}
LOG_DIR={shell_quote(args.log_dir)}
DIAG_DIR={shell_quote(args.diag_dir)}
OOM_RE={shell_quote(oom_regex)}
if grep -R -i -E "$OOM_RE" \
  "$LOG_DIR" \
  "$DIAG_DIR"/*seed20260529_20260528* \
  "$DIAG_DIR"/*seed20260530_20260528* \
  "$DIAG_DIR"/*seed20260531_20260528* 2>/dev/null | head -20 >/tmp/route13_oom_hits_$$; then
  if [ -s /tmp/route13_oom_hits_$$ ]; then
    cat /tmp/route13_oom_hits_$$
    rm -f /tmp/route13_oom_hits_$$
    echo OOM_FOUND
    exit 42
  fi
fi
rm -f /tmp/route13_oom_hits_$$
if [ -f "$DONE" ]; then
  echo DONE:$(cat "$DONE")
  exit 0
fi
active=0
pid=""
if [ -f "$PID_FILE" ]; then
  pid=$(cat "$PID_FILE")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    active=1
  fi
fi
gpu=$(nvidia-smi -i 6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
echo "ACTIVE:$active PID:$pid"
echo "$gpu"
if [ "$active" -eq 0 ]; then
  echo NO_ACTIVE_SUPERVISOR
  exit 43
fi
exit 1
"""
        result = ssh(args.host, cmd)
        output = result.stdout.strip()
        print(output, flush=True)
        if "OOM_FOUND" in output or result.returncode == 42:
            return 42
        if "DONE:" in output:
            try:
                return int(output.rsplit("DONE:", 1)[1].splitlines()[0])
            except Exception:
                return 1
        if "NO_ACTIVE_SUPERVISOR" in output or result.returncode == 43:
            return 43
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
