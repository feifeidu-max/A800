#!/usr/bin/env python3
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
    "DefaultCPUAllocator",
    "out of memory",
)


def ssh(host: str, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", host, command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def q(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="800")
    parser.add_argument(
        "--tag", default="route13_p2b_pskeep_airaise_lowtail_cwPAB_20260528"
    )
    parser.add_argument(
        "--log-dir",
        default="/duqifei/duqifei/fewshot/logs/route13_p2b_pskeep_airaise_lowtail",
    )
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()

    done = f"{args.log_dir}/done_{args.tag}.status"
    pid_file = f"{args.log_dir}/pids_{args.tag}/supervisor.pid"
    oom_regex = "|".join(p.replace(".", r"\.") for p in OOM_PATTERNS)
    while True:
        cmd = f"""
DONE={q(done)}
PID_FILE={q(pid_file)}
LOG_DIR={q(args.log_dir)}
TAG={q(args.tag)}
OOM_RE={q(oom_regex)}
hits=$(grep -R -i -E "$OOM_RE" "$LOG_DIR"/*"$TAG"* 2>/dev/null | head -20 || true)
if [ -n "$hits" ]; then
  echo "$hits"
  echo OOM_FOUND
  exit 42
fi
if [ -f "$DONE" ]; then
  echo DONE:$(cat "$DONE")
  exit 0
fi
pid=""
active=0
if [ -f "$PID_FILE" ]; then
  pid=$(cat "$PID_FILE")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then active=1; fi
fi
echo "ACTIVE:$active PID:$pid"
nvidia-smi -i 6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true
if [ "$active" -eq 0 ]; then
  echo NO_ACTIVE_SUPERVISOR
  exit 43
fi
exit 1
"""
        res = ssh(args.host, cmd)
        out = res.stdout.strip()
        print(out, flush=True)
        if "OOM_FOUND" in out or res.returncode == 42:
            return 42
        if "DONE:" in out:
            try:
                return int(out.rsplit("DONE:", 1)[1].splitlines()[0])
            except Exception:
                return 1
        if "NO_ACTIVE_SUPERVISOR" in out or res.returncode == 43:
            return 43
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
