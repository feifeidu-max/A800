#!/usr/bin/env python3
import argparse
import subprocess
import sys
import time

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
)


def ssh(host, command):
    return subprocess.run(
        ["ssh", host, command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="a800")
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--gpus", default="6,7")
    parser.add_argument("--idle-mem-mib", type=int, default=2000)
    parser.add_argument("--idle-util", type=int, default=5)
    args = parser.parse_args()

    done = f"{args.log_dir}/done_{args.tag}.status"
    pid_dir = f"{args.log_dir}/pids_{args.tag}"
    oom_regex = "|".join(p.replace("'", "'\"'\"'") for p in OOM_PATTERNS)

    while True:
        gpu_pattern = "|".join(g.strip() for g in args.gpus.split(",") if g.strip())
        cmd = (
            f"set -e; "
            f"if grep -R -i -E '{oom_regex}' {args.log_dir}/*{args.tag}* 2>/dev/null; then echo OOM_FOUND; exit 42; fi; "
            f"if [ -f {done} ]; then echo DONE:$(cat {done}); exit 0; fi; "
            f"active=0; "
            f"if [ -d {pid_dir} ]; then "
            f"for f in {pid_dir}/*.pid; do [ -f \"$f\" ] || continue; pid=$(cat \"$f\"); "
            f"if kill -0 \"$pid\" 2>/dev/null; then active=1; fi; done; fi; "
            f"busy=0; "
            f"gpu_lines=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | grep -E '^({gpu_pattern}), ' || true); "
            f"while IFS=, read -r idx mem util; do "
            f"[ -n \"$idx\" ] || continue; "
            f"mem=$(echo \"$mem\" | tr -dc '0-9'); util=$(echo \"$util\" | tr -dc '0-9'); "
            f"if [ \"${{mem:-0}}\" -gt {args.idle_mem_mib} ] || [ \"${{util:-0}}\" -gt {args.idle_util} ]; then busy=1; fi; "
            f"done <<EOF\n$gpu_lines\nEOF\n"
            f"echo ACTIVE:$active GPU_BUSY:$busy; "
            f"if [ \"$active\" -eq 0 ]; then echo NO_ACTIVE_PIDS; exit 43; fi; "
            f"if [ \"$busy\" -eq 0 ]; then echo GPU_IDLE; exit 44; fi"
        )
        res = ssh(args.host, cmd)
        out = res.stdout.strip()
        print(out, flush=True)
        if res.returncode == 42 or "OOM_FOUND" in out:
            return 42
        if res.returncode in (43, 44) or "NO_ACTIVE_PIDS" in out or "GPU_IDLE" in out:
            return res.returncode if res.returncode else 44
        if "DONE:" in out:
            try:
                rc = int(out.rsplit("DONE:", 1)[1].splitlines()[0])
            except Exception:
                rc = 1
            return rc
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
