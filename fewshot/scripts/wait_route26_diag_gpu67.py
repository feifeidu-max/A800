#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time


REMOTE_PY = r"""
import glob
import json
import os
import subprocess

tag = os.environ["TAG"]
log_dir = os.environ["LOG_DIR"]
gpu_ids = os.environ.get("GPU_IDS", "6,7")

def read(path, limit=None):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            data = f.read()
    except OSError:
        return ""
    if limit is not None and len(data) > limit:
        return data[-limit:]
    return data

def run(cmd):
    try:
        out = subprocess.run(cmd, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        return ""
    return out.stdout.strip()

done_path = os.path.join(log_dir, f"done_{tag}.status")
done_exists = os.path.isfile(done_path)
done_value = read(done_path).strip() if done_exists else ""
load_seen_path = os.path.join(log_dir, f"gpu_load_seen_{tag}.status")
load_seen = os.path.isfile(load_seen_path)
summary_path = os.path.join(log_dir, f"summary_{tag}.txt")
summary_tail = "\n".join(read(summary_path, 12000).splitlines()[-10:])

oom_hits = []
oom_patterns = [
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "out of memory",
]
for path in glob.glob(os.path.join(log_dir, f"*_{tag}.out")) + glob.glob(os.path.join(log_dir, "supervisor_*.out")):
    text = read(path, 80000)
    low = text.lower()
    if any(p.lower() in low for p in oom_patterns):
        oom_hits.append(path)

pid_dir = os.path.join(log_dir, f"pids_{tag}")
proc_lines = []
for pid_file in glob.glob(os.path.join(pid_dir, "*.pid")):
    try:
        pid = int(read(pid_file).strip())
    except Exception:
        continue
    cmd = run(["ps", "-p", str(pid), "-o", "pid=,stat=,cmd="])
    if cmd:
        proc_lines.append(cmd)

gpu_rows = []
gpu = run([
    "nvidia-smi",
    f"--id={gpu_ids}",
    "--query-gpu=index,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
])
for row in gpu.splitlines():
    parts = [p.strip() for p in row.split(",")]
    if len(parts) >= 4:
        try:
            gpu_rows.append({
                "index": int(parts[0]),
                "memory_used_mb": int(parts[1]),
                "memory_total_mb": int(parts[2]),
                "utilization_gpu": int(parts[3]),
            })
        except ValueError:
            pass
gpu_busy = bool(gpu_rows) and any(r["memory_used_mb"] > 1024 or r["utilization_gpu"] > 5 for r in gpu_rows)
active = bool(proc_lines)
completed = done_exists and done_value == "0"
failed = bool(oom_hits) or (done_exists and done_value not in ("", "0"))

print(json.dumps({
    "tag": tag,
    "log_dir": log_dir,
    "done_exists": done_exists,
    "done_value": done_value,
    "completed": completed,
    "failed": failed,
    "active": active,
    "load_seen": load_seen,
    "gpu_busy": gpu_busy,
    "gpu_rows": gpu_rows,
    "proc_lines": proc_lines,
    "oom_hits": oom_hits,
    "summary_tail": summary_tail,
}, ensure_ascii=False))
"""


def q(value: str) -> str:
    return shlex.quote(value)


def fetch(args: argparse.Namespace) -> dict:
    exports = "\n".join(
        [
            f"export TAG={q(args.tag)};",
            f"export LOG_DIR={q(args.log_dir)};",
            f"export GPU_IDS={q(args.gpu_ids)};",
        ]
    )
    cmd = f"{exports}\npython3 - <<'PY'\n{REMOTE_PY}\nPY\n"
    proc = subprocess.run(["ssh", args.host, cmd], text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip())
    return json.loads(proc.stdout)


def format_state(raw: dict) -> str:
    gpu = ", ".join(
        f"GPU{r['index']}:{r['memory_used_mb']}MB/{r['utilization_gpu']}%"
        for r in raw.get("gpu_rows", [])
    )
    return (
        f"active={raw.get('active')} load_seen={raw.get('load_seen')} "
        f"gpu_busy={raw.get('gpu_busy')} done={raw.get('done_value') if raw.get('done_exists') else 'missing'} "
        f"oom={len(raw.get('oom_hits') or [])} {gpu}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="800")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--gpu-ids", default="6,7")
    parser.add_argument("--interval", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=0.0)
    args = parser.parse_args()

    start = time.monotonic()
    saw_load = False
    while True:
        raw = fetch(args)
        saw_load = saw_load or bool(raw.get("load_seen")) or bool(raw.get("gpu_busy"))
        elapsed = int(time.monotonic() - start)
        print(f"[{elapsed:>6}s] {format_state(raw)}", flush=True)

        if raw.get("oom_hits"):
            print("OOM detected:", file=sys.stderr)
            for path in raw["oom_hits"]:
                print(path, file=sys.stderr)
            return 42
        if raw.get("completed"):
            if not saw_load:
                print("completed but no GPU load was observed; treating as invalid wait.", file=sys.stderr)
                return 44
            if raw.get("summary_tail"):
                print("summary:")
                print(raw["summary_tail"])
            return 0
        if raw.get("failed"):
            if raw.get("summary_tail"):
                print("summary:")
                print(raw["summary_tail"])
            return int(raw.get("done_value") or 1)
        if not raw.get("active") and not raw.get("done_exists"):
            print("no active diagnostic pids and no done marker.", file=sys.stderr)
            return 43
        if args.timeout and time.monotonic() - start >= args.timeout:
            print("wait timeout reached", file=sys.stderr)
            return 3
        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
