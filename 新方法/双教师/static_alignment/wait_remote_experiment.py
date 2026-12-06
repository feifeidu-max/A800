#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass


REMOTE_PY = r"""
import glob
import json
import os
import subprocess
import time

tag = os.environ.get("TAG", "").strip()
log_dir = os.environ.get("LOG_DIR", "")
root = os.environ.get("ROOT", "/duqifei/duqifei/fewshot")
repo = os.environ.get("REPO", os.path.join(root, "gfs-vl-rcpl-incremental-exp"))
gpu_ids = os.environ.get("GPU_IDS", "6,7")
wait_start_epoch = float(os.environ.get("WAIT_START_EPOCH", "0") or 0)
oom_scan_all_log_dir = os.environ.get("OOM_SCAN_ALL_LOG_DIR", "1") == "1"
oom_lookback_seconds = int(os.environ.get("OOM_LOOKBACK_SECONDS", "600") or 600)


def read_text(path, limit=None):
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


def find_log_dir():
    if log_dir and os.path.isdir(log_dir):
        return log_dir
    if not tag:
        return ""
    matches = []
    for done in glob.glob(os.path.join(root, "logs", "*", f"done_{tag}.status")):
        matches.append(os.path.dirname(done))
    for summary in glob.glob(os.path.join(root, "logs", "*", f"summary_{tag}.txt")):
        matches.append(os.path.dirname(summary))
    return sorted(set(matches))[0] if matches else log_dir


log_dir = find_log_dir()
done_path = os.path.join(log_dir, f"done_{tag}.status") if log_dir and tag else ""
summary_path = os.path.join(log_dir, f"summary_{tag}.txt") if log_dir and tag else ""
done_exists = bool(done_path and os.path.isfile(done_path))
done_value = read_text(done_path).strip() if done_exists else ""
summary_exists = bool(summary_path and os.path.isfile(summary_path))
summary_size = os.path.getsize(summary_path) if summary_exists else 0
summary_text = read_text(summary_path, 20000) if summary_exists else ""

test_logs = glob.glob(os.path.join(repo, "exp", "*", f"*{tag}*", "**", "test.log"), recursive=True) if tag else []
test_logs_final = []
test_logs_missing_final = []
for path in sorted(test_logs):
    text = read_text(path, 20000)
    if "Eval result: Final" in text:
        test_logs_final.append(path)
    else:
        test_logs_missing_final.append(path)

proc_lines = []
own_pids = {os.getpid(), os.getppid()}
ps = run(["ps", "-eo", "pid=,ppid=,stat=,cmd="])
for line in ps.splitlines():
    fields = line.strip().split(None, 3)
    if len(fields) < 4:
        continue
    try:
        pid = int(fields[0])
        ppid = int(fields[1])
    except ValueError:
        continue
    if pid in own_pids or ppid in own_pids:
        continue
    if tag and tag not in line:
        continue
    if "tools/train.py" in line or "tools/test.py" in line or "run_" in line or "supervisor_" in line:
        proc_lines.append(line.strip())

gpu_rows = []
gpu = run([
    "nvidia-smi",
    f"--id={gpu_ids}",
    "--query-gpu=index,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
])
for row in gpu.splitlines():
    parts = [part.strip() for part in row.split(",")]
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

gpu_memory_idle_threshold_mb = int(os.environ.get("GPU_MEMORY_IDLE_THRESHOLD_MB", "1024"))
gpu_util_idle_threshold = int(os.environ.get("GPU_UTIL_IDLE_THRESHOLD", "5"))
gpu_idle = bool(gpu_rows) and all(
    row["memory_used_mb"] <= gpu_memory_idle_threshold_mb
    and row["utilization_gpu"] <= gpu_util_idle_threshold
    for row in gpu_rows
)
gpu_active = bool(gpu_rows) and not gpu_idle

error_hits = []

oom_patterns = [
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "OutOfMemoryError",
    "out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "DefaultCPUAllocator: can't allocate memory",
]
oom_hits = []
oom_scan_since = max(0.0, wait_start_epoch - max(0, oom_lookback_seconds))
log_patterns = [
    os.path.join(log_dir, f"*_{tag}.train.out") if log_dir else "",
    os.path.join(log_dir, f"*_{tag}.eval.out") if log_dir else "",
    os.path.join(log_dir, f"supervisor_{tag}.out") if log_dir else "",
]
if oom_scan_all_log_dir and log_dir:
    log_patterns.extend([
        os.path.join(log_dir, "*.train.out"),
        os.path.join(log_dir, "*.eval.out"),
        os.path.join(log_dir, "supervisor*.out"),
    ])

for path in sorted(set(p for pattern in log_patterns if pattern for p in glob.glob(pattern))):
    text = read_text(path, 50000)
    if "Traceback (most recent call last)" in text or "RuntimeError:" in text or "NameError:" in text:
        error_hits.append(path)
    if os.path.getmtime(path) >= oom_scan_since and any(pattern in text for pattern in oom_patterns):
        matched = ""
        for line in text.splitlines():
            if any(pattern in line for pattern in oom_patterns):
                matched = line.strip()[:240]
        oom_hits.append({"path": path, "line": matched})

error_hits = sorted(set(error_hits))

done_ok = done_exists and done_value == "0"
summary_ok = summary_size > 0
final_ok = bool(test_logs_final) if tag else False
completed = done_ok and summary_ok and final_ok
failed = done_exists and done_value not in ("", "0")
active = bool(proc_lines)
oom_failed = bool(oom_hits)

if oom_failed:
    state = "oom_failed"
elif active:
    state = "running"
elif completed:
    state = "completed"
elif failed:
    state = "failed"
else:
    state = "stopped"

print(json.dumps({
    "tag": tag,
    "log_dir": log_dir,
    "done_path": done_path,
    "done_exists": done_exists,
    "done_value": done_value,
    "summary_path": summary_path,
    "summary_exists": summary_exists,
    "summary_size": summary_size,
    "summary_tail": "\n".join(summary_text.splitlines()[-8:]),
    "test_logs": test_logs,
    "test_logs_final": test_logs_final,
    "test_logs_missing_final": test_logs_missing_final,
    "proc_lines": proc_lines,
    "gpu_rows": gpu_rows,
    "gpu_idle": gpu_idle,
    "gpu_active": gpu_active,
    "gpu_memory_idle_threshold_mb": gpu_memory_idle_threshold_mb,
    "gpu_util_idle_threshold": gpu_util_idle_threshold,
    "error_hits": error_hits,
    "oom_failed": oom_failed,
    "oom_hits": oom_hits,
    "done_ok": done_ok,
    "summary_ok": summary_ok,
    "final_ok": final_ok,
    "completed": completed,
    "failed": failed,
    "active": active,
    "state": state,
}, ensure_ascii=False))
"""


@dataclass
class RemoteState:
    raw: dict

    @property
    def state(self) -> str:
        return str(self.raw.get("state", "unknown"))

    @property
    def completed(self) -> bool:
        return bool(self.raw.get("completed"))

    @property
    def active(self) -> bool:
        return bool(self.raw.get("active"))

    @property
    def failed(self) -> bool:
        return bool(self.raw.get("failed"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Block locally while the selected remote GPUs still have load. "
            "By default GPU6/GPU7 load is the blocking condition; logs, done files, "
            "and matching processes are reported only as diagnostics."
        )
    )
    parser.add_argument("--host", default="800", help="SSH host alias, default: 800")
    parser.add_argument(
        "--tag",
        default="",
        help=(
            "experiment tag, e.g. lpfa_support_regis1_gpu67_20260524_run1; "
            "if omitted, any fewshot train/test/supervisor process is treated as active"
        ),
    )
    parser.add_argument("--root", default="/duqifei/duqifei/fewshot", help="remote fewshot root")
    parser.add_argument("--repo", default="", help="remote experiment repo; defaults to ROOT/gfs-vl-rcpl-incremental-exp")
    parser.add_argument("--log-dir", default="", help="remote log group dir; auto-detected if omitted")
    parser.add_argument("--gpu-ids", default="6,7", help="remote GPU ids to print, default: 6,7")
    parser.add_argument(
        "--gpu-idle-exits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="return control once all selected GPUs look idle, even if stale matching processes remain",
    )
    parser.add_argument(
        "--gpu-load-blocks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="treat selected GPU load as the blocking condition, even when matching processes are absent",
    )
    parser.add_argument(
        "--gpu-memory-idle-threshold-mb",
        type=int,
        default=1024,
        help="GPU memory threshold for idle detection, default: 1024 MB",
    )
    parser.add_argument(
        "--gpu-util-idle-threshold",
        type=int,
        default=5,
        help="GPU utilization threshold for idle detection, default: 5 percent",
    )
    parser.add_argument("--interval", type=float, default=60.0, help="SSH polling interval in seconds")
    parser.add_argument("--timeout", type=float, default=0.0, help="max wait seconds; 0 means no timeout")
    parser.add_argument(
        "--idle-confirmations",
        type=int,
        default=1,
        help="number of consecutive idle samples required before returning, default: 1",
    )
    parser.add_argument(
        "--require-seen-gpu-active",
        action="store_true",
        help=(
            "deprecated compatibility flag; ignored. The wait condition is now strictly "
            "GPU-load based: selected GPUs idle means return control."
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="only print final status")
    parser.add_argument(
        "--strict-completion",
        action="store_true",
        help="return non-zero if the remote job stopped without done/summary/final-test evidence",
    )
    parser.add_argument(
        "--oom-exits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="return non-zero immediately if recent remote train/eval logs contain CUDA/OOM errors",
    )
    parser.add_argument(
        "--oom-scan-all-log-dir",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="scan all train/eval/supervisor logs in the detected log dir for OOM, not only files with the tag",
    )
    parser.add_argument(
        "--oom-lookback-seconds",
        type=int,
        default=600,
        help="include OOM hits from this many seconds before wait start; default: 600",
    )
    return parser.parse_args()


def shell_export(name: str, value: str) -> str:
    return f"export {name}={shlex.quote(value)};"


def fetch_state(args: argparse.Namespace) -> RemoteState:
    repo = args.repo or f"{args.root.rstrip('/')}/gfs-vl-rcpl-incremental-exp"
    exports = "\n".join(
        [
            shell_export("TAG", args.tag),
            shell_export("ROOT", args.root),
            shell_export("REPO", repo),
            shell_export("LOG_DIR", args.log_dir),
            shell_export("GPU_IDS", args.gpu_ids),
            shell_export("GPU_MEMORY_IDLE_THRESHOLD_MB", str(args.gpu_memory_idle_threshold_mb)),
            shell_export("GPU_UTIL_IDLE_THRESHOLD", str(args.gpu_util_idle_threshold)),
            shell_export("WAIT_START_EPOCH", str(getattr(args, "wait_start_epoch", 0.0))),
            shell_export("OOM_SCAN_ALL_LOG_DIR", "1" if args.oom_scan_all_log_dir else "0"),
            shell_export("OOM_LOOKBACK_SECONDS", str(args.oom_lookback_seconds)),
        ]
    )
    remote_cmd = f"{exports}\npython3 - <<'PY'\n{REMOTE_PY}\nPY\n"
    proc = subprocess.run(
        ["ssh", args.host, remote_cmd],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip() or f"ssh exited with {proc.returncode}")
    try:
        return RemoteState(json.loads(proc.stdout))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"remote output is not JSON: {proc.stdout[:1000]}") from exc


def format_state(state: RemoteState) -> str:
    raw = state.raw
    gpu = raw.get("gpu_rows") or []
    gpu_text = ", ".join(
        f"GPU{row.get('index')}: {row.get('memory_used_mb')}MB/{row.get('utilization_gpu')}%"
        for row in gpu
    )
    parts = [
        f"state={state.state}",
        f"done={raw.get('done_value') if raw.get('done_exists') else 'missing'}",
        f"summary={raw.get('summary_size', 0)}B",
        f"final_logs={len(raw.get('test_logs_final') or [])}",
        f"procs={len(raw.get('proc_lines') or [])}",
        f"gpu_idle={bool(raw.get('gpu_idle'))}",
        f"gpu_active={bool(raw.get('gpu_active'))}",
    ]
    if gpu_text:
        parts.append(gpu_text)
    if raw.get("error_hits"):
        parts.append(f"errors={len(raw.get('error_hits') or [])}")
    if raw.get("oom_hits"):
        parts.append(f"oom={len(raw.get('oom_hits') or [])}")
    return " | ".join(parts)


def print_final(state: RemoteState) -> None:
    raw = state.raw
    print(format_state(state))
    summary_tail = raw.get("summary_tail") or ""
    if summary_tail:
        print("summary:")
        print(summary_tail)
    if raw.get("error_hits"):
        print("error_logs:")
        for path in raw["error_hits"]:
            print(path)
    if raw.get("oom_hits"):
        print("oom_logs:")
        for hit in raw["oom_hits"]:
            print(f"{hit.get('path')}: {hit.get('line', '')}")


def main() -> int:
    args = parse_args()
    interval = max(args.interval, 5.0)
    start = time.monotonic()
    args.wait_start_epoch = time.time()
    idle_count = 0
    seen_gpu_active = False

    while True:
        try:
            state = fetch_state(args)
        except Exception as exc:
            print(f"remote-state-error: {exc}", file=sys.stderr)
            if args.timeout and time.monotonic() - start >= args.timeout:
                return 4
            time.sleep(interval)
            continue

        if args.oom_exits and state.raw.get("oom_hits"):
            print_final(state)
            print("remote OOM detected; returning control to caller for rescheduling.", file=sys.stderr)
            return 5

        if args.gpu_idle_exits and state.raw.get("gpu_idle"):
            idle_count += 1
            required_idle = max(1, int(args.idle_confirmations))
            if idle_count >= required_idle:
                print_final(state)
                print("selected GPUs are idle; returning control to caller.", file=sys.stderr)
                return 0
            if not args.quiet:
                elapsed = int(time.monotonic() - start)
                print(
                    f"[{elapsed:>6}s] idle-confirmation "
                    f"{idle_count}/{required_idle}: {format_state(state)}",
                    flush=True,
                )
            time.sleep(interval)
            continue
        idle_count = 0

        if args.gpu_load_blocks and state.raw.get("gpu_active"):
            seen_gpu_active = True
            if not args.quiet:
                elapsed = int(time.monotonic() - start)
                print(f"[{elapsed:>6}s] blocking-gpu-load: {format_state(state)}", flush=True)

            if args.timeout and time.monotonic() - start >= args.timeout:
                print_final(state)
                print("wait timeout reached", file=sys.stderr)
                return 3

            time.sleep(interval)
            continue

        if state.completed:
            print_final(state)
            return 0

        if state.failed and args.strict_completion:
            print_final(state)
            return 1

        if state.raw.get("oom_failed"):
            print_final(state)
            print("remote experiment hit OOM; returning control to caller.", file=sys.stderr)
            return 5

        if not state.active:
            print_final(state)
            if state.failed:
                print("remote experiment has stopped with non-zero done status; returning control to caller.", file=sys.stderr)
                return 0
            if args.strict_completion:
                print(
                    "remote experiment has stopped but completion evidence is incomplete.",
                    file=sys.stderr,
                )
                return 2
            print("remote experiment is no longer active; returning control to caller.", file=sys.stderr)
            return 0

        if not args.quiet:
            elapsed = int(time.monotonic() - start)
            print(f"[{elapsed:>6}s] blocking: {format_state(state)}", flush=True)

        if args.timeout and time.monotonic() - start >= args.timeout:
            print_final(state)
            print("wait timeout reached", file=sys.stderr)
            return 3

        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
