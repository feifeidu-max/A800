#!/usr/bin/env python3
"""
GPU 6/7 空闲守卫 — 实时阻塞版

行为：
  GPU 有负载 → 持续阻塞，每 60s 轮询一次
  GPU 空载   → 启动 30 分钟倒计时
  倒计时中途变 busy → 计时重置，继续阻塞
  连续空闲 ≥30 分钟 → 打印报警，exit(0)

用法：
  python gpu67_watchdog_daemon.py
  python gpu67_watchdog_daemon.py --interval 30 --idle-timeout 1800
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time


def log(msg: str, log_file: str = "", file=None):
    """打印到 stdout，同时可选写日志文件"""
    kwargs = {"flush": True}
    if file is not None:
        kwargs["file"] = file
    print(msg, **kwargs)
    if log_file:
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
                f.flush()
        except OSError:
            pass


# ── 这段 Python 在远端 a800 上执行 ──────────────────────────
REMOTE_PY = r"""import json, os, subprocess

gpu_ids = os.environ.get("GPU_IDS", "6,7")
mem_threshold = int(os.environ.get("MEM_THRESHOLD_MB", "1024"))
util_threshold = int(os.environ.get("UTIL_THRESHOLD", "5"))

# 检查 duqifei 的 python 进程
proc_lines = []
try:
    ps = subprocess.run(
        ["ps", "-eo", "pid=,stat=,cmd="],
        text=True, capture_output=True, check=False, timeout=10
    )
    for line in ps.stdout.splitlines():
        if "duqifei" not in line:
            continue
        if "python" not in line:
            continue
        if "grep" in line:
            continue
        proc_lines.append(line.strip())
except Exception:
    pass

# 查 GPU 6/7
gpu_rows = []
try:
    gpu = subprocess.run(
        ["nvidia-smi", f"--id={gpu_ids}",
         "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=False, timeout=10
    )
    for row in gpu.stdout.splitlines():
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
except Exception:
    pass

gpu_idle = bool(gpu_rows) and all(
    row["memory_used_mb"] <= mem_threshold
    and row["utilization_gpu"] <= util_threshold
    for row in gpu_rows
)

print(json.dumps({
    "gpu_rows": gpu_rows,
    "gpu_idle": gpu_idle,
    "duqifei_procs": len(proc_lines),
}, ensure_ascii=False))
"""


def fetch_gpu_state(host: str, gpu_ids: str,
                    mem_threshold: int, util_threshold: int) -> dict:
    exports = (
        f"export GPU_IDS={shlex.quote(gpu_ids)}; "
        f"export MEM_THRESHOLD_MB={mem_threshold}; "
        f"export UTIL_THRESHOLD={util_threshold}; "
    )
    remote_cmd = f"{exports}\npython3 - <<'PY'\n{REMOTE_PY}\nPY\n"
    proc = subprocess.run(
        ["ssh", host, remote_cmd],
        text=True, capture_output=True, check=False, timeout=20,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            (proc.stderr or proc.stdout).strip() or f"ssh exited with {proc.returncode}"
        )
    return json.loads(proc.stdout)


def fmt_gpu(gpu_rows: list) -> str:
    if not gpu_rows:
        return "no GPU data"
    return " | ".join(
        f"GPU{r['index']}: {r['utilization_gpu']}%/{r['memory_used_mb']}MiB"
        for r in gpu_rows
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GPU 6/7 空闲守卫 — 实时阻塞版"
    )
    parser.add_argument("--host", default="a800", help="SSH host/alias")
    parser.add_argument("--gpu-ids", default="6,7")
    parser.add_argument("--mem-threshold", type=int, default=1000,
                        help="空闲显存阈值 (MiB), 默认 1000")
    parser.add_argument("--util-threshold", type=int, default=5,
                        help="空闲利用率阈值 (%%), 默认 5")
    parser.add_argument("--interval", type=float, default=60.0,
                        help="轮询间隔 (秒), 默认 60")
    parser.add_argument("--idle-timeout", type=float, default=1800.0,
                        help="空闲报警时间 (秒), 默认 1800 (30 分钟)")
    parser.add_argument("--no-block", action="store_true",
                        help="GPU 有负载时不阻塞（仅用于测试）")
    parser.add_argument("--log-file", default="",
                        help="日志文件路径，默认不写文件")
    args = parser.parse_args()

    interval = max(args.interval, 5.0)
    idle_timeout = max(args.idle_timeout, 60.0)

    idle_since: float | None = None  # 空闲计时起始时间戳
    notified = False                  # 是否已报警过
    start_time = time.time()          # 脚本启动时间

    print(f"[守卫启动] GPU{args.gpu_ids} 空闲 {int(idle_timeout//60)} 分钟后报警，"
          f"轮询周期 {int(interval)}s", flush=True)
    print(f"[守卫启动] 空闲条件: util<{args.util_threshold}% 且 mem<{args.mem_threshold}MiB",
          flush=True)
    print("─" * 60, flush=True)

    while True:
        try:
            state = fetch_gpu_state(
                args.host, args.gpu_ids,
                args.mem_threshold, args.util_threshold,
            )
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
            time.sleep(interval)
            continue

        gpu_idle = state.get("gpu_idle", False)
        gpu_rows = state.get("gpu_rows", [])
        gpu_text = fmt_gpu(gpu_rows)
        now = time.time()

        # ── GPU 有负载 → 阻塞 ──
        if not gpu_idle:
            idle_since = None  # 重置计时
            notified = False
            if not args.no_block:
                block_elapsed = int(time.time() - start_time)
                print(f"[阻塞中] {gpu_text} | "
                      f"duqifei进程={state.get('duqifei_procs', 0)} | "
                      f"{block_elapsed}s", flush=True)
                time.sleep(interval)
                continue
            # no-block模式：直接继续

        # ── GPU 空载 ──
        if idle_since is None:
            # 首次空闲
            idle_since = now
            notified = False
            print(f"[空闲计时开始] {gpu_text}", flush=True)
            time.sleep(interval)
            continue

        elapsed = now - idle_since

        if notified:
            # 已报警过，继续显示剩余状态但不重复报
            remaining = int(idle_timeout - elapsed)
            if remaining > 0:
                print(f"[空闲等待] {gpu_text} | 还需 {remaining}s 才报警", flush=True)
            else:
                print(f"[已报警] {gpu_text}", flush=True)
            time.sleep(interval)
            continue

        if elapsed >= idle_timeout:
            # 报警！
            minutes = int(elapsed // 60)
            print("\n" + "=" * 60, flush=True)
            print(f"⚠️  GPU 6/7 已经空闲 {minutes} 分钟了！", flush=True)
            print(f"   {gpu_text}", flush=True)
            print("=" * 60 + "\n", flush=True)
            notified = True
            # 继续循环，不再重复报警
            time.sleep(interval)
            continue

        # 空闲计时中，还没到阈值
        remaining = int(idle_timeout - elapsed)
        print(f"[空闲等待] {gpu_text} | "
              f"已空闲 {int(elapsed//60)}m{int(elapsed%60)}s | "
              f"还需 {remaining}s 报警", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[守卫关闭]", flush=True)
        sys.exit(0)