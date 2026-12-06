#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


VAL_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+"
    r"([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)"
)
TRAIN_RE = re.compile(
    r"Train:\s*\[(\d+)/(\d+)\]\[(\d+)/(\d+)\].*?"
    r"Remain\s+([0-9:]+)\s+loss:\s*([0-9.]+)\s+Lr:\s*([0-9.eE+-]+)"
)


@dataclass
class ProcInfo:
    name: str
    pid: int | None
    alive: bool
    cmd: str = ""


@dataclass
class TaskStatus:
    tag: str
    log_group: str
    supervisor: ProcInfo | None = None
    queues: list[ProcInfo] = field(default_factory=list)
    trains: list[ProcInfo] = field(default_factory=list)
    evals: list[ProcInfo] = field(default_factory=list)
    latest_log_line: str = ""
    datasets: list[str] = field(default_factory=list)
    progress_lines: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    progress_items: list["ProgressInfo"] = field(default_factory=list)

    @property
    def is_active(self) -> bool:
        groups = [self.supervisor] + self.queues + self.trains + self.evals
        return any(p and p.alive for p in groups)


@dataclass
class ProgressInfo:
    dataset: str
    epoch_now: int
    epoch_total: int
    iter_now: int
    iter_total: int
    remain: str
    loss: str
    lr: str

    @property
    def ratio(self) -> float:
        if self.epoch_total <= 0 or self.iter_total <= 0:
            return 0.0
        done = (self.epoch_now - 1) * self.iter_total + self.iter_now
        total = self.epoch_total * self.iter_total
        return max(0.0, min(1.0, done / total))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch fewshot experiment progress from logs/, PID files, and train outputs."
    )
    parser.add_argument("--root", type=Path, default=None, help="fewshot root directory")
    parser.add_argument("--tag", default=None, help="only show tags containing this substring")
    parser.add_argument("--no-gpu", action="store_true", help="hide GPU summary")
    parser.add_argument("--all", action="store_true", help="include finished tasks")
    parser.add_argument("--once", action="store_true", help="print once and exit")
    parser.add_argument("--interval", type=float, default=1.0, help="refresh interval in watch mode")
    return parser.parse_args()


def detect_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()

    cwd = Path.cwd().resolve()
    candidates = [
        cwd,
        cwd.parent,
        Path("/duqifei/duqifei/fewshot"),
        Path("/duqifei/duqifei") / "fewshot",
    ]
    for candidate in candidates:
        if (candidate / "logs").is_dir() and (candidate / "scripts").is_dir():
            return candidate
    raise SystemExit("Cannot locate fewshot root. Use --root /duqifei/duqifei/fewshot")


def run_command(cmd: list[str]) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return ""
    return result.stdout.strip()


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_pid_file(path: Path, label: str) -> ProcInfo | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").strip()
        pid = int(raw)
    except Exception:
        return ProcInfo(name=label, pid=None, alive=False, cmd="invalid pid file")

    cmd = run_command(["ps", "-p", str(pid), "-o", "cmd="])
    return ProcInfo(name=label, pid=pid, alive=pid_alive(pid), cmd=cmd)


def tail_lines(path: Path, limit: int = 120) -> list[str]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return []
    return [line.rstrip("\n") for line in lines[-limit:]]


def latest_nonempty(lines: Iterable[str]) -> str:
    for line in reversed(list(lines)):
        line = line.strip()
        if line:
            return line
    return ""


def summarize_train_out(path: Path) -> str:
    for line in reversed(tail_lines(path, 180)):
        if "Val result:" in line or "Train:" in line or "Start Training" in line or "ERROR" in line or "Exception" in line:
            return line.strip()
    return ""


def parse_progress_line(dataset: str, line: str) -> ProgressInfo | None:
    match = TRAIN_RE.search(line)
    if not match:
        return None
    epoch_now, epoch_total, iter_now, iter_total, remain, loss, lr = match.groups()
    return ProgressInfo(
        dataset=dataset,
        epoch_now=int(epoch_now),
        epoch_total=int(epoch_total),
        iter_now=int(iter_now),
        iter_total=int(iter_total),
        remain=remain,
        loss=loss,
        lr=lr,
    )


def parse_summary_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    lines = []
    for line in tail_lines(path, 40):
        text = line.strip()
        if text and not text.startswith("["):
            lines.append(text)
    return lines[-6:]


def parse_results_from_exp(root: Path, tag: str) -> list[str]:
    repos = [root / "gfs-vl-rcpl-incremental-exp" / "exp", root / "gfs-vl-official" / "exp"]
    rows: list[str] = []
    for exp_root in repos:
        if not exp_root.is_dir():
            continue
        for log_path in exp_root.glob(f"*/*{tag}*/train.log"):
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            vals = VAL_RE.findall(text)
            if not vals:
                continue
            miou, base, novel, hm, *_ = vals[-1]
            rows.append(f"{log_path.parent.name}: mIoU={miou} Base={base} Novel={novel} HM={hm}")
        for log_path in exp_root.glob(f"*/*{tag}*/test.log"):
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            vals = VAL_RE.findall(text)
            if not vals:
                continue
            miou, base, novel, hm, *_ = vals[-1]
            rows.append(f"{log_path.parent.name} [test]: mIoU={miou} Base={base} Novel={novel} HM={hm}")
    # keep order stable and deduplicate
    seen = set()
    unique = []
    for row in rows:
        if row in seen:
            continue
        seen.add(row)
        unique.append(row)
    return unique[-8:]


def collect_task(root: Path, log_group_dir: Path, supervisor_pid_file: Path) -> TaskStatus:
    tag = supervisor_pid_file.stem.removeprefix("supervisor_")
    status = TaskStatus(tag=tag, log_group=log_group_dir.name)
    status.supervisor = read_pid_file(supervisor_pid_file, "supervisor")

    pid_dir = log_group_dir / f"pids_{tag}"
    if pid_dir.is_dir():
        for pid_file in sorted(pid_dir.glob("*.pid")):
            proc = read_pid_file(pid_file, pid_file.stem)
            if proc is None:
                continue
            name = pid_file.stem
            if name.endswith("_queue"):
                status.queues.append(proc)
            elif name.endswith("_train"):
                status.trains.append(proc)
            elif name.endswith("_eval"):
                status.evals.append(proc)

    main_log = log_group_dir / f"{tag}.log"
    status.latest_log_line = latest_nonempty(tail_lines(main_log, 80))

    train_outs = sorted(log_group_dir.glob(f"*_{tag}.train.out"))
    for train_out in train_outs:
        dataset = train_out.name.split("_gpu", 1)[0]
        status.datasets.append(dataset)
        progress = summarize_train_out(train_out)
        if progress:
            status.progress_lines.append(f"{dataset}: {progress}")
            progress_item = parse_progress_line(dataset, progress)
            if progress_item is not None:
                status.progress_items.append(progress_item)

    summary_file = log_group_dir / f"summary_{tag}.txt"
    status.results.extend(parse_summary_file(summary_file))
    if not status.results:
        status.results.extend(parse_results_from_exp(root, tag))
    return status


def scan_tasks(root: Path, tag_filter: str | None, include_finished: bool) -> list[TaskStatus]:
    logs_root = root / "logs"
    tasks: list[TaskStatus] = []
    for group in sorted([p for p in logs_root.iterdir() if p.is_dir()]) if logs_root.is_dir() else []:
        for supervisor_pid in sorted(group.glob("supervisor_*.pid")):
            task = collect_task(root, group, supervisor_pid)
            if tag_filter and tag_filter not in task.tag:
                continue
            has_observable_state = bool(task.latest_log_line or task.progress_lines or task.results)
            if include_finished or task.is_active or has_observable_state:
                tasks.append(task)

    def sort_key(item: TaskStatus) -> tuple[int, float]:
        main_log = root / "logs" / item.log_group / f"{item.tag}.log"
        ts = main_log.stat().st_mtime if main_log.exists() else 0.0
        return (0 if item.is_active else 1, -ts)

    return sorted(tasks, key=sort_key)


def gpu_summary() -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    out = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader",
        ]
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def make_bar(ratio: float, width: int = 28) -> str:
    filled = int(round(width * ratio))
    filled = max(0, min(width, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def render(root: Path, tasks: list[TaskStatus], show_gpu: bool) -> str:
    width = shutil.get_terminal_size((120, 40)).columns
    active_tasks = [task for task in tasks if task.is_active]
    lines = []
    lines.append(f"fewshot root: {root}")
    lines.append(f"active tasks: {len(active_tasks)}")
    lines.append("=" * min(width, 120))

    if show_gpu:
        gpu_lines = gpu_summary()
        if gpu_lines:
            lines.append("GPU:")
            lines.extend(f"  {line}" for line in gpu_lines)
            lines.append("-" * min(width, 120))

    if not active_tasks:
        lines.append("No active task found.")
        return "\n".join(lines)

    for task in active_tasks:
        lines.append(task.tag)
        progress_items = sorted(task.progress_items, key=lambda item: item.dataset)
        if progress_items:
            for item in progress_items:
                percent = item.ratio * 100.0
                bar = make_bar(item.ratio)
                lines.append(
                    f"  {item.dataset:<10} {bar} {percent:5.1f}%  "
                    f"E{item.epoch_now}/{item.epoch_total} I{item.iter_now}/{item.iter_total}  "
                    f"ETA {item.remain}"
                )
        else:
            for progress in task.progress_lines[:6]:
                lines.append(f"  {progress}")
        lines.append("-" * min(width, 120))
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    root = detect_root(args.root)

    while True:
        tasks = scan_tasks(root, args.tag, args.all)
        output = render(root, tasks, show_gpu=not args.no_gpu)
        if args.once:
            print(output)
            return 0

        print("\033[2J\033[H", end="")
        print(output, flush=True)
        time.sleep(max(args.interval, 0.2))


if __name__ == "__main__":
    sys.exit(main())
