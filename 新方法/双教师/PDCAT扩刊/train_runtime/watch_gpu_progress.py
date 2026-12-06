"""Read-only ZCode terminal for the isolated PDCAT preparation and model probes."""

import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time

UTC8 = timezone(timedelta(hours=8))
BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
TEACHER = "teacher_queue_r1_state.json"
PAIRED = "paired_preparation_r2_state.json"
PROBES = "model_probe_queue_r2_state.json"
PILOT_STATES = ()
LEASES = {0: (14, "2026-11-26T12:00:00+08:00"), 2: (12, "2026-11-26T00:00:00+08:00")}
END = "2026-11-28T00:00:00+08:00"
GPU0_NOT_BEFORE = "2026-11-26T14:00:00+08:00"
CASE = re.compile(r"(sc200|scpp)_k([15])_r(\d+)")
STEP = re.compile(r"Train:\s*\[(\d+)/(\d+)\]\s*\[(\d+)/(\d+)\]")
LOSS = re.compile(r"\bloss:\s*([-+\w.]+)")
FAILURES = {"preparation_failed": "资产准备或模型探针失败", "stage_failed": "子任务退出异常",
            "interrupted": "队列已中断", "lease_finished": "预约窗口结束",
            "reservation_no_longer_usable": "预约已不可用"}


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def process_seconds(pid):
    if not isinstance(pid, int) or pid <= 0:
        return None
    proc = Path("/proc") / str(pid)
    try:
        if str(BASE / "repo/ext_train").encode() not in (proc / "cmdline").read_bytes():
            return None
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in {"Z", "X"}:
            return None
        import os
        return max(0, float(Path("/proc/uptime").read_text().split()[0])
                   - int(fields[19]) / os.sysconf("SC_CLK_TCK"))
    except (OSError, IndexError, ValueError):
        return None


def train_step(log):
    try:
        path = Path(log).resolve()
        if path.parent != (BASE / "logs").resolve():
            return None
        with path.open("rb") as fp:
            fp.seek(max(0, path.stat().st_size - 65536))
            lines = fp.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            match = STEP.search(line)
            if match:
                loss = LOSS.search(line)
                return [*(int(v) for v in match.groups()), loss.group(1) if loss else None]
    except (OSError, TypeError):
        pass
    return None


def gpu_metrics():
    try:
        result = subprocess.run([
            "nvidia-smi", "-i", "0,2", "--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8, check=True)
    except (OSError, subprocess.SubprocessError):
        return {}
    metrics = {}
    for line in result.stdout.splitlines():
        try:
            gpu, util, used, total, free = (int(value) for value in line.split(","))
            if total > 0:
                metrics[str(gpu)] = (util, used, total, free)
        except ValueError:
            continue
    return metrics


def remote_sample():
    logs = BASE / "logs"
    known = {name: read_json(logs / name) for name in (TEACHER, PAIRED, PROBES)}
    teacher, paired = known[TEACHER], known[PAIRED]
    if teacher.get("status") == "stage_running":
        match = CASE.search(teacher.get("stage", ""))
        if match:
            short = teacher["stage"].startswith("teacher_p0_")
            root = BASE / "teacher_evidence" / ("p0_r1" if short else "full_r1") / match.group()
            progress = read_json(root / "progress.json")
            if progress.get("identity"):
                teacher["units"] = (len(progress["scenes"]), 2 if short else progress["identity"]["scene_count"])
    now = datetime.now(UTC8)
    active = {}
    for path in sorted(logs.glob("*_state.json")):
        state = known[path.name] if path.name in known else read_json(path)
        gpu = state.get("gpu")
        if (state.get("schema") != "pdcat_reserved_queue_state_v1" or gpu not in LEASES
                or state.get("reservation_id") != LEASES[gpu][0] or state.get("status") != "stage_running"):
            continue
        key = str(gpu)
        if key not in active or state.get("updated_utc8", "") > active[key].get("updated_utc8", ""):
            state["age"] = process_seconds(state.get("pid"))
            if not state.get("stage", "").startswith("teacher_"):
                state["step"] = train_step(state.get("log"))
            active[key] = state
    paired["alive"] = process_seconds(paired.get("pid")) is not None
    return {"now": now.isoformat(), "metrics": gpu_metrics(), "active": active,
            "teacher": teacher, "paired": paired, "probes": known[PROBES],
            "pilots": {name: read_json(logs / name) for name in PILOT_STATES}}


def duration(seconds):
    if seconds is None:
        return "未取得"
    minutes, sec = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}小时{minutes:02d}分" if hours else f"{minutes}分{sec:02d}秒"


def setting(stage):
    match = CASE.search(stage)
    if match is None:
        return ""
    dataset = "ScanNet200" if match[1] == "sc200" else "ScanNet++"
    variant = re.search(r"_(C|AB|A|B)(?:_|$)", stage)
    arm = " " + variant[1] if variant else ""
    return f"{dataset} {match[2]}-shot 第{match[3]}折{arm}"


def fraction(done, total):
    return f"{done}/{total}（{100 * done / total:.1f}%）"


def remaining(history, label, now, done, total):
    points = history.setdefault(label, deque(maxlen=5))
    if points and done < points[-1][1]:
        points.clear()
    points.append((now, done))
    then, earlier = points[0]
    if done >= total:
        return "导出完毕，正在校验" if label.startswith("teacher_") else "正在收尾"
    if len(points) < 2 or done <= earlier:
        return "本阶段剩余估算中"
    seconds = (now - then).total_seconds() * (total - done) / (done - earlier)
    return "本阶段剩余约 " + duration(seconds)


def gpu_line(gpu, reading):
    if reading is None:
        return f"GPU {gpu} 利用率、整卡显存未取得"
    util, used, total, free = reading
    return (f"GPU {gpu} {util}% | 整卡显存 {used / 1024:.2f}/{total / 1024:.2f} GiB"
            f"（{100 * used / total:.1f}%），余 {free / 1024:.2f} GiB")


def display(sample, history):
    now = datetime.fromisoformat(sample["now"])
    stamp = now.strftime("[%H:%M:%S]")
    teacher, paired, probes = (sample[name] for name in ("teacher", "paired", "probes"))
    ready = len(paired.get("ready_cases", []))
    for gpu, (lease, start) in LEASES.items():
        key = str(gpu)
        active = sample["active"].get(key)
        pilot_state = next((state for state in sample.get("pilots", {}).values() if state.get("gpu") == gpu), None)
        if active:
            stage = active.get("stage", "")
            case = setting(stage)
            age = duration(active.get("age"))
            if stage.startswith("teacher_"):
                units = active.get("units")
                progress = "初始化 | 本阶段剩余估算中"
                if units:
                    done, total = units
                    progress = f"{fraction(done, total)} 场景或块 | {remaining(history, stage, now, done, total)}"
                status = f"{case} 教师缓存 | {progress} | 已用 {age}"
            else:
                step = active.get("step")
                is_probe = stage.startswith("model_probe_")
                if is_probe:
                    done = len(active.get("completed_stages", []))
                    total = active.get("stages_total", 8)
                    queue = f"本卡已通过 {fraction(done, total)} | {remaining(history, 'probe_queue_' + key, now, done, total)}"
                    status = f"模型探针 {case} | {queue}"
                else:
                    pilot_epochs = active.get("progress", {}).get("pilot_epochs", 0)
                    status = f"{pilot_epochs}轮短程 {case}" if pilot_epochs else f"参数训练 {case}"
                    total = active.get("stages_total", 0)
                    if total:
                        status += f" | 本卡已完成 {len(active.get('completed_stages', []))}/{total} 条"
                if step:
                    epoch, max_epoch, batch, batches, loss = step
                    if not is_probe:
                        max_epoch = active.get("progress", {}).get("pilot_epochs", 0) or max_epoch
                    part = f"轮 {epoch}，微批 {batch}（目标至少 4）" if is_probe else f"轮 {epoch}/{max_epoch}，微批 {batch}/{batches}"
                    status += f" | {part}" + (f"，损失 {loss}" if loss is not None else "")
                    if not is_probe:
                        status += " | " + remaining(history, stage, now, (epoch - 1) * batches + batch, max_epoch * batches)
                elif not is_probe:
                    status += " | 初始化，剩余估算中"
                status += f" | 已用 {age}"
        elif gpu == 0 and now < datetime.fromisoformat(GPU0_NOT_BEFORE):
            status = "本项目未启动 | 已协商让用至 14:00，之后确认空卡再接入"
        elif now < datetime.fromisoformat(start):
            status = f"本项目未启动 | 预约 #{lease} 将于 {start[11:16]} 生效"
        elif now >= datetime.fromisoformat(END):
            status = f"预约 #{lease} 已结束 | 未检测到本项目作业"
        elif pilot_state is not None:
            state_status = pilot_state.get("status")
            completed = len(pilot_state.get("completed_stages", []))
            total = pilot_state.get("stages_total", 4)
            if state_status == "completed":
                phase = "探针" if "input_probes" in pilot_state.get("scope", "") else "短程"
                status = f"本卡{phase} {completed}/{total} 条完成，等待其余设置"
            elif state_status == "waiting_for_agreed_handoff":
                status = "等待约定的 14:00 交接"
            elif state_status == "waiting_for_unoccupied_reserved_gpu":
                status = "等待卡上已有任务释放，不会强行占卡"
            elif state_status in FAILURES:
                status = "短程停止：" + FAILURES[state_status]
            else:
                status = f"短程队列等待启动，本卡已完成 {completed}/{total} 条"
        elif gpu == 2 and probes.get("status") == "completed":
            status = "单步模型探针 8/8 通过 | 未检测到正式训练"
        elif gpu == 2 and teacher.get("status") == "preparation_completed":
            status = f"教师缓存 4/4 完成 | 训练输入就绪 {fraction(ready, 4)}，等待探针"
        else:
            status = f"预约 #{lease} 时段内 | 未检测到本项目作业"
        print(f"{stamp} {status} | {gpu_line(gpu, sample['metrics'].get(key))}", flush=True)
    if paired.get("status") == "cpu_stage_running":
        stage = paired.get("stage", "")
        label = {"bank": "严格预算锚点建包", "reliability": "训练内可靠性拟合", "config": "生成冻结配置",
                 "inputs": "输入批次审计"}.get(stage.split("_", 1)[0], "资产准备")
        started = datetime.fromisoformat(paired["updated_utc8"])
        print(f"{stamp} CPU {setting(stage)} {label} | 就绪 {fraction(ready, 4)} | "
              f"已用 {duration((now - started).total_seconds())}，剩余估算中", flush=True)
    elif paired.get("status") == "waiting_for_teacher":
        print(f"{stamp} CPU 输入就绪 {fraction(ready, 4)} | 等待 {setting(paired.get('waiting_for', ''))} 缓存", flush=True)


def watch(once):
    payload = Path(__file__).read_bytes()
    remote = "python3 -I - --remote-sample --paired-state " + PAIRED + " --probes-state " + PROBES
    for name in PILOT_STATES:
        remote += " --pilot-state " + name
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "a800", remote]
    history = {}
    offline_since = None
    missing = ()
    while True:
        tick = time.monotonic()
        try:
            result = subprocess.run(command, input=payload, capture_output=True, timeout=22, check=True)
            sample = json.loads(result.stdout)
            display(sample, history)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            if offline_since is None:
                offline_since = tick
                print("实时快照暂不可用，将自动重连；这不代表训练停止。", flush=True)
            if once or tick - offline_since >= 45 * 60:
                print(f"监督未能取得快照（{type(exc).__name__}）；远端任务未被改动。", flush=True)
                return 2
        else:
            offline_since = None
            tracked = ([(state, "短程队列") for state in sample["pilots"].values()] if PILOT_STATES else
                       [(sample[name], label) for name, label in
                        (("teacher", "教师缓存"), ("probes", "模型探针"), ("paired", "配对准备"))])
            for state, label in tracked:
                status = state.get("status")
                if status in FAILURES:
                    rc = state.get("returncode")
                    print(f"{label}停止：{FAILURES[status]}" + (f"（退出码 {rc}）" if rc is not None else ""), flush=True)
                    return 2 if status.startswith("lease_") or status.startswith("reservation_") else 1
            absent = tuple(sorted(key for key, state in sample["active"].items() if state.get("age") is None))
            paired = sample["paired"]
            if (not PILOT_STATES and paired.get("status") in {"cpu_stage_running", "waiting_for_teacher", "waiting_for_teacher_gpu_release",
                                                             "gpu_model_probes_running"} and not paired.get("alive")):
                absent += ("CPU",)
            if set(absent) & set(missing):
                print("异常：连续两次未找到状态记录中的任务进程；监督只读，未停止任何作业。", flush=True)
                return 1
            missing = absent
            if PILOT_STATES:
                if (all(state.get("status") == "completed" for state in sample["pilots"].values())
                        and len(sample["pilots"]) == len(PILOT_STATES) and not sample["active"]):
                    if all("input_probes" in state.get("scope", "") for state in sample["pilots"].values()):
                        print("四格 C/B 新数据管线单步探针完成，等待短程训练交接。", flush=True)
                    else:
                        print("四格 C/B 八轮短程全部完成；正式 benchmark 指标尚待确认。", flush=True)
                    return 0
            elif ((paired.get("status") == "model_input_probes_completed" or sample["probes"].get("status") == "completed")
                    and sample["teacher"].get("status") == "preparation_completed" and not sample["active"]):
                print("监督范围完成：四格教师缓存与 8/8 单步模型探针通过；尚未产生正式指标。", flush=True)
                return 0
            if once:
                return 0
        time.sleep(max(0, 60 - (time.monotonic() - tick)))


def main():
    global PAIRED, PROBES, PILOT_STATES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--paired-state", default=PAIRED)
    parser.add_argument("--probes-state", default=PROBES)
    parser.add_argument("--pilot-state", action="append", default=[])
    parser.add_argument("--remote-sample", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in (args.paired_state, args.probes_state, *args.pilot_state):
        if re.fullmatch(r"[A-Za-z0-9_-]+_state[.]json", name) is None:
            parser.error("state must be a filename inside the isolated log directory")
    PAIRED, PROBES = args.paired_state, args.probes_state
    PILOT_STATES = tuple(args.pilot_state)
    if args.remote_sample:
        print(json.dumps(remote_sample()))
        return 0
    return watch(args.once)


if __name__ == "__main__":
    sys.exit(main())
