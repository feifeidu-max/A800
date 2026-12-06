#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import signal
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPO_NAME = "gfs-vl-rcpl-incremental-exp"
REMOTE_PY = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
FINAL_RE = re.compile(
    r"(?:Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
    r"|Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/)"
)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm_regis(value: object) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text if text.startswith("regis") else f"regis{text}"


def read_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path)
    return pd.DataFrame()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    fields = list(row.keys())
    if exists:
        try:
            with path.open("r", newline="", encoding="utf-8") as f:
                header = next(csv.reader(f))
            fields = header
        except Exception:
            pass
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def exp_name(cid: str, stage: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", cid)
    if len(safe) > 120:
        safe = safe[:95] + "_" + str(abs(hash(cid)) % 10_000_000)
    return f"strict_active200_{stage}_{safe}"


def attempt_dir(root: Path, dataset: str, exp: str) -> Path:
    return root / REPO_NAME / "exp" / dataset / f"{exp}_attempt01_bs12_chunk32768"


def ckpt_path(root: Path, dataset: str, exp: str, split: str) -> Path:
    return attempt_dir(root, dataset, exp) / "model" / f"{split}_model_last.pth"


def train_log(root: Path, dataset: str, exp: str) -> Path:
    return attempt_dir(root, dataset, exp) / "train.log"


def build_train_cmd(root: Path, row: pd.Series, gpu: int, epoch: int, stage: str, resume_from: str = "") -> list[str]:
    dataset = str(row["dataset"])
    split = norm_regis(row["split"])
    exp = exp_name(str(row["candidate_id"]), stage)
    cmd = [
        sys.executable,
        "scripts/auto_resume_train.py",
        "--dataset", dataset,
        "--config", str(row["config"]),
        "--exp-name", exp,
        "--gpu", str(gpu),
        "--num-gpus", "1",
        "--python", REMOTE_PY,
        "--bs-list", "12",
        "--regis", split,
        "--option", f"regis_train_list=[{split}]",
        "--option", f"backbone_weight={root}/exp/{dataset}/ptv3_bk/model/model_best.pth",
        "--option", f"epoch={epoch}",
        "--option", f"eval_epoch={epoch}",
        "--option", "batch_size=12",
        "--option", "batch_size_val=1",
        "--option", "batch_size_test=1",
        "--option", "num_worker=0",
        "--option", f"seed={int(float(row['seed']))}",
        "--poll-seconds", "30",
        "--max-attempts", "1",
        "--no-auto-speedup-on-idle",
        "--no-epoch-rebatch",
        "--rcpl-chunk-list", "32768",
    ]
    if resume_from:
        cmd[cmd.index("--exp-name") + 2:cmd.index("--exp-name") + 2] = ["--resume-from", resume_from]
    return cmd


def build_diag_cmd(root: Path, out_dir: Path, row: pd.Series, gpu: int, short_ckpt: Path, short_log: Path) -> list[str]:
    cid = str(row["candidate_id"])
    art = out_dir / "artifacts" / cid
    ref_ckpt = str(row.get("reference_checkpoint", ""))
    ref_log = str(row.get("reference_log", "")) or ref_ckpt.replace("/model/" + norm_regis(row["split"]) + "_model_last.pth", "/train.log")
    return [
        REMOTE_PY,
        "tools/meta_router/extract_active_5ep_pair_diag.py",
        "--candidate-id", cid,
        "--dataset", str(row["dataset"]),
        "--split", norm_regis(row["split"]),
        "--candidate-config", str(row["config"]),
        "--candidate-weight", str(short_ckpt),
        "--candidate-log", str(short_log),
        "--reference-config", "semseg-pt-v3m1-0-gfsregistrain_k5",
        "--reference-weight", ref_ckpt,
        "--reference-log", ref_log,
        "--max-val-batches", str(int(float(row.get("max_val_batches", 12) or 12))),
        "--device", "cuda",
        "--output-json", str(art / "pair_diag_5ep.json"),
    ]


def parse_final_metric(path: Path) -> tuple[float, float, float, float] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    matches = FINAL_RE.findall(text)
    if not matches:
        return None
    last = matches[-1]
    if last[0]:
        return tuple(float(x) for x in last[:4])
    return tuple(float(x) for x in last[4:8])


def nvidia_rows(gpus: list[int]) -> list[dict]:
    gpuq = subprocess.run([
        "nvidia-smi",
        f"--id={','.join(map(str, gpus))}",
        "--query-gpu=index,uuid,pci.bus_id,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, capture_output=True, check=False).stdout.strip().splitlines()
    uuid_to_gpu = {}
    bus_to_gpu = {}
    util = {}
    for line in gpuq:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5:
            uuid_to_gpu[p[1]] = int(p[0])
            bus_to_gpu[p[2]] = int(p[0])
            util[int(p[0])] = {"utilization": int(p[3]), "memory_total_used": int(p[4])}
    apps = subprocess.run([
        "nvidia-smi",
        "--query-compute-apps=pid,used_memory,gpu_uuid,gpu_bus_id",
        "--format=csv,noheader,nounits",
    ], text=True, capture_output=True, check=False).stdout.strip().splitlines()
    rows = []
    for line in apps:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 4:
            gpu = uuid_to_gpu.get(p[2], bus_to_gpu.get(p[3]))
            if gpu in gpus:
                rows.append({"gpu": gpu, "pid": int(p[0]), "memory_mib": int(float(p[1])), **util.get(gpu, {})})
    return rows


def gpu_status(gpu: int) -> dict:
    out = subprocess.run([
        "nvidia-smi",
        f"--id={gpu}",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True, capture_output=True, check=False).stdout.strip()
    if not out:
        return {"gpu": gpu, "memory_total_used": 0, "utilization": 0}
    p = [x.strip() for x in out.splitlines()[0].split(",")]
    try:
        return {"gpu": int(p[0]), "memory_total_used": int(p[1]), "utilization": int(p[2])}
    except Exception:
        return {"gpu": gpu, "memory_total_used": 0, "utilization": 0}


def ps_cmd(pid: int) -> str:
    return subprocess.run(["ps", "-p", str(pid), "-o", "cmd="], text=True, capture_output=True, check=False).stdout.strip()


def matching_train_pids(exp: str) -> list[tuple[int, str]]:
    out = subprocess.run(["ps", "-eo", "pid=,cmd="], text=True, capture_output=True, check=False).stdout
    rows: list[tuple[int, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        first, _, cmd = line.partition(" ")
        try:
            pid = int(first)
        except ValueError:
            continue
        if exp in cmd and ("tools/train.py" in cmd or "auto_resume_train.py" in cmd):
            rows.append((pid, cmd))
    return rows


def active_strict_counts(gpus: list[int]) -> dict[int, int]:
    counts = {gpu: 0 for gpu in gpus}
    seen: set[str] = set()
    out = subprocess.run(["ps", "-eo", "cmd="], text=True, capture_output=True, check=False).stdout
    for cmd in out.splitlines():
        if "strict_active200_" not in cmd or "auto_resume_train.py" not in cmd:
            continue
        gpu_match = re.search(r"--gpu\s+(\d+)", cmd)
        exp_match = re.search(r"--exp-name\s+(strict_active200_[^\s]+)", cmd)
        if not gpu_match or not exp_match:
            continue
        gpu = int(gpu_match.group(1))
        exp = exp_match.group(1)
        if gpu in counts and exp not in seen:
            seen.add(exp)
            counts[gpu] += 1
    return counts


def log_progressing(path: Path, since_size: int) -> bool:
    if not path.is_file():
        return False
    stat = path.stat()
    if stat.st_size <= 0:
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")[-20000:].lower()
    has_train_text = any(token in text for token in ["epoch", "iter", "loss", "train", "hooks will be executed"])
    # Some Pointcept logs are created before the first epoch line appears and
    # then advance through external stdout/checkpoint writes. Treat a newly
    # updated non-empty train.log as log activity, but still require the
    # matching PID and GPU memory in confirm_load().
    recently_updated = time.time() - stat.st_mtime < 180
    return (stat.st_size > since_size and (has_train_text or recently_updated)) or (has_train_text and recently_updated)


def confirm_load(out_dir: Path, row: pd.Series, stage: str, gpu: int, log_path: Path, before_size: int) -> bool:
    cid = str(row["candidate_id"])
    exp = exp_name(cid, stage)
    matched = False
    notes = []
    pid = ""
    mem = 0
    util = 0
    for _ in range(8):
        time.sleep(15)
        gstat = gpu_status(gpu)
        for proc_pid, cmd in matching_train_pids(exp):
            if f"--gpu {gpu}" not in cmd:
                continue
            pid = proc_pid
            mem = int(gstat.get("memory_total_used", 0))
            util = int(gstat.get("utilization", 0))
            if mem > 1024 and log_progressing(log_path, before_size):
                matched = True
                break
        if matched:
            break
        notes.append("waiting_for_pid_memory_log_progress")
    append_row(out_dir / "gpu_load_checks.csv", {
        "candidate_id": cid,
        "stage": stage,
        "gpu": gpu,
        "pid": pid,
        "memory_mib": mem,
        "utilization": util,
        "log_path": str(log_path),
        "checkpoint_path": str(ckpt_path(ROOT, str(row["dataset"]), exp_name(cid, stage), norm_regis(row["split"]))),
        "load_confirmed": matched,
        "check_time": now(),
        "notes": ";".join(notes) if notes else "confirmed",
    })
    return matched


def kill_exp(exp: str) -> None:
    for pid, _cmd in matching_train_pids(exp):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(5)
    for pid, _cmd in matching_train_pids(exp):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def wait_for_stage_completion(
    *,
    exp: str,
    ckpt: Path,
    log_path: Path,
    expect_metric: bool,
    poll_seconds: int = 60,
    stale_minutes: int = 60,
) -> str:
    """Wait for one candidate stage, not for the whole GPU to become idle."""
    last_size = log_path.stat().st_size if log_path.is_file() else 0
    last_change = time.time()
    while True:
        if ckpt.is_file():
            if not expect_metric or parse_final_metric(log_path) is not None:
                return "complete"
        procs = matching_train_pids(exp)
        if not procs:
            if ckpt.is_file() and (not expect_metric or parse_final_metric(log_path) is not None):
                return "complete"
            return "stopped_missing_artifact"
        size = log_path.stat().st_size if log_path.is_file() else 0
        if size > last_size:
            last_size = size
            last_change = time.time()
        if time.time() - last_change > stale_minutes * 60:
            return "stale_log_no_progress"
        time.sleep(poll_seconds)


def run_wait(gpu: int) -> int:
    cmd = [
        sys.executable,
        "scripts/wait_remote_experiment.py",
        "--host", "800",
        "--root", str(ROOT),
        "--gpu-ids", str(gpu),
        "--interval", "60",
        "--idle-confirmations", "1",
        "--gpu-idle-exits",
        "--gpu-load-blocks",
        "--oom-exits",
    ]
    try:
        rc = subprocess.run(cmd, cwd=ROOT, check=False, timeout=30).returncode
    except subprocess.TimeoutExpired:
        rc = 124
    if rc == 0:
        return 0
    # When this supervisor itself runs on the remote host, the SSH alias may not
    # be available from remote->remote. Keep a blocking, non-busy fallback here;
    # the outer Codex launcher still invokes wait_remote_experiment.py locally
    # after load confirmation.
    idle_seen = 0
    while idle_seen < 1:
        time.sleep(60)
        rows = nvidia_rows([gpu])
        active = any(r.get("memory_mib", 0) > 1024 for r in rows)
        idle_seen = 0 if active else idle_seen + 1
    return rc


def materialize_old_records(out_dir: Path, target_cols: list[str]) -> int:
    old = read_csv(ROOT / "outputs/meta_router/active_5ep20ep/main_train_active.csv")
    if old.empty:
        write_csv(pd.DataFrame(columns=target_cols), out_dir / "main_train_active_v2.csv")
        return 0
    old = old.copy()
    old["strict_active_pair"] = True
    old["usable_for_5ep20ep"] = True
    old["train_eligibility"] = "main_train"
    old["source_type"] = "existing_strict_active"
    write_csv(old, out_dir / "main_train_active_v2.csv")
    write_csv(pd.DataFrame(columns=old.columns), out_dir / "new_strict_active_records.csv")
    return len(old)


def make_record(row: pd.Series, diag: dict, metric: tuple[float, float, float, float], full_ckpt: Path, full_log: Path) -> dict:
    miou, base, novel, hm = metric
    ref_hm = float(row["reference_HM"])
    ref_base = float(row["reference_Base"])
    full_gpu = float(row.get("full_candidate_gpu_hours", 0) or 0)
    delta_hm = hm - ref_hm
    base_drop = max(0.0, ref_base - base)
    utility = delta_hm - 0.001 * full_gpu - 0.25 * base_drop
    rec = row.to_dict()
    mapping = {
        "delta_novel_mass_5ep": diag.get("delta_novel_mass"),
        "delta_entropy_5ep": diag.get("delta_entropy"),
        "delta_abs_margin_5ep": diag.get("delta_abs_margin"),
        "base_to_novel_ratio_5ep": diag.get("base_to_novel_ratio"),
        "high_conf_base_flip_ratio_5ep": diag.get("high_conf_base_flip_ratio"),
        "disagreement_ratio_5ep": diag.get("disagreement_ratio"),
        "candidate_HM_5ep": diag.get("candidate_HM_5ep"),
        "candidate_Base_5ep": diag.get("candidate_Base_5ep"),
        "candidate_Novel_5ep": diag.get("candidate_Novel_5ep"),
        "candidate_mIoU_5ep": diag.get("candidate_mIoU_5ep"),
        "candidate_mIoU_20ep": miou,
        "candidate_Base_20ep": base,
        "candidate_Novel_20ep": novel,
        "candidate_HM_20ep": hm,
        "delta_HM_20ep": delta_hm,
        "base_drop_20ep": base_drop,
        "utility_20ep": utility,
        "y_improve_20ep": int(delta_hm > 0.002),
        "budget_tier_label": 2 if utility > 0.01 else (1 if utility > 0 else 0),
        "checkpoint_5ep_path": diag.get("candidate_checkpoint_5ep", ""),
        "checkpoint_20ep_path": str(full_ckpt),
        "log_path": str(full_log),
        "strict_active_pair": True,
        "usable_for_5ep20ep": True,
        "train_eligibility": "main_train",
        "source_type": "strict_active_200_new",
        "run_status": "success",
    }
    rec.update(mapping)
    return rec


def run_candidate(row: pd.Series, out_dir: Path, gpu: int, dry_run: bool = False) -> tuple[str, str]:
    cid = str(row["candidate_id"])
    art = out_dir / "artifacts" / cid
    art.mkdir(parents=True, exist_ok=True)
    (art / "queue_row.json").write_text(json.dumps(row.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    dataset = str(row["dataset"])
    split = norm_regis(row["split"])
    short_exp = exp_name(cid, "short5")
    full_exp = exp_name(cid, "full20")
    short_ckpt = ckpt_path(ROOT, dataset, short_exp, split)
    short_log = train_log(ROOT, dataset, short_exp)
    full_ckpt = ckpt_path(ROOT, dataset, full_exp, split)
    full_log = train_log(ROOT, dataset, full_exp)

    if dry_run:
        checks = {
            "config_name": str(row["config"]),
            "reference_checkpoint_exists": Path(str(row.get("reference_checkpoint", ""))).is_file(),
            "backbone_exists": (ROOT / "exp" / dataset / "ptv3_bk/model/model_best.pth").is_file(),
            "gpu": gpu,
        }
        (art / "dry_run_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
        if not checks["reference_checkpoint_exists"] or not checks["backbone_exists"]:
            return cid, "dry_run_failed"
        return cid, "dry_run_ok"

    if not short_ckpt.is_file():
        before = short_log.stat().st_size if short_log.is_file() else 0
        cmd = build_train_cmd(ROOT, row, gpu, 5, "short5")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        proc = subprocess.Popen(cmd, cwd=ROOT / REPO_NAME, env=env, start_new_session=True)
        if not confirm_load(out_dir, row, "short5", gpu, short_log, before):
            kill_exp(short_exp)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                pass
            return cid, "failed_no_confirmed_gpu_load_short5"
        stage_state = wait_for_stage_completion(exp=short_exp, ckpt=short_ckpt, log_path=short_log, expect_metric=False)
        rc = proc.wait()
        if not short_ckpt.is_file():
            return cid, f"failed_short5_{stage_state}_rc{rc}"

    diag_path = art / "pair_diag_5ep.json"
    if not diag_path.is_file():
        cmd = build_diag_cmd(ROOT, out_dir, row, gpu, short_ckpt, short_log)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        rc = subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode
        if rc != 0 or not diag_path.is_file():
            return cid, f"failed_diag_rc{rc}"
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    diag["candidate_checkpoint_5ep"] = str(short_ckpt)

    if not full_ckpt.is_file():
        before = full_log.stat().st_size if full_log.is_file() else 0
        cmd = build_train_cmd(ROOT, row, gpu, 20, "full20", resume_from=str(short_ckpt))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        proc = subprocess.Popen(cmd, cwd=ROOT / REPO_NAME, env=env, start_new_session=True)
        if not confirm_load(out_dir, row, "full20", gpu, full_log, before):
            kill_exp(full_exp)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                pass
            return cid, "failed_no_confirmed_gpu_load_full20"
        stage_state = wait_for_stage_completion(exp=full_exp, ckpt=full_ckpt, log_path=full_log, expect_metric=True)
        rc = proc.wait()
        if not full_ckpt.is_file():
            return cid, f"failed_full20_{stage_state}_rc{rc}"

    metric = parse_final_metric(full_log)
    if metric is None:
        return cid, "failed_missing_20ep_metric"
    record = make_record(row, diag, metric, full_ckpt, full_log)
    pd.DataFrame([record]).to_csv(art / "strict_record.csv", index=False)
    return cid, "success"


def current_count(out_dir: Path) -> int:
    df = read_csv(out_dir / "main_train_active_v2.csv")
    return 0 if df.empty else len(df)


def append_success(out_dir: Path, cid: str) -> None:
    rec_path = out_dir / "artifacts" / cid / "strict_record.csv"
    if not rec_path.is_file():
        return
    rec = pd.read_csv(rec_path)
    main = read_csv(out_dir / "main_train_active_v2.csv")
    new = read_csv(out_dir / "new_strict_active_records.csv")
    main = pd.concat([main, rec], ignore_index=True, sort=False).drop_duplicates("candidate_id", keep="last")
    new = pd.concat([new, rec], ignore_index=True, sort=False).drop_duplicates("candidate_id", keep="last")
    write_csv(main, out_dir / "main_train_active_v2.csv")
    write_csv(new, out_dir / "new_strict_active_records.csv")


def write_report(out_dir: Path, target_total: int) -> None:
    main = read_csv(out_dir / "main_train_active_v2.csv")
    status = read_csv(out_dir / "strict_active_200_status.csv")
    fail = read_csv(out_dir / "strict_active_200_failures.csv")
    lines = [
        "# strict active 200 数据扩展报告",
        "",
        f"- 目标：为 learned meta-router v2 生成最严格 same-run 5ep->20ep 监督数据，不训练 learned router。",
        f"- 最终 main_train_active_v2 行数：{len(main)} / {target_total}。",
        f"- 原 strict active 保留：{(main.get('source_type', pd.Series(dtype=str)).astype(str) == 'existing_strict_active').sum() if not main.empty else 0}。",
        f"- 新增 strict active：{(main.get('source_type', pd.Series(dtype=str)).astype(str) == 'strict_active_200_new').sum() if not main.empty else 0}。",
        f"- 成功/失败/状态记录：status={len(status)}, failures={len(fail)}。",
        "- GPU 边界：脚本只允许 GPU6/7，按每卡最多 2 个 slot、全局最多 4 个 candidate chain 调度；每个训练命令显式设置 CUDA_VISIBLE_DEVICES 与 --gpu。",
        "- 等待边界：每个训练 stage 先确认 PID、显存、日志推进后才调用 wait_remote_experiment.py；未确认负载的任务不会进入阻塞等待。",
    ]
    if not main.empty:
        for col in ["dataset", "shot", "split", "family"]:
            if col in main.columns:
                lines.append(f"- {col} 覆盖：{main[col].astype(str).value_counts().to_dict()}")
    if len(main) >= target_total:
        lines.append("- 结论：可以进入 learned router v2 训练。")
    else:
        lines.append("- 结论：尚未达到 200 条；若主队列与 reserve 均耗尽，需要补充候选模板或修复失败链路。")
    (out_dir / "strict_active_200_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--reserve-queue", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-total", type=int, default=200)
    ap.add_argument("--max-concurrent", type=int, default=4)
    ap.add_argument("--gpus", default="6,7")
    ap.add_argument("--per-gpu-slots", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if sorted(gpus) != [6, 7]:
        raise SystemExit("only --gpus 6,7 is allowed")
    if args.max_concurrent > 4 or args.per_gpu_slots > 2:
        raise SystemExit("max concurrency boundary exceeded")

    queue = read_csv(args.queue if args.queue.is_absolute() else ROOT / args.queue)
    reserve = read_csv(args.reserve_queue if args.reserve_queue.is_absolute() else ROOT / args.reserve_queue)
    if queue.empty:
        raise SystemExit("empty queue")

    if args.dry_run:
        rows = queue[queue["queue_role"].astype(str) != "existing_strict"].head(12)
        results = [run_candidate(r, out_dir, int(r.get("recommended_gpu", 6)), dry_run=True) for _, r in rows.iterrows()]
        pd.DataFrame([{"candidate_id": c, "status": s, "time": now()} for c, s in results]).to_csv(out_dir / "strict_active_200_dry_run.csv", index=False)
        print(json.dumps({"dry_run_rows": len(results), "failed": [x for x in results if x[1] != "dry_run_ok"]}, ensure_ascii=False, indent=2))
        return 0 if all(s == "dry_run_ok" for _, s in results) else 2

    if not args.resume or not (out_dir / "main_train_active_v2.csv").is_file():
        materialize_old_records(out_dir, [])

    pending = queue[queue["queue_role"].astype(str) != "existing_strict"].copy()
    if not reserve.empty:
        pending = pd.concat([pending, reserve], ignore_index=True, sort=False)
    done_ids = set(read_csv(out_dir / "main_train_active_v2.csv").get("candidate_id", pd.Series(dtype=str)).astype(str))
    pending = pending[~pending["candidate_id"].astype(str).isin(done_ids)].copy()
    pending = pending.sort_values(["queue_role", "queue_rank"])

    gpu_slots = {6: 0, 7: 0}
    futures = {}
    retry_count: dict[str, int] = {}
    pending_rows = deque([r for _, r in pending.iterrows()])

    with ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        while current_count(out_dir) < args.target_total:
            launched = False
            while len(futures) < args.max_concurrent:
                external_slots = active_strict_counts(gpus)
                own_slots = {gpu: 0 for gpu in gpus}
                for _fut, (_cid, fut_gpu, _row) in futures.items():
                    own_slots[fut_gpu] = own_slots.get(fut_gpu, 0) + 1
                effective_slots = {
                    gpu: min(args.per_gpu_slots, max(external_slots.get(gpu, 0), own_slots.get(gpu, 0)))
                    for gpu in gpus
                }
                if all(effective_slots.get(gpu, 0) >= args.per_gpu_slots for gpu in gpus):
                    break
                try:
                    row = pending_rows.popleft()
                except IndexError:
                    break
                gpu = int(row.get("recommended_gpu", 6))
                if gpu not in effective_slots:
                    gpu = 6 if effective_slots[6] <= effective_slots[7] else 7
                if effective_slots[gpu] >= args.per_gpu_slots:
                    gpu = 7 if gpu == 6 else 6
                if effective_slots[gpu] >= args.per_gpu_slots:
                    pending_rows.appendleft(row)
                    break
                gpu_slots[gpu] += 1
                fut = ex.submit(run_candidate, row, out_dir, gpu, False)
                futures[fut] = (str(row["candidate_id"]), gpu, row)
                append_row(out_dir / "strict_active_200_status.csv", {"candidate_id": row["candidate_id"], "status": "submitted", "gpu": gpu, "time": now()})
                launched = True
            if not futures:
                if pending_rows and any(active_strict_counts(gpus).get(gpu, 0) > 0 for gpu in gpus):
                    time.sleep(60)
                    continue
                break
            done, _ = wait(futures.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                cid, gpu, row = futures.pop(fut)
                gpu_slots[gpu] -= 1
                try:
                    _, status = fut.result()
                except Exception as exc:
                    status = f"failed_exception:{exc}"
                append_row(out_dir / "strict_active_200_status.csv", {"candidate_id": cid, "status": status, "gpu": gpu, "time": now()})
                if status == "success":
                    append_success(out_dir, cid)
                else:
                    retry_count[cid] = retry_count.get(cid, 0) + 1
                    append_row(out_dir / "strict_active_200_failures.csv", {"candidate_id": cid, "status": status, "retry_count": retry_count[cid], "time": now()})
                    if retry_count[cid] <= 1:
                        pending_rows.appendleft(row)
            write_report(out_dir, args.target_total)
            if not launched and not futures and current_count(out_dir) < args.target_total:
                break

    write_report(out_dir, args.target_total)
    return 0 if current_count(out_dir) >= args.target_total else 3


if __name__ == "__main__":
    raise SystemExit(main())
