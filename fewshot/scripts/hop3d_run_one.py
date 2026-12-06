#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "HOP3D"
OUT = ROOT / "results" / "hop3d_libra_compare_20260626"
LOGS = OUT / "logs"
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"


OOM_PAT = re.compile(
    r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemory|out of memory|CUBLAS_STATUS_ALLOC_FAILED",
    re.I,
)
ITER_PAT = re.compile(r"Train:\s*\[(\d+)/(\d+)\]\[(\d+)/(\d+)\]")
FINAL_PATTERNS = [
    re.compile(
        r"Eval result: Final mIoU/Base_IoU/Novel_IoU/HM_IoU\s+([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
    ),
    re.compile(
        r"Val result: mIoU/Base_IoU/Novel_IoU/HM_IoU\s+([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
    ),
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_tail(path: Path, n: int = 20000) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    return data[-n:]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def append_csv(path: Path, header: list[str], row: list[object]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def gpu_state(gpu_ids: str) -> str:
    proc = run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
            "-i",
            gpu_ids,
        ]
    )
    apps = proc.stdout.strip()
    util = run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            gpu_ids,
        ]
    ).stdout.strip()
    return f"apps=[{apps}] gpu=[{util}]"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def latest_iter(text: str) -> tuple[int, int, int, int] | None:
    matches = list(ITER_PAT.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    return tuple(int(m.group(i)) for i in range(1, 5))


def parse_metrics(text: str) -> tuple[float, float, float, float] | None:
    for pat in FINAL_PATTERNS:
        matches = list(pat.finditer(text))
        if matches:
            vals = tuple(float(x) for x in matches[-1].groups())
            return vals
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scannet200")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--split", default="regis1")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--w-orth", required=True)
    parser.add_argument("--gpu", default="6,7")
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--verify-timeout", type=int, default=900)
    parser.add_argument("--poll", type=int, default=60)
    parser.add_argument("--chunk-points", type=int, default=2048)
    parser.add_argument("--chunk-classes", type=int, default=16)
    parser.add_argument("--cuda-alloc-conf", default="")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()

    LOGS.mkdir(parents=True, exist_ok=True)
    run_id = f"hop3d_formal_{args.dataset}_k{args.shot}_{args.split}_{args.candidate}_20260626"
    exp_name = f"codex_formal_phase2_{args.dataset}_k{args.shot}_{args.split}_{args.candidate}_20260626"
    log_path = LOGS / f"{run_id}.train.out"
    pid_path = LOGS / f"{run_id}.pid"
    exit_path = LOGS / f"{run_id}.exit"
    start_path = LOGS / f"{run_id}.start"
    end_path = LOGS / f"{run_id}.end"

    if pid_path.exists() and pid_alive(int(pid_path.read_text().strip() or "0")):
        print(f"already_running pid={pid_path.read_text().strip()} log={log_path}")
        return 0

    cmd = [
        "sh",
        "scripts/train.sh",
        "-p",
        PYTHON,
        "-d",
        args.dataset,
        "-c",
        args.config_name,
        "-n",
        exp_name,
        "-g",
        str(args.num_gpus),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["HOP3D_FORWARD_CHUNK_POINTS"] = str(args.chunk_points)
    env["HOP3D_FORWARD_CHUNK_CLASSES"] = str(args.chunk_classes)
    env["HOP3D_HEAD_CHUNK_CLASSES"] = str(args.chunk_classes)
    if args.cuda_alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = args.cuda_alloc_conf
    else:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONUNBUFFERED"] = "1"

    start = time.time()
    start_iso = utc()
    start_path.write_text(start_iso, encoding="utf-8")
    quoted = " ".join(shlex.quote(x) for x in cmd)
    command_str = (
        f"CUDA_VISIBLE_DEVICES={args.gpu} "
        f"HOP3D_FORWARD_CHUNK_POINTS={args.chunk_points} "
        f"HOP3D_FORWARD_CHUNK_CLASSES={args.chunk_classes} "
        f"HOP3D_HEAD_CHUNK_CLASSES={args.chunk_classes} "
        f"PYTORCH_CUDA_ALLOC_CONF={args.cuda_alloc_conf or '<unset>'} {quoted}"
    )
    with log_path.open("ab") as f:
        f.write(f"\n===== {start_iso} START {run_id} =====\n{command_str}\n".encode())
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    print(f"launched run_id={run_id} pid={proc.pid} log={log_path}")

    first_iter = None
    last_iter = None
    last_iter_change = time.time()
    while time.time() - start < args.verify_timeout:
        text = read_tail(log_path)
        if OOM_PAT.search(text):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            exit_path.write_text("oom_during_verify", encoding="utf-8")
            print("oom_detected_during_verify")
            print("\n".join(text.splitlines()[-100:]))
            return 2
        it = latest_iter(text)
        if it:
            if first_iter is None:
                first_iter = it
            if it != last_iter:
                last_iter = it
                last_iter_change = time.time()
        gpu = gpu_state(args.gpu)
        gpu_has_load = bool(re.search(r",\s*[1-9][0-9]*\s*,\s*[0-9]+,\s*[0-9]+", gpu))
        if first_iter and time.time() - last_iter_change < max(20, args.poll * 2) and gpu_has_load:
            print(f"verified_training pid={proc.pid} iter={last_iter} gpu_apps={gpu}")
            break
        if proc.poll() is not None:
            code = proc.returncode
            exit_path.write_text(str(code), encoding="utf-8")
            print(f"process_exited_during_verify exit={code}")
            print("\n".join(text.splitlines()[-100:]))
            return code or 1
        time.sleep(min(30, args.poll))
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        exit_path.write_text("no_real_iteration_within_verify_timeout", encoding="utf-8")
        print("no_real_iteration_within_verify_timeout")
        print("\n".join(read_tail(log_path).splitlines()[-100:]))
        return 3

    if not args.wait:
        return 0

    while proc.poll() is None:
        text = read_tail(log_path)
        if OOM_PAT.search(text):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            exit_path.write_text("oom", encoding="utf-8")
            print("oom_detected")
            print("\n".join(text.splitlines()[-100:]))
            return 2
        it = latest_iter(text)
        gpu = gpu_state(args.gpu)
        print(f"[wait] {utc()} pid={proc.pid} iter={it} gpu_apps={gpu}", flush=True)
        time.sleep(args.poll)

    code = proc.returncode
    end_iso = utc()
    end_path.write_text(end_iso, encoding="utf-8")
    exit_path.write_text(str(code), encoding="utf-8")
    elapsed = time.time() - start
    gpu_hours = elapsed * args.num_gpus / 3600.0
    status = "success" if code == 0 else "failed"
    text = read_tail(log_path, 200000)
    metrics = parse_metrics(text)
    exp_model = REPO / "exp" / args.dataset / exp_name / "model"
    ckpt = exp_model / f"{args.split}_model_last.pth"
    if not ckpt.exists():
        ckpt = exp_model / "model_last.pth"

    append_csv(
        OUT / "run_manifest_formal.csv",
        [
            "run_id",
            "method",
            "dataset",
            "shot",
            "split",
            "candidate",
            "phase",
            "command",
            "pid",
            "gpu",
            "start_time_utc",
            "end_time_utc",
            "elapsed_seconds",
            "exit_code",
            "status",
            "checkpoint",
            "log",
            "reused_or_new",
            "deployable_or_analysis",
            "notes",
        ],
        [
            run_id,
            "HOP3D",
            args.dataset,
            args.shot,
            args.split,
            args.candidate,
            "phase2_train_eval",
            command_str,
            proc.pid,
            args.gpu,
            start_iso,
            end_iso,
            f"{elapsed:.3f}",
            code,
            status,
            str(ckpt),
            str(log_path),
            "new",
            "analysis",
            f"w_orth={args.w_orth}; chunk_points={args.chunk_points}; chunk_classes={args.chunk_classes}",
        ],
    )
    append_csv(
        OUT / "gpu_hours_formal.csv",
        ["run_id", "method", "dataset", "shot", "split", "candidate", "phase", "gpu_count", "elapsed_seconds", "gpu_hours", "source"],
        [run_id, "HOP3D", args.dataset, args.shot, args.split, args.candidate, "phase2_train_eval", args.num_gpus, f"{elapsed:.3f}", f"{gpu_hours:.6f}", str(log_path)],
    )
    if metrics:
        miou, base, novel, hm = metrics
        append_csv(
            OUT / "metrics_per_candidate_formal.csv",
            ["run_id", "method", "dataset", "shot", "split", "candidate", "mIoU", "base_mIoU", "novel_mIoU", "HM", "metric_source", "deployable_or_analysis"],
            [run_id, "HOP3D", args.dataset, args.shot, args.split, args.candidate, miou, base, novel, hm, str(log_path), "analysis"],
        )
        print(f"metrics mIoU={miou} base={base} novel={novel} HM={hm}")
    else:
        print("metrics_not_found_in_log")

    print(f"finished status={status} exit={code} elapsed_s={elapsed:.1f} gpu_hours={gpu_hours:.4f}")
    return int(code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
