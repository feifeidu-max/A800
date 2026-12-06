#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
OUT = ROOT / "results" / "gw_ptv3_libra_compare_20260627"
LOG_DIR = OUT / "logs"
PY = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
GPUS = "4,5,6,7"
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)


def log(msg: str) -> None:
    print(time.strftime("%F %T"), msg, flush=True)


def run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log("RUN " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, text=True, capture_output=True, check=False)
    if proc.stdout:
        print(proc.stdout[-12000:], flush=True)
    if proc.stderr:
        print(proc.stderr[-12000:], flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {' '.join(cmd)}")
    return proc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def env_for_libra(shot: int) -> dict[str, str]:
    e = os.environ.copy()
    e.update(
        {
            "CUDA_VISIBLE_DEVICES": GPUS,
            "LIBRA3D_FORMAL_SHOT": str(shot),
            "LIBRA3D_FORMAL_DATASET": "scannetpp",
            "LIBRA3D_FORMAL_SPLIT": "regis1",
            "LIBRA3D_FORMAL_POOL": f"k{shot}_scannetpp_regis1",
            "LIBRA3D_TAG": f"libra3d_frozen_scannetpp_k{shot}_regis1_20260630_run1",
            "LIBRA3D_RESULT_DIR": str(OUT / f"libra_frozen_scannetpp_k{shot}_regis1"),
            "LIBRA3D_LOG_DIR": str(OUT / f"logs_libra_scannetpp_k{shot}_regis1"),
            "LIBRA3D_NOVEL_CONTRACTION_VETO": "0",
            "PYTHONPATH": str(REPO),
        }
    )
    return e


def read_tail(path: Path, limit: int = 20000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[-limit:]
    except OSError:
        return ""


def gpu_rows() -> list[tuple[int, int, int]]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            f"--id={GPUS}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    rows = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
            except ValueError:
                pass
    return rows


def pid_alive(pid: str) -> bool:
    if not pid.strip():
        return False
    return bool(subprocess.run(["ps", "-p", pid.strip(), "-o", "pid="], text=True, capture_output=True).stdout.strip())


def allowed_gpus_busy() -> bool:
    rows = gpu_rows()
    return bool(rows) and any(mem > 1024 or util > 5 for _, mem, util in rows)


def wait_no_train(label: str) -> None:
    while True:
        rows = gpu_rows()
        log(f"wait_no_train {label} gpu={rows}")
        if not allowed_gpus_busy():
            return
        time.sleep(300)


def gw_metric_done(dataset: str, shot: int, h: int, run_date: str) -> bool:
    tag = f"gwptv3_{dataset}_k{shot}_regis1_H{h}_full_{run_date}_run1"
    text = read_tail(REPO / "exp" / dataset / tag / "train.log", 500000)
    return "Eval result: Final" in text


def ensure_gw_setting(dataset: str, shot: int, run_date: str) -> None:
    if all(gw_metric_done(dataset, shot, h, run_date) for h in [100, 150, 180, 250, 400]):
        log(f"GW {dataset} k{shot} already complete")
        run(
            [
                "python",
                "scripts/launch_gwptv3_formal_setting.py",
                "--dataset",
                dataset,
                "--shot",
                str(shot),
                "--split",
                "regis1",
                "--run-date",
                run_date,
            ],
            env={**os.environ.copy(), "CUDA_VISIBLE_DEVICES": GPUS},
            check=True,
        )
        return
    wait_no_train(f"before GW {dataset} k{shot}")
    run(
        [
            "python",
            "scripts/launch_gwptv3_formal_setting.py",
            "--dataset",
            dataset,
            "--shot",
            str(shot),
            "--split",
            "regis1",
            "--run-date",
            run_date,
        ],
        env={**os.environ.copy(), "CUDA_VISIBLE_DEVICES": GPUS},
        check=True,
    )


def libra_cmd(env: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    return run([PY, "scripts/libra3d_gwptv3_formal_regis1_protocol.py", *args], env=env, check=True)


def libra_status(env: dict[str, str]) -> list[dict[str, str]]:
    libra_cmd(env, "status")
    path = Path(env["LIBRA3D_RESULT_DIR"]) / "training_status.csv"
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stage_complete(env: dict[str, str], stage: str) -> bool:
    rows = libra_status(env)
    targets = [r for r in rows if r.get("stage") == stage]
    return bool(targets) and all(r.get("status") == "success" and r.get("metric_present") == "True" for r in targets)


def check_error_logs(log_dir: Path) -> None:
    for path in log_dir.glob("*.out"):
        text = read_tail(path, 80000).lower()
        if "cuda out of memory" in text or "outofmemoryerror" in text or "traceback" in text:
            raise RuntimeError(f"error marker in {path}")


def confirm_some_libra_load(env: dict[str, str], batch_tag: str) -> None:
    start = time.time()
    log_dir = Path(env["LIBRA3D_LOG_DIR"])
    seen_iter = False
    seen_gpu = False
    while time.time() - start < 900:
        check_error_logs(log_dir)
        text = ""
        for path in log_dir.glob(f"*{batch_tag}*.train.out"):
            text += read_tail(path)
        if "Train:" in text and ("loss:" in text or "Lr:" in text):
            seen_iter = True
        rows = gpu_rows()
        if any(mem > 1024 or util > 0 for _, mem, util in rows):
            seen_gpu = True
        log(f"confirm {batch_tag} iter={seen_iter} gpu={seen_gpu} rows={rows}")
        if seen_iter and seen_gpu:
            return
        if not allowed_gpus_busy() and not seen_iter:
            raise RuntimeError(f"{batch_tag} exited before confirmed training")
        time.sleep(30)
    raise TimeoutError(f"{batch_tag} startup not confirmed")


def wait_stage(env: dict[str, str], stage: str) -> None:
    log_dir = Path(env["LIBRA3D_LOG_DIR"])
    while True:
        check_error_logs(log_dir)
        rows = libra_status(env)
        targets = [r for r in rows if r.get("stage") == stage]
        good = bool(targets) and all(r.get("status") == "success" and r.get("metric_present") == "True" for r in targets)
        bad = [r for r in targets if r.get("status") not in {"success", "running"} and r.get("status") != "missing"]
        log(f"wait_stage {stage} good={good} bad={len(bad)} gpu={gpu_rows()}")
        if good:
            return
        if bad:
            raise RuntimeError(f"bad {stage} rows: {bad}")
        time.sleep(180)


def wait_current_train_batch(env: dict[str, str], stage: str) -> None:
    log_dir = Path(env["LIBRA3D_LOG_DIR"])
    while True:
        check_error_logs(log_dir)
        rows = libra_status(env)
        active = [r for r in rows if r.get("stage") == stage and r.get("status") == "running"]
        bad = [
            r
            for r in rows
            if r.get("stage") == stage
            and r.get("status") not in {"success", "running", "missing"}
        ]
        log(f"wait_current_train_batch {stage} active={len(active)} bad={len(bad)} gpu={gpu_rows()}")
        if bad:
            raise RuntimeError(f"bad {stage} rows: {bad}")
        if not allowed_gpus_busy() and not active:
            return
        time.sleep(180)


def launch_train_stage(env: dict[str, str], stage: str, limit: int = 4) -> None:
    if stage_complete(env, stage):
        log(f"LiBRA stage {stage} already complete")
        return
    while not stage_complete(env, stage):
        wait_no_train(f"before LiBRA {stage}")
        batch_tag = f"scannetpp_k{env['LIBRA3D_FORMAL_SHOT']}_{stage}_{int(time.time())}"
        proc = libra_cmd(
            env,
            "launch-train",
            "--stage",
            stage,
            "--limit",
            str(limit),
            "--max-per-gpu",
            "1",
            "--batch-tag",
            batch_tag,
        )
        if "nothing_to_launch" in proc.stdout and not stage_complete(env, stage):
            raise RuntimeError(f"LiBRA stage {stage} incomplete but no launchable tasks remain")
        confirm_some_libra_load(env, batch_tag)
        # Wait only for the batch that is currently running. Some stages have
        # more tasks than available GPUs; missing rows are expected until the
        # next batch is launched.
        wait_current_train_batch(env, stage)


def diag_complete(env: dict[str, str], stage: str) -> bool:
    result_dir = Path(env["LIBRA3D_RESULT_DIR"])
    if stage == "short":
        rows = read_csv(result_dir / "candidate_pool.csv")
        candidates = [
            row["candidate_id"]
            for row in rows
            if str(row.get("available", "True")).lower() in {"true", "1", "yes"}
        ]
        diag_stage = "short"
    else:
        rows = read_csv(result_dir / "top3_frontier.csv")
        candidates = [row["candidate_id"] for row in rows]
        diag_stage = "full"
    return bool(candidates) and all(
        (result_dir / "diagnostics" / diag_stage / f"{candidate_id}.csv").is_file()
        for candidate_id in candidates
    )


def launch_diag_stage(env: dict[str, str], stage: str) -> None:
    if diag_complete(env, stage):
        log(f"LiBRA diag stage {stage} already complete")
        return
    batch_tag = f"scannetpp_k{env['LIBRA3D_FORMAL_SHOT']}_{stage}_diag_{int(time.time())}"
    proc = libra_cmd(
        env,
        "launch-diag",
        "--stage",
        stage,
        "--limit",
        "4",
        "--max-per-gpu",
        "1",
        "--batch-tag",
        batch_tag,
        "--max-val-batches",
        "12",
    )
    if "nothing_to_launch" in proc.stdout and not diag_complete(env, stage):
        raise RuntimeError(f"LiBRA diag stage {stage} incomplete but no launchable tasks remain")
    # Diagnostics are short but still GPU-backed. Wait for workers to clear.
    while True:
        proc = subprocess.run(["pgrep", "-af", "diag-worker"], text=True, capture_output=True, check=False)
        log(f"wait_diag {stage} active={proc.returncode == 0} gpu={gpu_rows()}")
        check_error_logs(Path(env["LIBRA3D_LOG_DIR"]))
        if proc.returncode != 0:
            if diag_complete(env, stage):
                return
            batch_tag = f"scannetpp_k{env['LIBRA3D_FORMAL_SHOT']}_{stage}_diag_{int(time.time())}"
            proc = libra_cmd(
                env,
                "launch-diag",
                "--stage",
                stage,
                "--limit",
                "4",
                "--max-per-gpu",
                "1",
                "--batch-tag",
                batch_tag,
                "--max-val-batches",
                "12",
            )
            if "nothing_to_launch" in proc.stdout and not diag_complete(env, stage):
                raise RuntimeError(f"LiBRA diag stage {stage} incomplete but no launchable tasks remain")
        time.sleep(60)


def final_metrics_ok(env: dict[str, str]) -> bool:
    path = Path(env["LIBRA3D_RESULT_DIR"]) / "final_metrics.csv"
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return ",ok," in text or text.rstrip().endswith(",ok,True")


def ensure_libra_scannetpp_k1() -> None:
    env = env_for_libra(1)
    libra_cmd(env, "plan")
    launch_train_stage(env, "short", limit=4)
    launch_diag_stage(env, "short")
    libra_cmd(env, "combine-short-diagnostics")
    libra_cmd(env, "route-short")
    launch_train_stage(env, "reference-full", limit=1)
    launch_train_stage(env, "full", limit=1)
    launch_diag_stage(env, "full")
    libra_cmd(env, "route-final")
    libra_cmd(env, "final-metrics")
    libra_cmd(env, "cost-accounting")
    libra_cmd(env, "oracle-analysis")
    libra_cmd(env, "same-budget-baselines")
    libra_cmd(env, "readme")
    if not final_metrics_ok(env):
        raise RuntimeError("LiBRA scannetpp k1 final metrics missing/invalid")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # Finish/collect ScanNet++ 5-shot GW first; H400 may have been delegated to a small guard script.
    ensure_gw_setting("scannetpp", 5, "20260630")
    # Then complete the remaining formal frozen setting.
    ensure_libra_scannetpp_k1()
    ensure_gw_setting("scannetpp", 1, "20260630")
    run(["python", "scripts/build_final_validation_report_20260630.py"], env={**os.environ.copy(), "CUDA_VISIBLE_DEVICES": GPUS}, check=True)
    log("remaining ScanNet++ k5/k1 GW and LiBRA tasks completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
