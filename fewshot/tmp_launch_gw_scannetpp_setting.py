#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
OUT = ROOT / "results" / "gw_ptv3_libra_compare_20260627"
LOG_DIR = OUT / "logs"
PY = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
H_GRID = [100, 150, 180, 250, 400]
GPU_GRID = [4, 5, 6, 7]
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)


def sh(cmd: list[str], **kwargs):
    return subprocess.run(cmd, text=True, capture_output=True, check=False, **kwargs)


def read_tail(path: Path, limit: int = 20000) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    return data[-limit:]


def write_config(dataset: str, shot: int, split: str, h: int) -> Path:
    cfg = REPO / "configs" / dataset / f"semseg-pt-v3m1-0-gfsregistrain_k{shot}_gwptv3_h{h}_formal.py"
    artifact_rel = f"./exp/{dataset}/gwptv3_artifacts/k{shot}_{split}_H{h}.pt"
    cfg.write_text(
        f'''_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k{shot}.py"]

train = dict(type="GFS_VL_Trainer")
test = dict(type="GFSSemSegTester")

model = dict(
    type="GWPTv3RegisTrainSegmentor",
    gw_artifact_path="{artifact_rel}",
    gw_enable_gsr=True,
    gw_enable_gp=True,
    gw_enable_gcr=True,
    gw_tau=0.07,
    gw_alpha=0.15,
    gw_min_scale=0.85,
    gw_max_scale=1.15,
)

k_shot = {shot}
regis_train_list = ["{split}"]
batch_size = 12
batch_size_val = 1
batch_size_test = 1
num_worker = 0
epoch = 20
eval_epoch = 20
enable_amp = True
load_strict = False
find_unused_parameters = False
''',
        encoding="utf-8",
    )
    return cfg


def build_artifact(dataset: str, shot: int, split: str, h: int, cfg: Path, tag: str, gpu: int) -> Path:
    artifact = REPO / "exp" / dataset / "gwptv3_artifacts" / f"k{shot}_{split}_H{h}.pt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    if artifact.is_file():
        return artifact
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(REPO)
    log = LOG_DIR / f"{tag}.artifact.out"
    cmd = [
        PY,
        "tools/build_gw_ptv3_artifact.py",
        "--config-file",
        str(cfg.relative_to(REPO)),
        "--output",
        str(artifact),
        "--regis",
        split,
        "--h",
        str(h),
        "--max-points",
        "250000",
        "--num-worker",
        "0",
        "--options",
        f"save_path={REPO / 'exp' / dataset / (tag + '_artifact_build')}",
        f"backbone_weight={ROOT / 'exp' / dataset / 'ptv3_bk/model/model_best.pth'}",
        "batch_size=12",
        "batch_size_val=1",
        "batch_size_test=1",
        "num_worker=0",
        f"regis_train_list=[{split}]",
        f"model.gw_artifact_path={artifact}",
    ]
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=out, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"artifact build failed for {tag}, see {log}")
    return artifact


def launch_train(dataset: str, shot: int, split: str, h: int, cfg: Path, artifact: Path, tag: str, gpu: int) -> int:
    save_path = REPO / "exp" / dataset / tag
    if (save_path / "train.log").is_file() and FINAL_RE.findall(read_tail(save_path / "train.log", 200000)):
        return 0
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(REPO)
    cmd = [
        PY,
        "tools/train.py",
        "--config-file",
        str(cfg.relative_to(REPO)),
        "--num-gpus",
        "1",
        "--options",
        f"save_path={save_path}",
        f"backbone_weight={ROOT / 'exp' / dataset / 'ptv3_bk/model/model_best.pth'}",
        "batch_size=12",
        "batch_size_val=1",
        "batch_size_test=1",
        "num_worker=0",
        f"regis_train_list=[{split}]",
        f"model.gw_artifact_path={artifact}",
    ]
    (LOG_DIR / f"{tag}.cmd").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    out_path = LOG_DIR / f"{tag}.train.out"
    out = out_path.open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=out, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out.close()
    (LOG_DIR / f"{tag}.pid").write_text(str(proc.pid) + "\n", encoding="utf-8")
    return proc.pid


def gpu_seen(gpu: int) -> bool:
    out = sh(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    ).stdout.strip()
    if not out:
        return False
    mem, util = [int(x.strip()) for x in out.split(",")[:2]]
    return mem > 1024 or util > 0


def pid_alive(pid: int) -> bool:
    if pid == 0:
        return False
    return bool(sh(["ps", "-p", str(pid), "-o", "pid="]).stdout.strip())


def confirm_started(tasks: list[dict]) -> None:
    start = time.time()
    state = {t["tag"]: {"iter": False, "gpu": False} for t in tasks}
    while time.time() - start < 900:
        all_ok = True
        for t in tasks:
            if t["pid"] == 0:
                state[t["tag"]] = {"iter": True, "gpu": True}
                continue
            if not pid_alive(t["pid"]):
                text = read_tail(LOG_DIR / f"{t['tag']}.train.out") + read_tail(REPO / "exp" / t["dataset"] / t["tag"] / "train.log")
                raise RuntimeError(json.dumps({"state": "exited_before_start", "tag": t["tag"], "tail": text[-4000:]}))
            text = read_tail(LOG_DIR / f"{t['tag']}.train.out") + read_tail(REPO / "exp" / t["dataset"] / t["tag"] / "train.log")
            lower = text.lower()
            if "outofmemoryerror" in lower or "cuda out of memory" in lower or "out of memory" in lower:
                raise RuntimeError(json.dumps({"state": "oom", "tag": t["tag"], "tail": text[-4000:]}))
            if "traceback" in lower or "modulenotfounderror" in lower:
                raise RuntimeError(json.dumps({"state": "error", "tag": t["tag"], "tail": text[-4000:]}))
            if "Train:" in text and ("loss:" in text or "Lr:" in text):
                state[t["tag"]]["iter"] = True
            if gpu_seen(t["gpu"]):
                state[t["tag"]]["gpu"] = True
            all_ok = all_ok and state[t["tag"]]["iter"] and state[t["tag"]]["gpu"]
        if all_ok:
            print(json.dumps({"state": "started", "tasks": state}, ensure_ascii=False), flush=True)
            return
        time.sleep(15)
    raise TimeoutError(json.dumps({"state": "startup_timeout", "tasks": state}, ensure_ascii=False))


def wait_done(tasks: list[dict]) -> None:
    while True:
        alive = []
        for t in tasks:
            if t["pid"] and pid_alive(t["pid"]):
                alive.append(t["tag"])
            text = read_tail(LOG_DIR / f"{t['tag']}.train.out") + read_tail(REPO / "exp" / t["dataset"] / t["tag"] / "train.log")
            lower = text.lower()
            if "outofmemoryerror" in lower or "cuda out of memory" in lower or "out of memory" in lower or "traceback" in lower:
                raise RuntimeError(json.dumps({"state": "runtime_error", "tag": t["tag"], "tail": text[-4000:]}))
        gpu = sh(
            [
                "nvidia-smi",
                "--id=4,5,6,7",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        ).stdout.strip().replace("\n", "; ")
        print(time.strftime("%F %T"), "alive=", alive, "gpu=", gpu, flush=True)
        if not alive:
            return
        time.sleep(60)


def parse_metric(dataset: str, tag: str):
    train_log = REPO / "exp" / dataset / tag / "train.log"
    text = read_tail(train_log, 2_000_000)
    matches = FINAL_RE.findall(text)
    metric = tuple(float(v) for v in matches[-1]) if matches else None
    stamps = []
    for line in text.splitlines():
        m = re.match(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),", line)
        if m:
            stamps.append(m.group(1))
    elapsed = ""
    if stamps:
        elapsed = (
            datetime.strptime(stamps[-1], "%Y-%m-%d %H:%M:%S")
            - datetime.strptime(stamps[0], "%Y-%m-%d %H:%M:%S")
        ).total_seconds()
    return metric, elapsed


def collect(dataset: str, shot: int, split: str, run_date: str):
    rows = []
    for h in H_GRID:
        tag = f"gwptv3_{dataset}_k{shot}_{split}_H{h}_full_{run_date}_run1"
        metric, elapsed = parse_metric(dataset, tag)
        if metric is None:
            raise RuntimeError(f"missing metric for {tag}")
        rows.append(
            {
                "method": "GW-PTv3 adapted baseline",
                "dataset": dataset,
                "shot": shot,
                "split": split,
                "candidate": f"H{h}",
                "H": h,
                "mIoU": metric[0],
                "Base": metric[1],
                "Novel": metric[2],
                "HM": metric[3],
                "elapsed_sec": elapsed,
                "gpu_hours": float(elapsed) / 3600 if elapsed != "" else "",
                "tag": tag,
                "checkpoint": str(REPO / "exp" / dataset / tag / "model" / f"{split}_model_last.pth"),
                "train_log": str(REPO / "exp" / dataset / tag / "train.log"),
            }
        )
    out = OUT / f"gwptv3_{dataset}_k{shot}_{split}_hsearch_results.csv"
    with out.open("w", encoding="utf-8") as f:
        keys = list(rows[0])
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    best = max(rows, key=lambda r: r["HM"])
    print(json.dumps({"results_csv": str(out), "best": best, "total_gpu_hours": sum(float(r["gpu_hours"]) for r in rows)}, ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--shot", type=int, required=True)
    ap.add_argument("--split", default="regis1")
    ap.add_argument("--run-date", default="20260630")
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (OUT / "configs_snapshot").mkdir(parents=True, exist_ok=True)
    (REPO / "exp" / args.dataset / "gwptv3_artifacts").mkdir(parents=True, exist_ok=True)

    pending = H_GRID[:]
    while pending:
        wave = pending[: len(GPU_GRID)]
        pending = pending[len(GPU_GRID):]
        tasks = []
        for h, gpu in zip(wave, GPU_GRID):
            tag = f"gwptv3_{args.dataset}_k{args.shot}_{args.split}_H{h}_full_{args.run_date}_run1"
            cfg = write_config(args.dataset, args.shot, args.split, h)
            subprocess.run(["cp", str(cfg), str(OUT / "configs_snapshot" / f"{tag}.py")], check=False)
            artifact = build_artifact(args.dataset, args.shot, args.split, h, cfg, tag, gpu)
            pid = launch_train(args.dataset, args.shot, args.split, h, cfg, artifact, tag, gpu)
            tasks.append({"dataset": args.dataset, "shot": args.shot, "split": args.split, "H": h, "gpu": gpu, "tag": tag, "pid": pid})
            print(json.dumps({"launched": tag, "pid": pid, "gpu": gpu}, ensure_ascii=False), flush=True)
        active = [t for t in tasks if t["pid"]]
        if active:
            confirm_started(active)
            wait_done(active)
    collect(args.dataset, args.shot, args.split, args.run_date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
