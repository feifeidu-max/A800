#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR = Path("/duqifei/duqifei/fewshot/logs/route23_p2_eval_bias_m005")
BIAS = "-0.05"

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
)


@dataclass(frozen=True)
class Task:
    label: str
    gpu: int
    cfg: str
    weight: str
    save_path: str
    original_hm: float


TASKS = [
    Task(
        "s200_r2_bgcap1_neg",
        6,
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis2_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis2_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis2_model_last.pth",
        "./exp/scannet200/scannet200_k1_route23_p2_bias_m005_s200_r2_bgcap1",
        0.3936,
    ),
    Task(
        "spp_r5_bgcap1_neg",
        6,
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth",
        "./exp/scannetpp/scannetpp_k1_route23_p2_bias_m005_spp_r5_bgcap1",
        0.2663,
    ),
    Task(
        "s200_r5_bgcap1_pos",
        7,
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth",
        "./exp/scannet200/scannet200_k1_route23_p2_bias_m005_s200_r5_bgcap1",
        0.4043,
    ),
    Task(
        "spp_r3_bgcap1_pos",
        7,
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth",
        "./exp/scannetpp/scannetpp_k1_route23_p2_bias_m005_spp_r3_bgcap1",
        0.3567,
    ),
]


def read_tail(path: Path, limit: int = 200_000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > limit:
                f.seek(size - limit)
            return f.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def final_metric(text: str) -> tuple[float, float, float, float] | None:
    matches = re.findall(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)",
        text,
    )
    if not matches:
        return None
    return tuple(float(x) for x in matches[-1])


def active_gpus() -> set[int]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--id=6,7",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        ).stdout
    except Exception:
        return set()
    active = set()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpu = int(parts[0])
            memory = int(parts[1])
            util = int(parts[2])
        except ValueError:
            continue
        if memory > 512 or util >= 5:
            active.add(gpu)
    return active


def cmd(task: Task) -> list[str]:
    return [
        PYTHON,
        "tools/test.py",
        "--config-file",
        task.cfg,
        "--num-gpus",
        "1",
        "--options",
        f"save_path={task.save_path}",
        f"weight={task.weight}",
        f"eval_novel_logit_bias={BIAS}",
        "batch_size_val=1",
        "batch_size_test=1",
    ]


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    procs: dict[Task, subprocess.Popen] = {}
    files = {}
    for task in TASKS:
        out_path = LOG_DIR / f"{task.label}.out"
        out_file = out_path.open("w", encoding="utf-8", buffering=1)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(task.gpu)
        env["PYTHONPATH"] = (
            str(REPO)
            if not env.get("PYTHONPATH")
            else f"{REPO}:{env['PYTHONPATH']}"
        )
        procs[task] = subprocess.Popen(
            cmd(task),
            cwd=str(REPO),
            stdout=out_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        files[task] = (out_path, out_file)

    seen_active = False
    active_deadline = time.monotonic() + 300
    while True:
        for task, (path, _) in files.items():
            text = read_tail(path)
            for pattern in OOM_PATTERNS:
                if pattern in text:
                    for proc in procs.values():
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGTERM)
                    print(f"OOM detected task={task.label} pattern={pattern} path={path}", flush=True)
                    return 90

        running = [task for task, proc in procs.items() if proc.poll() is None]
        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                print(f"failed task={task.label} rc={rc} tail={read_tail(files[task][0], 4000)}", flush=True)
            return 1

        if not seen_active:
            active = active_gpus()
            if {6, 7}.issubset(active):
                seen_active = True
                print("gpu-active-confirmed gpus=6,7", flush=True)
            elif time.monotonic() >= active_deadline:
                print(f"no real GPU load observed active={sorted(active)}", flush=True)
                return 91

        if not running:
            break
        print(f"running={len(running)} labels={','.join(t.label for t in running)}", flush=True)
        time.sleep(30)

    for _, out_file in files.values():
        out_file.close()

    rows = []
    for task, (path, _) in files.items():
        metric = final_metric(read_tail(path, 1_000_000))
        if metric is None:
            rows.append((task, None))
        else:
            rows.append((task, metric))

    summary = LOG_DIR / "summary_route23_p2_eval_bias_m005.txt"
    with summary.open("w", encoding="utf-8") as f:
        f.write("Route23 P2 eval-only novel bias -0.05\n")
        for task, metric in rows:
            if metric is None:
                f.write(f"{task.label} missing_final originalHM={task.original_hm:.4f}\n")
            else:
                f.write(
                    f"{task.label} mIoU={metric[0]:.4f} Base={metric[1]:.4f} "
                    f"Novel={metric[2]:.4f} HM={metric[3]:.4f} "
                    f"originalHM={task.original_hm:.4f} delta={metric[3]-task.original_hm:+.4f}\n"
                )
    print(summary.read_text(encoding="utf-8"), flush=True)
    return 0 if all(metric is not None for _, metric in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
