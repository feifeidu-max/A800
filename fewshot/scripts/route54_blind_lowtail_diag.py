#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR = Path(os.environ.get("ROUTE54_LOG_DIR", ROOT / "logs" / "route54_blind_lowtail_diag"))
TAG = os.environ.get("ROUTE54_TAG", "route54_blind_lowtail_diag_p1_20260603_run1")
PID_DIR = LOG_DIR / f"pids_{TAG}"

GPU_ACTIVE_MEMORY_MB = 1024
GPU_ACTIVE_UTIL_PERCENT = 5
GPU_ACTIVE_TIMEOUT_SECONDS = 900
ACTIVE_CONFIRMATIONS = 2

RULE = {
    "delta_novel_mass": "0 > value >= -0.10",
    "delta_entropy": "0 > value >= -0.20",
    "delta_abs_margin": "value > 0",
    "base_to_novel_ratio": "value < 0.08",
    "high_conf_base_flip_ratio": "value < 0.05",
}
SCORE = (
    "-delta_novel_mass - delta_entropy + delta_abs_margin "
    "- base_to_novel_ratio - high_conf_base_flip_ratio - 0.25*disagreement_ratio"
)
FORBIDDEN_INPUTS = ["HM", "IoU", "query labels", "test labels", "dataset id", "split id"]


@dataclass(frozen=True)
class DiagTask:
    candidate_id: str
    blind_pool_id: str
    blind_candidate_id: str
    dataset: str
    split: str
    family: str
    candidate: str
    reference_name: str
    reference_config: str
    reference_weight: str
    candidate_config: str
    candidate_weight: str
    train_config_name: str
    init_checkpoint: str
    seed: int
    gpu: int


TASKS = [
    DiagTask(
        candidate_id="s200_r4_nbmix_ep15",
        blind_pool_id="blind_pool_01",
        blind_candidate_id="blind_candidate_01A",
        dataset="scannet200",
        split="regis4",
        family="novel_expansion_background_cap",
        candidate="upr_ai095_nbmix_fgtight_expand125_bgcap2",
        reference_name="upr_ai095_nbmix_fgtight",
        reference_config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_"
            "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py"
        ),
        reference_weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_"
            "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis4_model_last.pth"
        ),
        candidate_config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis4_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        candidate_weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis4_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis4_model_last.pth"
        ),
        train_config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
            "scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis4_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis4_model_last.pth"
        ),
        seed=59546064,
        gpu=6,
    ),
    DiagTask(
        candidate_id="s200_r4_sbal_ep15",
        blind_pool_id="blind_pool_01",
        blind_candidate_id="blind_candidate_01B",
        dataset="scannet200",
        split="regis4",
        family="support_balanced_expansion_background_cap",
        candidate="upr_ai095_sbal_fgtight_expand125_bgcap2",
        reference_name="upr_ai095_nbmix_fgtight",
        reference_config=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_"
            "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py"
        ),
        reference_weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_"
            "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis4_model_last.pth"
        ),
        candidate_config=(
            "exp/scannet200/scannet200_k1_upr_ai095_sbal_fgtight_expand125_bgcap2_regis4_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        candidate_weight=(
            "exp/scannet200/scannet200_k1_upr_ai095_sbal_fgtight_expand125_bgcap2_regis4_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis4_model_last.pth"
        ),
        train_config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand125_bgcap2",
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
            "scannet200_k1_upr_ai095_sbal_fgtight_expand125_bgcap2_regis4_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis4_model_last.pth"
        ),
        seed=17715001,
        gpu=6,
    ),
    DiagTask(
        candidate_id="spp_r1_nbmix_ep15",
        blind_pool_id="blind_pool_02",
        blind_candidate_id="blind_candidate_02A",
        dataset="scannetpp",
        split="regis1",
        family="novel_expansion_background_cap",
        candidate="upr_ai095_nbmix_fgtight_expand1375_bgcap2",
        reference_name="upr_ai095_nbmix_fgtight",
        reference_config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis1_"
            "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/config.py"
        ),
        reference_weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis1_"
            "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/model/regis1_model_last.pth"
        ),
        candidate_config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        candidate_weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis1_model_last.pth"
        ),
        train_config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2",
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
            "scannetpp_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_"
            "route44_k1_lowtail_nbmix_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis1_model_last.pth"
        ),
        seed=59132051,
        gpu=7,
    ),
    DiagTask(
        candidate_id="spp_r1_sbal_ep15",
        blind_pool_id="blind_pool_02",
        blind_candidate_id="blind_candidate_02B",
        dataset="scannetpp",
        split="regis1",
        family="support_balanced_expansion_background_cap",
        candidate="upr_ai095_sbal_fgtight_expand1375_bgcap2",
        reference_name="upr_ai095_nbmix_fgtight",
        reference_config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis1_"
            "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/config.py"
        ),
        reference_weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis1_"
            "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/model/regis1_model_last.pth"
        ),
        candidate_config=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2_regis1_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/config.py"
        ),
        candidate_weight=(
            "exp/scannetpp/scannetpp_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2_regis1_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis1_model_last.pth"
        ),
        train_config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2",
        init_checkpoint=(
            "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
            "scannetpp_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2_regis1_"
            "route48_k1_support_balanced_probe_p1_20260603_run1_ep15_bs12_attempt01_bs12_chunk32768/"
            "model/regis1_model_last.pth"
        ),
        seed=17699548,
        gpu=7,
    ),
]

METHOD_LABEL = "LiBRA-3D Route54 blind low-tail diagnostic screening"
MANIFEST_SOURCE = ""


def load_tasks_from_manifest(manifest_path: str) -> None:
    global TASKS, TAG, LOG_DIR, PID_DIR, METHOD_LABEL, MANIFEST_SOURCE, FORBIDDEN_INPUTS
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    TASKS = [
        DiagTask(
            candidate_id=str(task["candidate_id"]),
            blind_pool_id=str(task["blind_pool_id"]),
            blind_candidate_id=str(task["blind_candidate_id"]),
            dataset=str(task["dataset"]),
            split=str(task["split"]),
            family=str(task["family"]),
            candidate=str(task["candidate"]),
            reference_name=str(task["reference_name"]),
            reference_config=str(task["reference_config"]),
            reference_weight=str(task["reference_weight"]),
            candidate_config=str(task["candidate_config"]),
            candidate_weight=str(task["candidate_weight"]),
            train_config_name=str(task["train_config_name"]),
            init_checkpoint=str(task["init_checkpoint"]),
            seed=int(task["seed"]),
            gpu=int(task["gpu"]),
        )
        for task in manifest.get("tasks", [])
    ]
    TAG = str(manifest.get("tag", TAG))
    raw_log_dir = manifest.get("log_dir")
    LOG_DIR = Path(str(raw_log_dir)) if raw_log_dir else path.parent
    PID_DIR = LOG_DIR / f"pids_{TAG}"
    METHOD_LABEL = str(manifest.get("method", METHOD_LABEL))
    FORBIDDEN_INPUTS = [str(value) for value in manifest.get("forbidden_inputs", FORBIDDEN_INPUTS)]
    MANIFEST_SOURCE = str(path)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=20).stdout.strip()
    except Exception:
        return ""


def gpu_rows(gpu_ids: set[int]) -> dict[int, dict[str, int]]:
    out = run(
        [
            "nvidia-smi",
            f"--id={','.join(str(gpu) for gpu in sorted(gpu_ids))}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: dict[int, dict[str, int]] = {}
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {
                "memory_used_mb": int(parts[1]),
                "utilization_gpu": int(parts[2]),
            }
        except ValueError:
            pass
    return rows


def active_gpus(gpu_ids: set[int]) -> set[int]:
    active = set()
    for gpu, row in gpu_rows(gpu_ids).items():
        if row["memory_used_mb"] > GPU_ACTIVE_MEMORY_MB or row["utilization_gpu"] > GPU_ACTIVE_UTIL_PERCENT:
            active.add(gpu)
    return active


def read_tail(path: Path, limit: int = 500000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    patterns = [
        "CUDA out of memory",
        "torch.OutOfMemoryError",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "CUDNN_STATUS_ALLOC_FAILED",
        "out of memory",
    ]
    for path in paths:
        text = read_tail(path).lower()
        for pattern in patterns:
            if pattern.lower() in text:
                return True, path, pattern
    return False, None, ""


def task_by_id(candidate_id: str) -> DiagTask:
    for task in TASKS:
        if task.candidate_id == candidate_id:
            return task
    raise KeyError(candidate_id)


def resolve(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else REPO / p)


def worker(candidate_id: str, max_val_batches: int) -> int:
    task = task_by_id(candidate_id)
    sys.path.insert(0, str(REPO))
    import torch
    import torch.utils.data
    import scripts.route23_p2_pair_diag as pair_diag
    from pointcept.datasets import build_dataset

    ref_cfg = pair_diag.load_cfg(task.reference_config, task.reference_weight)
    cand_cfg = pair_diag.load_cfg(task.candidate_config, task.candidate_weight)
    loader = torch.utils.data.DataLoader(
        build_dataset(ref_cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda batch: batch,
    )
    ref_model = pair_diag.load_model(ref_cfg)
    cand_model = pair_diag.load_model(cand_cfg)
    sums: dict[str, float] = {}
    total = 0.0
    scene_count = 0
    for idx, batch in enumerate(loader):
        if idx >= max_val_batches:
            break
        ref_prob = pair_diag.infer_scene(ref_model, ref_cfg, batch[0])
        cand_prob = pair_diag.infer_scene(cand_model, cand_cfg, batch[0])
        metrics = pair_diag.pair_metrics(ref_prob, cand_prob, int(ref_cfg.data.num_bases))
        weight = metrics.pop("n")
        total += weight
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + float(value) * weight
        scene_count += 1
        del ref_prob, cand_prob
        torch.cuda.empty_cache()
    row: dict[str, object] = {
        "candidate_id": task.candidate_id,
        "blind_pool_id": task.blind_pool_id,
        "blind_candidate_id": task.blind_candidate_id,
        "dataset": task.dataset,
        "split": task.split,
        "family": task.family,
        "candidate": task.candidate,
        "reference_name": task.reference_name,
        "scene_count": scene_count,
        "sampled_points": int(total),
        "max_val_batches": max_val_batches,
        "diagnostic_source": TAG,
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_metric_feedback_for_deployed_rule": False,
    }
    for key, value in sums.items():
        row[key] = value / total if total else float("nan")
    out_dir = LOG_DIR / "worker_diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{task.candidate_id}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(f"wrote {out}", flush=True)
    return 0


def bounded_pass(row: dict[str, str]) -> bool:
    dnm = float(row["delta_novel_mass"])
    dent = float(row["delta_entropy"])
    dam = float(row["delta_abs_margin"])
    b2n = float(row["base_to_novel_ratio"])
    hfb = float(row["high_conf_base_flip_ratio"])
    return dnm < 0 and dnm >= -0.10 and dent < 0 and dent >= -0.20 and dam > 0 and b2n < 0.08 and hfb < 0.05


def score(row: dict[str, str]) -> float:
    if not bounded_pass(row):
        return -999.0
    return (
        -float(row["delta_novel_mass"])
        - float(row["delta_entropy"])
        + float(row["delta_abs_margin"])
        - float(row["base_to_novel_ratio"])
        - float(row["high_conf_base_flip_ratio"])
        - 0.25 * float(row["disagreement_ratio"])
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def redacted_screening_row(full_row: dict[str, object]) -> dict[str, object]:
    keep = [
        "tag",
        "blind_pool_id",
        "blind_candidate_id",
        "family",
        "candidate",
        "reference_name",
        "rank_by_frozen_score",
        "pool_size",
        "pass_count",
        "bounded_cleanup_pass",
        "screen_score",
        "screen_decision",
        "gpu_id",
        "batch_size",
        "max_val_batches",
        "delta_novel_mass",
        "delta_entropy",
        "delta_abs_margin",
        "base_to_novel_ratio",
        "high_conf_base_flip_ratio",
        "disagreement_ratio",
        "low_margin_change_total_ratio",
        "decision_locked_before_training",
        "forbidden_inputs_excluded",
    ]
    return {key: full_row[key] for key in keep if key in full_row}


def redacted_diag_row(row: dict[str, str]) -> dict[str, object]:
    keep = [
        "blind_pool_id",
        "blind_candidate_id",
        "family",
        "candidate",
        "reference_name",
        "scene_count",
        "sampled_points",
        "max_val_batches",
        "diagnostic_source",
        "uses_dataset_identity",
        "uses_split_identity",
        "uses_metric_feedback_for_deployed_rule",
        "ref_base_win_ratio",
        "cand_base_win_ratio",
        "delta_base_win_ratio",
        "ref_novel_mass",
        "cand_novel_mass",
        "delta_novel_mass",
        "ref_entropy",
        "cand_entropy",
        "delta_entropy",
        "ref_abs_margin",
        "cand_abs_margin",
        "delta_abs_margin",
        "disagreement_ratio",
        "base_to_novel_ratio",
        "novel_to_base_ratio",
        "high_conf_base_total_ratio",
        "high_conf_base_flip_total_ratio",
        "low_margin_total_ratio",
        "low_margin_change_total_ratio",
        "low_margin_base_to_novel_ratio",
        "high_conf_base_flip_ratio",
    ]
    return {key: row[key] for key in keep if key in row}


def lock_screening(max_val_batches: int) -> int:
    rows: list[dict[str, str]] = []
    for path in sorted((LOG_DIR / "worker_diag").glob("*.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if len(rows) != len(TASKS):
        log(f"missing diagnostic rows got={len(rows)} expected={len(TASKS)}")
        return 2

    locked: list[dict[str, object]] = []
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["blind_pool_id"], []).append(row)
    for blind_pool_id, group in sorted(groups.items()):
        ranked = sorted(group, key=score, reverse=True)
        pass_rows = [row for row in ranked if bounded_pass(row)]
        selected_ids = {row["candidate_id"] for row in pass_rows[:2]}
        for rank, row in enumerate(ranked, start=1):
            task = task_by_id(row["candidate_id"])
            locked.append(
                {
                    "tag": TAG,
                    "blind_pool_id": blind_pool_id,
                    "blind_candidate_id": row["blind_candidate_id"],
                    "candidate_id": row["candidate_id"],
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "family": row["family"],
                    "candidate": row["candidate"],
                    "reference_name": row["reference_name"],
                    "rank_by_frozen_score": rank,
                    "pool_size": len(group),
                    "pass_count": len(pass_rows),
                    "bounded_cleanup_pass": bounded_pass(row),
                    "screen_score": f"{score(row):.8f}",
                    "screen_decision": "train" if row["candidate_id"] in selected_ids else "reject",
                    "gpu_id": task.gpu,
                    "batch_size": 12,
                    "train_config_name": task.train_config_name,
                    "init_checkpoint": task.init_checkpoint,
                    "seed": task.seed,
                    "max_val_batches": max_val_batches,
                    "delta_novel_mass": row["delta_novel_mass"],
                    "delta_entropy": row["delta_entropy"],
                    "delta_abs_margin": row["delta_abs_margin"],
                    "base_to_novel_ratio": row["base_to_novel_ratio"],
                    "high_conf_base_flip_ratio": row["high_conf_base_flip_ratio"],
                    "disagreement_ratio": row["disagreement_ratio"],
                    "low_margin_change_total_ratio": row.get("low_margin_change_total_ratio", ""),
                    "decision_locked_before_training": True,
                    "forbidden_inputs_excluded": ";".join(FORBIDDEN_INPUTS),
                }
            )
    write_csv(LOG_DIR / f"locked_screening_{TAG}.csv", [redacted_screening_row(row) for row in locked])
    write_csv(LOG_DIR / f"locked_training_plan_{TAG}.csv", locked)
    write_csv(LOG_DIR / f"diagnostics_redacted_{TAG}.csv", [redacted_diag_row(row) for row in rows])
    summary = [
        f"{METHOD_LABEL} {TAG}",
        "Decision file excludes HM/IoU, dataset id and split id, and was locked before audit training.",
    ]
    if MANIFEST_SOURCE:
        summary.append(f"manifest_source={MANIFEST_SOURCE}")
    for row in locked:
        summary.append(
            "{blind_pool_id} {blind_candidate_id} decision={screen_decision} "
            "pass={bounded_cleanup_pass} score={screen_score}".format(**row)
        )
    (LOG_DIR / f"summary_{TAG}.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return 0


def spawn(task: DiagTask, max_val_batches: int) -> subprocess.Popen:
    out = LOG_DIR / f"{task.candidate_id}_{TAG}.diag.out"
    out.parent.mkdir(parents=True, exist_ok=True)
    handle = out.open("w", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(task.gpu)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        PYTHON,
        str(Path(__file__).resolve()),
        "--worker",
        task.candidate_id,
        "--max-val-batches",
        str(max_val_batches),
    ]
    if MANIFEST_SOURCE:
        cmd.extend(["--manifest", MANIFEST_SOURCE])
    log(f"launch diag {task.candidate_id} gpu={task.gpu}: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=handle, stderr=subprocess.STDOUT, env=env, text=True, start_new_session=True)
    proc._route54_out_file = handle  # type: ignore[attr-defined]
    return proc


def close_proc(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_route54_out_file", None)
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass


def kill_all(procs: dict[DiagTask, subprocess.Popen]) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
    time.sleep(5)
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass


def monitor_wave(procs: dict[DiagTask, subprocess.Popen]) -> int:
    required = {task.gpu for task in procs}
    confirmations = 0
    deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS
    while True:
        out_paths = [LOG_DIR / f"{task.candidate_id}_{TAG}.diag.out" for task in TASKS]
        found, path, pattern = has_oom(out_paths)
        if found:
            log(f"OOM detected path={path} pattern={pattern}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            (LOG_DIR / f"done_{TAG}.status").write_text("90", encoding="utf-8")
            return 90

        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                log(f"diag failed task={task.candidate_id} rc={rc}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 1

        running = [task for task, proc in procs.items() if proc.poll() is None]
        if not running:
            for proc in procs.values():
                close_proc(proc)
            return 0

        rows = gpu_rows(required)
        active = active_gpus(required)
        if confirmations < ACTIVE_CONFIRMATIONS:
            if required.issubset(active):
                confirmations += 1
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"diag gpu-active-confirmation {confirmations}/{ACTIVE_CONFIRMATIONS} rows={rows}")
                time.sleep(15)
                continue
            if time.monotonic() >= deadline:
                log(f"no real GPU load observed required={sorted(required)} active={sorted(active)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            log(f"waiting-for-gpu-load running={len(running)} rows={rows}")
            time.sleep(30)
            continue

        log(f"diagnostics running={len(running)} rows={rows}")
        time.sleep(60)


def supervisor(max_val_batches: int) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    (PID_DIR / "supervisor.pid").write_text(str(os.getpid()), encoding="utf-8")
    manifest = {
        "tag": TAG,
        "method": METHOD_LABEL,
        "manifest_source": MANIFEST_SOURCE,
        "rule": RULE,
        "score": SCORE,
        "forbidden_inputs": FORBIDDEN_INPUTS,
        "gpu_ids": sorted({task.gpu for task in TASKS}),
        "batch_size": 12,
        "max_val_batches": max_val_batches,
        "decision_locked_before_training": True,
        "scheduler": "one diagnostic process per GPU at a time",
        "tasks": [asdict(task) for task in TASKS],
    }
    (LOG_DIR / f"supervisor_manifest_{TAG}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    queues: dict[int, list[DiagTask]] = {gpu: [] for gpu in sorted({task.gpu for task in TASKS})}
    for task in TASKS:
        queues[task.gpu].append(task)
    wave = 0
    while any(queues.values()):
        wave += 1
        wave_tasks = []
        for gpu in sorted(queues):
            if queues[gpu]:
                wave_tasks.append(queues[gpu].pop(0))
        log(f"start diagnostic wave={wave} tasks={','.join(task.candidate_id for task in wave_tasks)}")
        procs = {task: spawn(task, max_val_batches) for task in wave_tasks}
        for task, proc in procs.items():
            (PID_DIR / f"{task.candidate_id}.pid").write_text(str(proc.pid), encoding="utf-8")
        rc = monitor_wave(procs)
        if rc:
            (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
            return rc

    rc = lock_screening(max_val_batches)
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    log(f"finish diagnostics rc={rc}")
    return rc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default="")
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--manifest", default=os.environ.get("ROUTE_DIAG_MANIFEST", ""))
    args = parser.parse_args()
    if args.manifest:
        os.environ["ROUTE_DIAG_MANIFEST"] = args.manifest
        load_tasks_from_manifest(args.manifest)
    if args.worker:
        return worker(args.worker, args.max_val_batches)
    return supervisor(args.max_val_batches)


if __name__ == "__main__":
    raise SystemExit(main())
