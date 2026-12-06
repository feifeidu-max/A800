#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
sys.path.insert(0, str(REPO))

from pointcept.datasets import build_dataset
from pointcept.datasets.utils import collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.config import Config


BASELINE_TAG = "route14_k1_baseline_guard_serial_gpu67_20260528_run1"
CANDIDATE = "upr_ai095_nbmix_fgtight"
TAG = "route22_p0_noharm_diag_20260531"
LOG_DIR = ROOT / "logs" / "route22_p0_noharm_diag"
SUMMARY = LOG_DIR / f"summary_{TAG}.txt"
DONE = LOG_DIR / f"done_{TAG}.status"
SUP_LOG = LOG_DIR / f"supervisor_{TAG}.out"
GPU_BY_DATASET = {"scannet200": "6", "scannetpp": "7"}

METRIC_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)"
)
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), "
    r"NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Route22 P0 no-harm diagnostics for baseline vs UPR-NBMix candidate checkpoints."
    )
    parser.add_argument("--datasets", default="scannet200,scannetpp")
    parser.add_argument("--splits", default="regis1,regis2,regis3,regis4,regis5")
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260531)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default=TAG)
    return parser.parse_args()


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {message}"
    print(line, flush=True)
    with SUP_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_from_log(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
    matches = METRIC_RE.findall(text)
    if matches:
        m = matches[-1]
        return {
            "mIoU": float(m[0]),
            "Base": float(m[1]),
            "Novel": float(m[2]),
            "HM": float(m[3]),
            "mAcc": float(m[4]),
            "allAcc": float(m[5]),
        }
    finals = FINAL_RE.findall(text)
    if finals:
        m = finals[-1]
        return {
            "mIoU": float(m[0]),
            "Base": float(m[1]),
            "Novel": float(m[2]),
            "HM": float(m[3]),
            "mAcc": float("nan"),
            "allAcc": float("nan"),
        }
    raise RuntimeError(f"no metric found in {path}")


def baseline_paths(dataset: str, split: str) -> tuple[Path, Path, Path]:
    run_root = (
        REPO
        / "exp"
        / dataset
        / f"{dataset}_k1_baseline_original_{split}_{BASELINE_TAG}_bs12"
    )
    return run_root / "config.py", run_root / "model" / f"{split}_model_last.pth", run_root / "test.log"


def candidate_root(dataset: str, split: str) -> Path:
    if split == "regis1":
        tag = "route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1"
    else:
        tag = "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1"
    return REPO / "exp" / dataset / f"{dataset}_k1_{CANDIDATE}_{split}_{tag}_bs12"


def candidate_paths(dataset: str, split: str) -> tuple[Path, Path, Path]:
    run_root = candidate_root(dataset, split)
    return run_root / "config.py", run_root / "model" / f"{split}_model_last.pth", run_root / "test.log"


def load_bssr_rows() -> dict[tuple[str, str], dict[str, str]]:
    path = ROOT / "logs" / "route18_bssr_v2_replay" / "route18_bssr_v2d_per_split.csv"
    rows = {}
    for row in read_csv(path):
        if row.get("shot") == "1":
            rows[(row["dataset"], row["split"])] = row
    return rows


def load_route21_rows() -> dict[tuple[str, str], dict[str, str]]:
    path = ROOT / "logs" / "route21_p6_final" / "route21_p6_final_per_split.csv"
    return {(row["dataset"], row["split"]): row for row in read_csv(path)}


def move_to_device(batch: dict, device: str) -> dict:
    for key, value in list(batch.items()):
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=True)
    return batch


def load_model(cfg, weight: Path, device: str):
    model = build_model(cfg.model).to(device)
    checkpoint = torch.load(weight, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        cleaned[key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        log(f"load_state_dict strict=False missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    return model


@torch.no_grad()
def model_forward_with_feat(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    batch["return_point_feat"] = True
    out = model(batch)
    return out["seg_logits"], out["point_feat"]


@torch.no_grad()
def extract_support(model, cfg, device: str, split: str, num_worker: int) -> dict:
    regis_cfg = getattr(cfg.data, split)
    loader = torch.utils.data.DataLoader(
        build_dataset(regis_cfg),
        batch_size=1,
        shuffle=False,
        num_workers=num_worker,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    num_base = int(cfg.data.num_bases)
    num_total = int(cfg.data.num_base_novels)
    num_novel = num_total - num_base
    feat_dim = model.novel_seg_head.in_features
    proto_sum = torch.zeros(num_novel, feat_dim, device=device)
    counts = torch.zeros(num_novel, device=device)
    margin_sum = torch.zeros(num_novel, device=device)
    sample_counts = torch.zeros(num_novel, device=device)

    for batch in loader:
        batch = move_to_device(batch, device)
        point = model.backbone(Point(batch))
        feat = point.feat if isinstance(point, Point) else point
        logits = torch.cat([model.seg_head(feat), model.novel_seg_head(feat)], dim=1)
        segment = batch["segment"]
        for class_id in segment.unique():
            cid = int(class_id.item())
            if cid < num_base or cid >= num_total:
                continue
            local = cid - num_base
            mask = segment == cid
            class_feat = feat[mask]
            class_logits = logits[mask]
            proto_sum[local] += class_feat.sum(dim=0)
            counts[local] += class_feat.shape[0]
            base_max = class_logits[:, :num_base].max(dim=1).values
            novel_true = class_logits[:, cid]
            margin_sum[local] += (novel_true - base_max).sum()
            sample_counts[local] += class_logits.shape[0]

    valid = counts > 0
    proto = torch.zeros_like(proto_sum)
    proto[valid] = F.normalize(proto_sum[valid] / counts[valid].unsqueeze(1), dim=1)
    margins = torch.full((num_novel,), float("nan"), device=device)
    margins[sample_counts > 0] = margin_sum[sample_counts > 0] / sample_counts[sample_counts > 0]
    head = F.normalize(model.novel_seg_head.weight.detach(), dim=1)
    cosine = torch.full((num_novel,), float("nan"), device=device)
    cosine[valid] = (head[valid] * proto[valid]).sum(dim=1)
    return {
        "proto": proto,
        "counts": counts,
        "margins": margins,
        "head_support_cosine": cosine,
        "valid": valid,
    }


def selected_batch_indices(loader_len: int, max_batches: int) -> set[int] | None:
    if max_batches > 0 and max_batches < loader_len:
        return set(int(x) for x in torch.linspace(0, loader_len - 1, steps=max_batches, dtype=torch.long).tolist())
    return None


@torch.no_grad()
def collect_pair_diag(
    baseline_model,
    candidate_model,
    cfg,
    support: dict,
    device: str,
    num_worker: int,
    max_batches: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    loader = torch.utils.data.DataLoader(
        build_dataset(cfg.data.val),
        batch_size=1,
        shuffle=False,
        num_workers=num_worker,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    num_base = int(cfg.data.num_bases)
    num_total = int(cfg.data.num_base_novels)
    num_novel = num_total - num_base
    names = list(cfg.data.names)
    selected = selected_batch_indices(len(loader), max_batches)

    totals = {
        "total": 0,
        "baseline_base_wins": 0,
        "candidate_base_wins": 0,
        "baseline_entropy_sum": 0.0,
        "candidate_entropy_sum": 0.0,
        "baseline_novel_mass_sum": 0.0,
        "candidate_novel_mass_sum": 0.0,
        "baseline_base_mass_sum": 0.0,
        "candidate_base_mass_sum": 0.0,
        "baseline_margin_sum": 0.0,
        "candidate_margin_sum": 0.0,
        "baseline_abs_margin_sum": 0.0,
        "candidate_abs_margin_sum": 0.0,
        "disagree": 0,
        "base_to_novel": 0,
        "novel_to_base": 0,
        "base_to_base_changed": 0,
        "novel_to_novel_changed": 0,
        "high_conf_base_total": 0,
        "high_conf_base_flip": 0,
        "low_margin_total": 0,
        "low_margin_change": 0,
        "low_margin_base_to_novel": 0,
    }
    class_stats = [
        {
            "points_proto_top": 0,
            "baseline_head_top": 0,
            "candidate_head_top": 0,
            "proto_head_agree_baseline": 0,
            "proto_head_agree_candidate": 0,
            "base_to_novel_c": 0,
            "novel_to_base_c": 0,
            "candidate_novel_gain_mass": 0.0,
        }
        for _ in range(num_novel)
    ]
    consumed = 0
    proto = support["proto"]

    for batch_idx, batch in enumerate(loader):
        if selected is not None and batch_idx not in selected:
            continue
        batch = move_to_device(batch, device)
        b_logits, b_feat = model_forward_with_feat(baseline_model, batch)
        c_logits, _ = model_forward_with_feat(candidate_model, batch)
        b_prob = F.softmax(b_logits, dim=1)
        c_prob = F.softmax(c_logits, dim=1)
        b_base_max = b_logits[:, :num_base].max(dim=1).values
        c_base_max = c_logits[:, :num_base].max(dim=1).values
        b_novel_logits = b_logits[:, num_base:]
        c_novel_logits = c_logits[:, num_base:]
        b_novel_max, b_novel_arg = b_novel_logits.max(dim=1)
        c_novel_max, c_novel_arg = c_novel_logits.max(dim=1)
        b_margin = b_base_max - b_novel_max
        c_margin = c_base_max - c_novel_max
        b_pred = b_logits.argmax(dim=1)
        c_pred = c_logits.argmax(dim=1)
        b_base_pred = b_pred < num_base
        c_base_pred = c_pred < num_base
        b_novel_pred = ~b_base_pred
        c_novel_pred = ~c_base_pred
        disagree = b_pred != c_pred
        b_entropy = -(b_prob * torch.log(torch.clamp(b_prob, min=1e-8))).sum(dim=1)
        c_entropy = -(c_prob * torch.log(torch.clamp(c_prob, min=1e-8))).sum(dim=1)
        b_novel_mass = b_prob[:, num_base:].sum(dim=1)
        c_novel_mass = c_prob[:, num_base:].sum(dim=1)
        b_base_mass = b_prob[:, :num_base].sum(dim=1)
        c_base_mass = c_prob[:, :num_base].sum(dim=1)
        feat_norm = F.normalize(b_feat, dim=1)
        sim = feat_norm @ proto.t()
        proto_arg = sim.argmax(dim=1)

        n = int(b_logits.shape[0])
        totals["total"] += n
        totals["baseline_base_wins"] += int((b_margin >= 0).sum().item())
        totals["candidate_base_wins"] += int((c_margin >= 0).sum().item())
        totals["baseline_entropy_sum"] += float(b_entropy.sum().item())
        totals["candidate_entropy_sum"] += float(c_entropy.sum().item())
        totals["baseline_novel_mass_sum"] += float(b_novel_mass.sum().item())
        totals["candidate_novel_mass_sum"] += float(c_novel_mass.sum().item())
        totals["baseline_base_mass_sum"] += float(b_base_mass.sum().item())
        totals["candidate_base_mass_sum"] += float(c_base_mass.sum().item())
        totals["baseline_margin_sum"] += float(b_margin.sum().item())
        totals["candidate_margin_sum"] += float(c_margin.sum().item())
        totals["baseline_abs_margin_sum"] += float(b_margin.abs().sum().item())
        totals["candidate_abs_margin_sum"] += float(c_margin.abs().sum().item())
        totals["disagree"] += int(disagree.sum().item())
        totals["base_to_novel"] += int((b_base_pred & c_novel_pred).sum().item())
        totals["novel_to_base"] += int((b_novel_pred & c_base_pred).sum().item())
        totals["base_to_base_changed"] += int((b_base_pred & c_base_pred & disagree).sum().item())
        totals["novel_to_novel_changed"] += int((b_novel_pred & c_novel_pred & disagree).sum().item())
        high_conf = b_base_pred & (b_margin > 2.0)
        low_margin = b_margin.abs() <= 0.5
        totals["high_conf_base_total"] += int(high_conf.sum().item())
        totals["high_conf_base_flip"] += int((high_conf & c_novel_pred).sum().item())
        totals["low_margin_total"] += int(low_margin.sum().item())
        totals["low_margin_change"] += int((low_margin & disagree).sum().item())
        totals["low_margin_base_to_novel"] += int((low_margin & b_base_pred & c_novel_pred).sum().item())

        candidate_novel_gain = c_novel_mass - b_novel_mass
        for cls in range(num_novel):
            proto_c = proto_arg == cls
            b_head_c = b_novel_arg == cls
            c_head_c = c_novel_arg == cls
            b_to_n_c = b_base_pred & c_novel_pred & (c_pred == (num_base + cls))
            n_to_b_c = b_novel_pred & (b_pred == (num_base + cls)) & c_base_pred
            class_stats[cls]["points_proto_top"] += int(proto_c.sum().item())
            class_stats[cls]["baseline_head_top"] += int(b_head_c.sum().item())
            class_stats[cls]["candidate_head_top"] += int(c_head_c.sum().item())
            class_stats[cls]["proto_head_agree_baseline"] += int((proto_c & b_head_c).sum().item())
            class_stats[cls]["proto_head_agree_candidate"] += int((proto_c & c_head_c).sum().item())
            class_stats[cls]["base_to_novel_c"] += int(b_to_n_c.sum().item())
            class_stats[cls]["novel_to_base_c"] += int(n_to_b_c.sum().item())
            if proto_c.any():
                class_stats[cls]["candidate_novel_gain_mass"] += float(candidate_novel_gain[proto_c].sum().item())
        consumed += 1
        if selected is None and max_batches > 0 and consumed >= max_batches:
            break

    total = max(int(totals["total"]), 1)
    high_total = max(int(totals["high_conf_base_total"]), 1)
    low_total = max(int(totals["low_margin_total"]), 1)
    split_diag = {
        "sampled_batches": consumed,
        "sampled_points": int(totals["total"]),
        "baseline_base_win_ratio": totals["baseline_base_wins"] / total,
        "candidate_base_win_ratio": totals["candidate_base_wins"] / total,
        "delta_base_win_ratio": (totals["candidate_base_wins"] - totals["baseline_base_wins"]) / total,
        "baseline_novel_mass": totals["baseline_novel_mass_sum"] / total,
        "candidate_novel_mass": totals["candidate_novel_mass_sum"] / total,
        "delta_novel_mass": (totals["candidate_novel_mass_sum"] - totals["baseline_novel_mass_sum"]) / total,
        "baseline_base_mass": totals["baseline_base_mass_sum"] / total,
        "candidate_base_mass": totals["candidate_base_mass_sum"] / total,
        "delta_base_mass": (totals["candidate_base_mass_sum"] - totals["baseline_base_mass_sum"]) / total,
        "baseline_entropy": totals["baseline_entropy_sum"] / total,
        "candidate_entropy": totals["candidate_entropy_sum"] / total,
        "delta_entropy": (totals["candidate_entropy_sum"] - totals["baseline_entropy_sum"]) / total,
        "baseline_base_minus_novel_margin": totals["baseline_margin_sum"] / total,
        "candidate_base_minus_novel_margin": totals["candidate_margin_sum"] / total,
        "delta_base_minus_novel_margin": (totals["candidate_margin_sum"] - totals["baseline_margin_sum"]) / total,
        "baseline_abs_margin": totals["baseline_abs_margin_sum"] / total,
        "candidate_abs_margin": totals["candidate_abs_margin_sum"] / total,
        "delta_abs_margin": (totals["candidate_abs_margin_sum"] - totals["baseline_abs_margin_sum"]) / total,
        "candidate_baseline_disagreement_ratio": totals["disagree"] / total,
        "base_to_novel_ratio": totals["base_to_novel"] / total,
        "novel_to_base_ratio": totals["novel_to_base"] / total,
        "base_to_base_changed_ratio": totals["base_to_base_changed"] / total,
        "novel_to_novel_changed_ratio": totals["novel_to_novel_changed"] / total,
        "high_conf_base_total_ratio": totals["high_conf_base_total"] / total,
        "high_conf_base_flip_ratio": totals["high_conf_base_flip"] / high_total,
        "high_conf_base_flip_total_ratio": totals["high_conf_base_flip"] / total,
        "low_margin_total_ratio": totals["low_margin_total"] / total,
        "low_margin_change_ratio": totals["low_margin_change"] / low_total,
        "low_margin_change_total_ratio": totals["low_margin_change"] / total,
        "low_margin_base_to_novel_ratio": totals["low_margin_base_to_novel"] / low_total,
    }

    class_rows = []
    counts = support["counts"]
    margins = support["margins"]
    cosines = support["head_support_cosine"]
    for cls, stats in enumerate(class_stats):
        proto_top = max(int(stats["points_proto_top"]), 1)
        class_rows.append(
            {
                "class_index": cls,
                "global_class_id": num_base + cls,
                "name": names[num_base + cls] if num_base + cls < len(names) else str(num_base + cls),
                "support_points": int(counts[cls].item()),
                "support_margin_c": float(torch.nan_to_num(margins[cls], nan=0.0).item()),
                "head_support_cosine_c": float(torch.nan_to_num(cosines[cls], nan=0.0).item()),
                "points_proto_top": int(stats["points_proto_top"]),
                "baseline_head_top": int(stats["baseline_head_top"]),
                "candidate_head_top": int(stats["candidate_head_top"]),
                "proto_head_agree_baseline_ratio": stats["proto_head_agree_baseline"] / proto_top,
                "proto_head_agree_candidate_ratio": stats["proto_head_agree_candidate"] / proto_top,
                "base_to_novel_c": int(stats["base_to_novel_c"]),
                "novel_to_base_c": int(stats["novel_to_base_c"]),
                "candidate_novel_gain_mass_per_proto": stats["candidate_novel_gain_mass"] / proto_top,
            }
        )
    return split_diag, class_rows


def fnum(value: object, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def support_summary(support: dict) -> dict[str, object]:
    margins = support["margins"].detach()
    counts = support["counts"].detach()
    valid_margin = margins[torch.isfinite(margins)]
    valid_counts = counts[counts > 0]
    out: dict[str, object] = {
        "support_negative_count": int((valid_margin < 0).sum().item()),
        "support_margin_mean": float(valid_margin.mean().item()) if valid_margin.numel() else math.nan,
        "support_margin_std": float(valid_margin.std(unbiased=False).item()) if valid_margin.numel() else math.nan,
        "support_points_min": int(valid_counts.min().item()) if valid_counts.numel() else 0,
        "support_points_mean": float(valid_counts.float().mean().item()) if valid_counts.numel() else 0.0,
    }
    return out


def risk_tag(row: dict[str, object]) -> str:
    d_hm = fnum(row.get("candidate_delta_vs_bssr"))
    d_base = fnum(row.get("candidate_delta_base_vs_bssr"))
    d_novel = fnum(row.get("candidate_delta_novel_vs_bssr"))
    if d_hm >= 0.002:
        return "candidate_clear_gain"
    if d_hm >= -0.001:
        return "candidate_neutral"
    if d_base < 0 and d_novel < 0:
        return "candidate_joint_damage"
    if d_base < 0 <= d_novel:
        return "candidate_base_damage_tradeoff"
    if d_novel < 0 <= d_base:
        return "candidate_novel_damage"
    return "candidate_negative_unclear"


def main() -> int:
    args = parse_args()
    global TAG, SUMMARY, DONE
    TAG = args.tag
    SUMMARY = LOG_DIR / f"summary_{TAG}.txt"
    DONE = LOG_DIR / f"done_{TAG}.status"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if DONE.exists():
        DONE.unlink()
    if SUMMARY.exists():
        SUMMARY.unlink()
    set_seed(args.seed)

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    bssr_rows = load_bssr_rows()
    route21_rows = load_route21_rows()
    split_rows: list[dict[str, object]] = []
    class_rows_all: list[dict[str, object]] = []
    pseudo_rows: list[dict[str, object]] = []
    nbmix_rows: list[dict[str, object]] = []

    try:
        for dataset in datasets:
            os.environ["CUDA_VISIBLE_DEVICES"] = GPU_BY_DATASET.get(dataset, "6")
            device = args.device if args.device.startswith("cuda") else args.device
            for split in splits:
                b_cfg_path, b_weight, b_log = baseline_paths(dataset, split)
                c_cfg_path, c_weight, c_log = candidate_paths(dataset, split)
                if not b_cfg_path.is_file() or not b_weight.is_file():
                    raise RuntimeError(f"missing baseline artifacts: {dataset} {split}")
                if not c_cfg_path.is_file() or not c_weight.is_file():
                    raise RuntimeError(f"missing candidate artifacts: {dataset} {split}")

                log(f"load baseline/candidate dataset={dataset} split={split} gpu={os.environ['CUDA_VISIBLE_DEVICES']}")
                cfg = Config.fromfile(str(b_cfg_path))
                cfg.num_worker_per_gpu = args.num_worker
                baseline_model = load_model(cfg, b_weight, device)
                candidate_model = load_model(Config.fromfile(str(c_cfg_path)), c_weight, device)
                support = extract_support(baseline_model, cfg, device, split, args.num_worker)
                ssum = support_summary(support)
                diag, class_rows = collect_pair_diag(
                    baseline_model,
                    candidate_model,
                    cfg,
                    support,
                    device,
                    args.num_worker,
                    args.max_val_batches,
                )
                b_metric = metric_from_log(b_log)
                c_metric = metric_from_log(c_log)
                bssr = bssr_rows.get((dataset, split), {})
                route21 = route21_rows.get((dataset, split), {})
                row = {
                    "dataset": dataset,
                    "split": split,
                    "shot": 1,
                    **ssum,
                    "frozen_support_negative_count": fnum(bssr.get("support_negative_count"), math.nan),
                    "frozen_support_margin_mean": fnum(bssr.get("support_margin_mean"), math.nan),
                    "frozen_base_win_ratio": fnum(bssr.get("base_win_ratio"), math.nan),
                    **diag,
                    "baseline_Base": b_metric["Base"],
                    "baseline_Novel": b_metric["Novel"],
                    "baseline_HM": b_metric["HM"],
                    "candidate_Base": c_metric["Base"],
                    "candidate_Novel": c_metric["Novel"],
                    "candidate_HM": c_metric["HM"],
                    "bssr_selected_method": bssr.get("selected_method", ""),
                    "bssr_Base": fnum(bssr.get("Base"), b_metric["Base"]),
                    "bssr_Novel": fnum(bssr.get("Novel"), b_metric["Novel"]),
                    "bssr_HM": fnum(bssr.get("HM"), b_metric["HM"]),
                    "route21_selected_method": route21.get("selected_method", ""),
                    "route21_HM": fnum(route21.get("HM"), math.nan),
                    "candidate_delta_vs_baseline": c_metric["HM"] - b_metric["HM"],
                    "candidate_delta_vs_bssr": c_metric["HM"] - fnum(bssr.get("HM"), b_metric["HM"]),
                    "candidate_delta_base_vs_bssr": c_metric["Base"] - fnum(bssr.get("Base"), b_metric["Base"]),
                    "candidate_delta_novel_vs_bssr": c_metric["Novel"] - fnum(bssr.get("Novel"), b_metric["Novel"]),
                    "candidate_wins_bssr": c_metric["HM"] > fnum(bssr.get("HM"), b_metric["HM"]) + 1e-12,
                    "route21_allows_candidate": route21.get("selected_method", "") == CANDIDATE,
                    "uses_dataset_identity": False,
                    "uses_split_identity": False,
                    "uses_metric_feedback_for_deployed_rule": False,
                }
                row["risk_tag"] = risk_tag(row)
                split_rows.append(row)
                for class_row in class_rows:
                    class_rows_all.append({"dataset": dataset, "split": split, "shot": 1, **class_row})
                pseudo_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "candidate": CANDIDATE,
                        "ai_thresh": getattr(Config.fromfile(str(c_cfg_path)), "ai_thresh", 0.95),
                        "support_negative_count": row["support_negative_count"],
                        "support_margin_mean": row["support_margin_mean"],
                        "delta_novel_mass": row["delta_novel_mass"],
                        "delta_entropy": row["delta_entropy"],
                        "candidate_delta_vs_bssr": row["candidate_delta_vs_bssr"],
                    }
                )
                nbmix_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "candidate": CANDIDATE,
                        "nb_mix_patch_mode": "foreground_tight",
                        "nb_mix_fg_expand_ratio": 1.5,
                        "nb_mix_max_bg_ratio": 2.0,
                        "candidate_baseline_disagreement_ratio": row["candidate_baseline_disagreement_ratio"],
                        "base_to_novel_ratio": row["base_to_novel_ratio"],
                        "high_conf_base_flip_ratio": row["high_conf_base_flip_ratio"],
                        "low_margin_change_ratio": row["low_margin_change_ratio"],
                        "candidate_delta_vs_bssr": row["candidate_delta_vs_bssr"],
                    }
                )
                log(
                    f"diag done dataset={dataset} split={split} cand_dBSSR={row['candidate_delta_vs_bssr']:+.4f} "
                    f"disagree={row['candidate_baseline_disagreement_ratio']:.4f} "
                    f"base2novel={row['base_to_novel_ratio']:.4f}"
                )
                del baseline_model, candidate_model
                torch.cuda.empty_cache()

        write_csv(LOG_DIR / "route22_candidate_vs_baseline_split_diag.csv", split_rows)
        write_csv(LOG_DIR / "route22_candidate_vs_baseline_class_diag.csv", class_rows_all)
        write_csv(LOG_DIR / "route22_candidate_pseudo_ai_diag.csv", pseudo_rows)
        write_csv(LOG_DIR / "route22_candidate_nbmix_diag.csv", nbmix_rows)

        lines = [
            TAG,
            f"datasets={','.join(datasets)} splits={','.join(splits)} max_val_batches={args.max_val_batches}",
            "diagnostics use support labels and unlabeled val/query logits; no query/test labels, IoU, HM, dataset id, or split id are used by any deployed rule.",
            "",
            "[split diagnostics]",
        ]
        for row in split_rows:
            lines.append(
                f"{row['dataset']} {row['split']} candHM={float(row['candidate_HM']):.4f} "
                f"bssr={float(row['bssr_HM']):.4f} dBSSR={float(row['candidate_delta_vs_bssr']):+.4f} "
                f"frozenNeg={float(row['frozen_support_negative_count']):.0f} "
                f"liveNeg={row['support_negative_count']} frozenMargin={float(row['frozen_support_margin_mean']):.3f} "
                f"dNovelMass={float(row['delta_novel_mass']):+.5f} dEntropy={float(row['delta_entropy']):+.5f} "
                f"disagree={float(row['candidate_baseline_disagreement_ratio']):.5f} "
                f"b2n={float(row['base_to_novel_ratio']):.5f} hcbFlip={float(row['high_conf_base_flip_ratio']):.5f} "
                f"risk={row['risk_tag']}"
            )
        lines.append("")
        lines.append("[by dataset]")
        for dataset in datasets:
            group = [r for r in split_rows if r["dataset"] == dataset]
            if not group:
                continue
            wins = sum(1 for r in group if r["candidate_wins_bssr"])
            lines.append(
                f"{dataset}: n={len(group)} wins_vs_bssr={wins} "
                f"mean_candidate_HM={mean(float(r['candidate_HM']) for r in group):.4f} "
                f"mean_bssr_HM={mean(float(r['bssr_HM']) for r in group):.4f} "
                f"mean_dBSSR={mean(float(r['candidate_delta_vs_bssr']) for r in group):+.4f} "
                f"mean_disagree={mean(float(r['candidate_baseline_disagreement_ratio']) for r in group):.5f}"
            )
        SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
        DONE.write_text("0\n", encoding="utf-8")
        print(SUMMARY.read_text(encoding="utf-8"))
        log(f"done marker written rc=0 path={DONE}")
        return 0
    except Exception as exc:
        log(f"FAILED: {exc}")
        DONE.write_text("1\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
