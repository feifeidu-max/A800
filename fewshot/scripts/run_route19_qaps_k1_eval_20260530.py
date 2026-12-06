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
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")

from pointcept.datasets import build_dataset
from pointcept.datasets.utils import collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.config import Config
from pointcept.utils.misc import intersection_and_union


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
TRAIN_TAG = "route14_k1_baseline_guard_serial_gpu67_20260528_run1"
TAG = "route19_qaps_k1_eval_gpu67_20260530_run1"
LOG_DIR = ROOT / "logs" / "route19_qaps_k1_eval"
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

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "DefaultCPUAllocator: can't allocate memory",
)


@dataclass(frozen=True)
class Action:
    name: str
    family: str
    alpha: float = 0.0
    beta: float = 0.0
    cap: float = 0.0
    top_k: int = 0
    point_budget: float = 0.0
    eta: float = 0.25
    seed_eta: float = 0.25
    boundary_upper: float = 2.0
    basecw_scale: float = 0.0
    basecw_cap: float = 0.0
    min_support: float = 500.0
    min_seed_count: float = 500.0
    min_seed_sim: float = 0.75
    min_agreement: float = 0.25
    min_cosine: float = 0.30
    min_margin: float = -0.50
    min_recovery_ratio: float = 0.10


SMOKE_ACTIONS = (
    Action("baseline", "baseline"),
    Action("QAPR_a005_cap010_top2", "QAPR", alpha=0.05, cap=0.10, top_k=2),
)

SAFE_ACTIONS = (
    Action("baseline", "baseline"),
    Action("QSB_safe_top1_b001", "QSB", alpha=0.05, beta=0.0, cap=0.08, top_k=1, point_budget=0.001),
)

HP_ACTIONS = (
    Action("baseline", "baseline"),
    Action(
        "QSB_hp_top1_b0005",
        "QSB",
        alpha=0.04,
        beta=0.0,
        cap=0.05,
        top_k=1,
        point_budget=0.0005,
        min_support=500.0,
        min_seed_count=1000.0,
        min_seed_sim=0.80,
        min_agreement=0.50,
        min_cosine=0.40,
        min_margin=0.00,
        min_recovery_ratio=0.25,
    ),
)

FIRST_ACTIONS = (
    Action("QAPR_a005_cap010_top2", "QAPR", alpha=0.05, cap=0.10, top_k=2),
    Action("QAPR_a010_cap015_top2", "QAPR", alpha=0.10, cap=0.15, top_k=2),
    Action("QAPR_a020_cap020_top2", "QAPR", alpha=0.20, cap=0.20, top_k=2),
    Action("QAPR_a010_cap015_top1", "QAPR", alpha=0.10, cap=0.15, top_k=1),
    Action("QSP_b025_a010_cap015_top2", "QSP", alpha=0.10, beta=0.25, cap=0.15, top_k=2),
    Action("QSP_b050_a010_cap015_top2", "QSP", alpha=0.10, beta=0.50, cap=0.15, top_k=2),
    Action("QSB_top1_b002", "QSB", alpha=0.10, beta=0.25, cap=0.15, top_k=1, point_budget=0.02),
    Action("QSB_top2_b004", "QSB", alpha=0.10, beta=0.25, cap=0.15, top_k=2, point_budget=0.04),
    Action("BaseCW_0p50", "BaseCW", basecw_scale=0.50, basecw_cap=0.60),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route19 P1 QAPS k1 eval-only regis1-first runner.")
    parser.add_argument("--datasets", default="scannet200,scannetpp")
    parser.add_argument("--splits", default="regis1")
    parser.add_argument("--action-set", choices=("smoke", "safe", "hp", "first"), default="smoke")
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default=TAG)
    return parser.parse_args()


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {message}"
    print(line, flush=True)
    with SUP_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def exp_name(dataset: str, split: str) -> str:
    return f"{dataset}_k1_baseline_original_{split}_{TRAIN_TAG}_bs12"


def baseline_paths(dataset: str, split: str) -> tuple[Path, Path, Path]:
    run_root = REPO / "exp" / dataset / exp_name(dataset, split)
    return run_root / "config.py", run_root / "model" / f"{split}_model_last.pth", run_root / "test.log"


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


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


@torch.no_grad()
def collect_query_stats(
    model,
    cfg,
    support: dict,
    device: str,
    num_worker: int,
    max_batches: int,
    seed: int,
    eta: float = 0.25,
    seed_eta: float = 0.25,
    boundary_upper: float = 2.0,
) -> dict:
    set_seed(seed + 31)
    loader = torch.utils.data.DataLoader(
        build_dataset(cfg.data.val),
        batch_size=1,
        shuffle=False,
        num_workers=num_worker,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    num_base = int(cfg.data.num_bases)
    num_novel = int(cfg.data.num_base_novels) - num_base
    proto = support["proto"]
    feat_dim = proto.shape[1]
    loader_len = len(loader)
    if max_batches < loader_len:
        selected = set(int(x) for x in torch.linspace(0, loader_len - 1, steps=max_batches, dtype=torch.long).tolist())
    else:
        selected = None

    recovery_count = torch.zeros(num_novel, device=device)
    strong_base_conflict_count = torch.zeros(num_novel, device=device)
    seed_count = torch.zeros(num_novel, device=device)
    seed_sim_sum = torch.zeros(num_novel, device=device)
    seed_feat_sum = torch.zeros(num_novel, feat_dim, device=device)
    proto_top_count = torch.zeros(num_novel, device=device)
    head_top_count = torch.zeros(num_novel, device=device)
    agree_count = torch.zeros(num_novel, device=device)

    total = 0
    base_wins = 0
    novel_wins = 0
    near_boundary = 0
    strong_base = 0
    consumed = 0
    for batch_idx, batch in enumerate(loader):
        if selected is not None and batch_idx not in selected:
            continue
        if selected is None and consumed >= max_batches:
            break
        batch = move_to_device(batch, device)
        logits, feat = model_forward_with_feat(model, batch)
        base_max = logits[:, :num_base].max(dim=1).values
        novel_logits = logits[:, num_base:]
        novel_max, novel_arg = novel_logits.max(dim=1)
        base_minus_novel = base_max - novel_max
        feat_norm = F.normalize(feat, dim=1)
        sim = feat_norm @ proto.t()
        sim_top, proto_arg = sim.max(dim=1)

        n = int(logits.shape[0])
        total += n
        base_wins += int((base_minus_novel >= 0).sum().item())
        novel_wins += int((base_minus_novel < 0).sum().item())
        near_mask = (base_minus_novel >= 0) & (base_minus_novel <= boundary_upper)
        strong_mask = base_minus_novel > boundary_upper
        near_boundary += int(near_mask.sum().item())
        strong_base += int(strong_mask.sum().item())

        for c in range(num_novel):
            proto_c = proto_arg == c
            head_c = novel_arg == c
            proto_top_count[c] += proto_c.sum()
            head_top_count[c] += head_c.sum()
            agree = proto_c & head_c
            agree_count[c] += agree.sum()
            recovery = near_mask & proto_c & (sim_top >= eta)
            strong_conflict = strong_mask & proto_c & (sim_top >= eta)
            seed = (base_minus_novel < 0) & head_c & proto_c & (sim_top >= seed_eta)
            recovery_count[c] += recovery.sum()
            strong_base_conflict_count[c] += strong_conflict.sum()
            if seed.any():
                seed_count[c] += seed.sum()
                seed_sim_sum[c] += sim_top[seed].sum()
                seed_feat_sum[c] += feat_norm[seed].sum(dim=0)
        consumed += 1

    seed_proto = torch.zeros_like(proto)
    seed_mask = seed_count > 0
    seed_proto[seed_mask] = F.normalize(seed_feat_sum[seed_mask] / seed_count[seed_mask].unsqueeze(1), dim=1)
    seed_sim_mean = torch.zeros(num_novel, device=device)
    seed_sim_mean[seed_mask] = seed_sim_sum[seed_mask] / seed_count[seed_mask]
    agreement = agree_count / torch.clamp(proto_top_count + head_top_count - agree_count, min=1)

    return {
        "sampled_batches": consumed,
        "sampled_points": total,
        "base_win_ratio": base_wins / max(total, 1),
        "novel_win_ratio": novel_wins / max(total, 1),
        "near_boundary_ratio": near_boundary / max(total, 1),
        "strong_base_ratio": strong_base / max(total, 1),
        "recovery_count": recovery_count,
        "strong_base_conflict_count": strong_base_conflict_count,
        "seed_count": seed_count,
        "seed_sim_mean": seed_sim_mean,
        "seed_proto": seed_proto,
        "seed_mask": seed_mask,
        "head_proto_agreement": agreement,
        "proto_top_count": proto_top_count,
        "head_top_count": head_top_count,
    }


def select_classes(action: Action, support: dict, qstats: dict) -> torch.Tensor:
    margins = support["margins"]
    cosine = support["head_support_cosine"]
    recovery = qstats["recovery_count"]
    strong_conflict = qstats["strong_base_conflict_count"]
    seed_count = qstats["seed_count"]
    seed_sim = qstats["seed_sim_mean"]
    selected = torch.zeros_like(margins, dtype=torch.bool)
    if action.family == "baseline":
        return selected

    margins = torch.nan_to_num(margins, nan=-999.0)
    cosine = torch.nan_to_num(cosine, nan=0.0)
    agreement = torch.nan_to_num(qstats["head_proto_agreement"], nan=0.0)
    recovery_ratio = recovery / torch.clamp(recovery + strong_conflict, min=1)
    valid = (
        (support["counts"] >= action.min_support)
        & (recovery >= 1000)
        & (seed_count >= action.min_seed_count)
        & (seed_sim >= action.min_seed_sim)
        & (agreement >= action.min_agreement)
        & (cosine >= action.min_cosine)
        & (margins >= action.min_margin)
        & (recovery_ratio >= action.min_recovery_ratio)
    )
    score = (
        torch.log1p(recovery)
        * agreement
        * torch.clamp(seed_sim, min=0.0)
        * torch.clamp(recovery_ratio, min=0.0)
        * torch.clamp(cosine, min=0.0)
    )
    score = torch.where(valid, torch.nan_to_num(score, nan=0.0), torch.zeros_like(score))
    if action.family == "BaseCW":
        raw = torch.clamp(-margins, min=0.0)
        return raw > 0
    if action.top_k and int(valid.sum().item()) > action.top_k:
        idx = torch.topk(score, k=action.top_k).indices
        selected[idx] = score[idx] > 0
    else:
        selected = valid
    return selected


def make_basecw_bias(action: Action, support: dict) -> torch.Tensor:
    margins = torch.nan_to_num(support["margins"], nan=0.0)
    raw = torch.clamp(-margins, min=0.0) * action.basecw_scale
    return torch.clamp(raw, max=action.basecw_cap)


def refined_proto(action: Action, support: dict, qstats: dict) -> torch.Tensor:
    proto = support["proto"]
    if action.beta <= 0:
        return proto
    seed_proto = qstats["seed_proto"]
    seed_mask = qstats["seed_mask"]
    out = proto.clone()
    if seed_mask.any():
        cos = (proto[seed_mask] * seed_proto[seed_mask]).sum(dim=1)
        good = cos >= 0.30
        idx = torch.where(seed_mask)[0][good]
        if idx.numel() > 0:
            out[idx] = F.normalize((1.0 - action.beta) * proto[idx] + action.beta * seed_proto[idx], dim=1)
    return out


def apply_action_logits(
    logits: torch.Tensor,
    feat: torch.Tensor,
    action: Action,
    support: dict,
    qstats: dict,
    selected_classes: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    if action.family == "baseline":
        return logits, {"correction_point_count": 0, "correction_mass": 0.0, "correction_class_count": 0}
    num_base = logits.shape[1] - selected_classes.numel()
    if action.family == "BaseCW":
        bias = make_basecw_bias(action, support).to(logits.device, logits.dtype)
        logits = logits.clone()
        logits[:, num_base:] = logits[:, num_base:] + bias.view(1, -1)
        return logits, {
            "correction_point_count": int(logits.shape[0]),
            "correction_mass": float(bias.sum().item()),
            "correction_class_count": int((bias > 0).sum().item()),
        }

    proto = refined_proto(action, support, qstats).to(logits.device, logits.dtype)
    base_max = logits[:, :num_base].max(dim=1).values
    novel_max = logits[:, num_base:].max(dim=1).values
    base_minus_novel = base_max - novel_max
    feat_norm = F.normalize(feat, dim=1)
    sim = feat_norm @ proto.t()
    sim_top, proto_arg = sim.max(dim=1)
    selected_for_point = selected_classes.to(logits.device)[proto_arg]
    point_mask = (
        selected_for_point
        & (base_minus_novel >= 0)
        & (base_minus_novel <= action.boundary_upper)
        & (sim_top >= action.eta)
    )
    if not point_mask.any():
        return logits, {"correction_point_count": 0, "correction_mass": 0.0, "correction_class_count": int(selected_classes.sum().item())}

    values = torch.clamp(action.alpha * (sim_top - action.eta) / max(1.0 - action.eta, 1e-6), min=0.0, max=action.cap)
    values = values * point_mask.to(values.dtype)
    if action.point_budget > 0:
        keep_n = max(1, int(math.ceil(action.point_budget * logits.shape[0])))
        active = torch.where(values > 0)[0]
        if active.numel() > keep_n:
            top = torch.topk(values[active], k=keep_n).indices
            keep = active[top]
            new_values = torch.zeros_like(values)
            new_values[keep] = values[keep]
            values = new_values
            point_mask = values > 0

    logits = logits.clone()
    row_idx = torch.where(point_mask)[0]
    col_idx = num_base + proto_arg[row_idx]
    logits[row_idx, col_idx] += values[row_idx]
    return logits, {
        "correction_point_count": int(row_idx.numel()),
        "correction_mass": float(values[row_idx].sum().item()),
        "correction_class_count": int(selected_classes.sum().item()),
    }


def test_loader_from_cfg(cfg, num_worker: int):
    return torch.utils.data.DataLoader(
        build_dataset(cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=num_worker,
        pin_memory=True,
        collate_fn=lambda batch: batch,
    )


@torch.no_grad()
def evaluate_action(
    model,
    cfg,
    action: Action,
    support: dict,
    qstats: dict,
    selected_classes: torch.Tensor,
    device: str,
    num_worker: int,
) -> tuple[dict[str, float], np.ndarray, dict[str, float]]:
    loader = test_loader_from_cfg(cfg, num_worker)
    num_classes = int(cfg.data.num_base_novels)
    num_base = int(cfg.data.num_bases)
    intersection_sum = np.zeros(num_classes)
    union_sum = np.zeros(num_classes)
    target_sum = np.zeros(num_classes)
    corr_points = 0
    corr_mass = 0.0
    corr_seen = 0

    for idx, data_dict in enumerate(loader):
        data_dict = data_dict[0]
        fragment_list = data_dict.pop("fragment_list")
        segment = data_dict.pop("segment")
        data_name = data_dict.pop("name")
        pred = torch.zeros((segment.size, num_classes))
        for i in range(len(fragment_list)):
            input_dict = collate_fn(fragment_list[i : i + 1])
            input_dict = move_to_device(input_dict, device)
            idx_part = input_dict["index"]
            logits, feat = model_forward_with_feat(model, input_dict)
            logits, stats = apply_action_logits(logits, feat, action, support, qstats, selected_classes)
            prob = F.softmax(logits, dim=-1).cpu()
            idx_cpu = idx_part.cpu()
            bs = 0
            for be in input_dict["offset"].cpu():
                pred[idx_cpu[bs:be], :] += prob[bs:be]
                bs = int(be)
            corr_points += stats["correction_point_count"]
            corr_mass += stats["correction_mass"]
            corr_seen += int(logits.shape[0])
        pred_label = pred.max(1)[1].data.cpu().numpy()
        if "origin_segment" in data_dict.keys():
            assert "inverse" in data_dict.keys()
            pred_label = pred_label[data_dict["inverse"]]
            segment = data_dict["origin_segment"]
        intersection, union, target = intersection_and_union(
            pred_label, segment, num_classes, cfg.data.ignore_index
        )
        intersection_sum += intersection
        union_sum += union
        target_sum += target
        log(f"eval progress action={action.name} scene={idx + 1}/{len(loader)} name={data_name}")

    iou_class = intersection_sum / (union_sum + 1e-10)
    acc_class = intersection_sum / (target_sum + 1e-10)
    m_iou = float(np.mean(iou_class))
    base_iou = float(np.mean(iou_class[:num_base]))
    novel_iou = float(np.mean(iou_class[num_base:]))
    hm_iou = float(2 * base_iou * novel_iou / (base_iou + novel_iou + 1e-10))
    m_acc = float(np.mean(acc_class))
    all_acc = float(np.sum(intersection_sum) / (np.sum(target_sum) + 1e-10))
    return (
        {"mIoU": m_iou, "Base": base_iou, "Novel": novel_iou, "HM": hm_iou, "mAcc": m_acc, "allAcc": all_acc},
        iou_class,
        {
            "correction_point_count": corr_points,
            "correction_point_ratio": corr_points / max(corr_seen, 1),
            "correction_mass": corr_mass,
        },
    )


def write_test_log(path: Path, action: Action, metric: dict[str, float], iou_class: np.ndarray, cfg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    class_names = list(cfg.data.names)
    lines = [
        f"Route19 standalone QAPS eval action={action.name}",
        "Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
        f"{metric['mIoU']:.4f}/{metric['Base']:.4f}/{metric['Novel']:.4f}/{metric['HM']:.4f}/{metric['mAcc']:.4f}/{metric['allAcc']:.4f}",
        f"Eval result: Final mIoU: {metric['mIoU']:.4f}, BASE: {metric['Base']:.4f}, NOVEL: {metric['Novel']:.4f}, hm_mIoU: {metric['HM']:.4f}",
    ]
    for idx, iou in enumerate(iou_class):
        name = class_names[idx] if idx < len(class_names) else str(idx)
        lines.append(f"Class_{idx} - {name} Result: iou/accuracy {float(iou):.4f}/nan")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["dataset"]), str(row["family"]))].append(row)
    out = []
    for (dataset, family), group in sorted(groups.items()):
        best = max(group, key=lambda r: float(r["HM"]))
        out.append(
            {
                "dataset": dataset,
                "family": family,
                "n": len(group),
                "best_action": best["action"],
                "best_HM": best["HM"],
                "mean_HM": mean(float(r["HM"]) for r in group),
                "mean_delta_HM": mean(float(r["delta_HM"]) for r in group),
                "best_delta_HM": float(best["delta_HM"]),
                "mean_delta_Base": mean(float(r["delta_Base"]) for r in group),
                "mean_delta_Novel": mean(float(r["delta_Novel"]) for r in group),
                "mean_correction_point_ratio": mean(float(r["correction_point_ratio"]) for r in group),
            }
        )
    return out


def diag_rows(dataset: str, split: str, cfg, support: dict, qstats: dict, actions: tuple[Action, ...]) -> tuple[list[dict[str, object]], dict[str, object]]:
    num_base = int(cfg.data.num_bases)
    names = list(cfg.data.names)
    rows = []
    for local in range(int(cfg.data.num_base_novels) - num_base):
        row = {
            "dataset": dataset,
            "split": split,
            "shot": 1,
            "class_index": local,
            "global_class_id": local + num_base,
            "name": names[local + num_base] if local + num_base < len(names) else str(local + num_base),
            "support_points": int(support["counts"][local].item()),
            "support_margin_c": float(torch.nan_to_num(support["margins"][local], nan=0.0).item()),
            "head_support_cosine_c": float(torch.nan_to_num(support["head_support_cosine"][local], nan=0.0).item()),
            "query_seed_count_c": int(qstats["seed_count"][local].item()),
            "query_seed_compactness_c": float(qstats["seed_sim_mean"][local].item()),
            "head_proto_agreement_c": float(qstats["head_proto_agreement"][local].item()),
            "proto_recovery_mass_c": int(qstats["recovery_count"][local].item()),
            "strong_base_conflict_mass_c": int(qstats["strong_base_conflict_count"][local].item()),
        }
        for action in actions:
            if action.family in {"QAPR", "QSP", "QSB", "BaseCW"}:
                selected = select_classes(action, support, qstats)
                row[f"gate_{action.name}"] = bool(selected[local].item())
        rows.append(row)
    split_summary = {
        "dataset": dataset,
        "split": split,
        "shot": 1,
        "base_win_ratio": qstats["base_win_ratio"],
        "novel_win_ratio": qstats["novel_win_ratio"],
        "near_boundary_ratio": qstats["near_boundary_ratio"],
        "strong_base_ratio": qstats["strong_base_ratio"],
        "support_margin_mean": float(torch.nanmean(support["margins"]).item()),
        "support_negative_count": int((support["margins"] < 0).sum().item()),
        "sampled_batches": qstats["sampled_batches"],
        "sampled_points": qstats["sampled_points"],
        "qapr_gate_class_count": int(select_classes(Action("tmp", "QAPR", alpha=0.1, cap=0.15, top_k=2), support, qstats).sum().item()),
        "qsp_gate_class_count": int(select_classes(Action("tmp", "QSP", alpha=0.1, beta=0.25, cap=0.15, top_k=2), support, qstats).sum().item()),
        "proto_recovery_mass_total": int(qstats["recovery_count"].sum().item()),
        "head_proto_agreement_mean": float(qstats["head_proto_agreement"].mean().item()),
        "query_seed_compactness_mean": float(qstats["seed_sim_mean"][qstats["seed_count"] > 0].mean().item()) if bool((qstats["seed_count"] > 0).any()) else 0.0,
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_metric_feedback": False,
    }
    return rows, split_summary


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

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if args.action_set == "smoke":
        actions = SMOKE_ACTIONS
    elif args.action_set == "safe":
        actions = SAFE_ACTIONS
    elif args.action_set == "hp":
        actions = HP_ACTIONS
    else:
        actions = FIRST_ACTIONS
    suffix = "regis1_" if splits == ["regis1"] else "full5_"
    suffix += args.action_set

    all_rows: list[dict[str, object]] = []
    all_diag_rows: list[dict[str, object]] = []
    split_summaries: list[dict[str, object]] = []

    try:
        for dataset in datasets:
            gpu = GPU_BY_DATASET.get(dataset, "6")
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
            device = args.device if args.device.startswith("cuda") else args.device
            for split in splits:
                config_path, weight_path, baseline_log = baseline_paths(dataset, split)
                if not config_path.is_file() or not weight_path.is_file() or not baseline_log.is_file():
                    raise RuntimeError(f"missing baseline artifacts for {dataset} {split}")
                baseline = metric_from_log(baseline_log)
                cfg = Config.fromfile(str(config_path))
                cfg.num_worker_per_gpu = args.num_worker
                log(f"load model dataset={dataset} split={split} gpu={gpu}")
                set_seed(args.seed)
                model = load_model(cfg, weight_path, device)
                support = extract_support(model, cfg, device, split, args.num_worker)
                qstats = collect_query_stats(
                    model,
                    cfg,
                    support,
                    device,
                    args.num_worker,
                    args.max_val_batches,
                    args.seed,
                )
                class_rows, split_summary = diag_rows(dataset, split, cfg, support, qstats, actions)
                all_diag_rows.extend(class_rows)
                split_summaries.append(split_summary)
                log(
                    f"diag dataset={dataset} split={split} base_win={qstats['base_win_ratio']:.4f} "
                    f"near={qstats['near_boundary_ratio']:.4f} recovery={int(qstats['recovery_count'].sum().item())}"
                )

                for action in actions:
                    selected = select_classes(action, support, qstats)
                    save_path = REPO / "exp" / dataset / f"{dataset}_k1_{action.name}_{split}_{TAG}_bs12"
                    test_log = save_path / "test.log"
                    if action.family == "baseline":
                        metric = baseline
                        iou_class = np.zeros(int(cfg.data.num_base_novels), dtype=float)
                        corr = {"correction_point_count": 0, "correction_point_ratio": 0.0, "correction_mass": 0.0}
                    elif test_log.is_file() and not args.force:
                        metric = metric_from_log(test_log)
                        iou_class = np.zeros(int(cfg.data.num_base_novels), dtype=float)
                        corr = {"correction_point_count": 0, "correction_point_ratio": 0.0, "correction_mass": 0.0}
                        log(f"reuse existing test_log action={action.name} path={test_log}")
                    else:
                        log(
                            f"eval start dataset={dataset} split={split} action={action.name} "
                            f"family={action.family} selected_classes={int(selected.sum().item())}"
                        )
                        metric, iou_class, corr = evaluate_action(
                            model,
                            cfg,
                            action,
                            support,
                            qstats,
                            selected,
                            device,
                            args.num_worker,
                        )
                        write_test_log(test_log, action, metric, iou_class, cfg)
                        log(
                            f"eval done dataset={dataset} split={split} action={action.name} "
                            f"HM={metric['HM']:.4f} dHM={metric['HM'] - baseline['HM']:+.4f}"
                        )
                    all_rows.append(
                        {
                            "dataset": dataset,
                            "split": split,
                            "action": action.name,
                            "family": action.family,
                            "mIoU": metric["mIoU"],
                            "Base": metric["Base"],
                            "Novel": metric["Novel"],
                            "HM": metric["HM"],
                            "baseline_Base": baseline["Base"],
                            "baseline_Novel": baseline["Novel"],
                            "baseline_HM": baseline["HM"],
                            "delta_Base": metric["Base"] - baseline["Base"],
                            "delta_Novel": metric["Novel"] - baseline["Novel"],
                            "delta_HM": metric["HM"] - baseline["HM"],
                            "selected_class_count": int(selected.sum().item()),
                            "correction_point_count": corr["correction_point_count"],
                            "correction_point_ratio": corr["correction_point_ratio"],
                            "correction_mass": corr["correction_mass"],
                            "base_win_ratio": qstats["base_win_ratio"],
                            "near_boundary_ratio": qstats["near_boundary_ratio"],
                            "strong_base_ratio": qstats["strong_base_ratio"],
                            "proto_recovery_mass_total": int(qstats["recovery_count"].sum().item()),
                            "head_proto_agreement_mean": float(qstats["head_proto_agreement"].mean().item()),
                            "query_seed_compactness_mean": split_summary["query_seed_compactness_mean"],
                            "alpha": action.alpha,
                            "beta": action.beta,
                            "cap": action.cap,
                            "top_k": action.top_k,
                            "point_budget": action.point_budget,
                            "eta": action.eta,
                            "boundary_upper": action.boundary_upper,
                            "uses_dataset_identity": False,
                            "uses_split_identity": False,
                            "uses_metric_feedback": False,
                        }
                    )
                del model
                torch.cuda.empty_cache()

        write_csv(LOG_DIR / f"route19_qaps_k1_eval_{suffix}_all_actions.csv", all_rows)
        write_csv(LOG_DIR / f"route19_qaps_k1_eval_{suffix}_family_means.csv", summarize(all_rows))
        write_csv(LOG_DIR / f"route19_qaps_k1_eval_{suffix}_class_rows.csv", all_diag_rows)
        write_csv(LOG_DIR / f"route19_qaps_k1_eval_{suffix}_split_summary.csv", split_summaries)
        manifest = {
            "tag": TAG,
            "datasets": datasets,
            "splits": splits,
            "action_set": args.action_set,
            "max_val_batches": args.max_val_batches,
            "seed": args.seed,
            "checkpoint_source": "k1 baseline_original",
            "uses_dataset_identity": False,
            "uses_split_identity": False,
            "uses_metric_feedback_for_action_generation": False,
            "actions": [action.__dict__ for action in actions],
        }
        (LOG_DIR / f"route19_qaps_k1_eval_{suffix}_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        family_rows = summarize(all_rows)
        lines = [TAG, f"datasets={','.join(datasets)} splits={','.join(splits)} action_set={args.action_set}", ""]
        lines.append("[family means]")
        for row in family_rows:
            lines.append(
                f"{row['dataset']} {row['family']} n={row['n']} best={row['best_action']} "
                f"bestHM={float(row['best_HM']):.4f} bestDelta={float(row['best_delta_HM']):+.4f} "
                f"meanDelta={float(row['mean_delta_HM']):+.4f} corrRatio={float(row['mean_correction_point_ratio']):.6f}"
            )
        lines.append("")
        lines.append("[actions]")
        for row in all_rows:
            lines.append(
                f"{row['dataset']} {row['split']} {row['action']} HM={float(row['HM']):.4f} "
                f"dHM={float(row['delta_HM']):+.4f} dBase={float(row['delta_Base']):+.4f} "
                f"dNovel={float(row['delta_Novel']):+.4f} selected={row['selected_class_count']} "
                f"corrRatio={float(row['correction_point_ratio']):.6f}"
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
    sys.exit(main())
