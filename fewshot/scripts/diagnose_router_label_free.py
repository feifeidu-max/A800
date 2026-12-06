#!/usr/bin/env python3
"""Generate label-free router diagnostics for GFS-VL checkpoints.

This is a clean variant of the historical diagnostic script.  It never parses
test.log and never writes IoU fields.  Outputs are restricted to support-set
evidence and unlabeled validation/query logit statistics.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets import build_dataset
from pointcept.datasets.utils import collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.config import Config, DictAction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-val-batches", type=int, default=80)
    parser.add_argument(
        "--val-sample-mode",
        choices=("first", "even"),
        default="first",
        help="How to choose unlabeled query batches for logit statistics.",
    )
    parser.add_argument("--max-quantile-points", type=int, default=2_000_000)
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--regis-key", default="regis1")
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--options", nargs="+", action=DictAction, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(cfg, weight_path: Path, device: str):
    model = build_model(cfg.model).to(device)
    checkpoint = torch.load(weight_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        cleaned[key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    return model, list(missing), list(unexpected)


def move_to_device(batch, device: str):
    for key, value in list(batch.items()):
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=True)
    return batch


@torch.no_grad()
def extract_support_stats(model, loader, cfg, device: str):
    model.eval()
    num_base = int(cfg.data.num_bases)
    num_total = int(cfg.data.num_base_novels)
    num_novel = num_total - num_base
    feat_dim = model.novel_seg_head.in_features
    proto_sum = torch.zeros(num_novel, feat_dim, device=device)
    counts = torch.zeros(num_novel, device=device)
    base_max_sum = torch.zeros(num_novel, device=device)
    novel_true_sum = torch.zeros(num_novel, device=device)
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
            idx = cid - num_base
            mask = segment == cid
            class_feat = feat[mask]
            class_logits = logits[mask]
            proto_sum[idx] += class_feat.sum(dim=0)
            counts[idx] += class_feat.shape[0]
            base_max = class_logits[:, :num_base].max(dim=1).values
            novel_true = class_logits[:, cid]
            base_max_sum[idx] += base_max.sum()
            novel_true_sum[idx] += novel_true.sum()
            margin_sum[idx] += (novel_true - base_max).sum()
            sample_counts[idx] += class_logits.shape[0]

    valid = counts > 0
    support_proto = torch.zeros_like(proto_sum)
    support_proto[valid] = F.normalize(
        proto_sum[valid] / counts[valid].unsqueeze(1), dim=1
    )
    head = F.normalize(model.novel_seg_head.weight.detach(), dim=1)
    cosine = torch.full((num_novel,), float("nan"), device=device)
    cosine[valid] = (head[valid] * support_proto[valid]).sum(dim=1)

    def mean_by_count(values):
        out = torch.full((num_novel,), float("nan"), device=device)
        mask = sample_counts > 0
        out[mask] = values[mask] / sample_counts[mask]
        return out

    return {
        "counts": counts.detach().cpu(),
        "valid": valid.detach().cpu(),
        "head_support_cosine": cosine.detach().cpu(),
        "support_base_max_logit": mean_by_count(base_max_sum).detach().cpu(),
        "support_true_novel_logit": mean_by_count(novel_true_sum).detach().cpu(),
        "support_true_minus_base_margin": mean_by_count(margin_sum).detach().cpu(),
        "base_head_norm_mean": model.seg_head.weight.detach().norm(dim=1).mean().cpu(),
        "novel_head_norm_mean": model.novel_seg_head.weight.detach().norm(dim=1).mean().cpu(),
        "novel_head_norm_min": model.novel_seg_head.weight.detach().norm(dim=1).min().cpu(),
        "novel_head_norm_max": model.novel_seg_head.weight.detach().norm(dim=1).max().cpu(),
    }


@torch.no_grad()
def extract_val_logit_stats(
    model,
    loader,
    cfg,
    device: str,
    max_batches: int,
    max_quantile_points: int,
    sample_mode: str,
):
    model.eval()
    num_base = int(cfg.data.num_bases)
    base_wins = 0
    novel_wins = 0
    total = 0
    base_max_values = []
    novel_max_values = []
    margins = []
    loader_len = len(loader)
    if sample_mode == "even" and max_batches < loader_len:
        selected = set(
            int(x)
            for x in torch.linspace(
                0, loader_len - 1, steps=max_batches, dtype=torch.long
            ).tolist()
        )
    else:
        selected = None
    consumed_batches = 0
    last_batch_idx = -1
    for batch_idx, batch in enumerate(loader):
        if selected is None:
            if consumed_batches >= max_batches:
                break
        elif batch_idx not in selected:
            continue
        last_batch_idx = batch_idx
        batch = move_to_device(batch, device)
        output = model(batch)
        logits = output["seg_logits"]
        base_max = logits[:, :num_base].max(dim=1).values
        novel_max = logits[:, num_base:].max(dim=1).values
        base_wins += int((base_max >= novel_max).sum().item())
        novel_wins += int((novel_max > base_max).sum().item())
        total += int(logits.shape[0])
        base_max_values.append(base_max.detach().cpu())
        novel_max_values.append(novel_max.detach().cpu())
        margins.append((novel_max - base_max).detach().cpu())
        consumed_batches += 1

    if total == 0:
        return {}
    base_max_all = torch.cat(base_max_values)
    novel_max_all = torch.cat(novel_max_values)
    margin_all = torch.cat(margins)
    if margin_all.numel() > max_quantile_points:
        idx = torch.linspace(
            0,
            margin_all.numel() - 1,
            steps=max_quantile_points,
            dtype=torch.long,
        )
        margin_for_quantile = margin_all[idx]
    else:
        margin_for_quantile = margin_all
    return {
        "sampled_points": total,
        "sampled_batches": consumed_batches,
        "loader_batches": loader_len,
        "last_batch_idx": last_batch_idx,
        "val_sample_mode": sample_mode,
        "base_win_ratio": base_wins / total,
        "novel_win_ratio": novel_wins / total,
        "base_max_mean": float(base_max_all.mean().item()),
        "novel_max_mean": float(novel_max_all.mean().item()),
        "novel_minus_base_margin_mean": float(margin_all.mean().item()),
        "novel_minus_base_margin_p10": float(torch.quantile(margin_for_quantile, 0.10).item()),
        "novel_minus_base_margin_p50": float(torch.quantile(margin_for_quantile, 0.50).item()),
        "novel_minus_base_margin_p90": float(torch.quantile(margin_for_quantile, 0.90).item()),
    }


def tensor_item(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.item())
        return [float(x) for x in value.tolist()]
    return value


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    cfg = Config.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    cfg.num_worker_per_gpu = args.num_worker
    device = args.device
    model, missing, unexpected = load_model(cfg, Path(args.weight), device)

    if not hasattr(cfg.data, args.regis_key):
        raise AttributeError(f"{args.regis_key} not found in cfg.data")
    regis_cfg = getattr(cfg.data, args.regis_key)
    regis_loader = torch.utils.data.DataLoader(
        build_dataset(regis_cfg),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_worker,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = torch.utils.data.DataLoader(
        build_dataset(cfg.data.val),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_worker,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # GridSample(mode="train") randomly selects one point per voxel.  Resetting
    # the seed before each traversal makes the diagnostic reproducible without
    # changing the training/evaluation config.
    set_seed(args.seed + 17)
    support = extract_support_stats(model, regis_loader, cfg, device)
    set_seed(args.seed + 31)
    val_logits = extract_val_logit_stats(
        model,
        val_loader,
        cfg,
        device,
        args.max_val_batches,
        args.max_quantile_points,
        args.val_sample_mode,
    )

    num_base = int(cfg.data.num_bases)
    names = list(cfg.data.names)
    class_rows = []
    for local_idx in range(int(cfg.data.num_base_novels) - num_base):
        global_idx = local_idx + num_base
        row = {
            "class_id": global_idx,
            "global_class_id": global_idx,
            "local_novel_id": local_idx,
            "name": names[global_idx] if global_idx < len(names) else str(global_idx),
            "support_points": int(support["counts"][local_idx].item()),
            "head_support_cosine": tensor_item(support["head_support_cosine"][local_idx]),
            "support_true_minus_base_margin": tensor_item(
                support["support_true_minus_base_margin"][local_idx]
            ),
            "support_true_novel_logit": tensor_item(
                support["support_true_novel_logit"][local_idx]
            ),
            "support_base_max_logit": tensor_item(
                support["support_base_max_logit"][local_idx]
            ),
        }
        class_rows.append(row)

    margins = [
        row["support_true_minus_base_margin"]
        for row in class_rows
        if row["support_true_minus_base_margin"] is not None
    ]
    result = {
        "config_file": args.config_file,
        "weight": args.weight,
        "regis_key": args.regis_key,
        "seed": args.seed,
        "val_sample_mode": args.val_sample_mode,
        "save_path": cfg.save_path,
        "label_free": True,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "head_norm": {
            "base_mean": tensor_item(support["base_head_norm_mean"]),
            "novel_mean": tensor_item(support["novel_head_norm_mean"]),
            "novel_min": tensor_item(support["novel_head_norm_min"]),
            "novel_max": tensor_item(support["novel_head_norm_max"]),
        },
        "support_summary": {
            "valid_ratio": float(support["valid"].float().mean().item()),
            "head_support_cosine_mean": float(
                torch.nanmean(support["head_support_cosine"]).item()
            ),
            "head_support_cosine_min": float(
                torch.nan_to_num(support["head_support_cosine"], nan=1.0).min().item()
            ),
            "support_margin_mean": float(
                torch.nanmean(support["support_true_minus_base_margin"]).item()
            ),
            "support_negative_count": int(sum(1 for margin in margins if margin < 0)),
        },
        "val_logit_summary": val_logits,
        "class_rows": class_rows,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "label_free": result["label_free"],
                "head_norm": result["head_norm"],
                "support_summary": result["support_summary"],
                "val_logit_summary": result["val_logit_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
