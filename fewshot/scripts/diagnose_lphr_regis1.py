#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from pointcept.datasets import build_dataset
from pointcept.datasets.utils import collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.config import Config, DictAction


VAL_RE = re.compile(
    r"Class_(\d+)\s+-\s+(.*?)\s+Final Result:\s+iou\s+([0-9.]+)"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-val-batches", type=int, default=80)
    parser.add_argument("--max-quantile-points", type=int, default=2000000)
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--regis-key", default="regis1")
    parser.add_argument("--options", nargs="+", action=DictAction, default=None)
    return parser.parse_args()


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
    novel_max_sum = torch.zeros(num_novel, device=device)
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
            novel_logits = class_logits[:, num_base:]
            novel_max = novel_logits.max(dim=1).values
            novel_true = class_logits[:, cid]
            base_max_sum[idx] += base_max.sum()
            novel_true_sum[idx] += novel_true.sum()
            novel_max_sum[idx] += novel_max.sum()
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
        "support_novel_max_logit": mean_by_count(novel_max_sum).detach().cpu(),
        "support_true_minus_base_margin": mean_by_count(margin_sum).detach().cpu(),
        "base_head_norm_mean": model.seg_head.weight.detach().norm(dim=1).mean().cpu(),
        "novel_head_norm_mean": model.novel_seg_head.weight.detach().norm(dim=1).mean().cpu(),
        "novel_head_norm_min": model.novel_seg_head.weight.detach().norm(dim=1).min().cpu(),
        "novel_head_norm_max": model.novel_seg_head.weight.detach().norm(dim=1).max().cpu(),
    }


@torch.no_grad()
def extract_val_logit_stats(
    model, loader, cfg, device: str, max_batches: int, max_quantile_points: int
):
    model.eval()
    num_base = int(cfg.data.num_bases)
    base_wins = 0
    novel_wins = 0
    total = 0
    base_max_values = []
    novel_max_values = []
    margins = []
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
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
        "sampled_batches": min(max_batches, batch_idx + 1),
        "base_win_ratio": base_wins / total,
        "novel_win_ratio": novel_wins / total,
        "base_max_mean": float(base_max_all.mean().item()),
        "novel_max_mean": float(novel_max_all.mean().item()),
        "novel_minus_base_margin_mean": float(margin_all.mean().item()),
        "novel_minus_base_margin_p10": float(torch.quantile(margin_for_quantile, 0.10).item()),
        "novel_minus_base_margin_p50": float(torch.quantile(margin_for_quantile, 0.50).item()),
        "novel_minus_base_margin_p90": float(torch.quantile(margin_for_quantile, 0.90).item()),
    }


def parse_class_iou(test_log: Path):
    if not test_log.is_file():
        return {}
    rows = {}
    for match in VAL_RE.finditer(test_log.read_text(errors="ignore")):
        class_id = int(match.group(1))
        rows[class_id] = {"name": match.group(2), "iou": float(match.group(3))}
    return rows


def tensor_item(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.item())
        return [float(x) for x in value.tolist()]
    return value


def main():
    args = parse_args()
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

    support = extract_support_stats(model, regis_loader, cfg, device)
    val_logits = extract_val_logit_stats(
        model,
        val_loader,
        cfg,
        device,
        args.max_val_batches,
        args.max_quantile_points,
    )
    class_iou = parse_class_iou(Path(cfg.save_path) / "test.log")

    num_base = int(cfg.data.num_bases)
    names = list(cfg.data.names)
    class_rows = []
    for local_idx in range(int(cfg.data.num_base_novels) - num_base):
        global_idx = local_idx + num_base
        # Most GFS-VL test logs enumerate all evaluated classes with global ids.
        # Some narrow novel-only evaluations may enumerate novel classes from 0,
        # so keep the local-id fallback only when the global-id row is absent.
        iou_row = class_iou.get(global_idx, class_iou.get(local_idx, {}))
        row = {
            "class_id": global_idx,
            "global_class_id": global_idx,
            "local_novel_id": local_idx,
            "name": names[global_idx] if global_idx < len(names) else str(global_idx),
            "eval_name": iou_row.get("name"),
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
            "iou": iou_row.get("iou"),
        }
        class_rows.append(row)

    result = {
        "config_file": args.config_file,
        "weight": args.weight,
        "regis_key": args.regis_key,
        "save_path": cfg.save_path,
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
        },
        "val_logit_summary": val_logits,
        "class_rows": class_rows,
        "low_iou_rows": sorted(
            [row for row in class_rows if row["iou"] is not None],
            key=lambda row: row["iou"],
        )[:10],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["head_norm", "support_summary", "val_logit_summary", "low_iou_rows"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
