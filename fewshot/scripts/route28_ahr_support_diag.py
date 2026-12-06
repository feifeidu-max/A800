#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.config import Config


def ref_config(dataset: str, shot: int) -> Path:
    if shot == 1:
        name = f"{dataset}_k1_baseline_original_regis1_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12"
    elif shot == 5:
        name = f"{dataset}_k5_original_regis1_gfsvl_original_regis1_gpu67_20260525_run1_direct_bs12"
    else:
        raise ValueError(shot)
    return REPO / "exp" / dataset / name / "config.py"


def load_model(cfg: Config, weight: Path) -> torch.nn.Module:
    model = build_model(cfg.model).cuda()
    ckpt = torch.load(str(weight), map_location="cpu")
    state = ckpt["state_dict"]
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def diagnose(cfg: Config, model: torch.nn.Module, split: str) -> dict[str, object]:
    dataset = build_dataset(cfg.data[split])
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    num_bases = int(cfg.data.num_bases)
    num_classes = int(cfg.data.num_base_novels)
    num_novel = num_classes - num_bases
    margin_sum = torch.zeros(num_novel, device="cuda")
    count = torch.zeros(num_novel, device="cuda")
    correct = torch.zeros(num_novel, device="cuda")
    novel_pred = torch.zeros(num_novel, device="cuda")
    any_novel_pred = 0
    total = 0
    with torch.no_grad():
        for input_dict in loader:
            for key, value in input_dict.items():
                if isinstance(value, torch.Tensor):
                    input_dict[key] = value.cuda(non_blocking=True)
            point = model.backbone(Point(input_dict))
            feat = point.feat if isinstance(point, Point) else point
            logits = torch.cat([model.seg_head(feat), model.novel_seg_head(feat)], dim=1)
            segment = input_dict["segment"].long()
            pred = logits.argmax(dim=1)
            any_novel_pred += int((pred >= num_bases).sum().item())
            total += int((segment >= num_bases).sum().item())
            for class_id_tensor in segment.unique():
                class_id = int(class_id_tensor.item())
                if class_id < num_bases or class_id >= num_classes:
                    continue
                novel_idx = class_id - num_bases
                mask = segment == class_id
                class_logits = logits[mask]
                if class_logits.numel() == 0:
                    continue
                base_max = class_logits[:, :num_bases].max(dim=1).values
                true_novel = class_logits[:, class_id]
                margin_sum[novel_idx] += (true_novel - base_max).sum()
                count[novel_idx] += mask.sum()
                correct[novel_idx] += (pred[mask] == class_id).sum()
                novel_pred[novel_idx] += (pred[mask] >= num_bases).sum()
    valid = count > 0
    margins = torch.zeros_like(count)
    margins[valid] = margin_sum[valid] / count[valid]
    acc = torch.zeros_like(count)
    acc[valid] = correct[valid] / count[valid]
    novel_hit = torch.zeros_like(count)
    novel_hit[valid] = novel_pred[valid] / count[valid]
    return {
        "valid_count": int(valid.sum().item()),
        "support_points": int(count.sum().item()),
        "support_margin_mean": float(margins[valid].mean().item()) if valid.any() else 0.0,
        "support_margin_min": float(margins[valid].min().item()) if valid.any() else 0.0,
        "support_margin_max": float(margins[valid].max().item()) if valid.any() else 0.0,
        "support_true_acc_mean": float(acc[valid].mean().item()) if valid.any() else 0.0,
        "support_novel_pred_mean": float(novel_hit[valid].mean().item()) if valid.any() else 0.0,
        "support_any_novel_pred_ratio": float(any_novel_pred / max(total, 1)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("scannet200", "scannetpp"))
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--split", default="regis1")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=Path, default=Path("/tmp/route28_ahr_support_diag.json"))
    args = parser.parse_args()
    cfg = Config.fromfile(str(ref_config(args.dataset, args.shot)))
    model = load_model(cfg, args.weight)
    row = {
        "label": args.label,
        "dataset": args.dataset,
        "shot": args.shot,
        "split": args.split,
        "weight": str(args.weight),
        **diagnose(cfg, model, args.split),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
