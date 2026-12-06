#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from pointcept.datasets import build_dataset
from pointcept.datasets.utils import collate_fn
from pointcept.models import build_model
from pointcept.utils.config import Config
from pointcept.utils.misc import intersection_and_union


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--biases", nargs="+", type=float, default=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--options", nargs="+", default=None)
    return parser.parse_args()


def move_to_device(batch, device):
    for key, value in list(batch.items()):
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=True)
    return batch


def load_model(cfg, weight_path, device):
    model = build_model(cfg.model).to(device)
    checkpoint = torch.load(weight_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    clean = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        clean[key] = value
    model.load_state_dict(clean, strict=False)
    model.eval()
    return model


@torch.no_grad()
def sweep(model, loader, cfg, biases, device):
    num_class = int(cfg.data.num_base_novels)
    num_base = int(cfg.data.num_bases)
    meters = {
        bias: {
            "intersection": np.zeros(num_class),
            "union": np.zeros(num_class),
            "target": np.zeros(num_class),
        }
        for bias in biases
    }

    for batch in loader:
        batch = move_to_device(batch, device)
        output = model(batch)
        logits = output["seg_logits"].detach()
        target = batch["segment"].detach().cpu().numpy()
        for bias in biases:
            adjusted = logits.clone()
            adjusted[:, num_base:] += float(bias)
            pred = adjusted.argmax(dim=1).cpu().numpy()
            intersection, union, target_area = intersection_and_union(
                pred, target, num_class, cfg.data.ignore_index
            )
            meters[bias]["intersection"] += intersection
            meters[bias]["union"] += union
            meters[bias]["target"] += target_area

    rows = []
    for bias in biases:
        intersection = meters[bias]["intersection"]
        union = meters[bias]["union"]
        target = meters[bias]["target"]
        iou_class = intersection / (union + 1e-10)
        acc_class = intersection / (target + 1e-10)
        miou = float(np.mean(iou_class))
        base = float(np.mean(iou_class[:num_base]))
        novel = float(np.mean(iou_class[num_base:]))
        hm = float(2 * base * novel / (base + novel + 1e-10))
        macc = float(np.mean(acc_class))
        allacc = float(np.sum(intersection) / (np.sum(target) + 1e-10))
        rows.append(
            {
                "novel_bias": bias,
                "mIoU": miou,
                "Base": base,
                "Novel": novel,
                "HM": hm,
                "mAcc": macc,
                "allAcc": allacc,
            }
        )
    return rows


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    model = load_model(cfg, Path(args.weight), args.device)
    loader = torch.utils.data.DataLoader(
        build_dataset(cfg.data.val),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_worker,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    rows = sweep(model, loader, cfg, args.biases, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            "bias={novel_bias:+.2f} mIoU={mIoU:.4f} Base={Base:.4f} "
            "Novel={Novel:.4f} HM={HM:.4f}".format(**row)
        )


if __name__ == "__main__":
    main()
