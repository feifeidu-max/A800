#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.data

REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.utils.config import Config


ROUTE21 = {
    ("scannet200", "regis2"): {
        "method": "upr_ai095_nbmix_fgtight",
        "hm": 0.4128,
        "config": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "weight": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis2_model_last.pth",
    },
    ("scannet200", "regis5"): {
        "method": "upr_ai095_nbmix_fgtight",
        "hm": 0.3918,
        "config": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis5_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "weight": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis5_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis5_model_last.pth",
    },
    ("scannetpp", "regis3"): {
        "method": "upr_ai095_nbmix_fgtight",
        "hm": 0.2909,
        "config": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis3_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "weight": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis3_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis3_model_last.pth",
    },
    ("scannetpp", "regis5"): {
        "method": "upr_ai095_nbmix_fgtight",
        "hm": 0.2887,
        "config": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis5_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
        "weight": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis5_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis5_model_last.pth",
    },
}


P2 = [
    ("scannet200", "regis2", "expand125_bgcap1", 0.3936, "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis2_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis2_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis2_model_last.pth"),
    ("scannet200", "regis2", "expand125_bgcap15", 0.4134, "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis2_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis2_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis2_model_last.pth"),
    ("scannet200", "regis5", "expand125_bgcap1", 0.4043, "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth"),
    ("scannet200", "regis5", "expand125_bgcap15", 0.4024, "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth"),
    ("scannetpp", "regis3", "expand125_bgcap1", 0.3567, "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth"),
    ("scannetpp", "regis3", "expand125_bgcap15", 0.3142, "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis3_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth"),
    ("scannetpp", "regis5", "expand125_bgcap1", 0.2663, "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth"),
    ("scannetpp", "regis5", "expand125_bgcap15", 0.2708, "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/config.py", "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis5_route23_p2_miniext_gpu67_20260601_run2_bs12_attempt01_bs12_chunk32768/model/regis5_model_last.pth"),
]


def resolve(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else REPO / p)


def load_cfg(config_path: str, weight: str) -> Config:
    cfg = Config.fromfile(resolve(config_path))
    cfg.weight = resolve(weight)
    return cfg


def load_model(cfg: Config) -> torch.nn.Module:
    model = build_model(cfg.model).cuda().eval()
    checkpoint = torch.load(cfg.weight, map_location="cpu")
    state = OrderedDict()
    for key, value in checkpoint["state_dict"].items():
        state[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(state, strict=True)
    return model


@torch.no_grad()
def infer_scene(model: torch.nn.Module, cfg: Config, data_dict: dict) -> torch.Tensor:
    pred = torch.zeros((data_dict["segment"].size, int(cfg.data.num_base_novels)), device="cuda")
    for fragment in data_dict["fragment_list"]:
        input_dict = collate_fn([fragment])
        for key, value in list(input_dict.items()):
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)
        logits = model(input_dict)["seg_logits"]
        part = F.softmax(logits, -1)
        bs = 0
        for be in input_dict["offset"]:
            pred[input_dict["index"][bs:be], :] += part[bs:be]
            bs = be
    return pred / pred.sum(dim=1, keepdim=True).clamp_min(1e-12)


def entropy(prob: torch.Tensor) -> torch.Tensor:
    return -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=1)


def pair_metrics(ref: torch.Tensor, cand: torch.Tensor, num_bases: int) -> dict[str, float]:
    ref = ref.float()
    cand = cand.float()
    ref_base = ref[:, :num_bases]
    cand_base = cand[:, :num_bases]
    ref_novel = ref[:, num_bases:]
    cand_novel = cand[:, num_bases:]
    ref_top_val, ref_top = ref.max(dim=1)
    cand_top_val, cand_top = cand.max(dim=1)
    ref_is_base = ref_top < num_bases
    cand_is_base = cand_top < num_bases
    changed = ref_top != cand_top
    high_conf_base = ref_is_base & (ref_top_val >= 0.70)
    high_conf_base_flip = high_conf_base & (~cand_is_base)
    ref_top2 = torch.topk(ref, k=2, dim=1).values
    cand_top2 = torch.topk(cand, k=2, dim=1).values
    low_margin = (ref_top2[:, 0] - ref_top2[:, 1]) <= 0.20
    base_to_novel = ref_is_base & (~cand_is_base)
    novel_to_base = (~ref_is_base) & cand_is_base
    out = {
        "n": float(ref.shape[0]),
        "ref_base_win_ratio": ref_is_base.float().mean().item(),
        "cand_base_win_ratio": cand_is_base.float().mean().item(),
        "delta_base_win_ratio": cand_is_base.float().mean().item() - ref_is_base.float().mean().item(),
        "ref_novel_mass": ref_novel.sum(dim=1).mean().item(),
        "cand_novel_mass": cand_novel.sum(dim=1).mean().item(),
        "delta_novel_mass": cand_novel.sum(dim=1).mean().item() - ref_novel.sum(dim=1).mean().item(),
        "ref_entropy": entropy(ref).mean().item(),
        "cand_entropy": entropy(cand).mean().item(),
        "delta_entropy": entropy(cand).mean().item() - entropy(ref).mean().item(),
        "ref_abs_margin": (ref_top2[:, 0] - ref_top2[:, 1]).mean().item(),
        "cand_abs_margin": (cand_top2[:, 0] - cand_top2[:, 1]).mean().item(),
        "delta_abs_margin": (cand_top2[:, 0] - cand_top2[:, 1]).mean().item() - (ref_top2[:, 0] - ref_top2[:, 1]).mean().item(),
        "disagreement_ratio": changed.float().mean().item(),
        "base_to_novel_ratio": base_to_novel.float().mean().item(),
        "novel_to_base_ratio": novel_to_base.float().mean().item(),
        "high_conf_base_total_ratio": high_conf_base.float().mean().item(),
        "high_conf_base_flip_total_ratio": high_conf_base_flip.float().mean().item(),
        "low_margin_total_ratio": low_margin.float().mean().item(),
        "low_margin_change_total_ratio": (low_margin & changed).float().mean().item(),
        "low_margin_base_to_novel_ratio": (low_margin & base_to_novel).float().mean().item(),
    }
    out["high_conf_base_flip_ratio"] = (
        high_conf_base_flip.float().sum().item() / max(1.0, high_conf_base.float().sum().item())
    )
    return out


def run_pair(dataset: str, split: str, candidate: str, hm: float, cfg_path: str, weight: str, max_batches: int) -> dict:
    ref_meta = ROUTE21[(dataset, split)]
    ref_cfg = load_cfg(ref_meta["config"], ref_meta["weight"])
    cand_cfg = load_cfg(cfg_path, weight)
    loader = torch.utils.data.DataLoader(
        build_dataset(ref_cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda batch: batch,
    )
    ref_model = load_model(ref_cfg)
    cand_model = load_model(cand_cfg)
    sums: dict[str, float] = {}
    total = 0.0
    scene_count = 0
    for idx, batch in enumerate(loader):
        if idx >= max_batches:
            break
        ref_prob = infer_scene(ref_model, ref_cfg, batch[0])
        cand_prob = infer_scene(cand_model, cand_cfg, batch[0])
        metrics = pair_metrics(ref_prob, cand_prob, int(ref_cfg.data.num_bases))
        weight_n = metrics.pop("n")
        total += weight_n
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + value * weight_n
        scene_count += 1
        del ref_prob, cand_prob
        torch.cuda.empty_cache()
    del ref_model, cand_model
    torch.cuda.empty_cache()
    row = {
        "dataset": dataset,
        "split": split,
        "candidate": candidate,
        "route21_method": ref_meta["method"],
        "route21_HM": ref_meta["hm"],
        "candidate_HM": hm,
        "delta_vs_route21": hm - ref_meta["hm"],
        "scene_count": scene_count,
        "sampled_points": int(total),
        "max_val_batches": max_batches,
    }
    for key, value in sums.items():
        row[key] = value / total if total else float("nan")
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scannet200", "scannetpp", "all"], default="all")
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--output-dir", default="/duqifei/duqifei/fewshot/logs/route23_p2_diag")
    args = parser.parse_args()
    rows = []
    for dataset, split, candidate, hm, cfg, weight in P2:
        if args.dataset != "all" and dataset != args.dataset:
            continue
        print(f"diag {dataset} {split} {candidate}", flush=True)
        rows.append(run_pair(dataset, split, candidate, hm, cfg, weight, args.max_val_batches))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"route23_p2_pair_diag_{args.dataset}_b{args.max_val_batches}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
