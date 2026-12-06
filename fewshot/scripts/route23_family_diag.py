#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data

REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.utils.config import Config


SAFE_CONFIGS = {
    "scannet200": {
        "method": "BSSR-v2d",
        "family": "safe_default",
        "hm": 0.4117,
        "config": "exp/scannet200/scannet200_k1_BaseCW_0p50_regis1_route18_bssr_k1_baseanchored_gpu67_20260529_run1_bs12/config.py",
    },
    "scannetpp": {
        "method": "baseline",
        "family": "safe_default",
        "hm": 0.2876,
        "config": "exp/scannetpp/scannetpp_k1_baseline_original_regis1_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12/config.py",
    },
}


CANDIDATES = [
    {
        "candidate": "upr_ai095_nbmix_fgtight",
        "family": "original_fgtight",
        "scannet200_hm": 0.4062,
        "scannetpp_hm": 0.2942,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_regis1_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/config.py",
    },
    {
        "candidate": "upr_aioff_nbmix_fgtight",
        "family": "disabled_ai",
        "scannet200_hm": 0.3601,
        "scannetpp_hm": 0.2924,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_aioff_nbmix_fgtight_regis1_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_bgcap1",
        "family": "tight_bgcap",
        "scannet200_hm": 0.4130,
        "scannetpp_hm": 0.2708,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_bgcap1_regis1_route22_p2_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_blks1",
        "family": "block_ablation",
        "scannet200_hm": 0.3918,
        "scannetpp_hm": 0.2903,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_blks1_regis1_route22_p2_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_blks2",
        "family": "block_ablation",
        "scannet200_hm": 0.4021,
        "scannetpp_hm": 0.2863,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_blks2_regis1_route22_p2_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_expand125_bgcap1",
        "family": "balanced",
        "scannet200_hm": 0.4124,
        "scannetpp_hm": 0.2906,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis1_route22_p2_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_expand125_bgcap15",
        "family": "context_preserve",
        "scannet200_hm": 0.4018,
        "scannetpp_hm": 0.3009,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_expand125_bgcap15_regis1_route22_p2b_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_expand125_bgcap2",
        "family": "tight_bgcap",
        "scannet200_hm": 0.4136,
        "scannetpp_hm": 0.2852,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis1_route22_p2b_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_expand1375_bgcap2",
        "family": "context_preserve",
        "scannet200_hm": 0.3986,
        "scannetpp_hm": 0.3144,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_expand1375_bgcap2_regis1_route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
    {
        "candidate": "upr_ai095_nbmix_fgtight_expand15_bgcap15",
        "family": "context_preserve",
        "scannet200_hm": 0.3976,
        "scannetpp_hm": 0.2948,
        "config_template": "exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_expand15_bgcap15_regis1_route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1_bs12/config.py",
    },
]


def resolve(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else REPO / p)


def load_cfg(config_path: str) -> Config:
    return Config.fromfile(resolve(config_path))


def load_model(cfg: Config) -> torch.nn.Module:
    model = build_model(cfg.model).cuda().eval()
    checkpoint = torch.load(resolve(cfg.weight), map_location="cpu")
    weight = OrderedDict()
    for key, value in checkpoint["state_dict"].items():
        if key.startswith("module."):
            key = key[7:]
        weight[key] = value
    model.load_state_dict(weight, strict=True)
    return model


def load_bias(cfg: Config, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    bias_file = getattr(cfg, "eval_novel_logit_bias_file", "")
    if not bias_file:
        return None
    import json

    with open(resolve(bias_file), "r", encoding="utf-8") as f:
        values = json.load(f)
    return torch.as_tensor(values, dtype=dtype, device=device)


def apply_eval_bias(logits: torch.Tensor, cfg: Config, bias_vector: torch.Tensor | None) -> torch.Tensor:
    num_bases = int(cfg.data.num_bases)
    scalar = float(getattr(cfg, "eval_novel_logit_bias", 0.0))
    if scalar:
        logits[:, num_bases:] = logits[:, num_bases:] + scalar
    if bias_vector is not None:
        logits[:, num_bases:] = logits[:, num_bases:] + bias_vector.view(1, -1)
    return logits


@torch.no_grad()
def infer_scene(model: torch.nn.Module, cfg: Config, data_dict: dict) -> torch.Tensor:
    fragment_list = data_dict["fragment_list"]
    segment = data_dict["segment"]
    num_classes = int(cfg.data.num_base_novels)
    pred = torch.zeros((segment.size, num_classes), device="cuda")
    bias_vector = None

    for fragment in fragment_list:
        input_dict = collate_fn([fragment])
        for key, value in list(input_dict.items()):
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)
        idx_part = input_dict["index"]
        logits = model(input_dict)["seg_logits"]
        if bias_vector is None:
            bias_vector = load_bias(cfg, logits.dtype, logits.device)
        logits = apply_eval_bias(logits, cfg, bias_vector)
        part = F.softmax(logits, -1)
        bs = 0
        for be in input_dict["offset"]:
            pred[idx_part[bs:be], :] += part[bs:be]
            bs = be
    return pred / pred.sum(dim=1, keepdim=True).clamp_min(1e-12)


class Accumulator:
    def __init__(self) -> None:
        self.n = 0
        self.sums = {}

    def add(self, name: str, value: float, weight: int) -> None:
        self.sums[name] = self.sums.get(name, 0.0) + float(value) * int(weight)

    def add_count(self, count: int) -> None:
        self.n += int(count)

    def mean(self, name: str) -> float:
        if self.n == 0:
            return float("nan")
        return self.sums.get(name, 0.0) / self.n


def entropy_mean(prob: torch.Tensor) -> float:
    ent = -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=1)
    return float(ent.mean().item())


def add_pair_metrics(acc: Accumulator, ref: torch.Tensor, cand: torch.Tensor, num_bases: int) -> None:
    ref = ref.float()
    cand = cand.float()
    count = int(ref.shape[0])
    acc.add_count(count)

    ref_base = ref[:, :num_bases]
    ref_novel = ref[:, num_bases:]
    cand_base = cand[:, :num_bases]
    cand_novel = cand[:, num_bases:]

    ref_base_top = ref_base.max(dim=1).values
    ref_novel_top = ref_novel.max(dim=1).values
    cand_base_top = cand_base.max(dim=1).values
    cand_novel_top = cand_novel.max(dim=1).values

    ref_top_val, ref_top = ref.max(dim=1)
    cand_top_val, cand_top = cand.max(dim=1)
    ref_top2 = torch.topk(ref, k=2, dim=1).values
    cand_top2 = torch.topk(cand, k=2, dim=1).values

    ref_is_base = ref_top < num_bases
    cand_is_base = cand_top < num_bases
    changed = ref_top != cand_top
    base_to_novel = ref_is_base & (~cand_is_base)
    novel_to_base = (~ref_is_base) & cand_is_base
    base_to_base_changed = ref_is_base & cand_is_base & changed
    novel_to_novel_changed = (~ref_is_base) & (~cand_is_base) & changed

    ref_margin = ref_top2[:, 0] - ref_top2[:, 1]
    low_margin = ref_margin <= 0.20
    high_conf_base = ref_is_base & (ref_top_val >= 0.70)
    high_conf_base_flip = high_conf_base & (~cand_is_base)

    acc.add("ref_base_win_ratio", ref_is_base.float().mean().item(), count)
    acc.add("candidate_base_win_ratio", cand_is_base.float().mean().item(), count)
    acc.add("ref_novel_mass", ref_novel.sum(dim=1).mean().item(), count)
    acc.add("candidate_novel_mass", cand_novel.sum(dim=1).mean().item(), count)
    acc.add("ref_base_mass", ref_base.sum(dim=1).mean().item(), count)
    acc.add("candidate_base_mass", cand_base.sum(dim=1).mean().item(), count)
    acc.add("ref_entropy", entropy_mean(ref), count)
    acc.add("candidate_entropy", entropy_mean(cand), count)
    acc.add("ref_base_minus_novel_margin", (ref_base_top - ref_novel_top).mean().item(), count)
    acc.add("candidate_base_minus_novel_margin", (cand_base_top - cand_novel_top).mean().item(), count)
    acc.add("ref_abs_margin", ref_margin.mean().item(), count)
    acc.add("candidate_abs_margin", (cand_top2[:, 0] - cand_top2[:, 1]).mean().item(), count)
    acc.add("candidate_ref_disagreement_ratio", changed.float().mean().item(), count)
    acc.add("base_to_novel_ratio", base_to_novel.float().mean().item(), count)
    acc.add("novel_to_base_ratio", novel_to_base.float().mean().item(), count)
    acc.add("base_to_base_changed_ratio", base_to_base_changed.float().mean().item(), count)
    acc.add("novel_to_novel_changed_ratio", novel_to_novel_changed.float().mean().item(), count)
    acc.add("high_conf_base_total_ratio", high_conf_base.float().mean().item(), count)
    acc.add("high_conf_base_flip_total_ratio", high_conf_base_flip.float().mean().item(), count)
    if int(high_conf_base.sum().item()) > 0:
        acc.add(
            "high_conf_base_flip_ratio",
            high_conf_base_flip.float().sum().item() / high_conf_base.float().sum().item(),
            count,
        )
    acc.add("low_margin_total_ratio", low_margin.float().mean().item(), count)
    acc.add("low_margin_change_total_ratio", (low_margin & changed).float().mean().item(), count)
    if int(low_margin.sum().item()) > 0:
        acc.add(
            "low_margin_change_ratio",
            (low_margin & changed).float().sum().item() / low_margin.float().sum().item(),
            count,
        )
        acc.add(
            "low_margin_base_to_novel_ratio",
            (low_margin & base_to_novel).float().sum().item() / low_margin.float().sum().item(),
            count,
        )


def run_pair(dataset: str, candidate: dict, max_batches: int) -> dict:
    safe = SAFE_CONFIGS[dataset]
    safe_cfg = load_cfg(safe["config"])
    cand_cfg_path = candidate["config_template"].format(dataset=dataset)
    cand_cfg = load_cfg(cand_cfg_path)
    loader = torch.utils.data.DataLoader(
        build_dataset(safe_cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda batch: batch,
    )

    safe_model = load_model(safe_cfg)
    cand_model = load_model(cand_cfg)
    acc = Accumulator()
    scene_count = 0
    num_bases = int(safe_cfg.data.num_bases)

    for idx, batch in enumerate(loader):
        if idx >= max_batches:
            break
        data_dict = batch[0]
        ref_prob = infer_scene(safe_model, safe_cfg, data_dict)
        cand_prob = infer_scene(cand_model, cand_cfg, data_dict)
        add_pair_metrics(acc, ref_prob, cand_prob, num_bases)
        scene_count += 1
        del ref_prob, cand_prob
        torch.cuda.empty_cache()

    del safe_model, cand_model
    torch.cuda.empty_cache()

    row = {
        "dataset": dataset,
        "split": "regis1",
        "shot": 1,
        "safe_method": safe["method"],
        "safe_family": safe["family"],
        "safe_HM_audit_only": safe["hm"],
        "candidate": candidate["candidate"],
        "family": candidate["family"],
        "candidate_HM_audit_only": candidate[f"{dataset}_hm"],
        "candidate_delta_vs_safe_audit_only": candidate[f"{dataset}_hm"] - safe["hm"],
        "max_val_batches": max_batches,
        "scene_count": scene_count,
        "sampled_points": acc.n,
        "candidate_config": cand_cfg_path,
        "safe_config": safe["config"],
    }

    names = [
        "ref_base_win_ratio",
        "candidate_base_win_ratio",
        "ref_novel_mass",
        "candidate_novel_mass",
        "ref_base_mass",
        "candidate_base_mass",
        "ref_entropy",
        "candidate_entropy",
        "ref_base_minus_novel_margin",
        "candidate_base_minus_novel_margin",
        "ref_abs_margin",
        "candidate_abs_margin",
        "candidate_ref_disagreement_ratio",
        "base_to_novel_ratio",
        "novel_to_base_ratio",
        "base_to_base_changed_ratio",
        "novel_to_novel_changed_ratio",
        "high_conf_base_total_ratio",
        "high_conf_base_flip_ratio",
        "high_conf_base_flip_total_ratio",
        "low_margin_total_ratio",
        "low_margin_change_ratio",
        "low_margin_change_total_ratio",
        "low_margin_base_to_novel_ratio",
    ]
    for name in names:
        row[name] = acc.mean(name)
    row["delta_base_win_ratio"] = row["candidate_base_win_ratio"] - row["ref_base_win_ratio"]
    row["delta_novel_mass"] = row["candidate_novel_mass"] - row["ref_novel_mass"]
    row["delta_base_mass"] = row["candidate_base_mass"] - row["ref_base_mass"]
    row["delta_entropy"] = row["candidate_entropy"] - row["ref_entropy"]
    row["delta_base_minus_novel_margin"] = (
        row["candidate_base_minus_novel_margin"] - row["ref_base_minus_novel_margin"]
    )
    row["delta_abs_margin"] = row["candidate_abs_margin"] - row["ref_abs_margin"]
    row["uses_dataset_identity"] = False
    row["uses_split_identity"] = False
    row["uses_metric_feedback_for_deployed_rule"] = False
    return row


def write_inventory(output_dir: Path) -> None:
    path = output_dir / "route23_existing_candidate_inventory.csv"
    fields = [
        "candidate",
        "family",
        "scannet200_HM_audit_only",
        "scannetpp_HM_audit_only",
        "scannet200_dSafe_audit_only",
        "scannetpp_dSafe_audit_only",
        "config_template",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in CANDIDATES:
            writer.writerow(
                {
                    "candidate": c["candidate"],
                    "family": c["family"],
                    "scannet200_HM_audit_only": c["scannet200_hm"],
                    "scannetpp_HM_audit_only": c["scannetpp_hm"],
                    "scannet200_dSafe_audit_only": c["scannet200_hm"] - SAFE_CONFIGS["scannet200"]["hm"],
                    "scannetpp_dSafe_audit_only": c["scannetpp_hm"] - SAFE_CONFIGS["scannetpp"]["hm"],
                    "config_template": c["config_template"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scannet200", "scannetpp", "all"], default="all")
    parser.add_argument("--candidate", default="", help="candidate name substring filter")
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument(
        "--output-dir",
        default="/duqifei/duqifei/fewshot/logs/route23_family_router_p0",
    )
    args = parser.parse_args()

    torch.multiprocessing.set_sharing_strategy("file_system")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_inventory(output_dir)

    datasets = ["scannet200", "scannetpp"] if args.dataset == "all" else [args.dataset]
    candidates = [
        c for c in CANDIDATES if not args.candidate or args.candidate in c["candidate"]
    ]
    rows = []
    for dataset in datasets:
        for candidate in candidates:
            cfg_path = resolve(candidate["config_template"].format(dataset=dataset))
            if not os.path.isfile(cfg_path):
                print(f"skip missing config dataset={dataset} candidate={candidate['candidate']} path={cfg_path}", flush=True)
                continue
            print(f"diag dataset={dataset} candidate={candidate['candidate']}", flush=True)
            rows.append(run_pair(dataset, candidate, args.max_val_batches))

    out = output_dir / f"route23_family_diag_regis1_{args.dataset}.csv"
    if rows:
        fields = list(rows[0].keys())
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {out} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
