#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from pointcept.datasets import build_dataset, collate_fn
from pointcept.engines.defaults import default_config_parser, default_setup
from pointcept.engines.train import TRAINERS
from pointcept.utils.config import DictAction


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose GFS-VL PS/AI seed reliability on selected registration splits."
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", required=True, choices=["scannet200", "scannetpp"])
    parser.add_argument("--splits", nargs="+", default=["regis1", "regis3"])
    parser.add_argument("--ps-thresh", type=float, default=0.55)
    parser.add_argument("--ai-thresh", type=float, default=None)
    parser.add_argument("--max-train-batches", type=int, default=60)
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--save-path", default="")
    parser.add_argument("--options", nargs="+", action=DictAction, default=None)
    return parser.parse_args()


def to_device(batch):
    for key, value in list(batch.items()):
        if isinstance(value, torch.Tensor):
            batch[key] = value.cuda(non_blocking=True)
    return batch


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def quantiles(values):
    if not values:
        return {"mean": None, "p10": None, "p50": None, "p90": None}
    tensor = torch.tensor(values, dtype=torch.float32)
    return {
        "mean": float(tensor.mean().item()),
        "p10": float(torch.quantile(tensor, 0.10).item()),
        "p50": float(torch.quantile(tensor, 0.50).item()),
        "p90": float(torch.quantile(tensor, 0.90).item()),
    }


def update_class(stats, class_id, **kwargs):
    row = stats[int(class_id)]
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            value = value.item()
        row[key] += float(value)


def local_consensus_stats(grid_coord, pred_classes, candidate_mask, num_classes, voxel_size=8):
    if grid_coord is None or candidate_mask.numel() == 0 or int(candidate_mask.sum().item()) == 0:
        return candidate_mask, torch.zeros_like(candidate_mask, dtype=torch.float32), torch.zeros_like(candidate_mask, dtype=torch.float32)

    candidate_idx = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
    coords = grid_coord[candidate_idx].long()
    if voxel_size > 1:
        coords = torch.div(coords, voxel_size, rounding_mode="floor")
    classes = pred_classes[candidate_idx].long()

    _, inverse = torch.unique(coords, dim=0, return_inverse=True)
    num_cells = int(inverse.max().item()) + 1
    cell_count = torch.bincount(inverse, minlength=num_cells).float()
    pair_key = inverse * int(num_classes) + classes
    pair_count_all = torch.bincount(pair_key, minlength=num_cells * int(num_classes)).float()
    pair_count = pair_count_all[pair_key]
    ratio = pair_count / cell_count[inverse].clamp_min(1.0)

    count_full = torch.zeros_like(candidate_mask, dtype=torch.float32)
    ratio_full = torch.zeros_like(candidate_mask, dtype=torch.float32)
    count_full[candidate_idx] = pair_count
    ratio_full[candidate_idx] = ratio
    keep = torch.zeros_like(candidate_mask, dtype=torch.bool)
    keep[candidate_idx] = (pair_count >= 4) & (ratio >= 0.55)
    return keep, count_full, ratio_full


@torch.no_grad()
def compute_vlm_proto(trainer, split_key):
    cfg = trainer.cfg
    val_cfg = getattr(cfg.data, split_key)
    val_data = build_dataset(val_cfg)
    loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, int(cfg.num_worker_per_gpu)),
        pin_memory=True,
        sampler=None,
        collate_fn=collate_fn,
    )
    return trainer.extract_3d_vlm_proto(loader)


@torch.no_grad()
def diagnose_split(trainer, split_key, ps_thresh, ai_thresh, max_train_batches):
    cfg = trainer.cfg
    num_base = int(cfg.data.num_bases)
    num_total = int(cfg.data.num_base_novels)
    ai_thresh = float(ai_thresh if ai_thresh is not None else cfg.ai_thresh)
    trainer.vlm_novel_proto = compute_vlm_proto(trainer, split_key)

    val_cfg = getattr(cfg.data, split_key)
    cfg.data.train.k_shot = cfg.k_shot
    cfg.data.train.seed = val_cfg["seed"]
    cfg.data.train.nb_mix_blks = cfg.nb_mix_blks
    train_loader = trainer.build_train_loader()

    class_stats = defaultdict(lambda: defaultdict(float))
    global_stats = defaultdict(float)
    sim_values = []
    ai_sim_values = []
    seed_consensus_ratios = []
    ai_consensus_ratios = []

    for batch_idx, input_dict in enumerate(train_loader):
        if batch_idx >= max_train_batches:
            break
        input_dict = to_device(input_dict)
        ret_dict = trainer.VLM_3D(trainer.construct_3D_vlm_input(input_dict))
        raw_pred = ret_dict["seg_preds"].clone()
        feats = ret_dict["all_feats"].clone()
        labels = input_dict["segment"].clone()
        bg_label_mask = labels == -1
        offset = input_dict["offset"].tolist()
        grid_all = input_dict.get("grid_coord")
        mask_all = input_dict.get("mask")
        global_stats["batches"] += 1
        global_stats["points"] += int(raw_pred.numel())
        global_stats["bg_points"] += int(bg_label_mask.sum().item())

        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            pred_cloud_raw = raw_pred[start_idx:end_idx].clone()
            pred_cloud = pred_cloud_raw.clone()
            feat_cloud = feats[start_idx:end_idx].clone()
            cur_label = labels[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            cur_grid = grid_all[start_idx:end_idx] if grid_all is not None else None
            cur_mask = mask_all[start_idx:end_idx].clone() if mask_all is not None else None

            for class_id_tensor in pred_cloud_raw.unique():
                class_id = int(class_id_tensor.item())
                class_mask_raw = pred_cloud_raw == class_id
                raw_count = int(class_mask_raw.sum().item())
                if class_id < num_base:
                    global_stats["raw_base_pred_points"] += raw_count
                    pred_cloud[class_mask_raw] = -1
                    continue
                if class_id < 0 or class_id >= num_total:
                    continue

                proto = feat_cloud[class_mask_raw].mean(dim=0)
                novel_proto = trainer.vlm_novel_proto[class_id - num_base]
                similarity = float(torch.cosine_similarity(proto, novel_proto, dim=0).item())
                sim_values.append(similarity)
                keep = similarity >= ps_thresh
                bg_count = int((class_mask_raw & cur_bg_mask).sum().item())
                update_class(class_stats, class_id, raw_pred_points=raw_count, raw_bg_points=bg_count)
                class_stats[class_id]["cloud_hits"] += 1.0
                class_stats[class_id]["prototype_similarity_sum"] += similarity
                class_stats[class_id]["prototype_similarity_count"] += 1.0
                if keep:
                    update_class(class_stats, class_id, ps_kept_points=raw_count, ps_kept_bg_points=bg_count)
                    global_stats["ps_kept_points"] += raw_count
                    global_stats["ps_kept_bg_points"] += bg_count
                else:
                    update_class(class_stats, class_id, ps_filtered_points=raw_count, ps_filtered_bg_points=bg_count)
                    global_stats["ps_filtered_points"] += raw_count
                    global_stats["ps_filtered_bg_points"] += bg_count
                    pred_cloud[class_mask_raw] = -1

            ps_seed_mask = (pred_cloud >= num_base) & cur_bg_mask
            seed_cons_keep, _, seed_ratio = local_consensus_stats(
                cur_grid,
                pred_cloud.clamp_min(0),
                ps_seed_mask,
                num_total,
                voxel_size=8,
            )
            if int(ps_seed_mask.sum().item()) > 0:
                seed_consensus_ratios.extend(seed_ratio[ps_seed_mask].detach().cpu().tolist())
            seed_cons_points = int((ps_seed_mask & seed_cons_keep).sum().item())
            global_stats["ps_seed_points"] += int(ps_seed_mask.sum().item())
            global_stats["ps_seed_consensus_points"] += seed_cons_points
            for cid in pred_cloud[ps_seed_mask].unique():
                class_mask = ps_seed_mask & (pred_cloud == cid)
                update_class(
                    class_stats,
                    int(cid.item()),
                    seed_consensus_keep_points=int((class_mask & seed_cons_keep).sum().item()),
                    seed_consensus_total_points=int(class_mask.sum().item()),
                )

            current_prototypes = {}
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]
            for cid_tensor in bg_pred_cloud.unique():
                cid = int(cid_tensor.item())
                if cid < num_base:
                    continue
                class_features = bg_feat_cloud[bg_pred_cloud == cid]
                current_prototypes[cid] = class_features.mean(dim=0)

            updated_prototypes = []
            updated_class_ids = []
            for cid in range(num_base, num_total):
                if cid in current_prototypes:
                    updated_prototypes.append(current_prototypes[cid])
                else:
                    updated_prototypes.append(trainer.vlm_novel_proto[cid - num_base].clone())
                updated_class_ids.append(cid)
            updated_prototypes = torch.stack(updated_prototypes)
            updated_class_ids_tensor = torch.tensor(updated_class_ids, device=pred_cloud.device)

            if cur_mask is not None:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1) & (cur_mask == 1)
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)
            feat_neg_one = feat_cloud[mask_neg_one]
            global_stats["ai_candidate_points"] += int(mask_neg_one.sum().item())
            if feat_neg_one.shape[0] > 0:
                similarities = torch.cosine_similarity(feat_neg_one[:, None, :], updated_prototypes[None, :, :], dim=-1)
                max_similarity, max_class_idx = similarities.max(dim=1)
                ai_labels = updated_class_ids_tensor[max_class_idx]
                ai_keep = max_similarity >= ai_thresh
                ai_cons_keep, _, ai_ratio = local_consensus_stats(
                    cur_grid[mask_neg_one] if cur_grid is not None else None,
                    ai_labels,
                    ai_keep,
                    num_total,
                    voxel_size=8,
                )
                kept_sim = max_similarity[ai_keep]
                if kept_sim.numel() > 0:
                    ai_sim_values.extend(kept_sim.detach().cpu().tolist())
                    ai_consensus_ratios.extend(ai_ratio[ai_keep].detach().cpu().tolist())
                global_stats["ai_filled_points"] += int(ai_keep.sum().item())
                global_stats["ai_consensus_points"] += int((ai_keep & ai_cons_keep).sum().item())
                for cid in ai_labels[ai_keep].unique():
                    class_mask = ai_keep & (ai_labels == cid)
                    update_class(
                        class_stats,
                        int(cid.item()),
                        ai_filled_points=int(class_mask.sum().item()),
                        ai_consensus_keep_points=int((class_mask & ai_cons_keep).sum().item()),
                    )

    class_rows = []
    for cid in sorted(class_stats):
        row = dict(class_stats[cid])
        row["class_id"] = int(cid)
        names = getattr(cfg.data, "names", None)
        row["class_name"] = str(names[cid]) if names is not None and cid < len(names) else str(cid)
        row["prototype_similarity_mean"] = safe_div(row.get("prototype_similarity_sum", 0.0), row.get("prototype_similarity_count", 0.0))
        row["ps_keep_ratio"] = safe_div(row.get("ps_kept_points", 0.0), row.get("raw_pred_points", 0.0))
        row["ps_bg_keep_ratio"] = safe_div(row.get("ps_kept_bg_points", 0.0), row.get("raw_bg_points", 0.0))
        row["seed_consensus_ratio"] = safe_div(row.get("seed_consensus_keep_points", 0.0), row.get("seed_consensus_total_points", 0.0))
        row["ai_consensus_ratio"] = safe_div(row.get("ai_consensus_keep_points", 0.0), row.get("ai_filled_points", 0.0))
        class_rows.append(row)

    total_seed = global_stats.get("ps_seed_points", 0.0)
    total_ai = global_stats.get("ai_filled_points", 0.0)
    summary = {
        "split": split_key,
        "ps_thresh": ps_thresh,
        "ai_thresh": ai_thresh,
        "max_train_batches": max_train_batches,
        "global": dict(global_stats),
        "ratios": {
            "ps_seed_consensus_ratio": safe_div(global_stats.get("ps_seed_consensus_points", 0.0), total_seed),
            "ai_consensus_ratio": safe_div(global_stats.get("ai_consensus_points", 0.0), total_ai),
            "ps_bg_keep_ratio": safe_div(global_stats.get("ps_kept_bg_points", 0.0), global_stats.get("ps_kept_bg_points", 0.0) + global_stats.get("ps_filtered_bg_points", 0.0)),
            "ai_fill_per_bg_point": safe_div(total_ai, global_stats.get("bg_points", 0.0)),
        },
        "prototype_similarity": quantiles(sim_values),
        "ai_kept_similarity": quantiles(ai_sim_values),
        "ps_seed_local_consensus_ratio": quantiles(seed_consensus_ratios),
        "ai_local_consensus_ratio": quantiles(ai_consensus_ratios),
        "class_rows": class_rows,
    }
    return summary


def build_cfg(args):
    options = dict(args.options or {})
    save_path = args.save_path or f"exp/{args.dataset}/ps_ai_diag_tmp_{os.getpid()}"
    options.update(
        {
            "save_path": save_path,
            "num_worker": int(args.num_worker),
            "batch_size": int(args.batch_size),
            "batch_size_val": 1,
            "batch_size_test": 1,
            "epoch": 20,
            "eval_epoch": 20,
            "evaluate": False,
            "ps_thresh": float(args.ps_thresh),
        }
    )
    cfg = default_config_parser(args.config_file, options)
    cfg = default_setup(cfg)
    return cfg


def main():
    args = parse_args()
    cfg = build_cfg(args)
    trainer = TRAINERS.build(dict(type="GFS_VL_Trainer", cfg=cfg))
    trainer.model.eval()
    trainer.VLM_3D.eval()

    results = {
        "dataset": args.dataset,
        "config_file": args.config_file,
        "splits": args.splits,
        "ps_thresh": args.ps_thresh,
        "ai_thresh": args.ai_thresh if args.ai_thresh is not None else float(cfg.ai_thresh),
        "max_train_batches": args.max_train_batches,
        "results": {},
    }
    for split in args.splits:
        print(f"[diag] dataset={args.dataset} split={split}", flush=True)
        results["results"][split] = diagnose_split(
            trainer,
            split,
            float(args.ps_thresh),
            args.ai_thresh,
            int(args.max_train_batches),
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for split, row in results["results"].items():
        ratios = row["ratios"]
        glob = row["global"]
        print(
            "[summary]",
            args.dataset,
            split,
            f"ps_seed={int(glob.get('ps_seed_points', 0))}",
            f"ps_seed_cons={ratios['ps_seed_consensus_ratio']:.4f}",
            f"ai_fill={int(glob.get('ai_filled_points', 0))}",
            f"ai_cons={ratios['ai_consensus_ratio']:.4f}",
            f"ps_bg_keep={ratios['ps_bg_keep_ratio']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
