#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from pointcept.datasets import build_dataset
from pointcept.utils.config import Config, DictAction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CPU-only C0 diagnosis for GFS-VL novel-base mix insertions."
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--dataset", required=True, choices=["scannet200", "scannetpp"])
    parser.add_argument("--split", default="regis1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--options", nargs="+", action=DictAction, default=None)
    return parser.parse_args()


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value


def safe_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "p10": None, "p50": None, "p90": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p10": float(np.quantile(arr, 0.10)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def class_name(dataset, class_id: int) -> str:
    all_names = list(getattr(dataset, "base_class_names", [])) + list(getattr(dataset, "novel_class_names", []))
    if 0 <= class_id < len(all_names):
        return str(all_names[class_id])
    return f"class_{class_id}"


def infer_context_mode(dataset, class_id: int, extent: np.ndarray) -> str:
    name = class_name(dataset, class_id).lower()
    wall_like = (
        any(key in name for key in ("picture", "whiteboard", "mirror", "curtain", "window", "doorframe", "blinds"))
        or (extent[2] > 1.2 * max(extent[0], extent[1]) and min(extent[0], extent[1]) < 0.45)
    )
    surface_like = (
        any(key in name for key in ("book", "keyboard", "mouse", "bottle", "telephone", "lamp", "monitor", "plant", "paper"))
        or (extent[0] * extent[1] < 0.35 and extent[2] < 0.9)
    )
    if getattr(dataset, "nb_mix_placement", "edge") != "context_aware":
        return "edge"
    if wall_like:
        return "wall"
    if surface_like:
        return "surface"
    return "floor"


def inspect_one(dataset, idx: int) -> dict:
    # Reproduce get_data() in a transparent way so the selected classes and
    # pre/post-transform insertion survival can be measured.
    data_path = dataset.data_list[idx % len(dataset.data_list)]
    if isinstance(data_path, (tuple, list)):
        data_path = data_path[-1]
    data_path = str(data_path)

    raw = {}
    for file in Path(data_path).iterdir():
        if file.suffix != ".npy" or file.stem not in dataset.VALID_ASSETS:
            continue
        raw[file.stem] = np.load(file)
    raw["name"] = Path(data_path).name
    raw["coord"] = raw["coord"].astype(np.float32)
    raw["color"] = raw["color"].astype(np.float32)
    raw["normal"] = raw["normal"].astype(np.float32)

    if args.dataset == "scannet200":
        raw["segment"] = raw.pop("segment200")
        raw["segment"] = dataset.convert_index(raw["segment"]).reshape(-1).astype(np.int32)
        augment = dataset._augment_with_novel_samples
    else:
        seg = raw.pop("segment")
        raw["segment"] = dataset.convert_index(seg[:, 0]).reshape(-1).astype(np.int32)
        augment = dataset._augment_with_novel_instances

    original_points = int(raw["coord"].shape[0])
    original_novel = int(np.sum((raw["segment"] >= len(dataset.base_class_names)) & (raw["segment"] >= 0)))
    selected = dataset._sample_novel_classes()
    selected_int = [int(x) for x in selected]
    novel_samples = []
    per_insert = []
    for cls in selected:
        samples = dataset._get_instances_from_class(cls)
        picked = random.sample(samples, 1)[0]
        novel_samples.append(picked)
        fg = int(np.sum(picked["segment"] == 1))
        cls_id = int(np.asarray(picked["class_id"]).reshape(-1)[0])
        coords = picked["coord"]
        target = coords[picked["segment"] == 1]
        if target.size:
            extent = np.maximum(np.max(target, axis=0) - np.min(target, axis=0), 1e-6)
        else:
            extent = np.maximum(np.max(coords, axis=0) - np.min(coords, axis=0), 1e-6)
        per_insert.append(
            {
                "raw_class": int(cls),
                "unified_class": cls_id,
                "class_name": class_name(dataset, cls_id),
                "support_fg_points": fg,
                "support_total_points": int(coords.shape[0]),
                "fg_extent_xyz": [safe_float(v) for v in extent.tolist()],
                "placement_mode": infer_context_mode(dataset, cls_id, extent),
            }
        )

    aug_coord, aug_color, aug_normal, aug_segment, aug_mask = augment(
        raw["coord"],
        raw["color"],
        raw["normal"],
        raw["segment"],
        novel_samples,
    )
    inserted_mask = aug_mask == 0
    inserted_points = int(np.sum(inserted_mask))
    inserted_fg = int(np.sum(inserted_mask & (aug_segment >= len(dataset.base_class_names))))
    inserted_ignore = int(np.sum(inserted_mask & (aug_segment < 0)))

    transformed_input = {
        "coord": aug_coord.copy(),
        "color": aug_color.copy(),
        "normal": aug_normal.copy(),
        "segment": aug_segment.copy(),
        "mask": aug_mask.copy(),
        "name": raw["name"],
    }
    transformed = dataset.transform(copy.deepcopy(transformed_input))
    out_mask = to_numpy(transformed.get("mask", np.asarray([], dtype=np.int32))).reshape(-1)
    out_segment = to_numpy(transformed.get("segment", np.asarray([], dtype=np.int32))).reshape(-1)
    post_points = int(out_segment.shape[0])
    post_inserted = int(np.sum(out_mask == 0)) if out_mask.size else 0
    post_inserted_fg = int(np.sum((out_mask == 0) & (out_segment >= len(dataset.base_class_names)))) if out_mask.size else 0

    return {
        "idx": int(idx),
        "name": raw["name"],
        "original_points": original_points,
        "original_novel_points": original_novel,
        "selected_raw_classes": selected_int,
        "selected_names": [item["class_name"] for item in per_insert],
        "per_insert": per_insert,
        "pre_transform_points": int(aug_segment.shape[0]),
        "inserted_points": inserted_points,
        "inserted_fg_points": inserted_fg,
        "inserted_ignore_points": inserted_ignore,
        "inserted_ratio": safe_float(inserted_points / max(1, aug_segment.shape[0])),
        "inserted_fg_ratio": safe_float(inserted_fg / max(1, aug_segment.shape[0])),
        "post_transform_points": post_points,
        "post_inserted_points": post_inserted,
        "post_inserted_fg_points": post_inserted_fg,
        "post_inserted_ratio": safe_float(post_inserted / max(1, post_points)),
        "post_inserted_fg_ratio": safe_float(post_inserted_fg / max(1, post_points)),
        "post_survival_ratio": safe_float(post_inserted / max(1, inserted_points)),
        "post_fg_survival_ratio": safe_float(post_inserted_fg / max(1, inserted_fg)),
    }


def main() -> int:
    global args
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = Config.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    train_cfg = cfg.data.train
    split_cfg = getattr(cfg.data, args.split)
    train_cfg.k_shot = cfg.k_shot
    train_cfg.seed = split_cfg["seed"]
    train_cfg.nb_mix_blks = cfg.nb_mix_blks

    dataset = build_dataset(train_cfg)
    n = min(int(args.samples), len(dataset))
    rows = [inspect_one(dataset, i) for i in range(n)]

    class_counter = Counter()
    placement_counter = Counter()
    support_fg_by_class = defaultdict(list)
    for row in rows:
        for item in row["per_insert"]:
            class_counter[item["class_name"]] += 1
            placement_counter[item["placement_mode"]] += 1
            support_fg_by_class[item["class_name"]].append(float(item["support_fg_points"]))

    payload = {
        "dataset": args.dataset,
        "config_file": args.config_file,
        "split": args.split,
        "samples": n,
        "nb_mix_sampling": getattr(dataset, "nb_mix_sampling", None),
        "nb_mix_placement": getattr(dataset, "nb_mix_placement", None),
        "nb_mix_blks": getattr(dataset, "nb_mix_blks", None),
        "nb_mix_hardclass_weight_file": getattr(dataset, "nb_mix_hardclass_weight_file", None),
        "class_sample_counts": dict(class_counter.most_common()),
        "placement_counts": dict(placement_counter.most_common()),
        "support_fg_by_top_class": {
            cls: summarize(vals) for cls, vals in list(class_counter.most_common(20)) for vals in [support_fg_by_class[cls]]
        },
        "summary": {
            "original_points": summarize([r["original_points"] for r in rows]),
            "inserted_points": summarize([r["inserted_points"] for r in rows]),
            "inserted_fg_points": summarize([r["inserted_fg_points"] for r in rows]),
            "inserted_ratio": summarize([r["inserted_ratio"] for r in rows]),
            "inserted_fg_ratio": summarize([r["inserted_fg_ratio"] for r in rows]),
            "post_transform_points": summarize([r["post_transform_points"] for r in rows]),
            "post_inserted_points": summarize([r["post_inserted_points"] for r in rows]),
            "post_inserted_fg_points": summarize([r["post_inserted_fg_points"] for r in rows]),
            "post_inserted_ratio": summarize([r["post_inserted_ratio"] for r in rows]),
            "post_inserted_fg_ratio": summarize([r["post_inserted_fg_ratio"] for r in rows]),
            "post_survival_ratio": summarize([r["post_survival_ratio"] for r in rows]),
            "post_fg_survival_ratio": summarize([r["post_fg_survival_ratio"] for r in rows]),
        },
        "rows": rows,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    s = payload["summary"]
    print(f"wrote {out}")
    print(
        f"{args.dataset} {args.split} sampling={payload['nb_mix_sampling']} "
        f"placement={payload['nb_mix_placement']} blks={payload['nb_mix_blks']}"
    )
    print(
        "inserted_ratio mean={:.4f} post_ratio mean={:.4f} "
        "fg_survival mean={:.4f}".format(
            s["inserted_ratio"]["mean"] or 0.0,
            s["post_inserted_ratio"]["mean"] or 0.0,
            s["post_fg_survival_ratio"]["mean"] or 0.0,
        )
    )
    print("top_classes:", ", ".join(f"{k}:{v}" for k, v in class_counter.most_common(8)))
    print("placements:", ", ".join(f"{k}:{v}" for k, v in placement_counter.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
