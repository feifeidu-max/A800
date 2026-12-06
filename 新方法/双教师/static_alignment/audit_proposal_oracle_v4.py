#!/usr/bin/env python3
"""Val-only Open3DIS proposal/semantic oracle diagnostic.

Open3DIS cache stores predicted instance masks as serialized one-based
``(start, length)`` run pairs in ``ins`` entries, plus confidence and
``final_class``.  This audit compares those
masks to ScanNet200 instance IDs *only for diagnosis*.  It separates:

1. proposal availability (best GT-instance IoU / recall), and
2. semantic correctness conditional on a sufficiently overlapping proposal.

No output of this script is a train target, and GT is never used to create or
filter a prediction.  It is designed to decide whether the next B-star effort
should prioritize proposal recovery or crop/classifier calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import torch
import yaml


RPL_DEFAULT = Path("/chencen005/users/duqifei/regionplc_val_evidence/v8")
DATA_DEFAULT = Path("/datasets/public/ScanNet200/val")
MAPPING_DEFAULT = Path("open3dis_fc2scannet200_v3.yaml")
PRED_ROOTS = {
    "gsam": Path("/chencen005/users/duqifei/open3dis_cache/x_gsam/Scannet200_OpenVocab_GSAM"),
    "isb": Path("/chencen005/users/duqifei/open3dis_cache/x_isb/Result_OpenVocab_ISBNet-GSAM/final_result_hier_agglo"),
}
GFS57 = [
    "floor", "wall", "door", "chair", "window", "trash can", "table",
    "ceiling", "doorframe", "cabinet", "object", "shelf", "desk", "sink",
    "picture", "backpack", "couch", "box", "pillow", "bed", "radiator",
    "mirror", "whiteboard", "lamp", "curtain", "toilet", "book", "monitor",
    "bookshelf", "towel", "tv", "clothes", "coffee table", "office chair",
    "nightstand", "bag", "dresser", "toilet paper", "recycling bin",
    "kitchen cabinet", "refrigerator", "bathtub", "telephone", "plant",
    "stool", "keyboard", "shoe", "jacket", "shower curtain", "armchair",
    "microwave", "computer tower", "bathroom vanity", "kitchen counter",
    "shower wall", "paper towel dispenser", "file cabinet",
]
BASE = [
    "refrigerator", "desk", "curtain", "bookshelf", "bed", "table",
    "window", "cabinet", "door", "chair", "floor", "wall",
]
BASEFIRST = BASE + [name for name in GFS57 if name not in BASE]
BF2BN = np.asarray([GFS57.index(name) for name in BASEFIRST], dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=tuple(PRED_ROOTS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rpl", type=Path, default=RPL_DEFAULT)
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--pred-root", type=Path, default=None)
    parser.add_argument("--mapping", type=Path, default=MAPPING_DEFAULT)
    parser.add_argument("--scenes-file", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=0,
                        help="Deterministic no-GT scene sample; 0 means all scenes.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-conf", type=float, default=-float("inf"))
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bf_to_bn(labels: np.ndarray) -> np.ndarray:
    labels = labels.astype(np.int64, copy=False)
    output = np.full(labels.shape, -1, dtype=np.int64)
    in_range = (labels >= 0) & (labels < len(GFS57))
    output[in_range] = BF2BN[labels[in_range]]
    return output


def scene_ids(args: argparse.Namespace) -> List[str]:
    if args.scenes_file is not None:
        ids = [line.strip() for line in args.scenes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        ids = sorted(path.stem for path in args.rpl.glob("*.npz"))
    if not ids:
        raise RuntimeError("No RPL scenes found.")
    if args.sample_size:
        if args.sample_size < 1:
            raise ValueError("sample-size must be positive or zero.")
        rng = np.random.RandomState(args.seed)
        chosen = rng.choice(len(ids), size=min(args.sample_size, len(ids)), replace=False)
        ids = [ids[index] for index in sorted(chosen.tolist())]
    return ids


def load_fc_to_gfs(mapping_path: Path) -> Dict[int, int]:
    raw = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
    result: Dict[int, int] = {}
    for raw_fc, record in raw["classes"].items():
        gfs_id = record.get("gfs_id")
        if isinstance(gfs_id, int) and 0 <= gfs_id < len(GFS57):
            result[int(raw_fc)] = gfs_id
    if len(result) != 55:
        raise AssertionError(f"Expected 55 static GFS mappings, got {len(result)}.")
    return result


def rle_positive_runs(rle: Mapping[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    """Return foreground start/length runs from Open3DIS's sparse encoding."""
    length = int(rle["length"])
    counts = np.asarray(rle["counts"], dtype=np.int64)
    if counts.ndim != 1 or counts.size == 0 or counts.size % 2:
        raise ValueError("Invalid Open3DIS sparse mask: expected non-empty start/length pairs.")
    # Open3DIS rle_encode_gpu_batch emits transition locations + 1, and its own
    # rle_decode subtracts one before slicing.  Preserve that contract exactly.
    starts = counts[::2] - 1
    sizes = counts[1::2]
    if np.any(starts < 0) or np.any(sizes < 0) or np.any(starts + sizes > length):
        raise ValueError("Invalid Open3DIS sparse mask: run lies outside declared length.")
    if starts.size > 1 and np.any(starts[1:] < starts[:-1] + sizes[:-1]):
        raise ValueError("Invalid Open3DIS sparse mask: runs overlap or are unsorted.")
    return starts, sizes


def rle_area(rle: Mapping[str, object]) -> int:
    return int(np.asarray(rle["counts"], dtype=np.int64)[1::2].sum())


def intersections_with_instances(
    rle: Mapping[str, object], instance: np.ndarray, eligible_ids: set[int]
) -> Tuple[int, Mapping[int, int]]:
    """Count proposal intersections with eligible GT instances without dense mask allocation."""
    starts, lengths = rle_positive_runs(rle)
    area = int(lengths.sum())
    pieces: List[np.ndarray] = []
    for start, length in zip(starts.tolist(), lengths.tolist()):
        if length:
            pieces.append(np.asarray(instance[start:start + length]))
    if not pieces:
        return area, {}
    ids, counts = np.unique(np.concatenate(pieces), return_counts=True)
    return area, {
        int(instance_id): int(count)
        for instance_id, count in zip(ids.tolist(), counts.tolist())
        if int(instance_id) in eligible_ids
    }


def gfs_gt_by_point(rpl_path: Path, n_points: int) -> Tuple[np.ndarray, Mapping[str, int]]:
    with np.load(rpl_path) as data:
        required = {"point_index", "gt"}
        if not required.issubset(data.files):
            raise KeyError(f"{rpl_path}: missing {required - set(data.files)}")
        point_index = data["point_index"].astype(np.int64)
        gt = bf_to_bn(data["gt"])
    in_bounds = (point_index >= 0) & (point_index < n_points)
    point_index, gt = point_index[in_bounds], gt[in_bounds]
    output = np.full(n_points, -1, dtype=np.int64)
    # Duplicate point IDs with inconsistent labels would invalidate the audit.
    unique_index, inverse, multiplicity = np.unique(point_index, return_inverse=True, return_counts=True)
    if (int(multiplicity.max()) if multiplicity.size else 0) > 1:
        for group in np.flatnonzero(multiplicity > 1):
            values = gt[inverse == group]
            if np.unique(values).size != 1:
                raise AssertionError(f"{rpl_path}: duplicate point index has conflicting GT labels.")
    output[point_index] = gt
    return output, {
        "rpl_points": int(len(point_index)),
        "unique_point_indices": int(len(unique_index)),
        "known_gfs_points": int((output >= 0).sum()),
    }


def build_gt_instances(
    instance: np.ndarray, gfs_gt: np.ndarray, allowed_gfs_ids: set[int]
) -> Mapping[int, Mapping[str, int]]:
    eligible = (instance >= 0) & (gfs_gt >= 0)
    result: Dict[int, Mapping[str, int]] = {}
    for instance_id in np.unique(instance[eligible]).tolist():
        full_mask = instance == instance_id
        labels = gfs_gt[full_mask & (gfs_gt >= 0)]
        if not labels.size:
            continue
        label_counts = np.bincount(labels, minlength=len(GFS57))
        gfs_id = int(label_counts.argmax())
        # This diagnostic is scoped to the 55 GFS labels that current static
        # Open3DIS can actually emit.  Structural/unmappable GT categories must
        # not be counted as proposal misses for this teacher.
        if gfs_id not in allowed_gfs_ids:
            continue
        result[int(instance_id)] = {
            "area": int(full_mask.sum()),
            "gfs_id": gfs_id,
            "gfs_points": int(labels.size),
        }
    return result


def init_stats() -> MutableMapping[str, object]:
    return {
        "all_pred": 0,
        "mapped_pred": 0,
        "all_matched_025": 0,
        "all_matched_050": 0,
        "mapped_matched_025": 0,
        "mapped_matched_050": 0,
        "semantic_correct_025": 0,
        "semantic_correct_050": 0,
        "gt": {},
        "per_class": {
            class_id: {
                "gt": 0,
                "all_recall_025": 0,
                "all_recall_050": 0,
                "mapped_recall_025": 0,
                "mapped_recall_050": 0,
                "all_best_iou_sum": 0.0,
                "mapped_best_iou_sum": 0.0,
            }
            for class_id in range(len(GFS57))
        },
        "scene": [],
        "rpl_coverage": [],
    }


def update_gt_best(
    best: MutableMapping[int, float],
    intersections: Mapping[int, int],
    area: int,
    gt_meta: Mapping[int, Mapping[str, int]],
) -> Tuple[float, int]:
    max_iou, max_id = 0.0, -1
    for instance_id, intersection in intersections.items():
        union = area + int(gt_meta[instance_id]["area"]) - intersection
        iou = intersection / max(union, 1)
        if iou > best[instance_id]:
            best[instance_id] = iou
        if iou > max_iou:
            max_iou, max_id = iou, instance_id
    return max_iou, max_id


def validate_prediction(data: Mapping[str, object], scene_id: str, n_points: int) -> None:
    required = {"ins", "conf", "final_class"}
    if not required.issubset(data):
        raise KeyError(f"{scene_id}: missing prediction fields {required - set(data)}")
    if not (len(data["ins"]) == len(data["conf"]) == len(data["final_class"])):
        raise AssertionError(f"{scene_id}: ins/conf/final_class lengths differ.")
    for rle in data["ins"]:
        if int(rle["length"]) != n_points:
            raise AssertionError(f"{scene_id}: RLE length {rle['length']} != data points {n_points}.")


def audit_scene(
    scene_id: str,
    pred_path: Path,
    rpl_path: Path,
    data_path: Path,
    fc_to_gfs: Mapping[int, int],
    min_conf: float,
    stats: MutableMapping[str, object],
) -> None:
    instance = np.load(data_path / "instance.npy", mmap_mode="r")
    gfs_gt, rpl_info = gfs_gt_by_point(rpl_path, len(instance))
    gt_meta = build_gt_instances(instance, gfs_gt, set(fc_to_gfs.values()))
    if not gt_meta:
        raise RuntimeError(f"{scene_id}: no GFS-labelled GT instances.")
    eligible_ids = set(gt_meta)
    all_best = {instance_id: 0.0 for instance_id in eligible_ids}
    mapped_best = {instance_id: 0.0 for instance_id in eligible_ids}
    pred = torch.load(pred_path, map_location="cpu", weights_only=False)
    validate_prediction(pred, scene_id, len(instance))
    conf = np.asarray(pred["conf"].detach().cpu(), dtype=np.float32)
    final_class = np.asarray(pred["final_class"].detach().cpu(), dtype=np.int64)
    scene_stats = defaultdict(int)
    for rle, score, fc in zip(pred["ins"], conf.tolist(), final_class.tolist()):
        if score < min_conf:
            continue
        area, intersections = intersections_with_instances(rle, instance, eligible_ids)
        if area <= 0:
            continue
        stats["all_pred"] += 1
        scene_stats["all_pred"] += 1
        best_iou, best_id = update_gt_best(all_best, intersections, area, gt_meta)
        if best_iou >= 0.25:
            stats["all_matched_025"] += 1
            scene_stats["all_matched_025"] += 1
        if best_iou >= 0.50:
            stats["all_matched_050"] += 1
            scene_stats["all_matched_050"] += 1
        pred_gfs = fc_to_gfs.get(int(fc), -1)
        if pred_gfs < 0:
            continue
        stats["mapped_pred"] += 1
        scene_stats["mapped_pred"] += 1
        mapped_iou, mapped_id = update_gt_best(mapped_best, intersections, area, gt_meta)
        if mapped_iou >= 0.25:
            stats["mapped_matched_025"] += 1
            scene_stats["mapped_matched_025"] += 1
            if pred_gfs == int(gt_meta[mapped_id]["gfs_id"]):
                stats["semantic_correct_025"] += 1
                scene_stats["semantic_correct_025"] += 1
        if mapped_iou >= 0.50:
            stats["mapped_matched_050"] += 1
            scene_stats["mapped_matched_050"] += 1
            if pred_gfs == int(gt_meta[mapped_id]["gfs_id"]):
                stats["semantic_correct_050"] += 1
                scene_stats["semantic_correct_050"] += 1
    for instance_id, meta in gt_meta.items():
        class_id = int(meta["gfs_id"])
        row = stats["per_class"][class_id]
        row["gt"] += 1
        row["all_recall_025"] += int(all_best[instance_id] >= 0.25)
        row["all_recall_050"] += int(all_best[instance_id] >= 0.50)
        row["mapped_recall_025"] += int(mapped_best[instance_id] >= 0.25)
        row["mapped_recall_050"] += int(mapped_best[instance_id] >= 0.50)
        row["all_best_iou_sum"] += all_best[instance_id]
        row["mapped_best_iou_sum"] += mapped_best[instance_id]
    scene_stats["gt"] = len(gt_meta)
    scene_stats["all_gt_recall_050"] = sum(value >= 0.50 for value in all_best.values())
    scene_stats["mapped_gt_recall_050"] = sum(value >= 0.50 for value in mapped_best.values())
    scene_stats["scene_id"] = scene_id
    stats["scene"].append(dict(scene_stats))
    stats["rpl_coverage"].append(rpl_info)


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def summarize(stats: Mapping[str, object]) -> Mapping[str, object]:
    per_class = {}
    total_gt = 0
    all_best_sum = mapped_best_sum = 0.0
    all_recall025 = all_recall050 = mapped_recall025 = mapped_recall050 = 0
    for class_id, row in stats["per_class"].items():
        gt = int(row["gt"])
        total_gt += gt
        all_best_sum += float(row["all_best_iou_sum"])
        mapped_best_sum += float(row["mapped_best_iou_sum"])
        all_recall025 += int(row["all_recall_025"])
        all_recall050 += int(row["all_recall_050"])
        mapped_recall025 += int(row["mapped_recall_025"])
        mapped_recall050 += int(row["mapped_recall_050"])
        per_class[GFS57[class_id]] = {
            "class_id": class_id,
            "gt_instances": gt,
            "all_proposal_recall_iou025": round(safe_ratio(int(row["all_recall_025"]), gt), 6),
            "all_proposal_recall_iou050": round(safe_ratio(int(row["all_recall_050"]), gt), 6),
            "mapped_proposal_recall_iou025": round(safe_ratio(int(row["mapped_recall_025"]), gt), 6),
            "mapped_proposal_recall_iou050": round(safe_ratio(int(row["mapped_recall_050"]), gt), 6),
            "mean_best_iou_all": round(safe_ratio(float(row["all_best_iou_sum"]), gt), 6),
            "mean_best_iou_mapped": round(safe_ratio(float(row["mapped_best_iou_sum"]), gt), 6),
        }
    return {
        "gfs_gt_instances": total_gt,
        "all_proposals": {
            "count": int(stats["all_pred"]),
            "matched_prediction_fraction_iou025": round(safe_ratio(int(stats["all_matched_025"]), int(stats["all_pred"])), 6),
            "matched_prediction_fraction_iou050": round(safe_ratio(int(stats["all_matched_050"]), int(stats["all_pred"])), 6),
            "gt_recall_iou025": round(safe_ratio(all_recall025, total_gt), 6),
            "gt_recall_iou050": round(safe_ratio(all_recall050, total_gt), 6),
            "mean_gt_best_iou": round(safe_ratio(all_best_sum, total_gt), 6),
        },
        "gfs_mapped_proposals": {
            "count": int(stats["mapped_pred"]),
            "matched_prediction_fraction_iou025": round(safe_ratio(int(stats["mapped_matched_025"]), int(stats["mapped_pred"])), 6),
            "matched_prediction_fraction_iou050": round(safe_ratio(int(stats["mapped_matched_050"]), int(stats["mapped_pred"])), 6),
            "gt_recall_iou025": round(safe_ratio(mapped_recall025, total_gt), 6),
            "gt_recall_iou050": round(safe_ratio(mapped_recall050, total_gt), 6),
            "mean_gt_best_iou": round(safe_ratio(mapped_best_sum, total_gt), 6),
        },
        "semantic_given_matched_mapped_proposal": {
            "top1_accuracy_iou025": round(safe_ratio(int(stats["semantic_correct_025"]), int(stats["mapped_matched_025"])), 6),
            "top1_accuracy_iou050": round(safe_ratio(int(stats["semantic_correct_050"]), int(stats["mapped_matched_050"])), 6),
            "matched_predictions_iou025": int(stats["mapped_matched_025"]),
            "matched_predictions_iou050": int(stats["mapped_matched_050"]),
        },
        "per_class": per_class,
        "rpl_point_coverage": {
            "min_unique_points": min(item["unique_point_indices"] for item in stats["rpl_coverage"]),
            "max_unique_points": max(item["unique_point_indices"] for item in stats["rpl_coverage"]),
            "mean_known_gfs_points": round(float(np.mean([item["known_gfs_points"] for item in stats["rpl_coverage"]])), 3),
        },
        "scene_records": stats["scene"],
    }


def self_test() -> None:
    runs = {"length": 10, "counts": np.asarray([3, 3, 7, 4], dtype=np.int64)}
    starts, lengths = rle_positive_runs(runs)
    assert starts.tolist() == [2, 6]
    assert lengths.tolist() == [3, 4]
    assert rle_area(runs) == 7
    inst = np.asarray([-1, -1, 1, 1, 2, -1, 2, 2, 2, 3])
    area, intersections = intersections_with_instances(runs, inst, {1, 2})
    assert area == 7 and intersections == {1: 2, 2: 4}


def main() -> None:
    args = parse_args()
    self_test()
    if args.self_test:
        print("self-test: passed")
        return
    if not args.mapping.exists():
        raise FileNotFoundError(f"Static mapping not found: {args.mapping}")
    pred_root = args.pred_root or PRED_ROOTS[args.variant]
    selected = scene_ids(args)
    fc_to_gfs = load_fc_to_gfs(args.mapping)
    stats = init_stats()
    missing: List[str] = []
    for number, scene_id in enumerate(selected, start=1):
        pred_path = pred_root / f"{scene_id}.pth"
        rpl_path = args.rpl / f"{scene_id}.npz"
        data_path = args.data / scene_id
        if not (pred_path.exists() and rpl_path.exists() and data_path.exists()):
            missing.append(scene_id)
            continue
        audit_scene(scene_id, pred_path, rpl_path, data_path, fc_to_gfs, args.min_conf, stats)
        if number % 25 == 0 or number == len(selected):
            print(f"processed {number}/{len(selected)} scenes", flush=True)
    if missing:
        raise FileNotFoundError(f"Missing inputs for {len(missing)} selected scenes, e.g. {missing[:5]}")
    summary = summarize(stats)
    result = {
        "audit_version": "proposal_oracle_v4",
        "variant": args.variant,
        "split": "val_only_descriptive",
        "num_scenes": len(selected),
        "scene_manifest_sha256": hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest(),
        "sample_size_requested": args.sample_size,
        "rng_seed": args.seed,
        "min_conf": args.min_conf,
        "mapping_gfs_classes": len(fc_to_gfs),
        "data_usage": "Open3DIS predictions fixed; GT instance/semantic arrays used only after prediction construction for diagnosis.",
        "script_sha256": sha256_file(Path(__file__)),
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "variant": args.variant,
        "scenes": len(selected),
        "all_proposal": summary["all_proposals"],
        "gfs_mapped_proposal": summary["gfs_mapped_proposals"],
        "semantic_given_matched": summary["semantic_given_matched_mapped_proposal"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
