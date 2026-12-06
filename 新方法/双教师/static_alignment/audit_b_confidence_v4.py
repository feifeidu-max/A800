#!/usr/bin/env python3
"""Val-only reliability audit for the current Open3DIS point confidence field.

The Open3DIS cache's ``conf`` is used by agreement/repair rules, but a global
threshold is only defensible if its observed reliability and Base/Novel risk are
reported.  This script consumes fixed B evidence and RPL GT solely to describe
calibration; it does not write targets or tune a training threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping

import numpy as np


RPL_DEFAULT = Path("/chencen005/users/duqifei/regionplc_val_evidence/v8")
EV3_DEFAULT = Path("/chencen005/users/duqifei/open3dis_cache/point_evidence_v3")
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
BASE_BN = np.asarray([GFS57.index(name) for name in BASE], dtype=np.int64)
THRESHOLDS = (0.0, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("gsam", "isb"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rpl", type=Path, default=RPL_DEFAULT)
    parser.add_argument("--ev3", type=Path, default=EV3_DEFAULT)
    parser.add_argument("--scenes-file", type=Path, default=None)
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
    valid = (labels >= 0) & (labels < len(GFS57))
    output[valid] = BF2BN[labels[valid]]
    return output


def base_mask(labels: np.ndarray) -> np.ndarray:
    return np.isin(labels, BASE_BN)


def scene_ids(args: argparse.Namespace) -> List[str]:
    if args.scenes_file is None:
        ids = sorted(path.stem for path in args.rpl.glob("*.npz"))
    else:
        ids = [line.strip() for line in args.scenes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise RuntimeError("No scenes selected.")
    return ids


def empty_threshold_stats() -> Mapping[float, Dict[str, object]]:
    return {
        threshold: {
            "accepted": 0,
            "correct": 0,
            "b2n": 0,
            "n2b": 0,
            "pred_count": np.zeros(len(GFS57), dtype=np.int64),
            "pred_correct": np.zeros(len(GFS57), dtype=np.int64),
        }
        for threshold in THRESHOLDS
    }


def summarize_threshold(row: Mapping[str, object], known_total: int) -> Mapping[str, object]:
    accepted = int(row["accepted"])
    pred_count = np.asarray(row["pred_count"], dtype=np.int64)
    pred_correct = np.asarray(row["pred_correct"], dtype=np.int64)
    per_pred_accuracy = np.divide(pred_correct, pred_count, out=np.zeros(len(GFS57)), where=pred_count > 0)
    supported = pred_count > 0
    lowest = [
        {
            "class_id": int(class_id),
            "name": GFS57[int(class_id)],
            "points": int(pred_count[class_id]),
            "precision": round(float(per_pred_accuracy[class_id]), 6),
        }
        for class_id in np.argsort(per_pred_accuracy + (~supported) * 2.0)[:10]
        if pred_count[class_id] > 0
    ]
    return {
        "accepted_known_points": accepted,
        "coverage_of_known": round(accepted / max(known_total, 1), 6),
        "precision": round(int(row["correct"]) / max(accepted, 1), 6),
        "b2n_rate": round(int(row["b2n"]) / max(accepted, 1), 6),
        "n2b_rate": round(int(row["n2b"]) / max(accepted, 1), 6),
        "macro_predicted_class_precision": round(float(per_pred_accuracy[supported].mean()) if supported.any() else 0.0, 6),
        "supported_predicted_classes": int(supported.sum()),
        "ten_lowest_predicted_class_precisions": lowest,
        "per_predicted_class": {
            GFS57[class_id]: {
                "class_id": class_id,
                "points": int(pred_count[class_id]),
                "correct": int(pred_correct[class_id]),
                "precision": round(float(per_pred_accuracy[class_id]), 6),
            }
            for class_id in range(len(GFS57))
        },
    }


def main() -> None:
    args = parse_args()
    if set(BASE_BN.tolist()) != {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}:
        raise AssertionError("Unexpected GFS57 Base IDs.")
    ids = scene_ids(args)
    ev_dir = args.ev3 / args.variant
    thresholds = empty_threshold_stats()
    known_total = 0
    valid_known_total = 0
    confidence_sum = np.zeros(10, dtype=np.float64)
    confidence_count = np.zeros(10, dtype=np.int64)
    confidence_correct = np.zeros(10, dtype=np.int64)
    global_conf_sum = 0.0
    global_correct_sum = 0.0

    for scene_id in ids:
        rpl_path = args.rpl / f"{scene_id}.npz"
        ev_path = ev_dir / f"{scene_id}.npz"
        if not ev_path.exists():
            raise FileNotFoundError(f"Missing evidence: {ev_path}")
        with np.load(rpl_path) as rpl, np.load(ev_path) as evidence:
            required_rpl = {"point_index", "gt"}
            required_ev = {"top1", "valid", "conf"}
            if not required_rpl.issubset(rpl.files) or not required_ev.issubset(evidence.files):
                raise KeyError(f"{scene_id}: incompatible RPL/evidence schema.")
            point_index = rpl["point_index"].astype(np.int64)
            gt = bf_to_bn(rpl["gt"])
            in_bounds = (point_index >= 0) & (point_index < len(evidence["top1"]))
            point_index, gt = point_index[in_bounds], gt[in_bounds]
            pred = evidence["top1"][point_index].astype(np.int64)
            valid = evidence["valid"][point_index].astype(bool)
            valid &= (pred >= 0) & (pred < len(GFS57))
            conf = evidence["conf"][point_index].astype(np.float32)

        known = gt >= 0
        known_total += int(known.sum())
        accepted_base = known & valid
        valid_known_total += int(accepted_base.sum())
        correct = pred == gt
        # Bin diagnostics only apply where B produced a mapped prediction.
        bin_id = np.clip(np.floor(conf * 10).astype(np.int64), 0, 9)
        for bin_index in range(10):
            take = accepted_base & (bin_id == bin_index)
            confidence_count[bin_index] += int(take.sum())
            confidence_correct[bin_index] += int((take & correct).sum())
            confidence_sum[bin_index] += float(conf[take].sum())
        global_conf_sum += float(conf[accepted_base].sum())
        global_correct_sum += float((accepted_base & correct).sum())

        for threshold, row in thresholds.items():
            take = accepted_base & (conf >= threshold)
            taken_pred = pred[take]
            taken_correct = correct[take]
            row["accepted"] += int(take.sum())
            row["correct"] += int(taken_correct.sum())
            row["b2n"] += int((take & base_mask(gt) & ~base_mask(pred)).sum())
            row["n2b"] += int((take & ~base_mask(gt) & base_mask(pred)).sum())
            row["pred_count"] += np.bincount(taken_pred, minlength=len(GFS57))[:len(GFS57)]
            row["pred_correct"] += np.bincount(taken_pred[taken_correct], minlength=len(GFS57))[:len(GFS57)]

    bin_rows = []
    ece = 0.0
    for bin_index in range(10):
        count = int(confidence_count[bin_index])
        mean_conf = float(confidence_sum[bin_index] / count) if count else 0.0
        accuracy = float(confidence_correct[bin_index] / count) if count else 0.0
        ece += abs(mean_conf - accuracy) * count / max(valid_known_total, 1)
        bin_rows.append({
            "range": f"[{bin_index / 10:.1f}, {(bin_index + 1) / 10:.1f})" if bin_index < 9 else "[0.9, 1.0]",
            "count": count,
            "mean_conf": round(mean_conf, 6),
            "precision": round(accuracy, 6),
            "calibration_gap_conf_minus_precision": round(mean_conf - accuracy, 6),
        })
    result = {
        "audit_version": "b_confidence_v4",
        "variant": args.variant,
        "split": "val_only_descriptive",
        "num_scenes": len(ids),
        "scene_manifest_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        "class_space": "GFS57_interleaved_basenovel",
        "base_ids": BASE_BN.tolist(),
        "known_gt_points": known_total,
        "valid_known_points": valid_known_total,
        "valid_coverage_of_known": round(valid_known_total / max(known_total, 1), 6),
        "valid_precision": round(global_correct_sum / max(valid_known_total, 1), 6),
        "mean_conf_valid": round(global_conf_sum / max(valid_known_total, 1), 6),
        "ece_10bin": round(ece, 6),
        "confidence_bins": bin_rows,
        "thresholds": {str(threshold): summarize_threshold(row, known_total) for threshold, row in thresholds.items()},
        "script_sha256": sha256_file(Path(__file__)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"confidence-audit variant={args.variant} scenes={len(ids)} valid_precision={result['valid_precision']:.4f} ece={result['ece_10bin']:.4f}")
    for threshold in THRESHOLDS:
        row = result["thresholds"][str(threshold)]
        print(f"t={threshold:.2f} prec={row['precision']:.4f} cov={row['coverage_of_known']:.4f} b2n={row['b2n_rate']:.4f}")


if __name__ == "__main__":
    main()
