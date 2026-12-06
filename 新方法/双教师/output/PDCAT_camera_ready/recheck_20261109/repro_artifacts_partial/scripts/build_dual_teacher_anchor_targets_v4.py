#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build leak-free F2 dual-teacher anchor targets for HOP3D training.

This program deliberately consumes prediction evidence only.  It never opens a
ScanNet semantic/instance label, and it refuses anything other than the train
split.  The resulting ``anchor`` array contains *novel-class agreement points
only*; HOP3D keeps its native Base supervision and its normal RegionPLC PS/AI
completion for every remaining background point.

Expected inputs for every train scene:

* RegionPLC keyed evidence: point_index, orig_ai, vlm_top1_prob, vlm_margin
  (``--region-label-space`` declares the label order of ``orig_ai``; the
  RegionPLC fork dumps use ``basefirst``)
* Open3DIS point evidence: top1, conf, valid, instance_fc
  (``--open3dis-label-space`` declares the label order of ``top1``; the static
  v3 mapped caches use ``gfs57_interleaved``)
* A registration-only, cross-fit calibration JSON (no validation GT) whose
  ``class_space`` field declares the ID space of ``allowed_novel_ids`` and of
  the ``min_open3dis_conf_by_class`` keys.

All comparisons and thresholds are evaluated in the interleaved space after an
explicit, name-bijective conversion (see ``gfs_class_space_v4``).  The written
``anchor`` array uses the *basefirst* Novel IDs 12..56 because that is the
label order of the HOP3D REGISTrain segment tensor consumed by
``ScanNet200Dataset_DualTeacherAnchorTrain`` in ``hop3d_extensions.py``.  The
output is intentionally r-specific: RegionPLC novel prototypes depend on the
registration split, so regis1/2/3 must each receive their own target directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from gfs_class_space_v4 import (
    CLASS_SPACE_TABLE_SHA256,
    NUM_BASE,
    NUM_TOTAL,
    from_interleaved,
    novel_ids,
    to_interleaved,
)

SCHEMA = "dualteach_f2_anchor_target_v1"
CALIBRATION_SCHEMA = "dualteach_registration_crossfit_calibration_v1"
# The student-side HOP3D REGISTrain segment is basefirst: Base=0..11,
# registered Novel patches=12..56.  Anchors must therefore be basefirst IDs.
ANCHOR_LABEL_SPACE = "basefirst"


class ContractError(RuntimeError):
    """Raised when an input could accidentally violate the experiment protocol."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _scene_digest(scenes: Sequence[str]) -> str:
    return _sha256_bytes("\n".join(sorted(scenes)).encode("utf-8"))


def _json_digest(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _scene_names(scene_root: Path) -> List[str]:
    if not scene_root.is_dir():
        raise ContractError(f"scene root does not exist: {scene_root}")
    scenes = sorted(p.name for p in scene_root.iterdir() if p.is_dir())
    if not scenes:
        raise ContractError(f"no scene directories found under: {scene_root}")
    return scenes


def _require_fields(data: Mapping[str, np.ndarray], fields: Iterable[str], where: str) -> None:
    missing = [name for name in fields if name not in data]
    if missing:
        raise ContractError(f"{where} is missing required prediction fields: {missing}")


def _as_int_set(values: Iterable[object]) -> set:
    return {int(v) for v in values}


def load_calibration(path: Path) -> Dict[str, object]:
    if not path.is_file():
        raise ContractError(f"registration-only calibration JSON is absent: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid calibration JSON: {path}: {exc}") from exc

    if payload.get("schema") != CALIBRATION_SCHEMA:
        raise ContractError(
            "calibration schema must be "
            f"{CALIBRATION_SCHEMA!r}, got {payload.get('schema')!r}"
        )
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise ContractError("calibration JSON lacks a provenance object")
    if provenance.get("fit_split") != "registration_only_crossfit":
        raise ContractError(
            "calibration must be fit only with registration annotations using "
            "cross-fit; full-train and validation fits are not allowed"
        )
    if provenance.get("validation_gt_used") is not False:
        raise ContractError("calibration must explicitly attest validation_gt_used=false")
    if provenance.get("novel_full_train_gt_used") is not False:
        raise ContractError(
            "calibration must explicitly attest novel_full_train_gt_used=false"
        )

    allowed = _as_int_set(payload.get("allowed_novel_ids", []))
    class_space = payload.get("class_space")
    if class_space not in ("gfs57_interleaved", "basefirst"):
        raise ContractError(
            "calibration must declare class_space as 'gfs57_interleaved' or 'basefirst'"
        )
    valid_novel = novel_ids(class_space)
    if not allowed or not allowed.issubset(valid_novel):
        raise ContractError(
            f"allowed_novel_ids must be a non-empty subset of the {class_space} "
            f"Novel set; rejected: {sorted(allowed - valid_novel)[:8]}"
        )
    if class_space == "gfs57_interleaved" and allowed & {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}:
        raise ContractError(
            "calibration declares gfs57_interleaved but allowed_novel_ids contains "
            "known Base IDs (negative class-space test failed)"
        )
    thresholds = payload.get("min_open3dis_conf_by_class")
    if not isinstance(thresholds, dict):
        raise ContractError("calibration lacks min_open3dis_conf_by_class")
    missing_thresholds = [str(c) for c in sorted(allowed) if str(c) not in thresholds]
    if missing_thresholds:
        raise ContractError(
            "calibration has no classwise Open3DIS threshold for: "
            + ", ".join(missing_thresholds)
        )
    for cls in allowed:
        value = float(thresholds[str(cls)])
        if not 0.0 <= value <= 1.0:
            raise ContractError(f"invalid confidence threshold for class {cls}: {value}")
    for key in ("min_regionplc_prob", "min_regionplc_margin"):
        if key not in payload:
            raise ContractError(f"calibration lacks {key}")
        if float(payload[key]) < 0:
            raise ContractError(f"calibration {key} must be non-negative")
    return payload


def _load_npz(path: Path, required: Sequence[str], role: str) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise ContractError(f"missing {role} evidence: {path}")
    with np.load(path, allow_pickle=False) as data:
        payload = {name: data[name] for name in data.files}
    _require_fields(payload, required, f"{role} evidence {path}")
    return payload


def _select_anchors(
    region: Mapping[str, np.ndarray],
    open3dis: Mapping[str, np.ndarray],
    calibration: Mapping[str, object],
    max_points_per_scene_class: int,
    max_points_per_instance: int,
    region_label_space: str,
    open3dis_label_space: str,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build one anchor vector without reading any GT-containing field.

    All ID comparisons happen in the interleaved (BN) space after an explicit
    name-bijective conversion; the returned anchor is re-expressed in the
    basefirst student space (Novel 12..56).
    """
    point_index = np.asarray(region["point_index"], dtype=np.int64).reshape(-1)
    region_ai_raw = np.asarray(region["orig_ai"], dtype=np.int32).reshape(-1)
    region_prob = np.asarray(region["vlm_top1_prob"], dtype=np.float32).reshape(-1)
    region_margin = np.asarray(region["vlm_margin"], dtype=np.float32).reshape(-1)

    top1_raw = np.asarray(open3dis["top1"], dtype=np.int32).reshape(-1)
    confidence = np.asarray(open3dis["conf"], dtype=np.float32).reshape(-1)
    valid = np.asarray(open3dis["valid"], dtype=bool).reshape(-1)
    instance_fc = np.asarray(open3dis["instance_fc"], dtype=np.int64).reshape(-1)
    n_points = int(top1_raw.size)
    if confidence.size != n_points or valid.size != n_points or instance_fc.size != n_points:
        raise ContractError("Open3DIS point-evidence arrays have inconsistent lengths")
    if not (point_index.size == region_ai_raw.size == region_prob.size == region_margin.size):
        raise ContractError("RegionPLC keyed-evidence arrays have inconsistent lengths")
    if point_index.size and (point_index.min() < 0 or point_index.max() >= n_points):
        raise ContractError("RegionPLC point_index is outside Open3DIS vertex order")

    # --- class-space normalization: everything below is interleaved (BN) ---
    region_ai = to_interleaved(region_ai_raw, region_label_space).astype(np.int32)
    top1 = to_interleaved(top1_raw, open3dis_label_space).astype(np.int32)

    allowed_raw = _as_int_set(calibration["allowed_novel_ids"])
    cal_space = str(calibration["class_space"])
    allowed = {int(v) for v in to_interleaved(sorted(allowed_raw), cal_space)}
    thresholds_raw = {int(k): float(v) for k, v in calibration["min_open3dis_conf_by_class"].items()}
    thresholds = {
        int(to_interleaved(np.asarray([k], dtype=np.int64), cal_space)[0]): v
        for k, v in thresholds_raw.items()
    }
    min_region_prob = float(calibration["min_regionplc_prob"])
    min_region_margin = float(calibration["min_regionplc_margin"])

    b_top = top1[point_index] if point_index.size else np.empty(0, dtype=np.int32)
    b_valid = valid[point_index] if point_index.size else np.empty(0, dtype=bool)
    b_conf = confidence[point_index] if point_index.size else np.empty(0, dtype=np.float32)
    class_threshold = np.asarray(
        [thresholds.get(int(label), np.inf) for label in region_ai], dtype=np.float32
    )
    candidate = (
        (region_ai >= 0)
        & np.isin(region_ai, np.asarray(sorted(allowed), dtype=np.int32))
        & b_valid
        & (region_ai == b_top)
        & (b_conf >= class_threshold)
        & (region_prob >= min_region_prob)
        & (region_margin >= min_region_margin)
    )

    anchor_bn = np.full(n_points, -1, dtype=np.int16)
    if not candidate.any():
        empty_stats = {
            "region_records": int(point_index.size),
            "eligible_records": 0,
            "accepted_points": 0,
            "class_counts": {},
            "duplicate_records_skipped": 0,
            "budget_records_skipped": 0,
        }
        return np.full(n_points, -1, dtype=np.int16), empty_stats

    candidate_ids = np.flatnonzero(candidate)
    # The ordering is entirely prediction-derived.  A stable tie break makes repeated
    # target construction deterministic even when evidence has duplicate point indices.
    score = b_conf[candidate_ids] + 0.20 * region_prob[candidate_ids] + 0.02 * np.clip(
        region_margin[candidate_ids], 0.0, 1.0
    )
    order = candidate_ids[np.argsort(-score, kind="mergesort")]
    class_counts: Counter = Counter()
    instance_counts: Counter = Counter()
    duplicate_records_skipped = 0
    budget_records_skipped = 0
    for row in order:
        point = int(point_index[row])
        label = int(region_ai[row])
        if anchor_bn[point] >= 0:
            duplicate_records_skipped += 1
            continue
        instance = int(instance_fc[point])
        instance_key = (label, instance)
        if class_counts[label] >= max_points_per_scene_class:
            budget_records_skipped += 1
            continue
        if instance_counts[instance_key] >= max_points_per_instance:
            budget_records_skipped += 1
            continue
        anchor_bn[point] = label
        class_counts[label] += 1
        instance_counts[instance_key] += 1

    # Student-side HOP3D segment is basefirst; re-express anchors before writing.
    anchor = from_interleaved(anchor_bn.astype(np.int64), ANCHOR_LABEL_SPACE).astype(np.int16)

    return anchor, {
        "region_records": int(point_index.size),
        "eligible_records": int(candidate_ids.size),
        "accepted_points": int((anchor >= 0).sum()),
        "class_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "duplicate_records_skipped": duplicate_records_skipped,
        "budget_records_skipped": budget_records_skipped,
    }


def build_targets(args: argparse.Namespace) -> Dict[str, object]:
    if args.split != "train":
        raise ContractError("F2 target construction is train-only; val/test targets are forbidden")
    scene_root = Path(args.scene_root).resolve()
    forbidden_root = Path(args.forbidden_scene_root).resolve()
    region_dir = Path(args.region_dir).resolve()
    open3dis_dir = Path(args.open3dis_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    calibration_path = Path(args.calibration_json).resolve()
    scenes = _scene_names(scene_root)
    forbidden_scenes = set(_scene_names(forbidden_root)) if forbidden_root.is_dir() else set()
    overlap = sorted(set(scenes) & forbidden_scenes)
    if overlap:
        raise ContractError(
            "train and forbidden (normally val) scene roots overlap: " + ", ".join(overlap[:5])
        )
    calibration = load_calibration(calibration_path)
    if int(args.max_points_per_scene_class) <= 0 or int(args.max_points_per_instance) <= 0:
        raise ContractError("anchor budgets must be positive")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    for index, scene in enumerate(scenes, start=1):
        region = _load_npz(
            region_dir / f"{scene}.npz",
            ("point_index", "orig_ai", "vlm_top1_prob", "vlm_margin"),
            "RegionPLC",
        )
        open3dis = _load_npz(
            open3dis_dir / f"{scene}.npz",
            ("top1", "conf", "valid", "instance_fc"),
            "Open3DIS",
        )
        anchor, stats = _select_anchors(
            region,
            open3dis,
            calibration,
            int(args.max_points_per_scene_class),
            int(args.max_points_per_instance),
            region_label_space=args.region_label_space,
            open3dis_label_space=args.open3dis_label_space,
        )
        values = set(np.unique(anchor).tolist())
        if not values.issubset({-1, *range(NUM_BASE, NUM_TOTAL)}):
            raise ContractError(
                f"internal target-contract failure for {scene}: anchor must be "
                f"{ANCHOR_LABEL_SPACE} Novel IDs; got {sorted(values)[:8]}"
            )
        target_path = out_dir / f"{scene}.npz"
        np.savez_compressed(
            target_path,
            schema=np.asarray(SCHEMA),
            scene_id=np.asarray(scene),
            anchor=anchor,
        )
        rows.append(
            {
                "scene": scene,
                "n_points": int(anchor.size),
                "anchor_sha256": _sha256_bytes(anchor.tobytes()),
                **stats,
            }
        )
        if index % 100 == 0 or index == len(scenes):
            print(f"built {index}/{len(scenes)} scenes", flush=True)

    total_anchor = int(sum(row["accepted_points"] for row in rows))
    total_points = int(sum(row["n_points"] for row in rows))
    manifest = {
        "schema": SCHEMA,
        "target_mode": "f2_anchor",
        "split": "train",
        "label_provenance": {
            "regionplc": "prediction fields only",
            "open3dis": "prediction fields only",
            "base_supervision": "left to native HOP3D dataset",
            "validation_gt_used": False,
            "novel_full_train_gt_used": False,
        },
        "scene_root": str(scene_root),
        "scene_set_sha256": _scene_digest(scenes),
        "n_scenes": len(scenes),
        "calibration_json": str(calibration_path),
        "calibration_sha256": _json_digest(calibration_path),
        "class_space": {
            "region_label_space": args.region_label_space,
            "open3dis_label_space": args.open3dis_label_space,
            "calibration_class_space": calibration["class_space"],
            "anchor_label_space": ANCHOR_LABEL_SPACE,
            "class_counts_space": "gfs57_interleaved",
            "table_sha256": CLASS_SPACE_TABLE_SHA256,
            "base_ids_gfs57_interleaved": sorted(
                {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
            ),
        },
        "parameters": {
            "max_points_per_scene_class": int(args.max_points_per_scene_class),
            "max_points_per_instance": int(args.max_points_per_instance),
            "num_base": NUM_BASE,
            "num_total": NUM_TOTAL,
        },
        "anchor_points": total_anchor,
        "total_points": total_points,
        "anchor_coverage": total_anchor / max(total_points, 1),
        "scenes": rows,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        "DONE "
        f"scenes={len(scenes)} anchors={total_anchor} coverage={manifest['anchor_coverage']:.6f}\n"
        f"manifest={manifest_path}",
        flush=True,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train",))
    parser.add_argument("--scene-root", required=True, help="processed ScanNet200/train directory")
    parser.add_argument(
        "--forbidden-scene-root",
        required=True,
        help="processed ScanNet200/val directory; used only for split-overlap guard",
    )
    parser.add_argument("--region-dir", required=True, help="r-specific RegionPLC keyed evidence")
    parser.add_argument("--open3dis-dir", required=True, help="train-only Open3DIS point evidence")
    parser.add_argument("--calibration-json", required=True)
    parser.add_argument(
        "--region-label-space",
        required=True,
        choices=("gfs57_interleaved", "basefirst"),
        help="label order of RegionPLC orig_ai (fork dumps are basefirst)",
    )
    parser.add_argument(
        "--open3dis-label-space",
        required=True,
        choices=("gfs57_interleaved", "basefirst"),
        help="label order of Open3DIS top1 (static v3 caches are gfs57_interleaved)",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-points-per-scene-class", type=int, default=4096)
    parser.add_argument("--max-points-per-instance", type=int, default=2048)
    return parser.parse_args()


def main() -> int:
    try:
        build_targets(parse_args())
    except ContractError as exc:
        print(f"CONTRACT ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
