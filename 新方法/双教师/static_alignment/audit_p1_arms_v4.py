#!/usr/bin/env python3
"""P0-v4 teacher-target audit for the RegionPLC × Open3DIS experiment.

This script supersedes server_p1_arms2.py for new analyses.  It intentionally
does not overwrite historical P1 outputs.  The key invariants are:

* RegionPLC labels are converted from BASEFIRST to interleaved GFS57 by name.
* Base/Novel membership is always determined by the explicit Base name set.
* S3 is a real conflict-veto arm, not an alias of S1.
* S4 uses one explicit RNG and never uses GT to choose its random target set.
* All arm metrics are evaluated on known GT points only, but target construction
  itself uses only deployable A/B evidence.

The output is a self-contained JSON audit with per-class statistics,
concentration diagnostics and scene-block bootstrap intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence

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
BASE_BN = np.asarray([GFS57.index(name) for name in BASE], dtype=np.int64)
EXPECTED_BASE_BN = {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
BF2BN = np.asarray([GFS57.index(name) for name in BASEFIRST], dtype=np.int64)
ARMS = ("S0", "S1", "S2", "S3", "S4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("gsam", "isb"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rpl", type=Path, default=RPL_DEFAULT)
    parser.add_argument("--ev3", type=Path, default=EV3_DEFAULT)
    parser.add_argument(
        "--scenes-file",
        type=Path,
        default=None,
        help="Optional newline-separated scene IDs. Default: all RPL NPZ files.",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def base_mask(labels: np.ndarray) -> np.ndarray:
    return np.isin(labels, BASE_BN)


def bf_to_bn(labels: np.ndarray) -> np.ndarray:
    labels = labels.astype(np.int64, copy=False)
    converted = np.full(labels.shape, -1, dtype=np.int64)
    in_range = (labels >= 0) & (labels < len(GFS57))
    converted[in_range] = BF2BN[labels[in_range]]
    return converted


def scene_ids(args: argparse.Namespace) -> List[str]:
    if args.scenes_file is not None:
        ids = [
            line.strip()
            for line in args.scenes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        ids = sorted(path.stem for path in args.rpl.glob("*.npz"))
    if not ids:
        raise RuntimeError("No scenes found for audit.")
    return ids


def empty_per_class() -> Dict[str, List[int]]:
    return {
        arm: [0] * len(GFS57)
        for arm in ARMS
    }


def empty_stats() -> Dict[str, MutableMapping[str, object]]:
    return {
        arm: {
            "good": 0,
            "known_hard": 0,
            "hard_all": 0,
            "b2n": 0,
            "n2b": 0,
            "target_support": [0] * len(GFS57),
            "per_class_gt": [0] * len(GFS57),
            "per_class_hard": [0] * len(GFS57),
            "per_class_good": [0] * len(GFS57),
            "per_class_b2n": [0] * len(GFS57),
            "per_class_n2b": [0] * len(GFS57),
            "scene": [],
        }
        for arm in ARMS
    }


def percentile_ci(values: np.ndarray) -> List[float]:
    return [
        round(float(np.percentile(values, 2.5)), 6),
        round(float(np.percentile(values, 97.5)), 6),
    ]


def scene_bootstrap(
    scene_rows: Sequence[Mapping[str, int]], seed: int, n_bootstrap: int
) -> Mapping[str, List[float]]:
    if not scene_rows or n_bootstrap <= 0:
        return {}
    rng = np.random.RandomState(seed)
    good = np.asarray([row["good"] for row in scene_rows], dtype=np.float64)
    hard = np.asarray([row["known_hard"] for row in scene_rows], dtype=np.float64)
    known = np.asarray([row["known"] for row in scene_rows], dtype=np.float64)
    draws = rng.randint(0, len(scene_rows), size=(n_bootstrap, len(scene_rows)))
    good_sum = good[draws].sum(axis=1)
    hard_sum = hard[draws].sum(axis=1)
    known_sum = known[draws].sum(axis=1)
    precision = np.divide(
        good_sum, hard_sum, out=np.zeros_like(good_sum), where=hard_sum > 0
    )
    coverage = np.divide(
        hard_sum, known_sum, out=np.zeros_like(hard_sum), where=known_sum > 0
    )
    return {
        "precision_95ci": percentile_ci(precision),
        "coverage_95ci": percentile_ci(coverage),
    }


def gini_from_counts(counts: Sequence[int]) -> float:
    values = np.asarray(counts, dtype=np.float64)
    values = values[values > 0]
    if values.size == 0:
        return 0.0
    values.sort()
    index = np.arange(1, values.size + 1, dtype=np.float64)
    return float((2.0 * np.dot(index, values) / (values.size * values.sum())) -
                 (values.size + 1.0) / values.size)


def summarize_arm(
    arm: str,
    data: Mapping[str, object],
    known_total: int,
    seed: int,
    n_bootstrap: int,
) -> Mapping[str, object]:
    good = int(data["good"])
    known_hard = int(data["known_hard"])
    hard_all = int(data["hard_all"])
    per_gt = np.asarray(data["per_class_gt"], dtype=np.int64)
    per_hard = np.asarray(data["per_class_hard"], dtype=np.int64)
    per_good = np.asarray(data["per_class_good"], dtype=np.int64)
    per_b2n = np.asarray(data["per_class_b2n"], dtype=np.int64)
    per_n2b = np.asarray(data["per_class_n2b"], dtype=np.int64)
    support = np.asarray(data["target_support"], dtype=np.int64)

    if int(per_gt.sum()) != known_total:
        raise AssertionError(f"{arm}: per-class GT total does not match global known.")
    if int(per_hard.sum()) != known_hard:
        raise AssertionError(f"{arm}: per-class hard total does not match global hard.")
    if int(per_good.sum()) != good:
        raise AssertionError(f"{arm}: per-class good total does not match global good.")

    class_present = per_gt > 0
    class_precision = np.divide(
        per_good, per_hard, out=np.zeros_like(per_good, dtype=np.float64),
        where=per_hard > 0,
    )
    class_coverage = np.divide(
        per_hard, per_gt, out=np.zeros_like(per_hard, dtype=np.float64),
        where=per_gt > 0,
    )
    supported = class_present & (per_hard > 0)
    macro_supported = float(class_precision[supported].mean()) if supported.any() else 0.0
    macro_zero_fill = float(class_precision[class_present].mean()) if class_present.any() else 0.0
    median_coverage = float(np.median(class_coverage[class_present])) if class_present.any() else 0.0
    zero_coverage = [
        GFS57[index] for index in np.flatnonzero(class_present & (per_hard == 0))
    ]
    total_support = int(support.sum())
    support_order = np.argsort(-support)
    top_rows = [
        {
            "class_id": int(index),
            "name": GFS57[int(index)],
            "hard_points": int(support[index]),
            "share": round(float(support[index] / max(total_support, 1)), 6),
        }
        for index in support_order[:10]
        if support[index] > 0
    ]
    top5_share = float(support[support_order[:5]].sum() / max(total_support, 1))

    per_class = {}
    for index, name in enumerate(GFS57):
        per_class[name] = {
            "class_id": index,
            "gt": int(per_gt[index]),
            "hard": int(per_hard[index]),
            "good": int(per_good[index]),
            "precision": round(float(class_precision[index]), 6),
            "coverage": round(float(class_coverage[index]), 6),
            "b2n": int(per_b2n[index]),
            "n2b": int(per_n2b[index]),
        }

    result = {
        "arm": arm,
        "hard_points_all": hard_all,
        "known_hard": known_hard,
        "good": good,
        "precision": round(good / max(known_hard, 1), 6),
        "coverage_of_known": round(known_hard / max(known_total, 1), 6),
        "b2n_rate_of_known_hard": round(int(data["b2n"]) / max(known_hard, 1), 6),
        "n2b_rate_of_known_hard": round(int(data["n2b"]) / max(known_hard, 1), 6),
        "macro_precision_supported": round(macro_supported, 6),
        "macro_precision_zero_fill": round(macro_zero_fill, 6),
        "median_per_class_coverage": round(median_coverage, 6),
        "zero_coverage_classes": zero_coverage,
        "top5_target_support_share": round(top5_share, 6),
        "target_support_gini": round(gini_from_counts(support), 6),
        "top10_target_support": top_rows,
        "scene_bootstrap": scene_bootstrap(
            data["scene"], seed=seed + ARMS.index(arm), n_bootstrap=n_bootstrap
        ),
        "per_class": per_class,
    }
    return result


def validate_constants() -> None:
    assert len(GFS57) == 57
    assert len(BASE) == 12
    assert len(BASEFIRST) == 57
    assert set(BASE_BN.tolist()) == EXPECTED_BASE_BN
    assert len(np.unique(BF2BN)) == 57


def update_stats(
    stats: MutableMapping[str, MutableMapping[str, object]],
    arm: str,
    target: np.ndarray,
    gt: np.ndarray,
    known: np.ndarray,
) -> None:
    hard = target >= 0
    if not set(np.unique(target)).issubset(set(range(len(GFS57))) | {-1}):
        raise AssertionError(f"{arm}: target contains labels outside GFS57/-1.")
    known_hard = known & hard
    good = known_hard & (target == gt)
    b2n = known_hard & base_mask(gt) & ~base_mask(target)
    n2b = known_hard & ~base_mask(gt) & base_mask(target)

    arm_stats = stats[arm]
    arm_stats["good"] += int(good.sum())
    arm_stats["known_hard"] += int(known_hard.sum())
    arm_stats["hard_all"] += int(hard.sum())
    arm_stats["b2n"] += int(b2n.sum())
    arm_stats["n2b"] += int(n2b.sum())
    arm_stats["scene"].append(
        {
            "good": int(good.sum()),
            "known_hard": int(known_hard.sum()),
            "known": int(known.sum()),
        }
    )

    for class_id in range(len(GFS57)):
        in_gt = known & (gt == class_id)
        in_target = hard & (target == class_id)
        arm_stats["per_class_gt"][class_id] += int(in_gt.sum())
        arm_stats["per_class_hard"][class_id] += int((in_gt & hard).sum())
        arm_stats["per_class_good"][class_id] += int((in_gt & (target == gt)).sum())
        arm_stats["per_class_b2n"][class_id] += int((in_gt & b2n).sum())
        arm_stats["per_class_n2b"][class_id] += int((in_gt & n2b).sum())
        arm_stats["target_support"][class_id] += int(in_target.sum())


def main() -> None:
    args = parse_args()
    validate_constants()
    scene_list = scene_ids(args)
    ev_dir = args.ev3 / args.variant
    stats = empty_stats()
    rng = np.random.RandomState(args.seed)
    known_total = 0
    scene_hash = hashlib.sha256("\n".join(scene_list).encode("utf-8")).hexdigest()

    for scene_id in scene_list:
        rpl_path = args.rpl / f"{scene_id}.npz"
        ev_path = ev_dir / f"{scene_id}.npz"
        if not ev_path.exists():
            raise FileNotFoundError(f"Missing evidence: {ev_path}")
        with np.load(rpl_path) as r, np.load(ev_path) as o:
            required_rpl = {"point_index", "gt", "ps_pred"}
            required_ev = {"top1", "valid", "conf"}
            if not required_rpl.issubset(r.files):
                raise KeyError(f"{scene_id}: RPL keys {r.files} missing {required_rpl}")
            if not required_ev.issubset(o.files):
                raise KeyError(f"{scene_id}: evidence keys {o.files} missing {required_ev}")

            point_index = r["point_index"].astype(np.int64)
            gt = bf_to_bn(r["gt"])
            ps = bf_to_bn(r["ps_pred"])
            n_evidence = len(o["top1"])
            in_bounds = (point_index >= 0) & (point_index < n_evidence)
            point_index, gt, ps = point_index[in_bounds], gt[in_bounds], ps[in_bounds]

            b = o["top1"][point_index].astype(np.int64)
            b_valid = o["valid"][point_index].astype(bool)
            b_valid &= (b >= 0) & (b < len(GFS57))
            b[~b_valid] = -1
            b_conf = o["conf"][point_index].astype(np.float32)

        known = gt >= 0
        ps_region = ps >= 0
        known_total += int(known.sum())
        agree = ps_region & b_valid & (b == ps) & (b_conf >= args.conf_threshold)
        conflict_hi = ps_region & b_valid & (b != ps) & (b_conf >= args.conf_threshold)

        targets = {
            "S0": np.where(ps_region, ps, -1),
            "S1": np.where(agree, ps, -1),
            # Deployment-available PS-base protection; no GT is used to build target.
            "S2": np.full(ps.shape, -1, dtype=np.int64),
            # A true veto: retain vanilla target except high-confidence B disagreement.
            "S3": np.where(ps_region & ~conflict_hi, ps, -1),
            "S4": np.full(ps.shape, -1, dtype=np.int64),
        }
        ps_is_base = ps_region & base_mask(ps)
        ps_is_novel = ps_region & ~base_mask(ps)
        targets["S2"][ps_is_base] = ps[ps_is_base]
        targets["S2"][ps_is_novel & agree] = ps[ps_is_novel & agree]
        targets["S2"][ps_is_novel & conflict_hi] = b[ps_is_novel & conflict_hi]

        # Match S1's full target budget per scene without looking at GT.
        candidate = np.flatnonzero(ps_region)
        rng.shuffle(candidate)
        s1_budget = int((targets["S1"] >= 0).sum())
        keep = np.zeros(ps.shape, dtype=bool)
        keep[candidate[:min(s1_budget, len(candidate))]] = True
        targets["S4"][keep] = ps[keep]

        for arm in ARMS:
            update_stats(stats, arm, targets[arm], gt, known)

    result = {
        "audit_version": "p1_arms_v4",
        "variant": args.variant,
        "split": "val_only_descriptive",
        "rpl_dir": str(args.rpl),
        "evidence_dir": str(ev_dir),
        "num_scenes": len(scene_list),
        "scene_manifest_sha256": scene_hash,
        "class_space": "GFS57_interleaved_basenovel",
        "base_names": BASE,
        "base_ids": BASE_BN.tolist(),
        "conf_threshold": args.conf_threshold,
        "rng_seed": args.seed,
        "s2_base_protection": "ps_label_membership_only",
        "s3_definition": "vanilla_ps_minus_high_conf_open3dis_conflicts",
        "s4_definition": "per_scene_random_ps_target_matched_to_S1_hard_count",
        "known_gt_points": known_total,
        "script_sha256": sha256_file(Path(__file__)),
        "arms": {
            arm: summarize_arm(
                arm, stats[arm], known_total, seed=args.seed, n_bootstrap=args.bootstrap
            )
            for arm in ARMS
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"v4 variant={args.variant} scenes={len(scene_list)} "
        f"known={known_total} seed={args.seed}"
    )
    for arm in ARMS:
        row = result["arms"][arm]
        print(
            f"{arm} prec={row['precision']:.4f} cov={row['coverage_of_known']:.4f} "
            f"macro0={row['macro_precision_zero_fill']:.4f} "
            f"b2n={row['b2n_rate_of_known_hard']:.4f} "
            f"top5={row['top5_target_support_share']:.4f}"
        )


if __name__ == "__main__":
    main()
