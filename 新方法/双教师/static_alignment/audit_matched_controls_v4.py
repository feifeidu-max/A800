#!/usr/bin/env python3
"""Evaluate whether Open3DIS agreement beats matched random PS selections.

This is a val-only *diagnostic*, not a train-target writer.  It resolves a
critical selection-bias ambiguity in the agreement arm:

* ``R_COUNT`` matches S1's number of hard points independently in every scene.
* ``R_SCENE_CLASS`` additionally matches S1's predicted GFS57 class histogram
  exactly within every scene.

Target construction uses only RegionPLC PS and Open3DIS evidence.  Ground truth
is loaded exclusively after construction to measure descriptive quality.  Thus a
positive S1--R_SCENE_CLASS gap is evidence for the agreement signal itself,
rather than merely a scene/class-budget allocation effect.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence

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
BF2BN = np.asarray([GFS57.index(name) for name in BASEFIRST], dtype=np.int64)
ARMS = ("S0", "S1", "R_COUNT", "R_SCENE_CLASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("gsam", "isb"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rpl", type=Path, default=RPL_DEFAULT)
    parser.add_argument("--ev3", type=Path, default=EV3_DEFAULT)
    parser.add_argument("--scenes-file", type=Path, default=None)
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


def stable_seed(seed: int, scene_id: str, arm: str) -> int:
    """Keep a scene's random target invariant to scene-list ordering/subsetting."""
    text = f"{seed}|{scene_id}|{arm}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "little")


def bf_to_bn(labels: np.ndarray) -> np.ndarray:
    labels = labels.astype(np.int64, copy=False)
    converted = np.full(labels.shape, -1, dtype=np.int64)
    in_range = (labels >= 0) & (labels < len(GFS57))
    converted[in_range] = BF2BN[labels[in_range]]
    return converted


def base_mask(labels: np.ndarray) -> np.ndarray:
    return np.isin(labels, BASE_BN)


def get_scene_ids(args: argparse.Namespace) -> List[str]:
    if args.scenes_file is None:
        ids = sorted(path.stem for path in args.rpl.glob("*.npz"))
    else:
        ids = [
            line.strip()
            for line in args.scenes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not ids:
        raise RuntimeError("No RPL scenes were selected.")
    return ids


def build_targets(
    ps: np.ndarray,
    b: np.ndarray,
    b_valid: np.ndarray,
    b_conf: np.ndarray,
    conf_threshold: float,
    scene_id: str,
    seed: int,
) -> Mapping[str, np.ndarray]:
    """Build deployable arms; deliberately accepts no GT argument."""
    ps_region = ps >= 0
    agree = ps_region & b_valid & (ps == b) & (b_conf >= conf_threshold)
    s0 = np.where(ps_region, ps, -1)
    s1 = np.where(agree, ps, -1)

    # Existing P0 S4-style control: exact hard budget for each scene.
    r_count = np.full(ps.shape, -1, dtype=np.int64)
    candidate = np.flatnonzero(ps_region)
    rng = np.random.RandomState(stable_seed(seed, scene_id, "R_COUNT"))
    rng.shuffle(candidate)
    r_count[candidate[: int(agree.sum())]] = ps[candidate[: int(agree.sum())]]

    # Strong control: exact S1 budget for every (scene, predicted class) cell.
    r_scene_class = np.full(ps.shape, -1, dtype=np.int64)
    rng = np.random.RandomState(stable_seed(seed, scene_id, "R_SCENE_CLASS"))
    for class_id in range(len(GFS57)):
        class_candidates = np.flatnonzero(ps_region & (ps == class_id))
        need = int((agree & (ps == class_id)).sum())
        if need > len(class_candidates):
            raise AssertionError(
                f"{scene_id}: need {need} candidates for class {class_id}, "
                f"but only {len(class_candidates)} are available."
            )
        rng.shuffle(class_candidates)
        selected = class_candidates[:need]
        r_scene_class[selected] = ps[selected]

    targets = {
        "S0": s0,
        "S1": s1,
        "R_COUNT": r_count,
        "R_SCENE_CLASS": r_scene_class,
    }
    # Selection contracts must hold prior to any access to GT.
    assert int((r_count >= 0).sum()) == int((s1 >= 0).sum())
    assert int((r_scene_class >= 0).sum()) == int((s1 >= 0).sum())
    for class_id in range(len(GFS57)):
        assert int((r_scene_class == class_id).sum()) == int((s1 == class_id).sum())
    return targets


def new_stats() -> Dict[str, MutableMapping[str, object]]:
    result: Dict[str, MutableMapping[str, object]] = {}
    for arm in ARMS:
        result[arm] = {
            "good": 0,
            "known_hard": 0,
            "hard_all": 0,
            "b2n": 0,
            "n2b": 0,
            "target_support": np.zeros(len(GFS57), dtype=np.int64),
            "per_gt": np.zeros(len(GFS57), dtype=np.int64),
            "per_hard": np.zeros(len(GFS57), dtype=np.int64),
            "per_good": np.zeros(len(GFS57), dtype=np.int64),
            "scene": [],
        }
    return result


def update_stats(
    store: MutableMapping[str, MutableMapping[str, object]],
    arm: str,
    target: np.ndarray,
    gt: np.ndarray,
    known: np.ndarray,
    scene_id: str,
) -> None:
    hard = target >= 0
    known_hard = known & hard
    good = known_hard & (target == gt)
    b2n = known_hard & base_mask(gt) & ~base_mask(target)
    n2b = known_hard & ~base_mask(gt) & base_mask(target)
    entry = store[arm]
    entry["good"] += int(good.sum())
    entry["known_hard"] += int(known_hard.sum())
    entry["hard_all"] += int(hard.sum())
    entry["b2n"] += int(b2n.sum())
    entry["n2b"] += int(n2b.sum())
    entry["target_support"] += np.bincount(
        target[hard], minlength=len(GFS57)
    )[: len(GFS57)]
    for class_id in range(len(GFS57)):
        in_gt = known & (gt == class_id)
        entry["per_gt"][class_id] += int(in_gt.sum())
        entry["per_hard"][class_id] += int((in_gt & hard).sum())
        entry["per_good"][class_id] += int((in_gt & good).sum())
    entry["scene"].append(
        {
            "scene_id": scene_id,
            "known": int(known.sum()),
            "hard": int(known_hard.sum()),
            "good": int(good.sum()),
            "b2n": int(b2n.sum()),
            "n2b": int(n2b.sum()),
        }
    )


def percentile_ci(values: np.ndarray) -> List[float]:
    return [
        round(float(np.percentile(values, 2.5)), 6),
        round(float(np.percentile(values, 97.5)), 6),
    ]


def bootstrap_summary(
    rows: Sequence[Mapping[str, int]], seed: int, n_bootstrap: int
) -> Mapping[str, List[float]]:
    if not rows or n_bootstrap <= 0:
        return {}
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(rows), size=(n_bootstrap, len(rows)))
    good = np.asarray([row["good"] for row in rows], dtype=np.float64)[draws].sum(1)
    hard = np.asarray([row["hard"] for row in rows], dtype=np.float64)[draws].sum(1)
    known = np.asarray([row["known"] for row in rows], dtype=np.float64)[draws].sum(1)
    precision = np.divide(good, hard, out=np.zeros_like(good), where=hard > 0)
    coverage = np.divide(hard, known, out=np.zeros_like(hard), where=known > 0)
    return {"precision_95ci": percentile_ci(precision), "coverage_95ci": percentile_ci(coverage)}


def gini(counts: np.ndarray) -> float:
    values = np.sort(counts[counts > 0].astype(np.float64))
    if not values.size:
        return 0.0
    rank = np.arange(1, values.size + 1, dtype=np.float64)
    return float(2 * np.dot(rank, values) / (values.size * values.sum()) - (values.size + 1) / values.size)


def summarize_arm(
    arm: str, entry: Mapping[str, object], known_total: int, seed: int, n_bootstrap: int
) -> Mapping[str, object]:
    good = int(entry["good"])
    hard = int(entry["known_hard"])
    per_gt = np.asarray(entry["per_gt"], dtype=np.int64)
    per_hard = np.asarray(entry["per_hard"], dtype=np.int64)
    per_good = np.asarray(entry["per_good"], dtype=np.int64)
    support = np.asarray(entry["target_support"], dtype=np.int64)
    if int(per_gt.sum()) != known_total or int(per_hard.sum()) != hard or int(per_good.sum()) != good:
        raise AssertionError(f"{arm}: aggregate/per-class totals disagree.")
    present = per_gt > 0
    class_precision = np.divide(per_good, per_hard, out=np.zeros(57), where=per_hard > 0)
    class_coverage = np.divide(per_hard, per_gt, out=np.zeros(57), where=per_gt > 0)
    order = np.argsort(-support)
    top10 = [
        {
            "class_id": int(index),
            "name": GFS57[int(index)],
            "hard_points": int(support[index]),
            "share": round(float(support[index] / max(int(support.sum()), 1)), 6),
        }
        for index in order[:10]
        if support[index] > 0
    ]
    return {
        "hard_points_all": int(entry["hard_all"]),
        "known_hard": hard,
        "good": good,
        "precision": round(good / max(hard, 1), 6),
        "coverage_of_known": round(hard / max(known_total, 1), 6),
        "b2n_rate_of_known_hard": round(int(entry["b2n"]) / max(hard, 1), 6),
        "n2b_rate_of_known_hard": round(int(entry["n2b"]) / max(hard, 1), 6),
        "macro_precision_zero_fill": round(float(class_precision[present].mean()), 6),
        "median_per_class_coverage": round(float(np.median(class_coverage[present])), 6),
        "zero_coverage_classes": [GFS57[i] for i in np.flatnonzero(present & (per_hard == 0))],
        "top5_target_support_share": round(float(support[order[:5]].sum() / max(int(support.sum()), 1)), 6),
        "target_support_gini": round(gini(support), 6),
        "top10_target_support": top10,
        "scene_bootstrap": bootstrap_summary(entry["scene"], seed, n_bootstrap),
        "per_class": {
            GFS57[i]: {
                "class_id": i,
                "gt": int(per_gt[i]),
                "hard": int(per_hard[i]),
                "good": int(per_good[i]),
                "precision": round(float(class_precision[i]), 6),
                "coverage": round(float(class_coverage[i]), 6),
            }
            for i in range(len(GFS57))
        },
    }


def paired_precision_lift(
    left_rows: Sequence[Mapping[str, int]],
    right_rows: Sequence[Mapping[str, int]],
    seed: int,
    n_bootstrap: int,
) -> Mapping[str, object]:
    if len(left_rows) != len(right_rows):
        raise AssertionError("Paired controls have different scene counts.")
    if [row["scene_id"] for row in left_rows] != [row["scene_id"] for row in right_rows]:
        raise AssertionError("Paired controls are not in identical scene order.")
    def ratio(rows: Sequence[Mapping[str, int]]) -> float:
        good = sum(row["good"] for row in rows)
        hard = sum(row["hard"] for row in rows)
        return good / max(hard, 1)
    observed = ratio(left_rows) - ratio(right_rows)
    if n_bootstrap <= 0:
        return {"observed_precision_lift": round(observed, 6)}
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(left_rows), size=(n_bootstrap, len(left_rows)))
    left_good = np.asarray([row["good"] for row in left_rows], dtype=np.float64)[draws].sum(1)
    left_hard = np.asarray([row["hard"] for row in left_rows], dtype=np.float64)[draws].sum(1)
    right_good = np.asarray([row["good"] for row in right_rows], dtype=np.float64)[draws].sum(1)
    right_hard = np.asarray([row["hard"] for row in right_rows], dtype=np.float64)[draws].sum(1)
    lifts = np.divide(left_good, left_hard, out=np.zeros_like(left_good), where=left_hard > 0)
    lifts -= np.divide(right_good, right_hard, out=np.zeros_like(right_good), where=right_hard > 0)
    return {
        "observed_precision_lift": round(observed, 6),
        "scene_block_bootstrap_95ci": percentile_ci(lifts),
        "probability_lift_gt_zero": round(float((lifts > 0).mean()), 6),
    }


def main() -> None:
    args = parse_args()
    if set(BASE_BN.tolist()) != {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}:
        raise AssertionError("Base IDs must be the explicit interleaved GFS57 IDs.")
    scene_ids = get_scene_ids(args)
    ev_dir = args.ev3 / args.variant
    stats = new_stats()
    known_total = 0
    scene_contract_violations = 0

    for scene_id in scene_ids:
        rpl_path = args.rpl / f"{scene_id}.npz"
        ev_path = ev_dir / f"{scene_id}.npz"
        if not ev_path.exists():
            raise FileNotFoundError(f"Missing evidence: {ev_path}")
        with np.load(rpl_path) as rpl, np.load(ev_path) as evidence:
            required_rpl = {"point_index", "gt", "ps_pred"}
            required_ev = {"top1", "valid", "conf"}
            if not required_rpl.issubset(rpl.files):
                raise KeyError(f"{scene_id}: missing RPL keys {required_rpl - set(rpl.files)}")
            if not required_ev.issubset(evidence.files):
                raise KeyError(f"{scene_id}: missing evidence keys {required_ev - set(evidence.files)}")
            point_index = rpl["point_index"].astype(np.int64)
            gt = bf_to_bn(rpl["gt"])
            ps = bf_to_bn(rpl["ps_pred"])
            in_bounds = (point_index >= 0) & (point_index < len(evidence["top1"]))
            point_index, gt, ps = point_index[in_bounds], gt[in_bounds], ps[in_bounds]
            b = evidence["top1"][point_index].astype(np.int64)
            b_valid = evidence["valid"][point_index].astype(bool)
            b_valid &= (b >= 0) & (b < len(GFS57))
            b[~b_valid] = -1
            b_conf = evidence["conf"][point_index].astype(np.float32)

        targets = build_targets(ps, b, b_valid, b_conf, args.conf_threshold, scene_id, args.seed)
        # The contracts in build_targets are strict.  Keep this explicit counter in
        # the report so an empty value means a verified zero, not an omitted check.
        if int((targets["S1"] >= 0).sum()) != int((targets["R_COUNT"] >= 0).sum()):
            scene_contract_violations += 1
        known = gt >= 0
        known_total += int(known.sum())
        for arm in ARMS:
            update_stats(stats, arm, targets[arm], gt, known, scene_id)

    scene_manifest = hashlib.sha256("\n".join(scene_ids).encode("utf-8")).hexdigest()
    result = {
        "audit_version": "matched_controls_v4",
        "variant": args.variant,
        "split": "val_only_descriptive",
        "num_scenes": len(scene_ids),
        "scene_manifest_sha256": scene_manifest,
        "class_space": "GFS57_interleaved_basenovel",
        "base_names": BASE,
        "base_ids": BASE_BN.tolist(),
        "conf_threshold": args.conf_threshold,
        "rng_seed": args.seed,
        "known_gt_points": known_total,
        "target_construction": "RegionPLC ps_pred + Open3DIS top1/valid/conf only; GT excluded",
        "r_count_definition": "per-scene random PS selection, exact S1 hard count",
        "r_scene_class_definition": "per-scene, per-predicted-class random PS selection, exact S1 class count",
        "selection_contract_violations": scene_contract_violations,
        "script_sha256": sha256_file(Path(__file__)),
        "arms": {
            arm: summarize_arm(arm, stats[arm], known_total, args.seed + i, args.bootstrap)
            for i, arm in enumerate(ARMS)
        },
        "paired_precision_lifts": {
            "S1_minus_R_COUNT": paired_precision_lift(
                stats["S1"]["scene"], stats["R_COUNT"]["scene"], args.seed + 101, args.bootstrap
            ),
            "S1_minus_R_SCENE_CLASS": paired_precision_lift(
                stats["S1"]["scene"], stats["R_SCENE_CLASS"]["scene"], args.seed + 102, args.bootstrap
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"matched-controls variant={args.variant} scenes={len(scene_ids)} known={known_total}")
    for arm in ARMS:
        row = result["arms"][arm]
        print(
            f"{arm} prec={row['precision']:.4f} cov={row['coverage_of_known']:.4f} "
            f"macro0={row['macro_precision_zero_fill']:.4f} top5={row['top5_target_support_share']:.4f}"
        )
    for name, row in result["paired_precision_lifts"].items():
        print(f"{name} lift={row['observed_precision_lift']:+.4f} ci={row.get('scene_block_bootstrap_95ci')}")


if __name__ == "__main__":
    main()
