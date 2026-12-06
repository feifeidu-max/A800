#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


GATE = {
    "delta_mass_min": -0.10,
    "delta_mass_max": 0.0,
    "delta_ent_min": -0.20,
    "delta_ent_max": 0.0,
    "delta_margin_min": 0.0,
    "rb2n_max": 0.08,
    "rhbf_max": 0.05,
}

QUEUE_COLUMNS = [
    "candidate_id",
    "pool_id",
    "dataset",
    "shot",
    "regis",
    "family",
    "qcore",
    "fixed_gate_pass",
    "fixed_gate_decision",
    "learned_score",
    "learned_p_improve",
    "learned_uncertainty",
    "boundary_violation_count",
    "acquisition_category",
    "acquisition_reason",
    "priority_score",
    "recommended_batch_id",
    "recommended_gpu",
    "command_template",
    "notes",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_regis(text: object) -> float:
    m = re.search(r"(\d+)", str(text))
    return float(m.group(1)) if m else np.nan


def norm01(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    lo = float(np.nanmin(s)) if np.isfinite(np.nanmin(s)) else 0.0
    hi = float(np.nanmax(s)) if np.isfinite(np.nanmax(s)) else 0.0
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def clip01(v: float) -> float:
    if pd.isna(v):
        return 0.0
    return float(max(0.0, min(1.0, v)))


def default_command_template() -> str:
    return (
        "stage1=CUDA_VISIBLE_DEVICES={recommended_gpu} python scripts/auto_resume_train.py "
        "--dataset {dataset} --config {train_config_name} --exp-name {exp_name_5ep} --gpu {recommended_gpu} "
        "--num-gpus 1 --python /duqifei/duqifei/.conda/envs/pointcept/bin/python --bs-list 12 --regis {split} "
        "--option regis_train_list=[{split}] --option backbone_weight={backbone_weight} "
        "--option epoch=5 --option eval_epoch=5 --option batch_size=12 --option batch_size_val=1 "
        "--option batch_size_test=1 --option num_worker=0 --option seed={seed} --poll-seconds 30 "
        "--max-attempts 1 --no-auto-speedup-on-idle --no-epoch-rebatch --rcpl-chunk-list 32768 ; "
        "stage2=CUDA_VISIBLE_DEVICES={recommended_gpu} python scripts/auto_resume_train.py "
        "--dataset {dataset} --config {train_config_name} --exp-name {exp_name_20ep} --gpu {recommended_gpu} "
        "--num-gpus 1 --python /duqifei/duqifei/.conda/envs/pointcept/bin/python --bs-list 12 --regis {split} "
        "--option regis_train_list=[{split}] --option backbone_weight={backbone_weight} "
        "--option epoch=20 --option eval_epoch=20 --option batch_size=12 --option batch_size_val=1 "
        "--option batch_size_test=1 --option num_worker=0 --option seed={seed} --poll-seconds 30 "
        "--max-attempts 1 --no-auto-speedup-on-idle --no-epoch-rebatch --rcpl-chunk-list 32768"
    )


def aggregate_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    if preds.empty:
        return preds
    keep = [
        "candidate_id",
        "p_improve",
        "p_tier2",
        "uncertainty",
        "router_decision",
        "feature_set",
        "model",
        "protocol",
        "holdout",
        "split_role",
    ]
    pred = preds[keep].copy()
    for col in ["p_improve", "p_tier2", "uncertainty", "router_decision"]:
        pred[col] = to_num(pred[col])
    agg = (
        pred.groupby("candidate_id", as_index=False)
        .agg(
            learned_p_improve=("p_improve", "mean"),
            learned_p_tier2=("p_tier2", "mean"),
            learned_uncertainty=("uncertainty", "mean"),
            learned_router_decision=("router_decision", "mean"),
            learned_model_count=("candidate_id", "size"),
        )
    )
    agg["learned_score"] = (
        0.65 * agg["learned_p_improve"].fillna(0.0)
        + 0.20 * agg["learned_p_tier2"].fillna(0.0)
        - 0.25 * agg["learned_uncertainty"].fillna(1.0)
    )
    return agg


def boundary_violation_count(row: pd.Series) -> int:
    checks = [
        pd.notna(row.get("delta_novel_mass")) and not (GATE["delta_mass_min"] <= float(row["delta_novel_mass"]) <= GATE["delta_mass_max"]),
        pd.notna(row.get("delta_entropy")) and not (GATE["delta_ent_min"] <= float(row["delta_entropy"]) <= GATE["delta_ent_max"]),
        pd.notna(row.get("delta_abs_margin")) and not (float(row["delta_abs_margin"]) > GATE["delta_margin_min"]),
        pd.notna(row.get("base_to_novel_ratio")) and not (float(row["base_to_novel_ratio"]) <= GATE["rb2n_max"]),
        pd.notna(row.get("high_conf_base_flip_ratio")) and not (float(row["high_conf_base_flip_ratio"]) <= GATE["rhbf_max"]),
    ]
    return int(sum(bool(item) for item in checks))


def gate_distance(row: pd.Series) -> float:
    terms = []
    if pd.notna(row.get("delta_novel_mass")):
        v = float(row["delta_novel_mass"])
        terms.append(max(0.0, GATE["delta_mass_min"] - v, v - GATE["delta_mass_max"]))
    if pd.notna(row.get("delta_entropy")):
        v = float(row["delta_entropy"])
        terms.append(max(0.0, GATE["delta_ent_min"] - v, v - GATE["delta_ent_max"]))
    if pd.notna(row.get("delta_abs_margin")):
        v = float(row["delta_abs_margin"])
        terms.append(max(0.0, GATE["delta_margin_min"] - v))
    if pd.notna(row.get("base_to_novel_ratio")):
        v = float(row["base_to_novel_ratio"])
        terms.append(max(0.0, v - GATE["rb2n_max"]))
    if pd.notna(row.get("high_conf_base_flip_ratio")):
        v = float(row["high_conf_base_flip_ratio"])
        terms.append(max(0.0, v - GATE["rhbf_max"]))
    return float(sum(terms))


def choose_primary_category(row: pd.Series) -> tuple[str, str]:
    learned_p = clip01(row.get("learned_p_improve", 0.5))
    uncertainty = clip01(row.get("learned_uncertainty", 1.0))
    pass_gate = bool(row.get("fixed_gate_pass", False))
    viol = int(row.get("boundary_violation_count", 0))
    dist = float(row.get("gate_distance", 0.0))
    drift = clip01(row.get("drift_score", 0.0))

    if (not pass_gate) and learned_p >= 0.70 and uncertainty <= 0.40:
        return "A", "fixed gate rejects/reserves but learned router is high-confidence positive"
    if pass_gate and (learned_p <= 0.35 or uncertainty >= 0.65 or drift >= 0.70):
        return "B", "fixed gate passes but learned router is low-confidence or high-risk"
    if viol == 1:
        return "C", "near-boundary candidate violates exactly one fixed-gate clause"
    if drift >= 0.80 and dist >= 0.02:
        return "E", "high drift / entropy / base-flip hard negative"
    if uncertainty >= 0.60:
        return "D", "learned router remains uncertain under route-time evidence"
    return "F", "selected for coverage balancing across pool, family, dataset, shot, and regis"


def assign_batches(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["priority_score", "learned_score", "learned_uncertainty", "candidate_id"], ascending=[False, False, True, True]).reset_index(drop=True)
    if len(df) < 96:
        batch_cut = [32, 64, 96]
    else:
        batch_cut = [32, 64, 96]
    batch_ids = []
    for idx in range(len(df)):
        if idx < batch_cut[0]:
            batch_ids.append(1)
        elif idx < batch_cut[1]:
            batch_ids.append(2)
        elif idx < batch_cut[2]:
            batch_ids.append(3)
        else:
            batch_ids.append(0)
    df["recommended_batch_id"] = batch_ids
    return df


def build_queue(root: Path, out_dir: Path) -> pd.DataFrame:
    meta = read_csv(root / "outputs/meta_router/meta_candidates.csv")
    old = read_csv(root / "outputs/meta_router/old_gate_replay.csv")
    preds = read_csv(root / "outputs/meta_router/learned_router_predictions.csv")
    _ = read_csv(root / "outputs/meta_router/learned_router_results.csv")
    _ = json.loads((root / "outputs/meta_router/feature_manifest.json").read_text(encoding="utf-8"))
    _ = (root / "outputs/meta_router/label_definition.md").read_text(encoding="utf-8")

    meta = meta.copy()
    meta["shot"] = to_num(meta["shot"])
    meta["qcore"] = to_num(meta["qcore"])
    meta["regis"] = meta["split"].map(parse_regis)
    meta["available"] = meta.get("available", True).astype(bool)

    old = old.rename(columns={"gate_pass": "fixed_gate_pass", "decision": "fixed_gate_decision"})
    merged = meta.merge(
        old[["candidate_id", "fixed_gate_pass", "fixed_gate_decision", "violation_count", "violation_distance"]],
        on="candidate_id",
        how="left",
    )
    learned = aggregate_predictions(preds)
    merged = merged.merge(learned, on="candidate_id", how="left")

    merged["fixed_gate_pass"] = merged["fixed_gate_pass"].fillna(False).astype(bool)
    default_decision = pd.Series(
        np.where(merged["fixed_gate_pass"], "ACTIVATE", "REJECT"),
        index=merged.index,
    )
    merged["fixed_gate_decision"] = merged["fixed_gate_decision"].fillna(default_decision)
    merged["learned_p_improve"] = merged["learned_p_improve"].fillna(0.50)
    merged["learned_uncertainty"] = merged["learned_uncertainty"].fillna(0.95)
    merged["learned_score"] = merged["learned_score"].fillna(0.5 * merged["learned_p_improve"] - 0.25 * merged["learned_uncertainty"])

    diag_cols = [
        "delta_novel_mass",
        "delta_entropy",
        "delta_abs_margin",
        "base_to_novel_ratio",
        "high_conf_base_flip_ratio",
        "disagreement_ratio",
    ]
    for col in diag_cols:
        merged[col] = to_num(merged[col])
    merged["boundary_violation_count"] = merged.apply(boundary_violation_count, axis=1)
    merged["gate_distance"] = merged.apply(gate_distance, axis=1)
    merged["drift_score"] = (
        0.35 * norm01(merged["delta_entropy"].abs())
        + 0.25 * norm01(merged["delta_novel_mass"].abs())
        + 0.20 * norm01(merged["high_conf_base_flip_ratio"])
        + 0.20 * norm01(merged["disagreement_ratio"])
    ).clip(0, 1)

    categories = []
    reasons = []
    for _, row in merged.iterrows():
        cat, reason = choose_primary_category(row)
        categories.append(cat)
        reasons.append(reason)
    merged["acquisition_category"] = categories
    merged["acquisition_reason"] = reasons

    pool_rank = merged.groupby("pool_id")["learned_score"].transform(lambda s: s.rank(ascending=False, method="first"))
    merged["pool_rank"] = pool_rank
    pool_strength = merged.groupby("pool_id")["learned_score"].transform("mean")
    pool_strength_bonus = norm01(pool_strength)
    family_counts = merged["family"].value_counts(dropna=False)
    family_freq = merged["family"].map(family_counts).fillna(family_counts.max() if len(family_counts) else 1)
    family_bonus = 1.0 - norm01(family_freq)
    shot_bonus = 1.0 - norm01(merged["shot"])
    regis_bonus = 1.0 - norm01(merged["regis"])

    category_weight = merged["acquisition_category"].map({"A": 1.00, "B": 0.80, "C": 0.65, "D": 0.50, "E": 0.70, "F": 0.40}).fillna(0.25)
    route_signal = (
        0.55 * merged["learned_score"].fillna(0.0)
        + 0.18 * merged["learned_p_improve"].fillna(0.0)
        + 0.10 * (1.0 - merged["learned_uncertainty"].fillna(1.0))
        + 0.08 * (1.0 - norm01(merged["boundary_violation_count"]))
        + 0.05 * (1.0 - norm01(merged["gate_distance"]))
        + 0.04 * merged["qcore"].fillna(0.0)
    )
    merged["priority_score"] = (
        route_signal
        + 0.12 * category_weight
        + 0.08 * pool_strength_bonus
        + 0.06 * family_bonus
        + 0.04 * shot_bonus
        + 0.03 * regis_bonus
    )

    # Pool-balanced selection: keep coverage across the 20 pools, then fill to 96.
    pool_summary = (
        merged.groupby("pool_id")["priority_score"]
        .agg(["mean", "max", "count"])
        .rename(columns={"mean": "pool_mean", "max": "pool_max", "count": "pool_count"})
        .sort_values(["pool_mean", "pool_max", "pool_count"], ascending=False)
    )
    high_quota_pools = set(pool_summary.head(16).index)

    selected_rows = []
    for pool_id, sub in merged.sort_values(["priority_score", "learned_score", "candidate_id"], ascending=[False, False, True]).groupby("pool_id", sort=False):
        quota = 5 if pool_id in high_quota_pools else 4
        selected_rows.extend(sub.head(quota).index.tolist())

    selected = merged.loc[sorted(set(selected_rows))].copy()
    if len(selected) > 96:
        selected = selected.sort_values(["priority_score", "learned_score", "learned_uncertainty", "candidate_id"], ascending=[False, False, True, True]).head(96).copy()
    elif len(selected) < 96:
        remaining = merged.loc[~merged.index.isin(selected.index)].sort_values(
            ["priority_score", "learned_score", "learned_uncertainty", "candidate_id"],
            ascending=[False, False, True, True],
        )
        need = 96 - len(selected)
        selected = pd.concat([selected, remaining.head(need)], axis=0)

    selected = assign_batches(selected)

    selected["recommended_gpu"] = np.where(selected["regis"] % 2 == 1, 6, 7)
    selected["recommended_gpu"] = selected["recommended_gpu"].fillna(6).astype(int)

    selected["command_template"] = selected.apply(
        lambda row: default_command_template().format(
            recommended_gpu=int(row["recommended_gpu"]),
            dataset=row["dataset"],
            train_config_name=row["config"],
            split=row["split"],
            backbone_weight=f"/duqifei/duqifei/fewshot/exp/{row['dataset']}/ptv3_bk/model/model_best.pth",
            seed=int(row["seed"]) if pd.notna(row["seed"]) else 0,
            exp_name_5ep=f"{row['dataset']}_{row['split']}_{row['candidate_id']}_active_5ep20ep_pair",
            exp_name_20ep=f"{row['dataset']}_{row['split']}_{row['candidate_id']}_active_5ep20ep_pair",
        ),
        axis=1,
    )
    selected["notes"] = (
        "learned features are route-time only; final HM/IoU is label-only; "
        "20ep label must never enter queue scoring"
    )

    # Build a full augmented table for auditing and future appends.
    augmented = merged.copy()
    augmented["recommended_batch_id"] = 0
    augmented["recommended_gpu"] = np.where(augmented["regis"] % 2 == 1, 6, 7)
    augmented["command_template"] = augmented.apply(
        lambda row: default_command_template().format(
            recommended_gpu=int(row["recommended_gpu"]),
            dataset=row["dataset"],
            train_config_name=row["config"],
            split=row["split"],
            backbone_weight=f"/duqifei/duqifei/fewshot/exp/{row['dataset']}/ptv3_bk/model/model_best.pth",
            seed=int(row["seed"]) if pd.notna(row["seed"]) else 0,
            exp_name_5ep=f"{row['dataset']}_{row['split']}_{row['candidate_id']}_active_5ep20ep_pair",
            exp_name_20ep=f"{row['dataset']}_{row['split']}_{row['candidate_id']}_active_5ep20ep_pair",
        ),
        axis=1,
    )
    augmented["notes"] = selected["notes"].iloc[0] if len(selected) else "learned features are route-time only"

    out_dir.mkdir(parents=True, exist_ok=True)
    queue_path = out_dir / "active_5ep20ep_queue.csv"
    augmented_path = out_dir / "meta_candidates_augmented.csv"
    manifest_path = out_dir / "active_5ep20ep_queue_manifest.json"

    selected = selected.sort_values(["recommended_batch_id", "priority_score", "candidate_id"], ascending=[True, False, True])
    selected = selected[QUEUE_COLUMNS]
    selected.to_csv(queue_path, index=False)
    augmented_out_cols = [c for c in merged.columns if c in merged.columns]
    augmented.to_csv(augmented_path, index=False)

    summary = {
        "total_candidates": int(len(selected)),
        "batch_1": int((selected["recommended_batch_id"] == 1).sum()),
        "batch_2": int((selected["recommended_batch_id"] == 2).sum()),
        "batch_3": int((selected["recommended_batch_id"] == 3).sum()),
        "category_counts": {k: int(v) for k, v in selected["acquisition_category"].value_counts().sort_index().items()},
        "pool_count": int(selected["pool_id"].nunique()),
        "family_count": int(selected["family"].nunique()),
        "gpu_counts": {str(k): int(v) for k, v in selected["recommended_gpu"].value_counts().sort_index().items()},
        "selected_pools": sorted(selected["pool_id"].unique().tolist()),
        "queue_path": str(queue_path),
        "augmented_path": str(augmented_path),
    }
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    selected = build_queue(root=root, out_dir=out_dir)
    print(selected[QUEUE_COLUMNS].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
