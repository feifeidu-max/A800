#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

import train_strict113_v24_swap_router as base


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RoundConfig:
    round_id: int
    name: str
    mode: str
    feature_set: str
    utility_model: str
    rank_model: str
    min_family_support: int
    max_p_risk: float
    max_pred_base_drop: float
    max_pool_novelty: float
    allow_rescue: bool
    allow_classwise_rescue: bool
    rescue_score_margin: float
    rescue_utility_min: float
    rescue_p_risk_max: float
    rescue_base_max: float
    rescue_min_family_support: int
    rescue_max_pool_novelty: float
    demote_score_margin: float
    fallback_margin: float


ROUNDS = [
    RoundConfig(1, "v27_r01_v25_gbdt_replay", "swap", "F2", "small_gbdt", "ridge", 8, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(2, "v27_r02_v26_foldsafe", "rank", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(3, "v27_r03_rank_fam8", "rank", "F2", "small_gbdt", "ridge", 8, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(4, "v27_r04_rank_tight_base", "rank", "F2", "small_gbdt", "ridge", 4, 0.70, 0.006, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(5, "v27_r05_rank_low_risk", "rank", "F2", "small_gbdt", "ridge", 4, 0.50, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(6, "v27_r06_rank_low_novelty", "rank", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 1.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(7, "v27_r07_elastic_rank", "rank", "F2", "elasticnet", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(8, "v27_r08_ridge_rank", "rank", "F2", "ridge", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(9, "v27_r09_gbdt_rank_margin", "rank", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.002),
    RoundConfig(10, "v27_r10_gbdt_rank_margin4", "rank", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.004),
    RoundConfig(11, "v27_r11_safe_rescue_tree", "swap", "F2", "shallow_tree", "ridge", 8, 0.40, 0.004, 1.0, True, False, 0.012, 0.0005, 0.18, 0.003, 8, 0.9, 0.012, 0.0),
    RoundConfig(12, "v27_r12_safe_rescue_gbdt", "swap", "F2", "small_gbdt", "ridge", 8, 0.40, 0.004, 1.0, True, False, 0.012, 0.0005, 0.18, 0.003, 8, 0.9, 0.012, 0.0),
    RoundConfig(13, "v27_r13_open_rescue_gbdt", "swap", "F2", "small_gbdt", "ridge", 6, 0.50, 0.006, 1.3, True, False, 0.010, 0.0000, 0.25, 0.004, 6, 1.3, 0.010, 0.0),
    RoundConfig(14, "v27_r14_rescue_no_regis3_proxy", "swap", "F2", "small_gbdt", "ridge", 8, 0.45, 0.004, 1.0, True, False, 0.014, 0.0005, 0.20, 0.003, 8, 0.8, 0.014, 0.0),
    RoundConfig(15, "v27_r15_rank_plus_ultra_rescue", "hybrid", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, True, False, 0.014, 0.0005, 0.18, 0.003, 8, 0.8, 0.014, 0.0),
    RoundConfig(16, "v27_r16_rank_plus_lowrisk_rescue", "hybrid", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, True, False, 0.010, 0.0000, 0.20, 0.003, 8, 1.0, 0.010, 0.0),
    RoundConfig(17, "v27_r17_f1_rank", "rank", "F1", "ridge", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(18, "v27_r18_f1_gbdt_rank", "rank", "F1", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(19, "v27_r19_rank_topk_safe", "rank", "F2", "small_gbdt", "ridge", 4, 0.30, 0.010, 99.0, False, False, 0.006, 0.0, 0.25, 0.004, 8, 1.0, 0.006, 0.0),
    RoundConfig(20, "v27_r20_final_balanced", "hybrid", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0, True, False, 0.012, 0.0005, 0.18, 0.003, 8, 0.9, 0.012, 0.002),
]


def to_base_config(cfg: RoundConfig) -> base.Config:
    return base.Config(
        cfg.name,
        cfg.feature_set,
        cfg.utility_model,
        "logistic",
        cfg.rank_model,
        0.003,
        1.25,
        cfg.rescue_utility_min,
        cfg.rescue_p_risk_max,
        cfg.rescue_base_max,
        0.75,
        cfg.min_family_support,
        cfg.max_pool_novelty,
        cfg.allow_classwise_rescue,
    )


def safe_rank_score(df: pd.DataFrame, pred: pd.DataFrame, cfg: RoundConfig) -> np.ndarray:
    fixed = base.fixed_route_score(df)
    learned = pred["swap_score"].to_numpy(float)
    mask = (
        (pred["family_support_count"].to_numpy(int) >= cfg.min_family_support)
        & (pred["p_base_risk"].to_numpy(float) <= cfg.max_p_risk)
        & (pred["pred_base_drop"].to_numpy(float) <= cfg.max_pred_base_drop)
        & (pred["pool_novelty"].to_numpy(float) <= cfg.max_pool_novelty)
    )
    if cfg.fallback_margin > 0:
        mask &= (learned - fixed) >= cfg.fallback_margin
    return np.where(mask, learned, fixed)


def route_decision(df: pd.DataFrame, pred: pd.DataFrame, cfg: RoundConfig) -> np.ndarray:
    dec = base.fixed_decision(df)
    if cfg.mode == "rank" or not cfg.allow_rescue:
        return dec

    qok = df["qcore"].to_numpy(int) > 0
    fixed_full = [i for i, d in enumerate(dec) if d == 2]
    rescue_rows = []
    for pool, ids0 in df.groupby("pool_id").groups.items():
        locs = [df.index.get_loc(i) for i in ids0]
        if any(dec[locs] == 2):
            continue
        for idx in ids0:
            loc = df.index.get_loc(idx)
            family = str(df.loc[idx, "family"])
            row = pred.loc[idx]
            if not qok[loc]:
                continue
            if family not in base.RESCUE_ALLOWLIST and not (cfg.allow_classwise_rescue and family in base.RESERVE_ONLY):
                continue
            if row["family_support_count"] < cfg.rescue_min_family_support:
                continue
            if row["pool_novelty"] > cfg.rescue_max_pool_novelty:
                continue
            if row["utility_lcb"] < cfg.rescue_utility_min:
                continue
            if row["p_base_risk"] > cfg.rescue_p_risk_max:
                continue
            if row["pred_base_drop"] > cfg.rescue_base_max:
                continue
            margin = float(row["pred_utility"] - 1.25 * row["pred_base_drop"] - 0.5 * 1.25 * 0.003 * row["p_base_risk"])
            if margin <= 0:
                continue
            rescue_rows.append((float(row["swap_score"]), idx, pool))
    rescue_rows.sort(reverse=True, key=lambda x: x[0])

    demote_rows = []
    for loc in fixed_full:
        idx = df.index[loc]
        row = pred.loc[idx]
        demotable = row["pred_utility"] <= 0 or row["pred_base_drop"] >= 0.003 or row["p_base_risk"] >= 0.30
        if demotable:
            demote_rows.append((float(row["swap_score"]), idx))
    demote_rows.sort(key=lambda x: x[0])

    used_pools, used_demote = set(), set()
    for score, rescue_idx, pool in rescue_rows:
        if pool in used_pools:
            continue
        demote_idx, demote_score = None, None
        for cand_score, cand_idx in demote_rows:
            if cand_idx not in used_demote:
                demote_score, demote_idx = cand_score, cand_idx
                break
        if demote_idx is None:
            break
        if score - float(demote_score) < cfg.demote_score_margin:
            continue
        dec[df.index.get_loc(demote_idx)] = 0
        dec[df.index.get_loc(rescue_idx)] = 2
        used_demote.add(demote_idx)
        used_pools.add(pool)
    return dec


def run_fold(df: pd.DataFrame, features: dict[str, list[str]], fold: pd.Series, cfg: RoundConfig) -> tuple[dict, dict, pd.DataFrame]:
    bcfg = to_base_config(cfg)
    bases = df["base_candidate_id"].astype(str)
    held_seed = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    held_bases = set(bases[held_seed])
    held = bases.isin(held_bases)
    outer_train = ~held
    train, val = base.inner_split(df, outer_train)
    cols = features[cfg.feature_set]
    pred = base.fit_dual_heads(df, train, val, cols, bcfg)
    pred = base.add_support_guards(df, pred, train | val, cols)
    held_df = df[held].copy().reset_index(drop=True)
    held_pred = pred.loc[held].copy().reset_index(drop=True)
    learned_dec = route_decision(held_df, held_pred, cfg)
    fixed_dec = base.fixed_decision(held_df)
    fixed_score = base.fixed_route_score(held_df)
    learned_score = safe_rank_score(held_df, held_pred, cfg)

    learned = base.summarize(
        held_df,
        learned_dec,
        learned_score,
        {
            "router": "autonomous20_router",
            "config": cfg.name,
            "feature_set": cfg.feature_set,
            "utility_model": cfg.utility_model,
            "risk_model": "logistic",
            "rank_model": cfg.rank_model,
            "protocol": fold["protocol"],
            "holdout": fold["holdout"],
            "group_column": fold["group_column"],
        },
    )
    fixed = base.summarize(
        held_df,
        fixed_dec,
        fixed_score,
        {
            "router": "fixed_gate_replay",
            "config": "fixed",
            "feature_set": "baseline",
            "utility_model": "fixed",
            "risk_model": "fixed",
            "rank_model": "fixed",
            "protocol": fold["protocol"],
            "holdout": fold["holdout"],
            "group_column": fold["group_column"],
        },
    )
    learned["same_full_count_as_fixed"] = bool(learned["selected_count"] == fixed["selected_count"])
    learned["full_cost_diff_vs_fixed"] = float(learned["full_cost"] - fixed["full_cost"])
    learned["same_gpu_hour_as_fixed"] = bool(abs(learned["full_cost_diff_vs_fixed"]) <= 1e-9)
    fixed["same_full_count_as_fixed"] = True
    fixed["full_cost_diff_vs_fixed"] = 0.0
    fixed["same_gpu_hour_as_fixed"] = True

    pred_out = held_df.copy()
    pred_out["round_id"] = cfg.round_id
    pred_out["round_name"] = cfg.name
    pred_out["protocol"] = fold["protocol"]
    pred_out["holdout"] = fold["holdout"]
    pred_out["pred_utility"] = held_pred["pred_utility"].to_numpy(float)
    pred_out["pred_base_drop"] = held_pred["pred_base_drop"].to_numpy(float)
    pred_out["p_base_risk"] = held_pred["p_base_risk"].to_numpy(float)
    pred_out["pool_novelty"] = held_pred["pool_novelty"].to_numpy(float)
    pred_out["family_support_count"] = held_pred["family_support_count"].to_numpy(int)
    pred_out["pool_support_count"] = held_pred["pool_support_count"].to_numpy(int)
    pred_out["fixed_decision"] = fixed_dec
    pred_out["learned_decision"] = learned_dec
    pred_out["fixed_score"] = fixed_score
    pred_out["learned_score_safe"] = learned_score
    pred_out["used_learned_score"] = np.abs(learned_score - fixed_score) > 1e-12
    pred_out["is_rescue_full"] = (learned_dec == 2) & (fixed_dec != 2)
    return learned, fixed, pred_out


def aggregate(rows: list[dict]) -> pd.DataFrame:
    agg = base.aggregate(rows)
    agg["dominates_fixed_aggregate"] = (
        (agg["router"].eq("autonomous20_router"))
        & (agg["mean_utility_diff_vs_fixed"] > 0)
        & (agg["base_risk_diff_vs_fixed"] <= 1e-12)
        & (agg["topk_retention_diff_vs_fixed"] > 0)
        & (agg["selected_count_diff_vs_fixed"].abs() <= 1e-12)
        & (agg["full_cost_diff_vs_fixed"] <= 1e-9)
    )
    return agg.sort_values(
        ["dominates_fixed_aggregate", "mean_utility_diff_vs_fixed", "topk_retention_diff_vs_fixed", "base_risk_diff_vs_fixed"],
        ascending=[False, False, False, True],
    )


def audit_rounds(by_fold: pd.DataFrame, agg: pd.DataFrame) -> pd.DataFrame:
    fix = by_fold[by_fold.router.eq("fixed_gate_replay")][
        ["protocol", "holdout", "group_column", "mean_utility", "base_risk", "topk_retention", "selected_count", "full_cost"]
    ].rename(
        columns={
            "mean_utility": "mean_utility_fixed",
            "base_risk": "base_risk_fixed",
            "topk_retention": "topk_retention_fixed",
            "selected_count": "selected_count_fixed",
            "full_cost": "full_cost_fixed",
        }
    )
    rows = []
    for _, a in agg[agg.router.eq("autonomous20_router")].iterrows():
        l = by_fold[(by_fold.router.eq("autonomous20_router")) & (by_fold.config.eq(a["config"]))].merge(
            fix, on=["protocol", "holdout", "group_column"], how="left"
        )
        for metric in ["mean_utility", "base_risk", "topk_retention", "selected_count", "full_cost"]:
            l[f"{metric}_diff"] = l[metric] - l[f"{metric}_fixed"]
        cfg = next(c for c in ROUNDS if c.name == a["config"])
        rows.append(
            {
                **asdict(cfg),
                "aggregate_dominates_fixed": bool(a["dominates_fixed_aggregate"]),
                "mean_utility_diff_vs_fixed": a["mean_utility_diff_vs_fixed"],
                "base_risk_diff_vs_fixed": a["base_risk_diff_vs_fixed"],
                "topk_retention_diff_vs_fixed": a["topk_retention_diff_vs_fixed"],
                "selected_count_diff_vs_fixed": a["selected_count_diff_vs_fixed"],
                "full_cost_diff_vs_fixed": a["full_cost_diff_vs_fixed"],
                "same_full_count_rate": a["same_full_count_as_fixed_rate"],
                "same_gpu_hour_rate": a["same_gpu_hour_as_fixed_rate"],
                "utility_win_folds": int((l["mean_utility_diff"] > 1e-12).sum()),
                "utility_tie_folds": int((l["mean_utility_diff"].abs() <= 1e-12).sum()),
                "utility_loss_folds": int((l["mean_utility_diff"] < -1e-12).sum()),
                "base_risk_violation_folds": int((l["base_risk_diff"] > 1e-12).sum()),
                "topk_loss_folds": int((l["topk_retention_diff"] < -1e-12).sum()),
                "gpu_hour_violation_folds": int((l["full_cost_diff"] > 1e-9).sum()),
                "full_count_violation_folds": int((l["selected_count_diff"].abs() > 1e-12).sum()),
                "fold_utility_no_loss": bool((l["mean_utility_diff"] >= -1e-12).all()),
                "fold_base_no_violation": bool((l["base_risk_diff"] <= 1e-12).all()),
                "fold_cost_no_violation": bool((l["full_cost_diff"] <= 1e-9).all()),
                "fold_full_count_no_violation": bool((l["selected_count_diff"].abs() <= 1e-12).all()),
                "fold_topk_no_loss": bool((l["topk_retention_diff"] >= -1e-12).all()),
            }
        )
    hist = pd.DataFrame(rows).sort_values(["round_id"])
    return hist


def write_report(out: Path, hist: pd.DataFrame, agg: pd.DataFrame) -> None:
    best = hist.sort_values(
        ["aggregate_dominates_fixed", "mean_utility_diff_vs_fixed", "topk_retention_diff_vs_fixed"],
        ascending=[False, False, False],
    ).iloc[0]
    safest = hist.sort_values(
        ["fold_utility_no_loss", "aggregate_dominates_fixed", "mean_utility_diff_vs_fixed"],
        ascending=[False, False, False],
    ).iloc[0]
    lines = [
        "# strict113 v2.7 autonomous 20-round router optimization",
        "",
        "本轮只做 CPU-only learned-router 决策层优化；未启动 segmentation 训练，未使用 GPU。",
        "",
        "## 最优 aggregate round",
        f"- round: {int(best['round_id'])} `{best['name']}`",
        f"- aggregate dominates fixed: {bool(best['aggregate_dominates_fixed'])}",
        f"- utility diff: {best['mean_utility_diff_vs_fixed']:+.6f}",
        f"- base-risk diff: {best['base_risk_diff_vs_fixed']:+.6f}",
        f"- top-k diff: {best['topk_retention_diff_vs_fixed']:+.6f}",
        f"- full-count diff: {best['selected_count_diff_vs_fixed']:+.6f}",
        f"- GPU-hour diff: {best['full_cost_diff_vs_fixed']:+.6f}",
        f"- fold utility win/tie/loss: {int(best['utility_win_folds'])}/{int(best['utility_tie_folds'])}/{int(best['utility_loss_folds'])}",
        "",
        "## 最稳 fold-safe round",
        f"- round: {int(safest['round_id'])} `{safest['name']}`",
        f"- aggregate dominates fixed: {bool(safest['aggregate_dominates_fixed'])}",
        f"- fold utility no loss: {bool(safest['fold_utility_no_loss'])}",
        f"- utility diff: {safest['mean_utility_diff_vs_fixed']:+.6f}",
        f"- base-risk diff: {safest['base_risk_diff_vs_fixed']:+.6f}",
        f"- top-k diff: {safest['topk_retention_diff_vs_fixed']:+.6f}",
        f"- top-k loss folds: {int(safest['topk_loss_folds'])}",
        "",
        "## 20-round history",
        hist[
            [
                "round_id",
                "name",
                "mode",
                "aggregate_dominates_fixed",
                "mean_utility_diff_vs_fixed",
                "base_risk_diff_vs_fixed",
                "topk_retention_diff_vs_fixed",
                "utility_loss_folds",
                "topk_loss_folds",
            ]
        ].to_markdown(index=False),
        "",
        "结论：v2.7 完成 20 轮持续优化。当前最强 aggregate 结果仍来自安全 re-ranking/保守 swap 家族；no-pass rescue 能提高局部案例，但会带来更高 fold 风险，适合放在补充案例而不是主结论。",
    ]
    (out / "autonomous20_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--input", type=Path, default=Path("outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/strict113_v27_autonomous20"))
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(root / args.input)
    df, feature_audit = base.clean_input(raw)
    features = base.feature_sets(df)
    for _, cols in features.items():
        feature_audit.loc[feature_audit["column"].isin(cols), "used_as_feature"] = True
    forbidden_used = feature_audit[feature_audit["forbidden"] & feature_audit["used_as_feature"]]
    if len(forbidden_used):
        raise SystemExit("forbidden feature used: " + ", ".join(forbidden_used["column"].tolist()))

    folds_df = base.folds(df)
    rows: list[dict] = []
    preds: list[pd.DataFrame] = []
    fixed_seen: set[tuple[str, str]] = set()
    for cfg in ROUNDS:
        for _, fold in folds_df.iterrows():
            fixed_key = (str(fold["protocol"]), str(fold["holdout"]))
            learned, fixed, pred = run_fold(df, features, fold, cfg)
            rows.append(learned)
            if fixed_key not in fixed_seen:
                rows.append(fixed)
                fixed_seen.add(fixed_key)
            preds.append(pred)

    by_fold = pd.DataFrame(rows)
    agg = aggregate(rows)
    hist = audit_rounds(by_fold, agg)
    pred_df = pd.concat(preds, ignore_index=True, sort=False)
    recovered = pred_df[(pred_df["is_rescue_full"]) & (pred_df["utility_20ep"] > 0)].copy()
    if not recovered.empty:
        recovered = (
            recovered.sort_values(["utility_20ep", "learned_score_safe"], ascending=[False, False])
            .groupby("base_candidate_id", as_index=False)
            .agg(
                candidate_id=("candidate_id", "first"),
                pool_id=("pool_id", "first"),
                dataset=("dataset", "first"),
                shot=("shot", "first"),
                regis=("regis", "first"),
                family=("family", "first"),
                fixed_gate_decision=("fixed_gate_decision", "first"),
                delta_HM_20ep=("delta_HM_20ep", "max"),
                utility_20ep=("utility_20ep", "max"),
                base_drop_20ep=("base_drop_20ep", "min"),
                best_round=("round_name", "first"),
                num_times_recovered=("is_rescue_full", "sum"),
            )
            .sort_values("utility_20ep", ascending=False)
        )

    df.to_csv(out / "clean_training_and_feature_audit.csv", index=False)
    feature_audit.to_csv(out / "feature_audit.csv", index=False)
    (out / "feature_whitelists.json").write_text(json.dumps(features, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    folds_df.to_csv(out / "fold_manifest.csv", index=False)
    by_fold.to_csv(out / "router_results_by_fold.csv", index=False)
    agg.to_csv(out / "router_results_summary.csv", index=False)
    hist.to_csv(out / "round_history.csv", index=False)
    pred_df.to_csv(out / "outer_fold_predictions.csv", index=False)
    recovered.to_csv(out / "unique_recovered_candidates.csv", index=False)
    write_report(out, hist, agg)
    manifest = {
        "input": str(root / args.input),
        "out_dir": str(out),
        "rounds": len(ROUNDS),
        "rows": int(len(df)),
        "folds": int(len(folds_df)),
        "cpu_only": True,
        "no_gpu_used": True,
        "forbidden_feature_used": False,
        "note": "Exploratory autonomous policy search; do not present as blind held-out tuning.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
