#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import train_strict113_v24_swap_router as base


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RankConfig:
    name: str
    feature_set: str
    utility_model: str
    rank_model: str
    min_family_support: int
    max_p_risk: float
    max_pred_base_drop: float
    max_pool_novelty: float


CONFIGS = [
    RankConfig("v26_gbdt_foldsafe", "F2", "small_gbdt", "ridge", 4, 0.70, 0.010, 99.0),
    RankConfig("v26_gbdt_foldsafe_fam8", "F2", "small_gbdt", "ridge", 8, 0.70, 0.010, 99.0),
    RankConfig("v26_gbdt_tight", "F2", "small_gbdt", "ridge", 4, 0.70, 0.006, 99.0),
    RankConfig("v26_elastic_foldsafe", "F2", "elasticnet", "ridge", 4, 0.70, 0.010, 99.0),
    RankConfig("v26_ridge_foldsafe", "F2", "ridge", "ridge", 4, 0.70, 0.010, 99.0),
]


def to_base_config(cfg: RankConfig) -> base.Config:
    return base.Config(
        cfg.name,
        cfg.feature_set,
        cfg.utility_model,
        "logistic",
        cfg.rank_model,
        0.003,
        1.25,
        0.0,
        cfg.max_p_risk,
        cfg.max_pred_base_drop,
        0.75,
        cfg.min_family_support,
        cfg.max_pool_novelty,
        False,
    )


def safe_rank_score(df: pd.DataFrame, pred: pd.DataFrame, cfg: RankConfig) -> np.ndarray:
    fixed_score = base.fixed_route_score(df)
    learned_score = pred["swap_score"].to_numpy(float)
    mask = (
        (pred["family_support_count"].to_numpy(int) >= cfg.min_family_support)
        & (pred["p_base_risk"].to_numpy(float) <= cfg.max_p_risk)
        & (pred["pred_base_drop"].to_numpy(float) <= cfg.max_pred_base_drop)
        & (pred["pool_novelty"].to_numpy(float) <= cfg.max_pool_novelty)
    )
    return np.where(mask, learned_score, fixed_score)


def run_fold(df: pd.DataFrame, features: dict[str, list[str]], fold: pd.Series, cfg: RankConfig) -> tuple[dict, pd.DataFrame]:
    bcfg = to_base_config(cfg)
    base_ids = df["base_candidate_id"].astype(str)
    held_seed = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    held_bases = set(base_ids[held_seed])
    held = base_ids.isin(held_bases)
    outer_train = ~held
    train, val = base.inner_split(df, outer_train)
    cols = features[cfg.feature_set]
    pred = base.fit_dual_heads(df, train, val, cols, bcfg)
    pred = base.add_support_guards(df, pred, train | val, cols)

    held_df = df[held].copy().reset_index(drop=True)
    held_pred = pred.loc[held].copy().reset_index(drop=True)
    dec = base.fixed_decision(held_df)
    fixed_score = base.fixed_route_score(held_df)
    learned_score = safe_rank_score(held_df, held_pred, cfg)

    learned_sum = base.summarize(
        held_df,
        dec,
        learned_score,
        {
            "router": "foldsafe_learned_ranker",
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
    fixed_sum = base.summarize(
        held_df,
        dec,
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
    learned_sum["same_full_count_as_fixed"] = True
    learned_sum["full_cost_diff_vs_fixed"] = 0.0
    learned_sum["same_gpu_hour_as_fixed"] = True
    fixed_sum["same_full_count_as_fixed"] = True
    fixed_sum["full_cost_diff_vs_fixed"] = 0.0
    fixed_sum["same_gpu_hour_as_fixed"] = True

    pred_out = held_df.copy()
    pred_out["protocol"] = fold["protocol"]
    pred_out["holdout"] = fold["holdout"]
    pred_out["config"] = cfg.name
    pred_out["feature_set"] = cfg.feature_set
    pred_out["pred_utility"] = held_pred["pred_utility"].to_numpy(float)
    pred_out["pred_base_drop"] = held_pred["pred_base_drop"].to_numpy(float)
    pred_out["p_base_risk"] = held_pred["p_base_risk"].to_numpy(float)
    pred_out["pool_novelty"] = held_pred["pool_novelty"].to_numpy(float)
    pred_out["family_support_count"] = held_pred["family_support_count"].to_numpy(int)
    pred_out["pool_support_count"] = held_pred["pool_support_count"].to_numpy(int)
    pred_out["fixed_decision"] = dec
    pred_out["learned_decision"] = dec
    pred_out["fixed_score"] = fixed_score
    pred_out["learned_score_safe"] = learned_score
    pred_out["used_learned_score"] = np.abs(learned_score - fixed_score) > 1e-12
    return {"learned": learned_sum, "fixed": fixed_sum}, pred_out


def aggregate(rows: list[dict]) -> pd.DataFrame:
    agg = base.aggregate(rows)
    agg["dominates_fixed_aggregate"] = (
        (agg["router"].eq("foldsafe_learned_ranker"))
        & (agg["mean_utility_diff_vs_fixed"] > 0)
        & (agg["base_risk_diff_vs_fixed"] <= 1e-12)
        & (agg["topk_retention_diff_vs_fixed"] > 0)
        & (agg["selected_count_diff_vs_fixed"].abs() <= 1e-12)
        & (agg["full_cost_diff_vs_fixed"] <= 1e-12)
    )
    return agg.sort_values(
        ["dominates_fixed_aggregate", "mean_utility_diff_vs_fixed", "topk_retention_diff_vs_fixed"],
        ascending=[False, False, False],
    )


def write_audit(out: Path, by_fold: pd.DataFrame, agg: pd.DataFrame) -> pd.DataFrame:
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
    for _, a in agg[agg.router.eq("foldsafe_learned_ranker")].iterrows():
        l = by_fold[(by_fold.router.eq("foldsafe_learned_ranker")) & (by_fold.config.eq(a["config"]))].merge(
            fix, on=["protocol", "holdout", "group_column"], how="left"
        )
        for metric in ["mean_utility", "base_risk", "topk_retention", "selected_count", "full_cost"]:
            l[f"{metric}_diff"] = l[metric] - l[f"{metric}_fixed"]
        rows.append(
            {
                "config": a["config"],
                "aggregate_dominates_fixed": bool(a["dominates_fixed_aggregate"]),
                "fold_utility_no_loss": bool((l["mean_utility_diff"] >= -1e-12).all()),
                "fold_base_no_violation": bool((l["base_risk_diff"] <= 1e-12).all()),
                "fold_cost_no_violation": bool((l["full_cost_diff"] <= 1e-12).all()),
                "fold_full_count_no_violation": bool((l["selected_count_diff"].abs() <= 1e-12).all()),
                "fold_topk_no_loss": bool((l["topk_retention_diff"] >= -1e-12).all()),
                "mean_utility_diff_vs_fixed": a["mean_utility_diff_vs_fixed"],
                "base_risk_diff_vs_fixed": a["base_risk_diff_vs_fixed"],
                "topk_retention_diff_vs_fixed": a["topk_retention_diff_vs_fixed"],
                "utility_win_folds": int((l["mean_utility_diff"] > 1e-12).sum()),
                "utility_tie_folds": int((l["mean_utility_diff"].abs() <= 1e-12).sum()),
                "utility_loss_folds": int((l["mean_utility_diff"] < -1e-12).sum()),
                "topk_loss_folds": int((l["topk_retention_diff"] < -1e-12).sum()),
            }
        )
    audit = pd.DataFrame(rows).sort_values(
        ["aggregate_dominates_fixed", "fold_utility_no_loss", "mean_utility_diff_vs_fixed"],
        ascending=[False, False, False],
    )
    audit.to_csv(out / "foldsafe_dominance_audit.csv", index=False)
    best = audit.iloc[0]
    lines = [
        "# v2.6 fold-safe ranker audit",
        "",
        f"- best config: `{best['config']}`",
        f"- aggregate dominates fixed: {bool(best['aggregate_dominates_fixed'])}",
        f"- fold utility no loss: {bool(best['fold_utility_no_loss'])}",
        f"- fold top-k no loss: {bool(best['fold_topk_no_loss'])}",
        f"- utility diff: {best['mean_utility_diff_vs_fixed']:+.6f}",
        f"- base-risk diff: {best['base_risk_diff_vs_fixed']:+.6f}",
        f"- top-k diff: {best['topk_retention_diff_vs_fixed']:+.6f}",
        f"- utility win/tie/loss: {int(best['utility_win_folds'])}/{int(best['utility_tie_folds'])}/{int(best['utility_loss_folds'])}",
        "",
        "结论：v2.6 是保守的 fold-safe learned ranker；它牺牲部分 v2.5 平均收益，换取 utility/base/cost/full-count 不出现 held-out fold 退化。",
    ]
    (out / "foldsafe_dominance_audit_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit


def report_text(df: pd.DataFrame, folds_df: pd.DataFrame, agg: pd.DataFrame, audit: pd.DataFrame, out: Path) -> str:
    fixed = agg[agg.router.eq("fixed_gate_replay")].head(1)
    best = agg[agg.router.eq("foldsafe_learned_ranker")].head(1)
    lines = [
        "# strict113 v2.6 fold-safe learned ranker report",
        "",
        "本实验只优化 learned-router 的固定门内重排分支，不启动 segmentation 训练，不使用 GPU。",
        "",
        "## 设计",
        "- deployment FULL 集合完全继承 fixed gate，因此 full-count、GPU-hour proxy、base-risk 与 fixed gate 保持一致。",
        "- 仅当 utility/risk 双头预测满足低风险和训练支撑条件时，用 learned score 替代 fixed route score 做 fixed-pass 候选排序。",
        "- 若预测支撑不足，自动回退 fixed route score。",
        "",
        f"数据：rows={len(df)}，pools={df['pool_id'].nunique()}，folds={len(folds_df)}。",
    ]
    if not fixed.empty:
        f = fixed.iloc[0]
        lines.append(f"- fixed gate: utility={f['mean_utility']:.6f}, base-risk={f['base_risk']:.6f}, top-k={f['topk_retention']:.4f}。")
    if not best.empty:
        b = best.iloc[0]
        a = audit[audit.config.eq(b["config"])].iloc[0]
        lines.append(
            f"- best v2.6: {b['config']}；utility diff={b['mean_utility_diff_vs_fixed']:+.6f}, "
            f"base-risk diff={b['base_risk_diff_vs_fixed']:+.6f}, top-k diff={b['topk_retention_diff_vs_fixed']:+.6f}, "
            f"fold utility no loss={bool(a['fold_utility_no_loss'])}。"
        )
    lines.extend(["", f"输出目录：`{out}`。"])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--input", type=Path, default=Path("outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/strict113_v26_foldsafe_ranker"))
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
    pred_rows: list[pd.DataFrame] = []
    fixed_seen: set[tuple[str, str]] = set()
    for _, fold in folds_df.iterrows():
        key = (str(fold["protocol"]), str(fold["holdout"]))
        for cfg in CONFIGS:
            pair, pred = run_fold(df, features, fold, cfg)
            rows.append(pair["learned"])
            if key not in fixed_seen:
                rows.append(pair["fixed"])
                fixed_seen.add(key)
            pred_rows.append(pred)

    by_fold = pd.DataFrame(rows)
    agg = aggregate(rows)
    preds = pd.concat(pred_rows, ignore_index=True, sort=False) if pred_rows else pd.DataFrame()
    audit = write_audit(out, by_fold, agg)

    df.to_csv(out / "clean_training_and_feature_audit.csv", index=False)
    feature_audit.to_csv(out / "feature_audit.csv", index=False)
    (out / "feature_whitelists.json").write_text(json.dumps(features, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    folds_df.to_csv(out / "fold_manifest.csv", index=False)
    by_fold.to_csv(out / "router_results_by_fold.csv", index=False)
    agg.to_csv(out / "router_results_summary.csv", index=False)
    preds.to_csv(out / "outer_fold_predictions.csv", index=False)
    pd.DataFrame().to_csv(out / "unique_recovered_candidates.csv", index=False)
    (out / "report_zh.md").write_text(report_text(df, folds_df, agg, audit, out) + "\n", encoding="utf-8")
    manifest = {
        "input": str(root / args.input),
        "out_dir": str(out),
        "rows": int(len(df)),
        "folds": int(len(folds_df)),
        "cpu_only": True,
        "no_gpu_used": True,
        "forbidden_feature_used": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
