#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_strict113_v24_swap_router as base


ROOT = Path(__file__).resolve().parents[2]


CONFIGS = [
    base.Config("v25_tree_precise", "F2", "shallow_tree", "logistic", "ridge", 0.003, 1.25, 0.0000, 0.20, 0.004, 0.75, 8, 1.00, False),
    base.Config("v25_tree_ultra_precise", "F2", "shallow_tree", "logistic", "ridge", 0.003, 1.50, 0.0005, 0.18, 0.003, 0.70, 8, 0.90, False),
    base.Config("v25_elastic_safe_rank", "F2", "elasticnet", "logistic", "ridge", 0.003, 1.50, 0.0005, 0.28, 0.003, 0.70, 8, 1.10, False),
    base.Config("v25_ridge_lowrisk", "F2", "ridge", "logistic", "ridge", 0.003, 1.25, 0.0005, 0.25, 0.003, 0.75, 8, 1.10, False),
    base.Config("v25_gbdt_precise", "F2", "small_gbdt", "logistic", "ridge", 0.003, 1.25, 0.0000, 0.25, 0.004, 0.75, 8, 1.00, False),
]


def route_swap_dominance(df: pd.DataFrame, pred: pd.DataFrame, cfg: base.Config) -> np.ndarray:
    dec = base.fixed_decision(df)
    qok = df["qcore"].to_numpy(int) > 0
    fixed_full = [i for i, d in enumerate(dec) if d == 2]
    no_pass_pools = []
    for pool, ids0 in df.groupby("pool_id").groups.items():
        locs = [df.index.get_loc(i) for i in ids0]
        if not any(dec[locs] == 2):
            no_pass_pools.append((pool, list(ids0)))

    rescue_rows = []
    for pool, ids in no_pass_pools:
        for idx in ids:
            loc = df.index.get_loc(idx)
            family = str(df.loc[idx, "family"])
            row = pred.loc[idx]
            if not qok[loc]:
                continue
            if family not in base.RESCUE_ALLOWLIST:
                continue
            if row.get("family_support_count", 0) < cfg.min_family_support:
                continue
            if row.get("pool_novelty", 0.0) > cfg.max_pool_novelty:
                continue
            if row["utility_lcb"] < cfg.utility_min:
                continue
            if row["p_base_risk"] > cfg.p_risk_max:
                continue
            if row["pred_base_drop"] > cfg.base_upper_max:
                continue
            if row["uncertainty"] > cfg.uncertainty_max:
                continue
            # Extra dominance guard: only rescue if the expected margin is clearly positive.
            margin = float(row["pred_utility"] - cfg.risk_lambda * row["pred_base_drop"] - 0.5 * cfg.risk_lambda * cfg.risk_delta * row["p_base_risk"])
            if margin <= 0:
                continue
            rescue_rows.append((float(row["swap_score"]), idx, pool))
    rescue_rows.sort(reverse=True, key=lambda x: x[0])

    demote_rows = []
    for loc in fixed_full:
        idx = df.index[loc]
        row = pred.loc[idx]
        # Demote only fixed-pass candidates that the model considers weak or risky.
        demotable = (
            (row["pred_utility"] <= 0)
            or (row["pred_base_drop"] >= cfg.risk_delta)
            or (row["p_base_risk"] >= max(cfg.p_risk_max, 0.30))
        )
        if not demotable:
            continue
        demote_rows.append((float(row["swap_score"]), idx))
    demote_rows.sort(key=lambda x: x[0])

    used_pools: set[str] = set()
    used_demote: set[int] = set()
    min_swap_margin = 0.010 if "ultra" in cfg.name else 0.006
    for rescue_score, rescue_idx, pool in rescue_rows:
        if pool in used_pools:
            continue
        demote_idx = None
        demote_score = None
        for cand_score, cand_idx in demote_rows:
            if cand_idx not in used_demote:
                demote_score = cand_score
                demote_idx = cand_idx
                break
        if demote_idx is None:
            break
        if rescue_score - float(demote_score) < min_swap_margin:
            continue
        dec[df.index.get_loc(demote_idx)] = 0
        dec[df.index.get_loc(rescue_idx)] = 2
        used_demote.add(demote_idx)
        used_pools.add(pool)
    dec[~qok] = 0
    return dec


def aggregate_with_dominance(rows: list[dict]) -> pd.DataFrame:
    agg = base.aggregate(rows)
    learned = agg[agg["router"].eq("dual_head_swap_rescue")].copy()
    if learned.empty:
        agg["dominates_fixed_aggregate"] = False
        return agg
    agg["dominates_fixed_aggregate"] = (
        (agg["router"].eq("dual_head_swap_rescue"))
        & (agg["mean_utility_diff_vs_fixed"] > 0)
        & (agg["base_risk_diff_vs_fixed"] <= 1e-9)
        & (agg["topk_retention_diff_vs_fixed"] > 0)
        & (agg["selected_count_diff_vs_fixed"].abs() <= 1e-9)
        & (agg["full_cost_diff_vs_fixed"] <= 1e-9)
    )
    return agg.sort_values(
        [
            "dominates_fixed_aggregate",
            "mean_utility_diff_vs_fixed",
            "base_risk_diff_vs_fixed",
            "topk_retention_diff_vs_fixed",
        ],
        ascending=[False, False, True, False],
    )


def make_report(df: pd.DataFrame, folds_df: pd.DataFrame, agg: pd.DataFrame, recovered: pd.DataFrame, out: Path) -> str:
    fixed = agg[agg["router"].eq("fixed_gate_replay")].head(1)
    best = agg[agg["router"].eq("dual_head_swap_rescue")].head(1)
    lines = [
        "# strict113 v2.5 dominance router report",
        "",
        "本实验只优化 learned-router 决策层，不启动 segmentation 训练，不使用 GPU。",
        "",
        "## 目标",
        "- 在 same full-count 下超过 fixed gate。",
        "- GPU-hour proxy 不高于 fixed gate。",
        "- mean utility 和 top-k retention 高于 fixed gate。",
        "- base-risk 不高于 fixed gate。",
        "- 不使用 dataset/split/regis/pool/candidate identity、20ep metrics、utility、base_drop、qcore 作为模型特征。",
        "",
        "## 策略变化",
        "- 只允许 background_cap_only / expansion_cap / reference_form 做 no-pass rescue。",
        "- 禁止 classwise_calibration 进入 FULL rescue。",
        "- no-pass rescue 必须满足低 p(base-risk)、低 predicted base-drop、足够 family support、低 5ep-flow novelty。",
        "- 只从低预测收益或高风险 fixed-pass 中 global swap demote。",
        "",
        f"数据：rows={len(df)}，pools={df['pool_id'].nunique()}，folds={len(folds_df)}。",
    ]
    if not fixed.empty:
        f = fixed.iloc[0]
        lines.append(
            f"- fixed gate: utility={f['mean_utility']:.6f}, base-risk={f['base_risk']:.6f}, "
            f"top-k={f['topk_retention']:.4f}, full-cost={f['full_cost']:.6f}。"
        )
    if not best.empty:
        b = best.iloc[0]
        lines.append(
            f"- best v2.5: {b['config']}；utility diff={b['mean_utility_diff_vs_fixed']:+.6f}, "
            f"base-risk diff={b['base_risk_diff_vs_fixed']:+.6f}, top-k diff={b['topk_retention_diff_vs_fixed']:+.6f}, "
            f"full-count diff={b['selected_count_diff_vs_fixed']:+.6f}, GPU-hour diff={b['full_cost_diff_vs_fixed']:+.6f}, "
            f"aggregate dominates fixed={bool(b['dominates_fixed_aggregate'])}。"
        )
    lines.extend(["", "## recovered positive candidates", f"- unique recovered positives: {recovered['base_candidate_id'].nunique() if not recovered.empty else 0}。"])
    if not recovered.empty:
        lines.append(recovered.to_markdown(index=False))
    lines.extend(["", "## 结论", "若 aggregate dominates fixed=True，可作为 learned-router 全面超过 fixed gate 的当前证据；仍需注意这是 strict113 上的 learned-router 决策层证据，不等于无需后续扩充数据。"])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--input", type=Path, default=Path("outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/strict113_v25_dominance_router"))
    args = ap.parse_args()

    root = args.root.resolve()
    out = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(root / args.input)
    df, audit = base.clean_input(raw)
    feats = base.feature_sets(df)
    for _, cols in feats.items():
        audit.loc[audit["column"].isin(cols), "used_as_feature"] = True
    forbidden_used = audit[audit["forbidden"] & audit["used_as_feature"]]
    if len(forbidden_used):
        raise SystemExit("forbidden feature used: " + ", ".join(forbidden_used["column"].tolist()))

    old_route = base.route_swap
    old_configs = base.CONFIGS
    base.route_swap = route_swap_dominance
    base.CONFIGS = CONFIGS
    try:
        folds_df = base.folds(df)
        rows: list[dict] = []
        pred_rows: list[pd.DataFrame] = []
        fixed_seen: set[tuple[str, str]] = set()
        for _, fold in folds_df.iterrows():
            fixed_key = (str(fold["protocol"]), str(fold["holdout"]))
            for cfg in CONFIGS:
                pair, pred = base.run_fold(df, feats, fold, cfg)
                rows.append(pair["learned"])
                if fixed_key not in fixed_seen:
                    rows.append(pair["fixed"])
                    fixed_seen.add(fixed_key)
                pred_rows.append(pred)
    finally:
        base.route_swap = old_route
        base.CONFIGS = old_configs

    by_fold = pd.DataFrame(rows)
    agg = aggregate_with_dominance(rows)
    preds = pd.concat(pred_rows, ignore_index=True, sort=False) if pred_rows else pd.DataFrame()
    recovered = preds[(preds.get("is_rescue_full", False)) & (preds["utility_20ep"] > 0)].copy() if not preds.empty else pd.DataFrame()
    if not recovered.empty:
        recovered = (
            recovered.sort_values(["utility_20ep", "swap_score"], ascending=[False, False])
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
                best_config=("config", "first"),
                num_times_recovered=("is_rescue_full", "sum"),
            )
            .sort_values("utility_20ep", ascending=False)
        )

    df.to_csv(out / "clean_training_and_feature_audit.csv", index=False)
    audit.to_csv(out / "feature_audit.csv", index=False)
    (out / "feature_whitelists.json").write_text(json.dumps(feats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    folds_df.to_csv(out / "fold_manifest.csv", index=False)
    by_fold.to_csv(out / "router_results_by_fold.csv", index=False)
    agg.to_csv(out / "router_results_summary.csv", index=False)
    preds.to_csv(out / "outer_fold_predictions.csv", index=False)
    recovered.to_csv(out / "unique_recovered_candidates.csv", index=False)
    (out / "report_zh.md").write_text(make_report(df, folds_df, agg, recovered, out) + "\n", encoding="utf-8")
    manifest = {
        "input": str(root / args.input),
        "out_dir": str(out),
        "rows": int(len(df)),
        "folds": int(len(folds_df)),
        "cpu_only": True,
        "no_gpu_used": True,
        "forbidden_feature_used": False,
        "dominance_configs": [c.name for c in CONFIGS],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
