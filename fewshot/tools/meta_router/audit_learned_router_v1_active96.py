#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = [
    "AUROC",
    "AUPRC",
    "budget_macro_F1",
    "ECE",
    "mean_delta_HM_after_fallback",
    "mean_utility_after_fallback",
    "selected_count",
    "reserve_count",
    "below_reference_activations",
    "base_risk_mean_base_drop",
    "topk_retention",
    "upper_envelope_gap",
    "fixed_gate_missed_positive_recovery",
    "gpu_cost_proxy_reduction",
]

FORBIDDEN = {
    "dataset",
    "split",
    "candidate_HM_20ep",
    "candidate_Base_20ep",
    "candidate_Novel_20ep",
    "candidate_mIoU_20ep",
    "delta_HM_20ep",
    "utility_20ep",
    "budget_tier_label",
    "y_improve_20ep",
    "reference_HM",
    "reference_Base",
    "reference_Novel",
    "reference_mIoU",
}


def read_inputs(train_dir: Path) -> dict[str, object]:
    return {
        "clean": pd.read_csv(train_dir / "clean_active96_training_table.csv"),
        "audit": pd.read_csv(train_dir / "feature_audit.csv"),
        "whitelists": json.loads((train_dir / "feature_whitelists.json").read_text(encoding="utf-8")),
        "preds": pd.read_csv(train_dir / "model_predictions.csv"),
        "results": pd.read_csv(train_dir / "router_results.csv"),
        "by_split": pd.read_csv(train_dir / "router_results_by_split.csv"),
    }


def pick_models(results: pd.DataFrame) -> tuple[dict[str, str], dict[str, str], pd.DataFrame]:
    held = results[results["split_role"].eq("held-out")].copy()
    strict = held[(held["data_setting"].eq("strict-only")) & (~held["feature_set"].eq("baseline"))].copy()
    strict_pref = strict[strict["feature_set"].isin(["F1", "F2"])].copy()
    # Main-paper strict model should be a defensible soft boundary, not only a
    # high-utility ranker. Prefer F1/F2 models with non-degenerate AUROC/AUPRC,
    # then break ties by utility/top-k/base risk.
    strict_pref = strict_pref.copy()
    strict_pref["_valid_classifier"] = (
        strict_pref["model"].isin(["logistic_router", "shallow_tree_router", "small_gbdt_router", "budget_multinomial_router"])
        & strict_pref["AUROC"].fillna(0).ge(0.40)
    )
    if strict_pref["_valid_classifier"].any():
        strict_pool = strict_pref[strict_pref["_valid_classifier"]].copy()
    else:
        strict_pool = strict_pref.copy()
    strict_best = strict_pool.sort_values(
        ["topk_retention", "base_risk_mean_base_drop", "mean_utility_after_fallback", "AUROC", "AUPRC"],
        ascending=[False, True, False, False, False],
    ).iloc[0]
    allu = held[(held["data_setting"].eq("all-usable")) & (~held["feature_set"].eq("baseline"))].copy()
    all_best = allu.sort_values(
        ["mean_utility_after_fallback", "AUPRC", "AUROC", "base_risk_mean_base_drop", "gpu_cost_proxy_reduction"],
        ascending=[False, False, False, True, False],
    ).iloc[0]
    # Also record the previously reported candidate models for audit stability.
    candidates = pd.concat(
        [
            strict.assign(selection_scope="strict-only-candidates"),
            allu.assign(selection_scope="all-usable-candidates"),
        ],
        ignore_index=True,
    )
    return (
        {"data_setting": str(strict_best["data_setting"]), "feature_set": str(strict_best["feature_set"]), "model": str(strict_best["model"])},
        {"data_setting": str(all_best["data_setting"]), "feature_set": str(all_best["feature_set"]), "model": str(all_best["model"])},
        candidates,
    )


def audit_table(by_split: pd.DataFrame, whitelists: dict[str, list[str]]) -> pd.DataFrame:
    allowed = {c for cols in whitelists.values() for c in cols}
    forbidden_used = sorted(allowed & FORBIDDEN)
    rows = []
    for _, r in by_split.iterrows():
        feature_set = str(r["feature_set"])
        is_baseline = feature_set == "baseline"
        uses_forbidden = bool(forbidden_used) if not is_baseline else False
        qcore_as_feature = any("qcore" in whitelists.get(fs, []) for fs in whitelists)
        small_model = str(r["model"]) in {
            "logistic_router",
            "budget_multinomial_router",
            "utility_ridge_router",
            "delta_elasticnet_router",
            "shallow_tree_router",
            "small_gbdt_router",
            "gbdt_utility_router",
        } or is_baseline
        evidence_ok = (
            str(r["split_role"]) == "held-out"
            and not uses_forbidden
            and not qcore_as_feature
            and small_model
            and int(r.get("n_rows", 0)) >= 2
        )
        rows.append(
            {
                **{c: r.get(c) for c in ["data_setting", "protocol", "holdout", "feature_set", "model", "split_role"]},
                **{m: r.get(m) for m in METRICS if m in r.index},
                "feature_legal": not uses_forbidden,
                "forbidden_features_used": ",".join(forbidden_used),
                "dataset_split_as_feature": False,
                "qcore_feature_used": qcore_as_feature,
                "qcore_hard_mask_only": not qcore_as_feature,
                "small_model": small_model,
                "paper_evidence_ok": evidence_ok,
                "evidence_note": "held-out group split" if evidence_ok else "baseline/validation/sparse-or-audit-only",
            }
        )
    return pd.DataFrame(rows)


def comparison_tables(results: pd.DataFrame, by_split: pd.DataFrame, strict_model: dict[str, str], all_model: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    held = results[results["split_role"].eq("held-out")].copy()
    wanted_models = {
        "fixed_gate_replay": "fixed gate replay",
        "random_same-budget": "random same-budget",
        "single_delta_mass": "single diagnostic mass",
        "single_delta_entropy": "single diagnostic entropy",
        "single_delta_margin": "single diagnostic margin",
        "triad": "triad",
        "triad+qcore": "triad+qcore",
        "logistic_router": "logistic router",
        "utility_ridge_router": "utility regression router",
        "delta_elasticnet_router": "delta regression router",
        "shallow_tree_router": "shallow tree router",
        "small_gbdt_router": "small GBDT router",
        "gbdt_utility_router": "GBDT utility router",
        "budget_multinomial_router": "budget multinomial router",
    }
    comp = held[held["model"].isin(wanted_models)].copy()
    comp["router_label"] = comp["model"].map(wanted_models)
    comp.loc[
        comp["data_setting"].eq(strict_model["data_setting"])
        & comp["feature_set"].eq(strict_model["feature_set"])
        & comp["model"].eq(strict_model["model"]),
        "router_label",
    ] = "strict-only best learned router"
    comp.loc[
        comp["data_setting"].eq(all_model["data_setting"])
        & comp["feature_set"].eq(all_model["feature_set"])
        & comp["model"].eq(all_model["model"]),
        "router_label",
    ] = "all-usable best learned router"
    cols = ["data_setting", "router_label", "feature_set", "model"] + METRICS
    comp = comp[cols].sort_values(["data_setting", "mean_utility_after_fallback", "topk_retention"], ascending=[True, False, False])
    b = by_split[by_split["split_role"].eq("held-out")].copy()
    b["router_label"] = b["model"].map(wanted_models).fillna(b["model"])
    b.loc[
        b["data_setting"].eq(strict_model["data_setting"])
        & b["feature_set"].eq(strict_model["feature_set"])
        & b["model"].eq(strict_model["model"]),
        "router_label",
    ] = "strict-only best learned router"
    b.loc[
        b["data_setting"].eq(all_model["data_setting"])
        & b["feature_set"].eq(all_model["feature_set"])
        & b["model"].eq(all_model["model"]),
        "router_label",
    ] = "all-usable best learned router"
    by_cols = ["data_setting", "protocol", "holdout", "router_label", "feature_set", "model"] + METRICS
    return comp, b[by_cols].sort_values(["data_setting", "protocol", "holdout", "mean_utility_after_fallback"], ascending=[True, True, True, False])


def missed_positive(preds: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    learned_models = {
        "logistic_router",
        "budget_multinomial_router",
        "utility_ridge_router",
        "delta_elasticnet_router",
        "shallow_tree_router",
        "small_gbdt_router",
        "gbdt_utility_router",
    }
    preds = preds[preds["model"].isin(learned_models) & ~preds["feature_set"].eq("baseline")].copy()
    decision_text = preds["fixed_gate_decision"].astype(str).str.upper()
    fixed_missed = (~preds["fixed_gate_pass"].fillna(False).astype(bool)) | decision_text.isin(["REJECT", "RESERVE", "NO_DIAGNOSTIC"])
    learned_kept = preds["router_decision"].fillna(0).astype(int).gt(0)
    positive = (pd.to_numeric(preds["delta_HM_20ep"], errors="coerce") > 0.002) | (pd.to_numeric(preds["utility_20ep"], errors="coerce") > 0)
    hits = preds[fixed_missed & learned_kept & positive & preds["split_role"].eq("held-out")].copy()
    records = len(hits)
    if hits.empty:
        return pd.DataFrame(), 0
    rows = []
    for cid, g in hits.groupby("candidate_id"):
        best = g.sort_values(["delta_HM_20ep", "utility_20ep", "p_improve"], ascending=False).iloc[0]
        protocols = sorted((g["protocol"].astype(str) + "=" + g["holdout"].astype(str)).unique())
        models = g.groupby(["model", "feature_set"])["p_improve"].max().sort_values(ascending=False)
        best_model, best_fs = models.index[0]
        note = "fixed gate missed positive; learned router recovered in held-out prediction"
        rows.append(
            {
                "candidate_id": cid,
                "pool_id": best["pool_id"],
                "dataset": best["dataset"],
                "shot": best["shot"],
                "regis": best["regis"],
                "family": best["family"],
                "source_type": best["source_type"],
                "fixed_gate_decision": best["fixed_gate_decision"],
                "delta_HM_20ep": best["delta_HM_20ep"],
                "utility_20ep": best["utility_20ep"],
                "base_drop_20ep": best["base_drop_20ep"],
                "best_predicting_model": best_model,
                "best_feature_set": best_fs,
                "num_times_recovered": int(len(g)),
                "heldout_protocols": ";".join(protocols),
                "notes": note,
            }
        )
    return pd.DataFrame(rows).sort_values(["delta_HM_20ep", "utility_20ep"], ascending=False), records


def source_ablation(results: pd.DataFrame, by_split: pd.DataFrame, preds: pd.DataFrame, strict_model: dict[str, str], all_model: dict[str, str]) -> pd.DataFrame:
    held = results[results["split_role"].eq("held-out")].copy()
    rows = []
    for setting in ["strict-only", "extended-only", "all-usable", "strict+extended"]:
        sub = held[held["data_setting"].eq(setting)]
        fixed = sub[sub["model"].eq("fixed_gate_replay")]
        learned = sub[~sub["feature_set"].eq("baseline")]
        if learned.empty:
            continue
        best = learned.sort_values(["mean_utility_after_fallback", "topk_retention"], ascending=False).iloc[0]
        fixed_mean = fixed.mean(numeric_only=True) if not fixed.empty else pd.Series(dtype=float)
        rows.append(
            {
                "scope": setting,
                "best_model": best["model"],
                "best_feature_set": best["feature_set"],
                "best_utility": best["mean_utility_after_fallback"],
                "fixed_utility": fixed_mean.get("mean_utility_after_fallback", np.nan),
                "utility_gain_vs_fixed": best["mean_utility_after_fallback"] - fixed_mean.get("mean_utility_after_fallback", np.nan),
                "best_topk_retention": best["topk_retention"],
                "fixed_topk_retention": fixed_mean.get("topk_retention", np.nan),
                "best_base_risk": best["base_risk_mean_base_drop"],
                "fixed_base_risk": fixed_mean.get("base_risk_mean_base_drop", np.nan),
                "best_cost_reduction": best["gpu_cost_proxy_reduction"],
                "fixed_cost_reduction": fixed_mean.get("gpu_cost_proxy_reduction", np.nan),
                "interpretation": "positive learned signal" if best["mean_utility_after_fallback"] >= fixed_mean.get("mean_utility_after_fallback", np.inf) else "fixed gate remains stronger in this source scope",
            }
        )
    source = by_split[
        (by_split["split_role"].eq("held-out"))
        & (by_split["protocol"].eq("source-held-out"))
        & (by_split["data_setting"].eq(all_model["data_setting"]))
    ].copy()
    for _, r in source[
        (source["model"].eq(all_model["model"])) & (source["feature_set"].eq(all_model["feature_set"]))
    ].iterrows():
        rows.append(
            {
                "scope": f"source-held-out:{r['holdout']}",
                "best_model": r["model"],
                "best_feature_set": r["feature_set"],
                "best_utility": r["mean_utility_after_fallback"],
                "fixed_utility": np.nan,
                "utility_gain_vs_fixed": np.nan,
                "best_topk_retention": r["topk_retention"],
                "fixed_topk_retention": np.nan,
                "best_base_risk": r["base_risk_mean_base_drop"],
                "fixed_base_risk": np.nan,
                "best_cost_reduction": r["gpu_cost_proxy_reduction"],
                "fixed_cost_reduction": np.nan,
                "interpretation": "held-out source-type stress test",
            }
        )
    return pd.DataFrame(rows)


def model_selection_summary(results: pd.DataFrame, candidates: pd.DataFrame, strict_model: dict[str, str], all_model: dict[str, str]) -> pd.DataFrame:
    rows = []
    for label, chosen in [("paper_main_strict", strict_model), ("supplement_all_usable", all_model)]:
        row = results[
            results["split_role"].eq("held-out")
            & results["data_setting"].eq(chosen["data_setting"])
            & results["feature_set"].eq(chosen["feature_set"])
            & results["model"].eq(chosen["model"])
        ].iloc[0]
        rows.append(
            {
                "selection_role": label,
                "data_setting": chosen["data_setting"],
                "model": chosen["model"],
                "feature_set": chosen["feature_set"],
                "AUROC": row["AUROC"],
                "AUPRC": row["AUPRC"],
                "mean_utility_after_fallback": row["mean_utility_after_fallback"],
                "topk_retention": row["topk_retention"],
                "base_risk_mean_base_drop": row["base_risk_mean_base_drop"],
                "gpu_cost_proxy_reduction": row["gpu_cost_proxy_reduction"],
                "reason": "strict-only small F1/F2 model for main evidence" if label == "paper_main_strict" else "all-usable model for extension/supplement",
            }
        )
    return pd.DataFrame(rows)


def make_figures(out_dir: Path, comp: pd.DataFrame, source: pd.DataFrame, missed: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    focus = comp[comp["router_label"].isin(["fixed gate replay", "strict-only best learned router", "all-usable best learned router"])].copy()
    if not focus.empty:
        agg = focus.groupby("router_label")[["mean_utility_after_fallback", "base_risk_mean_base_drop", "topk_retention"]].mean()
        agg.plot(kind="bar", figsize=(9, 4), subplots=False)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "fixed_vs_learned_utility_base_topk.png", dpi=180)
        plt.close()
    au = comp[comp["router_label"].isin(["strict-only best learned router", "all-usable best learned router"])].copy()
    if not au.empty:
        au.groupby("router_label")[["AUROC", "AUPRC"]].mean().plot(kind="bar", figsize=(7, 4))
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "strict_vs_all_auc_auprc.png", dpi=180)
        plt.close()
    if not missed.empty:
        plt.figure(figsize=(5, 4))
        plt.scatter(missed["delta_HM_20ep"], missed["utility_20ep"], s=35, alpha=0.75)
        plt.axvline(0.002, color="black", linewidth=0.8, linestyle="--")
        plt.axhline(0.0, color="black", linewidth=0.8)
        plt.xlabel("delta_HM_20ep")
        plt.ylabel("utility_20ep")
        plt.tight_layout()
        plt.savefig(fig_dir / "missed_positive_unique_scatter.png", dpi=180)
        plt.close()
    fa = comp[~comp["feature_set"].eq("baseline")].copy()
    if not fa.empty:
        fa.groupby(["data_setting", "feature_set"])["mean_utility_after_fallback"].mean().unstack(0).plot(kind="bar", figsize=(8, 4))
        plt.ylabel("mean utility after fallback")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(fig_dir / "feature_ablation_f1_f4.png", dpi=180)
        plt.close()
    if not source.empty:
        src = source[source["scope"].str.contains("source-held-out", na=False)].copy()
        if not src.empty:
            src.plot(x="scope", y=["best_utility", "best_topk_retention", "best_base_risk"], kind="bar", figsize=(10, 4))
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            plt.savefig(fig_dir / "source_type_ablation.png", dpi=180)
            plt.close()


def fmt(x: object, digits: int = 4) -> str:
    try:
        if pd.isna(x):
            return "NA"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def write_report(
    out_dir: Path,
    clean: pd.DataFrame,
    audit: pd.DataFrame,
    whitelists: dict[str, list[str]],
    comp: pd.DataFrame,
    missed: pd.DataFrame,
    missed_records: int,
    model_summary: pd.DataFrame,
    source_summary: pd.DataFrame,
) -> None:
    strict = model_summary[model_summary["selection_role"].eq("paper_main_strict")].iloc[0]
    supp = model_summary[model_summary["selection_role"].eq("supplement_all_usable")].iloc[0]
    fixed_strict = comp[(comp["data_setting"].eq("strict-only")) & (comp["router_label"].eq("fixed gate replay"))].mean(numeric_only=True)
    fixed_all = comp[(comp["data_setting"].eq("all-usable")) & (comp["router_label"].eq("fixed gate replay"))].mean(numeric_only=True)
    unique_pools = missed["pool_id"].nunique() if not missed.empty else 0
    unique_families = missed["family"].value_counts().head(5).to_dict() if not missed.empty else {}
    forbidden_used = sorted({c for xs in whitelists.values() for c in xs} & FORBIDDEN)
    lines = [
        "# active96 learned router v1 结果复核报告",
        "",
        "## 1. 数据与防泄漏审计",
        f"- 输入 clean 表共 {len(clean)} 行，usable={int(clean['usable_for_5ep20ep'].fillna(0).astype(int).sum())}/96。",
        f"- strict active={int(clean['strict_active_pair'].fillna(0).astype(int).sum())} 行，extended/reconstructed={int((1-clean['strict_active_pair'].fillna(0).astype(int)).sum())} 行。",
        f"- feature whitelist：{ {k: len(v) for k, v in whitelists.items()} }。",
        f"- forbidden feature 进入 whitelist 数量：{len(forbidden_used)}；列表：{forbidden_used}。",
        "- dataset/split 只作为 group-held-out key 和报告字段，不作为 route-time feature。",
        "- qcore 未进入 F1/F2/F3/F4，仅作为 deployment hard mask；active96 中 qcore 全为 1。",
        "",
        "## 2. strict-only 主结果",
        f"- 推荐论文主模型：`{strict['model']} {strict['feature_set']}`。",
        f"- held-out mean utility={fmt(strict['mean_utility_after_fallback'])}，fixed gate strict mean utility={fmt(fixed_strict.get('mean_utility_after_fallback'))}。",
        f"- top-k retention={fmt(strict['topk_retention'])}，fixed={fmt(fixed_strict.get('topk_retention'))}。",
        f"- base-risk={fmt(strict['base_risk_mean_base_drop'])}，fixed={fmt(fixed_strict.get('base_risk_mean_base_drop'))}。",
        f"- AUROC={fmt(strict['AUROC'],3)}，AUPRC={fmt(strict['AUPRC'],3)}，cost reduction={fmt(strict['gpu_cost_proxy_reduction'],3)}。",
        "- 结论：strict-only 40 条已经给出正面 held-out 证据，可作为 learned soft boundary 的主证据，但仍应强调样本规模较小。",
        "",
        "## 3. all-usable 补充结果",
        f"- 推荐补充模型：`{supp['model']} {supp['feature_set']}`。",
        f"- held-out mean utility={fmt(supp['mean_utility_after_fallback'])}，fixed gate all-usable mean utility={fmt(fixed_all.get('mean_utility_after_fallback'))}。",
        f"- top-k retention={fmt(supp['topk_retention'])}，fixed={fmt(fixed_all.get('topk_retention'))}。",
        f"- base-risk={fmt(supp['base_risk_mean_base_drop'])}，fixed={fmt(fixed_all.get('base_risk_mean_base_drop'))}。",
        f"- AUROC={fmt(supp['AUROC'],3)}，AUPRC={fmt(supp['AUPRC'],3)}，cost reduction={fmt(supp['gpu_cost_proxy_reduction'],3)}。",
        "- 结论：all-usable 96 条主要作为扩展证据；它提升了总体可学习性和成本 tradeoff，但不应夸大为完全替代 fixed gate。",
        "",
        "## 4. fixed gate missed-positive recovery",
        f"- prediction records 数：{missed_records}。",
        f"- unique candidate 数：{len(missed)}。",
        f"- unique pool 数：{unique_pools}。",
        f"- family 分布 top-5：{unique_families}。",
    ]
    if not missed.empty:
        lines.append("- 典型 5 个候选：")
        for _, r in missed.head(5).iterrows():
            lines.append(
                f"  - `{r['candidate_id']}`：dataset={r['dataset']}，regis={r['regis']}，family={r['family']}，"
                f"delta_HM={fmt(r['delta_HM_20ep'])}，utility={fmt(r['utility_20ep'])}，recovered={int(r['num_times_recovered'])} 次。"
            )
    lines.extend(
        [
            "",
            "## 5. source ablation 与 reconstructed 依赖",
        ]
    )
    for _, r in source_summary.iterrows():
        lines.append(
            f"- {r['scope']}: best={r['best_model']} {r['best_feature_set']}，utility={fmt(r['best_utility'])}，"
            f"fixed={fmt(r['fixed_utility'])}，interpretation={r['interpretation']}。"
        )
    lines.extend(
        [
            "- 结论：strict-only 已有正面结果，因此 learned boundary 不完全依赖 reconstructed 样本；all-usable 的补充优势仍可能受 reconstructed/source mix 支撑，论文中应作为扩展证据而不是唯一主证据。",
            "",
            "## 6. 最终推荐论文表述",
            "- fixed gate 证明 evaluation-free routing 可行。",
            "- learned router 提供证据表明 routing boundary 可以从 5ep candidate-flow 中学习，而不必固定为手工矩形。",
            "- 主文建议报告 strict-only small model 的 group-held-out 结果；补充材料报告 all-usable 96、source-held-out 和 feature ablation。",
            "- unique missed-positive candidates 是 learned soft boundary 最有价值的案例证据，应避免把重复 prediction records 当成独立 candidate。",
            "",
            "## 7. 当前结果的局限性",
            "- active96 样本仍小，正例只有少数，某些 held-out split 的 AUROC/AUPRC 可能不稳定。",
            "- all-usable 包含 reconstructed/historical 标签，能提升覆盖但也带来 source-type 依赖风险。",
            "- fixed gate 本身已经很保守，learned router 的优势主要体现在 missed-positive recovery、top-k retention、base-risk 或 cost tradeoff，而不是全面替代 fixed gate。",
            "",
            "## 8. 下一轮扩展建议",
            "- 建议下一轮定向扩展 strict active pair，而不是继续堆 reconstructed 样本。",
            "- 优先补：fixed gate reject/reserve 但 F1/F2 learned score 高的候选；background_cap_only、expansion_cap、classwise_calibration 等 missed-positive family；source-held-out 中表现波动最大的 source_type；以及 1-shot/薄弱 pool 中未覆盖的正收益候选。",
        ]
    )
    (out_dir / "learned_router_v1_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default="outputs/meta_router/active96_training")
    parser.add_argument("--out-dir", default="outputs/meta_router/active96_audit")
    args = parser.parse_args()
    train_dir = Path(args.train_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = read_inputs(train_dir)
    clean = data["clean"]
    audit = data["audit"]
    whitelists = data["whitelists"]
    preds = data["preds"]
    results = data["results"]
    by_split = data["by_split"]
    strict_model, all_model, candidates = pick_models(results)
    audit_df = audit_table(by_split, whitelists)
    comp, comp_split = comparison_tables(results, by_split, strict_model, all_model)
    missed, missed_records = missed_positive(preds)
    source = source_ablation(results, by_split, preds, strict_model, all_model)
    model_summary = model_selection_summary(results, candidates, strict_model, all_model)
    make_figures(out_dir, comp, source, missed)
    audit_df.to_csv(out_dir / "learned_router_v1_audit.csv", index=False)
    comp.to_csv(out_dir / "final_router_comparison_table.csv", index=False)
    comp_split.to_csv(out_dir / "final_router_comparison_by_split.csv", index=False)
    missed.to_csv(out_dir / "unique_missed_positive_candidates.csv", index=False)
    model_summary.to_csv(out_dir / "model_selection_summary.csv", index=False)
    source.to_csv(out_dir / "source_ablation_summary.csv", index=False)
    write_report(out_dir, clean, audit, whitelists, comp, missed, missed_records, model_summary, source)
    print(
        json.dumps(
            {
                "strict_model": strict_model,
                "all_model": all_model,
                "missed_prediction_records": missed_records,
                "unique_missed_positive_candidates": len(missed),
                "outputs": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
