#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--result-dir", type=Path, default=Path("outputs/meta_router/strict113_v25_dominance_router"))
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.result_dir if args.result_dir.is_absolute() else root / args.result_dir
    agg = pd.read_csv(out / "router_results_summary.csv")
    by = pd.read_csv(out / "router_results_by_fold.csv")
    fix = by[by.router.eq("fixed_gate_replay")][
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
    for _, a in agg[agg.router.eq("dual_head_swap_rescue")].iterrows():
        cfg = a["config"]
        l = by[(by.router.eq("dual_head_swap_rescue")) & (by.config.eq(cfg))].merge(
            fix, on=["protocol", "holdout", "group_column"], how="left"
        )
        for metric in ["mean_utility", "base_risk", "topk_retention", "selected_count", "full_cost"]:
            l[f"{metric}_diff"] = l[metric] - l[f"{metric}_fixed"]
        aggregate_dominates = (
            (a["mean_utility_diff_vs_fixed"] > 0)
            and (a["base_risk_diff_vs_fixed"] <= 1e-9)
            and (a["topk_retention_diff_vs_fixed"] > 0)
            and (abs(a["selected_count_diff_vs_fixed"]) <= 1e-9)
            and (a["full_cost_diff_vs_fixed"] <= 1e-9)
        )
        rows.append(
            {
                "config": cfg,
                "aggregate_dominates_fixed": bool(aggregate_dominates),
                "paper_main_candidate": bool(aggregate_dominates and a["mean_utility_diff_vs_fixed"] >= 0.001),
                "mean_utility_diff_vs_fixed": a["mean_utility_diff_vs_fixed"],
                "base_risk_diff_vs_fixed": a["base_risk_diff_vs_fixed"],
                "topk_retention_diff_vs_fixed": a["topk_retention_diff_vs_fixed"],
                "selected_count_diff_vs_fixed": a["selected_count_diff_vs_fixed"],
                "full_cost_diff_vs_fixed": a["full_cost_diff_vs_fixed"],
                "same_full_count_rate": a["same_full_count_as_fixed_rate"],
                "same_gpu_hour_rate": a["same_gpu_hour_as_fixed_rate"],
                "unique_recovered_base": a["unique_recovered_base"],
                "rescue_positive_full_count": a["rescue_positive_full_count"],
                "utility_win_folds": int((l["mean_utility_diff"] > 1e-12).sum()),
                "utility_tie_folds": int((l["mean_utility_diff"].abs() <= 1e-12).sum()),
                "utility_loss_folds": int((l["mean_utility_diff"] < -1e-12).sum()),
                "base_risk_violation_folds": int((l["base_risk_diff"] > 1e-12).sum()),
                "topk_loss_folds": int((l["topk_retention_diff"] < -1e-12).sum()),
                "gpu_hour_violation_folds": int((l["full_cost_diff"] > 1e-9).sum()),
                "full_count_violation_folds": int((l["selected_count_diff"].abs() > 1e-12).sum()),
                "fold_level_dominates_all": bool(
                    (l["mean_utility_diff"] >= -1e-12).all()
                    and (l["base_risk_diff"] <= 1e-12).all()
                    and (l["topk_retention_diff"] >= -1e-12).all()
                    and (l["full_cost_diff"] <= 1e-9).all()
                    and (l["selected_count_diff"].abs() <= 1e-12).all()
                ),
            }
        )
    audit = pd.DataFrame(rows).sort_values(
        ["aggregate_dominates_fixed", "paper_main_candidate", "mean_utility_diff_vs_fixed", "base_risk_diff_vs_fixed"],
        ascending=[False, False, False, True],
    )
    audit.to_csv(out / "dominance_audit.csv", index=False)
    best = audit.iloc[0]
    lines = [
        "# v2.5 dominance audit",
        "",
        f"- best config: `{best['config']}`",
        f"- aggregate dominates fixed: {bool(best['aggregate_dominates_fixed'])}",
        f"- fold-level dominates all folds: {bool(best['fold_level_dominates_all'])}",
        f"- utility diff: {best['mean_utility_diff_vs_fixed']:+.6f}",
        f"- base-risk diff: {best['base_risk_diff_vs_fixed']:+.6f}",
        f"- top-k diff: {best['topk_retention_diff_vs_fixed']:+.6f}",
        f"- full-count diff: {best['selected_count_diff_vs_fixed']:+.6f}",
        f"- GPU-hour diff: {best['full_cost_diff_vs_fixed']:+.6f}",
        f"- fold utility win/tie/loss: {int(best['utility_win_folds'])}/{int(best['utility_tie_folds'])}/{int(best['utility_loss_folds'])}",
        "",
        "结论：可以把 v2.5 写成 aggregate-level dominance over fixed gate；不能写成 every held-out fold uniformly dominates。",
    ]
    (out / "dominance_audit_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(audit.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
