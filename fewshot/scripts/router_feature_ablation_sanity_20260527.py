#!/usr/bin/env python3
"""Feature ablation sanity check for the Route11 eval-time router.

The goal is not to find a larger search space.  We keep the same shared,
dataset-agnostic rule template and remove one evidence source at a time to see
which diagnostic signal is actually carrying HM.
"""

from __future__ import annotations

import os
import runpy


ROOT = "/duqifei/duqifei/fewshot"


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def choose(feat: dict[str, float], variant: str) -> str:
    base = feat["base_win_ratio"]
    supp = feat["support_margin_mean"]
    bias = feat["bias_active"]

    if variant == "full":
        if base < 0.685:
            return "v3U"
        if supp < 1.90:
            return "BudgetCW_top2"
        if base > 0.780:
            return "CW_0.50"
        if supp > 3.25:
            return "CW_0.10"
        if supp < 2.50:
            return "v3U"
        if bias >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "no_base_win":
        if supp < 1.90:
            return "BudgetCW_top2"
        if supp > 3.25:
            return "CW_0.10"
        if supp < 2.50:
            return "v3U"
        if bias >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "no_support_margin":
        if base < 0.685:
            return "v3U"
        if base > 0.780:
            return "CW_0.50"
        if bias >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "no_bias_active":
        if base < 0.685:
            return "v3U"
        if supp < 1.90:
            return "BudgetCW_top2"
        if base > 0.780:
            return "CW_0.50"
        if supp > 3.25:
            return "CW_0.10"
        if supp < 2.50:
            return "v3U"
        return "CW_0.50"

    if variant == "base_only":
        if base < 0.685:
            return "v3U"
        if base > 0.780:
            return "CW_0.50"
        return "CW_0.50"

    if variant == "support_only":
        if supp < 1.90:
            return "BudgetCW_top2"
        if supp > 3.25:
            return "CW_0.10"
        if supp < 2.50:
            return "v3U"
        return "CW_0.50"

    raise ValueError(f"unknown variant: {variant}")


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v2_feature_only_offline.py"))
    parse_metrics = helper["parse_metrics"]
    parse_features = helper["parse_features"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]

    metrics = parse_metrics(ROOT)
    features = parse_features(ROOT)

    def oracle(dataset: str, split: str) -> str:
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    variants = (
        "full",
        "no_base_win",
        "no_support_margin",
        "no_bias_active",
        "base_only",
        "support_only",
    )
    lines = []
    lines.append("router_feature_ablation_sanity_20260527")
    lines.append("All variants use one shared rule for both datasets and all splits.")
    lines.append("Ablation asks which evidence source is necessary for HM.\n")

    for variant in variants:
        rows = []
        for dataset in datasets:
            for split in splits:
                method = choose(features[(dataset, split)], variant)
                best = oracle(dataset, split)
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "method": method,
                        "family": family(method),
                        "oracle": best,
                        "oracle_family": family(best),
                        **metrics[(dataset, split, method)],
                    }
                )
        exact = sum(1 for row in rows if row["method"] == row["oracle"])
        fam = sum(1 for row in rows if row["family"] == row["oracle_family"])
        lines.append(f"[{variant}] exact={exact}/10 family={fam}/10")
        for dataset in datasets:
            ds_rows = [row for row in rows if row["dataset"] == dataset]
            methods = ", ".join(f"{row['split']}:{row['method']}" for row in ds_rows)
            lines.append(
                f"  {dataset} mIoU={mean(ds_rows, 'mIoU'):.4f} "
                f"Base={mean(ds_rows, 'Base'):.4f} Novel={mean(ds_rows, 'Novel'):.4f} "
                f"HM={mean(ds_rows, 'HM'):.4f} methods={methods}"
            )
        lines.append("")

    out = os.path.join(
        ROOT,
        "logs",
        "offline_router_analysis",
        "summary_router_feature_ablation_sanity_20260527.txt",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    text = "\n".join(lines)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
