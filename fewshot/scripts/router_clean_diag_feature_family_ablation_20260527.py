#!/usr/bin/env python3
"""Feature-family ablation using seeded clean label-free diagnostics."""

from __future__ import annotations

import json
import os
import runpy


ROOT = "/duqifei/duqifei/fewshot"
TAG = "label_free_router_diag_full5_gpu67_20260527_run1"
CLEAN_DIR = os.path.join(ROOT, "logs", "offline_router_analysis", "label_free_router_diag_full5")


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def load_features(datasets, splits) -> dict[tuple[str, str], dict[str, float]]:
    out = {}
    for dataset in datasets:
        for split in splits:
            path = os.path.join(CLEAN_DIR, f"{dataset}_{split}_{TAG}.label_free_diag.json")
            diag = json.load(open(path, encoding="utf-8"))
            out[(dataset, split)] = {
                "base_win_ratio": float(diag["val_logit_summary"]["base_win_ratio"]),
                "support_margin_mean": float(diag["support_summary"]["support_margin_mean"]),
                "support_negative_count": float(diag["support_summary"]["support_negative_count"]),
            }
    return out


def choose(feat: dict[str, float], variant: str) -> str:
    base = feat["base_win_ratio"]
    supp = feat["support_margin_mean"]
    neg = feat["support_negative_count"]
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
        if neg >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "support_only":
        if supp < 1.90:
            return "BudgetCW_top2"
        if supp > 3.25:
            return "CW_0.10"
        if supp < 2.50:
            return "v3U"
        if neg >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "query_only":
        if base < 0.685:
            return "v3U"
        if base > 0.780:
            return "CW_0.50"
        return "CW_0.50"

    if variant == "no_query_base_win":
        if supp < 1.90:
            return "BudgetCW_top2"
        if supp > 3.25:
            return "CW_0.10"
        if supp < 2.50:
            return "v3U"
        if neg >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "no_support_margin":
        if base < 0.685:
            return "v3U"
        if base > 0.780:
            return "CW_0.50"
        if neg >= 5:
            return "BudgetCW_top3"
        return "CW_0.50"

    if variant == "no_support_neg":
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

    raise ValueError(variant)


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v3_label_free_offline.py"))
    parse_metrics = helper["parse_metrics"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]
    metrics = parse_metrics(ROOT)
    features = load_features(datasets, splits)

    def oracle(dataset: str, split: str) -> str:
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    variants = (
        "full",
        "support_only",
        "query_only",
        "no_query_base_win",
        "no_support_margin",
        "no_support_neg",
    )
    lines = []
    lines.append("router_clean_diag_feature_family_ablation_20260527")
    lines.append("All variants use seeded clean label-free diagnostics.")
    lines.append("No dataset name, split id, validation/test labels, or IoU are policy inputs.\n")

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
        "summary_router_clean_diag_feature_family_ablation_20260527.txt",
    )
    text = "\n".join(lines)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
