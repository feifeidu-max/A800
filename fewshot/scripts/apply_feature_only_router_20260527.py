#!/usr/bin/env python3
"""Apply the dataset-agnostic feature-only eval-time router.

Outputs:
- JSON manifest with feature evidence and selected policy per split.
- CSV final table with metrics for the selected policy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import runpy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/duqifei/duqifei/fewshot")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--tag", default="feature_only_router_v2_20260527")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root
    out_dir = args.out_dir or os.path.join(root, "logs", "offline_router_analysis")
    os.makedirs(out_dir, exist_ok=True)

    helper_path = os.path.join(root, "scripts", "legal_router_v2_feature_only_offline.py")
    ns = runpy.run_path(helper_path)
    parse_metrics = ns["parse_metrics"]
    parse_features = ns["parse_features"]
    feature_only_policy = ns["feature_only_policy"]
    mean_metrics = ns["mean_metrics"]
    DATASETS = ns["DATASETS"]
    SPLITS = ns["SPLITS"]

    metrics = parse_metrics(root)
    features = parse_features(root)

    manifest = {
        "tag": args.tag,
        "policy": {
            "name": "feature_only_v2",
            "uses_dataset_identity": False,
            "uses_split_identity": False,
            "features": ["base_win_ratio", "support_margin_mean", "bias_active"],
            "rules": [
                "if base_win_ratio < 0.685 -> v3U",
                "elif support_margin_mean < 1.90 -> BudgetCW_top2",
                "elif base_win_ratio > 0.780 -> CW_0.50",
                "elif support_margin_mean > 3.25 -> CW_0.10",
                "elif support_margin_mean < 2.50 -> v3U",
                "elif bias_active >= 5 -> BudgetCW_top3",
                "else -> CW_0.50",
            ],
        },
        "decisions": [],
    }
    rows = []
    for dataset in DATASETS:
        for split in SPLITS:
            feat = features[(dataset, split)]
            method = feature_only_policy(feat)
            metric = metrics[(dataset, split, method)]
            decision = {
                "dataset": dataset,
                "split": split,
                "selected_method": method,
                "features": {
                    "base_win_ratio": feat["base_win_ratio"],
                    "support_margin_mean": feat["support_margin_mean"],
                    "bias_active": feat["bias_active"],
                    "novel_minus_base_margin_mean": feat["novel_minus_base_margin_mean"],
                    "bias_sum": feat["bias_sum"],
                    "bias_max": feat["bias_max"],
                },
                "metric": metric,
            }
            manifest["decisions"].append(decision)
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "selected_method": method,
                    "base_win_ratio": feat["base_win_ratio"],
                    "support_margin_mean": feat["support_margin_mean"],
                    "bias_active": feat["bias_active"],
                    "mIoU": metric["mIoU"],
                    "Base": metric["Base"],
                    "Novel": metric["Novel"],
                    "HM": metric["HM"],
                }
            )

    means = {}
    for dataset in DATASETS:
        ds_metrics = [
            row | {"mIoU": float(row["mIoU"]), "Base": float(row["Base"]), "Novel": float(row["Novel"]), "HM": float(row["HM"])}
            for row in rows
            if row["dataset"] == dataset
        ]
        means[dataset] = mean_metrics(ds_metrics)
    manifest["means"] = means

    json_path = os.path.join(out_dir, f"{args.tag}_manifest.json")
    csv_path = os.path.join(out_dir, f"{args.tag}_final_table.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "split",
                "selected_method",
                "base_win_ratio",
                "support_margin_mean",
                "bias_active",
                "mIoU",
                "Base",
                "Novel",
                "HM",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"WROTE {json_path}")
    print(f"WROTE {csv_path}")
    for dataset in DATASETS:
        mean = means[dataset]
        print(
            f"{dataset} feature_only_v2 mIoU={mean['mIoU']:.4f} "
            f"Base={mean['Base']:.4f} Novel={mean['Novel']:.4f} HM={mean['HM']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
