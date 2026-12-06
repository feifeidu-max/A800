#!/usr/bin/env python3
"""Counterfactual action-value audit for the label-free Route11 router.

This script does not search thresholds or change the policy.  It uses existing
candidate metrics to answer a mechanistic question: how much value is actually
created by choosing one action rather than another on each split?
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import runpy
from collections import defaultdict


DEFAULT_ROOT = "/duqifei/duqifei/fewshot"
DEFAULT_ROUTER_TABLE = (
    "logs/offline_router_analysis/label_free_router_lowquery_even_b12_20260527_table.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--router-table", default=DEFAULT_ROUTER_TABLE)
    parser.add_argument(
        "--out-prefix",
        default="router_action_value_counterfactual_20260527",
        help="Output prefix under logs/offline_router_analysis.",
    )
    return parser.parse_args()


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / max(1, len(rows))


def load_router_rows(root: str, rel_path: str) -> dict[tuple[str, str], dict[str, str]]:
    path = rel_path if os.path.isabs(rel_path) else os.path.join(root, rel_path)
    with open(path, newline="", encoding="utf-8") as handle:
        return {
            (row["dataset"], row["split"]): row
            for row in csv.DictReader(handle)
        }


def action_rows_for_split(metrics: dict, candidates: tuple[str, ...], dataset: str, split: str) -> list[dict]:
    rows = []
    for method in candidates:
        metric = metrics.get((dataset, split, method))
        if not metric:
            continue
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "method": method,
                "family": family(method),
                **metric,
            }
        )
    rows.sort(key=lambda row: float(row["HM"]), reverse=True)
    return rows


def summarize_dataset_policy(rows: list[dict], method_key: str) -> dict[str, float]:
    return {
        "mIoU": mean(rows, "mIoU"),
        "Base": mean(rows, "Base"),
        "Novel": mean(rows, "Novel"),
        "HM": mean(rows, "HM"),
        "method_key": method_key,
    }


def main() -> int:
    args = parse_args()
    helper = runpy.run_path(os.path.join(args.root, "scripts", "legal_router_v3_label_free_offline.py"))
    parse_metrics = helper["parse_metrics"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]
    metrics = parse_metrics(args.root)
    router = load_router_rows(args.root, args.router_table)

    out_dir = os.path.join(args.root, "logs", "offline_router_analysis")
    os.makedirs(out_dir, exist_ok=True)

    split_rows = []
    all_action_rows = []
    for dataset in datasets:
        for split in splits:
            ranked = action_rows_for_split(metrics, candidates, dataset, split)
            if len(ranked) < 2:
                raise RuntimeError(f"Need at least two actions for {dataset} {split}")
            chosen = router[(dataset, split)]["selected_method"]
            chosen_metric = metrics[(dataset, split, chosen)]
            best = ranked[0]
            second = ranked[1]
            worst = ranked[-1]
            best_family_rows = [row for row in ranked if row["family"] == best["family"]]
            best_other_family_rows = [row for row in ranked if row["family"] != best["family"]]
            best_same_family_hm = max(float(row["HM"]) for row in best_family_rows)
            best_other_family_hm = (
                max(float(row["HM"]) for row in best_other_family_rows)
                if best_other_family_rows
                else float("nan")
            )
            split_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "chosen": chosen,
                    "chosen_family": family(chosen),
                    "chosen_HM": chosen_metric["HM"],
                    "chosen_Base": chosen_metric["Base"],
                    "chosen_Novel": chosen_metric["Novel"],
                    "best": best["method"],
                    "best_family": best["family"],
                    "best_HM": best["HM"],
                    "best_Base": best["Base"],
                    "best_Novel": best["Novel"],
                    "second": second["method"],
                    "second_family": second["family"],
                    "second_HM": second["HM"],
                    "best_minus_second_HM": float(best["HM"]) - float(second["HM"]),
                    "best_minus_chosen_HM": float(best["HM"]) - float(chosen_metric["HM"]),
                    "worst": worst["method"],
                    "worst_HM": worst["HM"],
                    "best_minus_worst_HM": float(best["HM"]) - float(worst["HM"]),
                    "best_family_minus_best_other_family_HM": best_same_family_hm - best_other_family_hm,
                    "is_fragile_gap_lt_0p002": float(best["HM"]) - float(second["HM"]) < 0.002,
                    "is_high_value_gap_ge_0p005": float(best["HM"]) - float(second["HM"]) >= 0.005,
                }
            )
            for rank, row in enumerate(ranked, start=1):
                all_action_rows.append(
                    {
                        "rank": rank,
                        "is_chosen": row["method"] == chosen,
                        "delta_to_best_HM": float(row["HM"]) - float(best["HM"]),
                        **row,
                    }
                )

    split_csv = os.path.join(out_dir, f"{args.out_prefix}_split_value.csv")
    action_csv = os.path.join(out_dir, f"{args.out_prefix}_all_actions.csv")
    manifest_path = os.path.join(out_dir, f"{args.out_prefix}_manifest.json")
    summary_path = os.path.join(out_dir, f"summary_{args.out_prefix}.txt")

    with open(split_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(split_rows[0].keys()))
        writer.writeheader()
        writer.writerows(split_rows)
    with open(action_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_action_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_action_rows)

    global_policy_rows: dict[str, list[dict]] = defaultdict(list)
    for method in ("v3J", "v3U", "CW_0.10", "CW_0.50", "BudgetCW_top2", "BudgetCW_top3"):
        for dataset in datasets:
            for split in splits:
                if (dataset, split, method) in metrics:
                    global_policy_rows[method].append(
                        {"dataset": dataset, "split": split, "method": method, **metrics[(dataset, split, method)]}
                    )

    chosen_rows_by_dataset = defaultdict(list)
    best_rows_by_dataset = defaultdict(list)
    for row in split_rows:
        dataset = row["dataset"]
        chosen_rows_by_dataset[dataset].append(
            {
                "mIoU": metrics[(dataset, row["split"], row["chosen"])]["mIoU"],
                "Base": row["chosen_Base"],
                "Novel": row["chosen_Novel"],
                "HM": row["chosen_HM"],
            }
        )
        best_rows_by_dataset[dataset].append(
            {
                "mIoU": metrics[(dataset, row["split"], row["best"])]["mIoU"],
                "Base": row["best_Base"],
                "Novel": row["best_Novel"],
                "HM": row["best_HM"],
            }
        )

    manifest = {
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_validation_or_test_labels_for_policy": False,
        "purpose": "mechanistic counterfactual audit, not policy tuning",
        "split_rows": split_rows,
    }
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    lines = []
    lines.append(args.out_prefix)
    lines.append("Purpose: counterfactual action-value audit; no threshold search and no policy change.")
    lines.append(f"router_table={args.router_table}")
    lines.append("")
    lines.append("[dataset_means]")
    for dataset in datasets:
        chosen_mean = summarize_dataset_policy(chosen_rows_by_dataset[dataset], "label_free_router")
        best_mean = summarize_dataset_policy(best_rows_by_dataset[dataset], "oracle_by_split")
        single_candidates = []
        for method, rows in global_policy_rows.items():
            ds_rows = [row for row in rows if row["dataset"] == dataset]
            if len(ds_rows) == len(splits):
                single_candidates.append((method, summarize_dataset_policy(ds_rows, method)))
        single_candidates.sort(key=lambda item: item[1]["HM"], reverse=True)
        best_single_method, best_single = single_candidates[0]
        lines.append(
            f"{dataset} router HM={chosen_mean['HM']:.4f} Base={chosen_mean['Base']:.4f} "
            f"Novel={chosen_mean['Novel']:.4f}; best_single={best_single_method} "
            f"HM={best_single['HM']:.4f}; gain_vs_best_single={chosen_mean['HM'] - best_single['HM']:+.4f}; "
            f"oracle_gap={chosen_mean['HM'] - best_mean['HM']:+.4f}"
        )
    lines.append("")
    lines.append("[split_action_value]")
    for row in split_rows:
        lines.append(
            f"{row['dataset']} {row['split']} choose={row['chosen']} HM={float(row['chosen_HM']):.4f}; "
            f"second={row['second']} HM={float(row['second_HM']):.4f}; "
            f"gap1-2={float(row['best_minus_second_HM']):.4f}; "
            f"worst_loss={float(row['best_minus_worst_HM']):.4f}; "
            f"family_gap={float(row['best_family_minus_best_other_family_HM']):+.4f}; "
            f"fragile={row['is_fragile_gap_lt_0p002']} high_value={row['is_high_value_gap_ge_0p005']}"
        )
    lines.append("")
    lines.append("[mechanistic_readout]")
    fragile = [row for row in split_rows if row["is_fragile_gap_lt_0p002"]]
    high_value = [row for row in split_rows if row["is_high_value_gap_ge_0p005"]]
    lines.append(f"fragile_decisions={len(fragile)}/10: " + ", ".join(f"{r['dataset']}:{r['split']}" for r in fragile))
    lines.append(f"high_value_decisions={len(high_value)}/10: " + ", ".join(f"{r['dataset']}:{r['split']}" for r in high_value))
    lines.append(
        "Interpretation: if high-value decisions dominate, the router captures a real action-selection "
        "mechanism; if fragile decisions dominate, the current result should remain diagnostic."
    )
    lines.append("")
    lines.append(f"WROTE {split_csv}")
    lines.append(f"WROTE {action_csv}")
    lines.append(f"WROTE {manifest_path}")
    text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
