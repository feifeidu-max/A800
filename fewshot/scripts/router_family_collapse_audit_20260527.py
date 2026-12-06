#!/usr/bin/env python3
"""Audit whether Route11 router value survives after collapsing micro-actions.

The goal is to avoid a story that depends on tiny CW scale or budget choices.
We keep the existing label-free router decisions, collapse them to mechanism
families, and evaluate fixed representatives for each family.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import runpy


DEFAULT_ROOT = "/duqifei/duqifei/fewshot"
DEFAULT_ROUTER_TABLE = (
    "logs/offline_router_analysis/label_free_router_lowquery_even_b12_20260527_table.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--router-table", default=DEFAULT_ROUTER_TABLE)
    parser.add_argument("--out-prefix", default="router_family_collapse_audit_20260527")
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


def policy_rows(metrics: dict, datasets, splits, router: dict, representatives: dict[str, str]) -> list[dict]:
    rows = []
    for dataset in datasets:
        for split in splits:
            selected = router[(dataset, split)]["selected_method"]
            method = representatives.get(family(selected), selected)
            metric = metrics[(dataset, split, method)]
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "router_selected": selected,
                    "router_family": family(selected),
                    "collapsed_method": method,
                    **metric,
                }
            )
    return rows


def dataset_means(rows: list[dict], datasets) -> dict[str, dict[str, float]]:
    return {
        dataset: {
            "mIoU": mean([row for row in rows if row["dataset"] == dataset], "mIoU"),
            "Base": mean([row for row in rows if row["dataset"] == dataset], "Base"),
            "Novel": mean([row for row in rows if row["dataset"] == dataset], "Novel"),
            "HM": mean([row for row in rows if row["dataset"] == dataset], "HM"),
        }
        for dataset in datasets
    }


def main() -> int:
    args = parse_args()
    helper = runpy.run_path(os.path.join(args.root, "scripts", "legal_router_v3_label_free_offline.py"))
    metrics = helper["parse_metrics"](args.root)
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    router = load_router_rows(args.root, args.router_table)

    out_dir = os.path.join(args.root, "logs", "offline_router_analysis")
    os.makedirs(out_dir, exist_ok=True)

    cw_reps = ("CW_0.10", "CW_0.20", "CW_0.30", "CW_0.40", "CW_0.50")
    budget_reps = ("BudgetCW_top2", "BudgetCW_top3")
    variants = []
    for cw, budget in itertools.product(cw_reps, budget_reps):
        reps = {"CW": cw, "BudgetCW": budget, "v3U": "v3U", "v3J": "v3J"}
        rows = policy_rows(metrics, datasets, splits, router, reps)
        means = dataset_means(rows, datasets)
        variants.append(
            {
                "cw_rep": cw,
                "budget_rep": budget,
                "scannet200_HM": means["scannet200"]["HM"],
                "scannetpp_HM": means["scannetpp"]["HM"],
                "mean_HM": (means["scannet200"]["HM"] + means["scannetpp"]["HM"]) / 2,
                "rows": rows,
                "means": means,
            }
        )
    variants.sort(key=lambda row: (row["mean_HM"], row["scannet200_HM"], row["scannetpp_HM"]), reverse=True)

    # A conservative, pre-declared canonical collapse: CW_0.50 is strongest as a
    # single policy on ScanNet200, and BudgetCW_top2 is the smaller correction.
    canonical = next(v for v in variants if v["cw_rep"] == "CW_0.50" and v["budget_rep"] == "BudgetCW_top2")
    best = variants[0]

    csv_path = os.path.join(out_dir, f"{args.out_prefix}_variants.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["cw_rep", "budget_rep", "scannet200_HM", "scannetpp_HM", "mean_HM"],
        )
        writer.writeheader()
        for row in variants:
            writer.writerow({key: row[key] for key in writer.fieldnames})

    detail_path = os.path.join(out_dir, f"{args.out_prefix}_canonical_rows.csv")
    with open(detail_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(canonical["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(canonical["rows"])

    summary_path = os.path.join(out_dir, f"summary_{args.out_prefix}.txt")
    lines = []
    lines.append(args.out_prefix)
    lines.append("Purpose: mechanism-family collapse audit; no router threshold search.")
    lines.append("Question: does value survive without relying on tiny CW/top-k micro-action choices?")
    lines.append("")
    lines.append("[canonical_family_collapse]")
    lines.append("representatives: v3U=v3U, CW=CW_0.50, BudgetCW=BudgetCW_top2")
    for dataset in datasets:
        m = canonical["means"][dataset]
        lines.append(
            f"{dataset} mIoU={m['mIoU']:.4f} Base={m['Base']:.4f} Novel={m['Novel']:.4f} HM={m['HM']:.4f}"
        )
    lines.append("")
    lines.append("[best_family_representatives_for_audit_only]")
    lines.append(
        f"cw_rep={best['cw_rep']} budget_rep={best['budget_rep']} "
        f"scannet200_HM={best['scannet200_HM']:.4f} scannetpp_HM={best['scannetpp_HM']:.4f} "
        f"mean_HM={best['mean_HM']:.4f}"
    )
    lines.append("")
    lines.append("[top_variants]")
    for row in variants[:5]:
        lines.append(
            f"cw={row['cw_rep']} budget={row['budget_rep']} "
            f"scannet200_HM={row['scannet200_HM']:.4f} "
            f"scannetpp_HM={row['scannetpp_HM']:.4f} mean_HM={row['mean_HM']:.4f}"
        )
    lines.append("")
    lines.append("[canonical_rows]")
    for row in canonical["rows"]:
        lines.append(
            f"{row['dataset']} {row['split']} family={row['router_family']} "
            f"router={row['router_selected']} collapsed={row['collapsed_method']} "
            f"HM={float(row['HM']):.4f} Base={float(row['Base']):.4f} Novel={float(row['Novel']):.4f}"
        )
    lines.append("")
    lines.append(f"WROTE {csv_path}")
    lines.append(f"WROTE {detail_path}")
    text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
