#!/usr/bin/env python3
"""Mechanism-level Base/Novel delta audit for Route11 router decisions."""

from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--out-prefix", default="router_mechanism_delta_audit_20260527")
    return parser.parse_args()


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def load_router_rows(root: str, rel_path: str) -> dict[tuple[str, str], dict[str, str]]:
    path = rel_path if os.path.isabs(rel_path) else os.path.join(root, rel_path)
    with open(path, newline="", encoding="utf-8") as handle:
        return {
            (row["dataset"], row["split"]): row
            for row in csv.DictReader(handle)
        }


def mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def main() -> int:
    args = parse_args()
    helper = runpy.run_path(os.path.join(args.root, "scripts", "legal_router_v3_label_free_offline.py"))
    metrics = helper["parse_metrics"](args.root)
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]
    router = load_router_rows(args.root, args.router_table)

    rows = []
    for dataset in datasets:
        for split in splits:
            selected = router[(dataset, split)]["selected_method"]
            selected_family = family(selected)
            selected_metric = metrics[(dataset, split, selected)]
            other_methods = [
                method
                for method in candidates
                if (dataset, split, method) in metrics and family(method) != selected_family
            ]
            best_other = max(other_methods, key=lambda method: metrics[(dataset, split, method)]["HM"])
            best_other_metric = metrics[(dataset, split, best_other)]
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "selected": selected,
                    "selected_family": selected_family,
                    "best_other": best_other,
                    "best_other_family": family(best_other),
                    "delta_HM": selected_metric["HM"] - best_other_metric["HM"],
                    "delta_Base": selected_metric["Base"] - best_other_metric["Base"],
                    "delta_Novel": selected_metric["Novel"] - best_other_metric["Novel"],
                    "selected_HM": selected_metric["HM"],
                    "selected_Base": selected_metric["Base"],
                    "selected_Novel": selected_metric["Novel"],
                    "best_other_HM": best_other_metric["HM"],
                    "best_other_Base": best_other_metric["Base"],
                    "best_other_Novel": best_other_metric["Novel"],
                }
            )

    out_dir = os.path.join(args.root, "logs", "offline_router_analysis")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{args.out_prefix}_rows.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_path = os.path.join(out_dir, f"summary_{args.out_prefix}.txt")
    lines = []
    lines.append(args.out_prefix)
    lines.append("Purpose: attribute router value to mechanism families and Base/Novel trade-offs.")
    lines.append("Comparison: selected family vs best action from any other family.")
    lines.append("")
    lines.append("[per_split_delta]")
    for row in rows:
        lines.append(
            f"{row['dataset']} {row['split']} {row['selected_family']}({row['selected']}) "
            f"vs {row['best_other_family']}({row['best_other']}): "
            f"dHM={row['delta_HM']:+.4f} dBase={row['delta_Base']:+.4f} dNovel={row['delta_Novel']:+.4f}"
        )
    lines.append("")
    lines.append("[by_selected_family]")
    for fam in ("v3U", "CW", "BudgetCW"):
        fam_rows = [row for row in rows if row["selected_family"] == fam]
        if not fam_rows:
            continue
        lines.append(
            f"{fam} n={len(fam_rows)} mean_dHM={mean([r['delta_HM'] for r in fam_rows]):+.4f} "
            f"mean_dBase={mean([r['delta_Base'] for r in fam_rows]):+.4f} "
            f"mean_dNovel={mean([r['delta_Novel'] for r in fam_rows]):+.4f}"
        )
    lines.append("")
    lines.append("[readout]")
    lines.append(
        "A mechanism is valuable when dHM remains positive against the strongest other family; "
        "Base/Novel deltas show whether it protects base evidence or recovers novel evidence."
    )
    lines.append(f"WROTE {csv_path}")
    text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
