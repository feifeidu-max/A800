#!/usr/bin/env python3
"""Cross-dataset transfer sanity check for feature-only router rules.

This script is intentionally eval-only.  It tunes shared feature thresholds on
one dataset's five splits, then applies the same rule family to the other
dataset.  No policy is allowed to branch on dataset name or split id.
"""

from __future__ import annotations

import os
import runpy
from statistics import median


ROOT = "/duqifei/duqifei/fewshot"


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def configs() -> list[tuple[float, float, float, float, float, int]]:
    out = []
    for low_base in (0.675, 0.685, 0.695):
        for low_support in (1.8, 1.9, 2.0):
            for high_base in (0.770, 0.780, 0.790):
                for high_support in (3.15, 3.25, 3.35):
                    for mid_support in (2.4, 2.5, 2.6):
                        for budget_bias in (4, 5):
                            out.append(
                                (
                                    low_base,
                                    low_support,
                                    high_base,
                                    high_support,
                                    mid_support,
                                    budget_bias,
                                )
                            )
    return out


def choose(feat: dict[str, float], cfg: tuple[float, float, float, float, float, int]) -> str:
    low_base, low_support, high_base, high_support, mid_support, budget_bias = cfg
    base = feat["base_win_ratio"]
    supp = feat["support_margin_mean"]
    bias = feat["bias_active"]
    if base < low_base:
        return "v3U"
    if supp < low_support:
        return "BudgetCW_top2"
    if base > high_base:
        return "CW_0.50"
    if supp > high_support:
        return "CW_0.10"
    if supp < mid_support:
        return "v3U"
    if bias >= budget_bias:
        return "BudgetCW_top3"
    return "CW_0.50"


def cfg_desc(cfg: tuple[float, float, float, float, float, int]) -> str:
    low_base, low_support, high_base, high_support, mid_support, budget_bias = cfg
    return (
        f"low_base={low_base:.3f} low_support={low_support:.2f} "
        f"high_base={high_base:.3f} high_support={high_support:.2f} "
        f"mid_support={mid_support:.2f} budget_bias={budget_bias}"
    )


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v2_feature_only_offline.py"))
    parse_metrics = helper["parse_metrics"]
    parse_features = helper["parse_features"]
    data_sets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]

    metrics = parse_metrics(ROOT)
    features = parse_features(ROOT)
    cfgs = configs()

    def oracle(dataset: str, split: str) -> str:
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    def eval_cfg(dataset: str, cfg: tuple[float, float, float, float, float, int]) -> dict:
        rows = []
        for split in splits:
            method = choose(features[(dataset, split)], cfg)
            metric = metrics[(dataset, split, method)]
            best = oracle(dataset, split)
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "method": method,
                    "family": family(method),
                    "oracle": best,
                    "oracle_family": family(best),
                    **metric,
                }
            )
        return {
            "rows": rows,
            "hm": mean(rows, "HM"),
            "miou": mean(rows, "mIoU"),
            "base": mean(rows, "Base"),
            "novel": mean(rows, "Novel"),
            "family_acc": sum(1 for row in rows if row["family"] == row["oracle_family"]),
            "exact_acc": sum(1 for row in rows if row["method"] == row["oracle"]),
        }

    lines = []
    lines.append("router_cross_dataset_transfer_sanity_20260527")
    lines.append("Thresholds are selected on one dataset, then transferred to the other.")
    lines.append("All candidate policies use the same feature-only rule template.")
    lines.append("No candidate policy branches on dataset name or split id.\n")

    fixed_cfg = (0.685, 1.90, 0.780, 3.25, 2.50, 5)
    lines.append("[fixed_route11_policy]")
    for dataset in data_sets:
        result = eval_cfg(dataset, fixed_cfg)
        methods = ", ".join(f"{row['split']}:{row['method']}" for row in result["rows"])
        lines.append(
            f"{dataset} mIoU={result['miou']:.4f} Base={result['base']:.4f} "
            f"Novel={result['novel']:.4f} HM={result['hm']:.4f} "
            f"exact={result['exact_acc']}/5 family={result['family_acc']}/5 methods={methods}"
        )

    lines.append("\n[cross_dataset_transfer]")
    for train_dataset in data_sets:
        transfer_dataset = [dataset for dataset in data_sets if dataset != train_dataset][0]
        scored = []
        for cfg in cfgs:
            train = eval_cfg(train_dataset, cfg)
            transfer = eval_cfg(transfer_dataset, cfg)
            scored.append(
                {
                    "cfg": cfg,
                    "train": train,
                    "transfer": transfer,
                }
            )

        scored.sort(
            key=lambda item: (
                item["train"]["family_acc"],
                item["train"]["hm"],
                item["train"]["novel"],
                item["train"]["exact_acc"],
            ),
            reverse=True,
        )
        best = scored[0]
        best_family = best["train"]["family_acc"]
        best_hm = best["train"]["hm"]
        robust = [
            item
            for item in scored
            if item["train"]["family_acc"] == best_family and item["train"]["hm"] >= best_hm - 0.0005
        ]
        transfer_hms = [item["transfer"]["hm"] for item in robust]
        transfer_family = [item["transfer"]["family_acc"] for item in robust]
        transfer_exact = [item["transfer"]["exact_acc"] for item in robust]

        lines.append(f"\ntrain={train_dataset} transfer={transfer_dataset}")
        lines.append(
            f"selected_cfg {cfg_desc(best['cfg'])} "
            f"train_HM={best['train']['hm']:.4f} train_family={best['train']['family_acc']}/5 "
            f"transfer_HM={best['transfer']['hm']:.4f} transfer_family={best['transfer']['family_acc']}/5 "
            f"transfer_exact={best['transfer']['exact_acc']}/5"
        )
        methods = ", ".join(f"{row['split']}:{row['method']}" for row in best["transfer"]["rows"])
        lines.append(
            f"transfer_metrics mIoU={best['transfer']['miou']:.4f} "
            f"Base={best['transfer']['base']:.4f} Novel={best['transfer']['novel']:.4f} "
            f"HM={best['transfer']['hm']:.4f} methods={methods}"
        )
        lines.append(
            f"near_tie_configs={len(robust)} transfer_HM_min/median/max="
            f"{min(transfer_hms):.4f}/{median(transfer_hms):.4f}/{max(transfer_hms):.4f} "
            f"transfer_family_min/max={min(transfer_family)}/5/{max(transfer_family)}/5 "
            f"transfer_exact_min/max={min(transfer_exact)}/5/{max(transfer_exact)}/5"
        )

    out = os.path.join(
        ROOT,
        "logs",
        "offline_router_analysis",
        "summary_router_cross_dataset_transfer_sanity_20260527.txt",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
