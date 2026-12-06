#!/usr/bin/env python3
"""Leave-one sanity check for dataset-agnostic feature router rules."""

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


def mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v2_feature_only_offline.py"))
    parse_metrics = helper["parse_metrics"]
    parse_features = helper["parse_features"]
    DATASETS = helper["DATASETS"]
    SPLITS = helper["SPLITS"]
    CANDIDATES = helper["CANDIDATES"]
    metrics = parse_metrics(ROOT)
    features = parse_features(ROOT)
    keys = [(ds, sp) for ds in DATASETS for sp in SPLITS]

    def oracle(ds, sp):
        available = [m for m in CANDIDATES if (ds, sp, m) in metrics]
        return max(available, key=lambda m: metrics[(ds, sp, m)]["HM"])

    oracle_family = {key: family(oracle(*key)) for key in keys}

    configs = []
    for low_base in (0.675, 0.685, 0.695):
        for low_support in (1.8, 1.9, 2.0):
            for high_base in (0.770, 0.780, 0.790):
                for high_support in (3.15, 3.25, 3.35):
                    for mid_support in (2.4, 2.5, 2.6):
                        for budget_bias in (4, 5):
                            configs.append((low_base, low_support, high_base, high_support, mid_support, budget_bias))

    def choose(feat, cfg):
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

    lines = []
    lines.append("router_leave_one_sanity_20260527")
    lines.append("For each held-out split, choose thresholds using only the other 9 splits.")
    lines.append("No policy uses dataset name or split id.\n")

    heldout_rows = []
    for held in keys:
        train_keys = [key for key in keys if key != held]
        scored = []
        for cfg in configs:
            rows = []
            for key in train_keys:
                method = choose(features[key], cfg)
                metric = metrics[(key[0], key[1], method)]
                rows.append({"key": key, "method": method, "family": family(method), **metric})
            fam_acc = sum(1 for row in rows if row["family"] == oracle_family[row["key"]])
            hm_mean = mean(rows, "HM")
            hm_min = min(row["HM"] for row in rows)
            scored.append((fam_acc, hm_mean, hm_min, cfg))
        scored.sort(reverse=True)
        fam_acc, hm_mean, hm_min, cfg = scored[0]
        method = choose(features[held], cfg)
        metric = metrics[(held[0], held[1], method)]
        best = oracle(*held)
        best_metric = metrics[(held[0], held[1], best)]
        heldout_rows.append({
            "dataset": held[0],
            "split": held[1],
            "chosen": method,
            "chosen_hm": metric["HM"],
            "oracle": best,
            "oracle_hm": best_metric["HM"],
            "gap": metric["HM"] - best_metric["HM"],
            "train_family_acc": fam_acc,
            "train_hm_mean": hm_mean,
            "train_hm_min": hm_min,
            "cfg": cfg,
        })

    exact = sum(1 for row in heldout_rows if row["chosen"] == row["oracle"])
    family_exact = sum(1 for row in heldout_rows if family(row["chosen"]) == family(row["oracle"]))
    avg_gap = mean(heldout_rows, "gap")
    lines.append(f"heldout_exact_method={exact}/10")
    lines.append(f"heldout_exact_family={family_exact}/10")
    lines.append(f"heldout_avg_gap={avg_gap:+.4f}\n")

    for row in heldout_rows:
        lines.append(
            f"{row['dataset']} {row['split']} choose={row['chosen']} HM={row['chosen_hm']:.4f} "
            f"oracle={row['oracle']} oracleHM={row['oracle_hm']:.4f} gap={row['gap']:+.4f} "
            f"train_family_acc={row['train_family_acc']}/9 trainHM={row['train_hm_mean']:.4f}"
        )

    for dataset in DATASETS:
        rows = [row for row in heldout_rows if row["dataset"] == dataset]
        lines.append(
            f"\n{dataset} heldout_router_HM={mean(rows, 'chosen_hm'):.4f} "
            f"heldout_oracle_HM={mean(rows, 'oracle_hm'):.4f} "
            f"gap={mean(rows, 'gap'):+.4f}"
        )

    out = os.path.join(ROOT, "logs", "offline_router_analysis", "summary_router_leave_one_sanity_20260527.txt")
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
