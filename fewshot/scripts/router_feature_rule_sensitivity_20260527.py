#!/usr/bin/env python3
"""Sensitivity check for dataset-agnostic eval-time router rules."""

from __future__ import annotations

import itertools
import os
import runpy


ROOT = "/duqifei/duqifei/fewshot"


def load_helpers():
    path = os.path.join(ROOT, "scripts", "legal_router_v2_feature_only_offline.py")
    ns = runpy.run_path(path)
    return ns


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def main() -> int:
    ns = load_helpers()
    parse_metrics = ns["parse_metrics"]
    parse_features = ns["parse_features"]
    DATASETS = ns["DATASETS"]
    SPLITS = ns["SPLITS"]
    CANDIDATES = ns["CANDIDATES"]

    metrics = parse_metrics(ROOT)
    features = parse_features(ROOT)

    def oracle(ds, sp):
        methods = [m for m in CANDIDATES if (ds, sp, m) in metrics]
        return max(methods, key=lambda m: metrics[(ds, sp, m)]["HM"])

    oracle_family = {(ds, sp): family(oracle(ds, sp)) for ds in DATASETS for sp in SPLITS}

    lines = []
    lines.append("router_feature_rule_sensitivity_20260527")
    lines.append("All policies below are dataset-agnostic and use only feature thresholds.\n")

    configs = []
    for low_base in (0.675, 0.685, 0.695):
        for low_support in (1.8, 1.9, 2.0):
            for high_base in (0.770, 0.780, 0.790):
                for high_support in (3.15, 3.25, 3.35):
                    for mid_support in (2.4, 2.5, 2.6):
                        for budget_bias in (4, 5):
                            configs.append((low_base, low_support, high_base, high_support, mid_support, budget_bias))

    survivors = []
    for cfg in configs:
        low_base, low_support, high_base, high_support, mid_support, budget_bias = cfg

        def choose(feat):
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

        rows = []
        for ds in DATASETS:
            for sp in SPLITS:
                method = choose(features[(ds, sp)])
                metric = metrics[(ds, sp, method)]
                rows.append({"dataset": ds, "split": sp, "method": method, "family": family(method), **metric})
        acc = sum(1 for r in rows if r["family"] == oracle_family[(r["dataset"], r["split"])])
        hm200 = mean([r for r in rows if r["dataset"] == "scannet200"], "HM")
        hmpp = mean([r for r in rows if r["dataset"] == "scannetpp"], "HM")
        if hm200 >= 0.4445 and hmpp >= 0.3210 and acc >= 7:
            survivors.append((hm200, hmpp, acc, cfg, rows))

    survivors.sort(key=lambda x: (x[0] + x[1], x[2]), reverse=True)
    lines.append(f"tested_configs={len(configs)} pass_configs={len(survivors)}")
    for rank, (hm200, hmpp, acc, cfg, rows) in enumerate(survivors[:20], start=1):
        low_base, low_support, high_base, high_support, mid_support, budget_bias = cfg
        lines.append(
            f"rank={rank} hm200={hm200:.4f} hmpp={hmpp:.4f} family_acc={acc}/10 "
            f"low_base={low_base:.3f} low_support={low_support:.2f} high_base={high_base:.3f} "
            f"high_support={high_support:.2f} mid_support={mid_support:.2f} budget_bias={budget_bias}"
        )
        lines.append(
            "  methods="
            + ", ".join(f"{r['dataset']}:{r['split']}:{r['method']}" for r in rows)
        )

    out = os.path.join(ROOT, "logs", "offline_router_analysis", "summary_router_feature_rule_sensitivity_20260527.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
