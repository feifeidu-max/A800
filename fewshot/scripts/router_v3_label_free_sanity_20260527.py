#!/usr/bin/env python3
"""Leave-one and cross-dataset sanity checks for label-free router v3."""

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
                        for neg_count in (4, 5):
                            out.append(
                                (
                                    low_base,
                                    low_support,
                                    high_base,
                                    high_support,
                                    mid_support,
                                    neg_count,
                                )
                            )
    return out


def choose(feat: dict[str, float], cfg: tuple[float, float, float, float, float, int]) -> str:
    low_base, low_support, high_base, high_support, mid_support, neg_count = cfg
    base = feat["base_win_ratio"]
    supp = feat["support_margin_mean"]
    neg = feat["support_negative_count"]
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
    if neg >= neg_count:
        return "BudgetCW_top3"
    return "CW_0.50"


def cfg_desc(cfg: tuple[float, float, float, float, float, int]) -> str:
    low_base, low_support, high_base, high_support, mid_support, neg_count = cfg
    return (
        f"low_base={low_base:.3f} low_support={low_support:.2f} "
        f"high_base={high_base:.3f} high_support={high_support:.2f} "
        f"mid_support={mid_support:.2f} support_negative_count={neg_count}"
    )


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v3_label_free_offline.py"))
    parse_metrics = helper["parse_metrics"]
    parse_features = helper["parse_features"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]

    metrics = parse_metrics(ROOT)
    features = parse_features(ROOT)
    keys = [(dataset, split) for dataset in datasets for split in splits]
    cfgs = configs()

    def oracle(dataset: str, split: str) -> str:
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    oracle_family = {key: family(oracle(*key)) for key in keys}

    def eval_cfg(eval_keys: list[tuple[str, str]], cfg: tuple[float, float, float, float, float, int]) -> dict:
        rows = []
        for key in eval_keys:
            method = choose(features[key], cfg)
            metric = metrics[(key[0], key[1], method)]
            best = oracle(*key)
            rows.append(
                {
                    "key": key,
                    "dataset": key[0],
                    "split": key[1],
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
    lines.append("router_v3_label_free_sanity_20260527")
    lines.append("Rules use only support margins and unlabeled query logits.")
    lines.append("No dataset name, split id, validation/test labels, or IoU are policy inputs.\n")

    lines.append("[leave_one_split]")
    heldout_rows = []
    for held in keys:
        train_keys = [key for key in keys if key != held]
        scored = []
        for cfg in cfgs:
            train = eval_cfg(train_keys, cfg)
            scored.append((train["family_acc"], train["hm"], train["novel"], train["exact_acc"], cfg))
        scored.sort(reverse=True)
        cfg = scored[0][-1]
        result = eval_cfg([held], cfg)["rows"][0]
        result["cfg"] = cfg
        result["gap"] = result["HM"] - metrics[(held[0], held[1], oracle(*held))]["HM"]
        heldout_rows.append(result)
        lines.append(
            f"{held[0]} {held[1]} choose={result['method']} HM={result['HM']:.4f} "
            f"oracle={result['oracle']} gap={result['gap']:+.4f} {cfg_desc(cfg)}"
        )
    lines.append(
        f"heldout_exact={sum(1 for row in heldout_rows if row['method'] == row['oracle'])}/10 "
        f"heldout_family={sum(1 for row in heldout_rows if row['family'] == row['oracle_family'])}/10 "
        f"heldout_avg_gap={mean(heldout_rows, 'gap'):+.4f}\n"
    )

    lines.append("[cross_dataset_transfer]")
    for train_dataset in datasets:
        transfer_dataset = [dataset for dataset in datasets if dataset != train_dataset][0]
        train_keys = [(train_dataset, split) for split in splits]
        transfer_keys = [(transfer_dataset, split) for split in splits]
        scored = []
        for cfg in cfgs:
            train = eval_cfg(train_keys, cfg)
            transfer = eval_cfg(transfer_keys, cfg)
            scored.append((train["family_acc"], train["hm"], train["novel"], train["exact_acc"], cfg, train, transfer))
        scored.sort(reverse=True)
        best = scored[0]
        _, best_hm, _, _, best_cfg, train, transfer = best
        near = [
            item
            for item in scored
            if item[0] == best[0] and item[1] >= best_hm - 0.0005
        ]
        near_transfer_hm = [item[-1]["hm"] for item in near]
        methods = ", ".join(f"{row['split']}:{row['method']}" for row in transfer["rows"])
        lines.append(
            f"train={train_dataset} transfer={transfer_dataset} {cfg_desc(best_cfg)} "
            f"train_HM={train['hm']:.4f} train_family={train['family_acc']}/5 "
            f"transfer_mIoU={transfer['miou']:.4f} transfer_Base={transfer['base']:.4f} "
            f"transfer_Novel={transfer['novel']:.4f} transfer_HM={transfer['hm']:.4f} "
            f"transfer_family={transfer['family_acc']}/5 transfer_exact={transfer['exact_acc']}/5 "
            f"methods={methods}"
        )
        lines.append(
            f"  near_tie_configs={len(near)} transfer_HM_min/median/max="
            f"{min(near_transfer_hm):.4f}/{median(near_transfer_hm):.4f}/{max(near_transfer_hm):.4f}"
        )

    out = os.path.join(
        ROOT,
        "logs",
        "offline_router_analysis",
        "summary_router_v3_label_free_sanity_20260527.txt",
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
