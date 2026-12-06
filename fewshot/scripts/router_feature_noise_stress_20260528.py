#!/usr/bin/env python3
"""Route13 P0-C: feature-noise stress test for the label-free router.

The test perturbs only label-free diagnostic features and replays the router.
It measures whether the decision family and HM survive small query/support
feature noise without using labels, IoU, dataset-specific rules, or split ids.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import runpy
from collections import defaultdict


ROOT = "/duqifei/duqifei/fewshot"
DATASETS = ("scannet200", "scannetpp")
SPLITS = ("regis1", "regis2", "regis3", "regis4", "regis5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT)
    parser.add_argument(
        "--diag-dir",
        default=os.path.join(ROOT, "logs", "offline_router_analysis", "label_free_router_diag_lowquery_even_b12"),
    )
    parser.add_argument("--diag-tag", default="label_free_router_lowquery_even_b12_seed20260529_20260528")
    parser.add_argument("--out-prefix", default="route13_p0c_feature_noise_stress_20260528")
    parser.add_argument("--n-trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260528)
    return parser.parse_args()


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def choose(feat: dict[str, float]) -> str:
    base = feat["base_win_ratio"]
    supp = feat["support_margin_mean"]
    neg = feat["support_negative_count"]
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


def choose_family_collapse(feat: dict[str, float]) -> str:
    representatives = {"v3U": "v3U", "CW": "CW_0.50", "BudgetCW": "BudgetCW_top2"}
    return representatives[family(choose(feat))]


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / max(1, len(rows))


def load_features(diag_dir: str, diag_tag: str) -> dict[tuple[str, str], dict[str, float]]:
    features: dict[tuple[str, str], dict[str, float]] = {}
    for dataset in DATASETS:
        for split in SPLITS:
            path = os.path.join(diag_dir, f"{dataset}_{split}_{diag_tag}.label_free_diag.json")
            diag = json.load(open(path, encoding="utf-8"))
            features[(dataset, split)] = {
                "base_win_ratio": float(diag["val_logit_summary"]["base_win_ratio"]),
                "support_margin_mean": float(diag["support_summary"]["support_margin_mean"]),
                "support_negative_count": float(diag["support_summary"]["support_negative_count"]),
            }
    return features


def perturb(feat: dict[str, float], base_noise: float, margin_noise: float, neg_noise: int) -> dict[str, float]:
    out = dict(feat)
    out["base_win_ratio"] = max(0.0, min(1.0, out["base_win_ratio"] + random.uniform(-base_noise, base_noise)))
    out["support_margin_mean"] = out["support_margin_mean"] + random.uniform(-margin_noise, margin_noise)
    if neg_noise:
        out["support_negative_count"] = max(
            0.0,
            out["support_negative_count"] + random.choice([-neg_noise, 0, neg_noise]),
        )
    return out


def dataset_means(rows: list[dict]) -> dict[str, dict[str, float]]:
    means = {}
    for dataset in DATASETS:
        ds_rows = [row for row in rows if row["dataset"] == dataset]
        means[dataset] = {
            "mIoU": mean(ds_rows, "mIoU"),
            "Base": mean(ds_rows, "Base"),
            "Novel": mean(ds_rows, "Novel"),
            "HM": mean(ds_rows, "HM"),
        }
    return means


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    helper = runpy.run_path(os.path.join(args.root, "scripts", "legal_router_v3_label_free_offline.py"))
    metrics = helper["parse_metrics"](args.root)
    features = load_features(args.diag_dir, args.diag_tag)

    clean_exact = {(dataset, split): choose(features[(dataset, split)]) for dataset in DATASETS for split in SPLITS}
    clean_family = {(dataset, split): family(clean_exact[(dataset, split)]) for dataset in DATASETS for split in SPLITS}

    def eval_policy(methods: dict[tuple[str, str], str]) -> list[dict]:
        rows = []
        for dataset in DATASETS:
            for split in SPLITS:
                method = methods[(dataset, split)]
                rows.append({"dataset": dataset, "split": split, "method": method, **metrics[(dataset, split, method)]})
        return rows

    clean_exact_rows = eval_policy(clean_exact)
    clean_exact_means = dataset_means(clean_exact_rows)
    clean_collapse_methods = {(dataset, split): choose_family_collapse(features[(dataset, split)]) for dataset in DATASETS for split in SPLITS}
    clean_collapse_means = dataset_means(eval_policy(clean_collapse_methods))

    levels = [
        (0.002, 0.03, 0),
        (0.005, 0.05, 0),
        (0.010, 0.10, 1),
    ]
    out_dir = os.path.join(args.root, "logs", "offline_router_analysis")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{args.out_prefix}_trials.csv")
    summary_path = os.path.join(out_dir, f"summary_{args.out_prefix}.txt")

    fieldnames = [
        "level",
        "trial",
        "base_noise",
        "margin_noise",
        "neg_noise",
        "router",
        "exact_stability",
        "family_stability",
        "scannet200_HM",
        "scannetpp_HM",
        "mean_HM",
        "worst_changed_split",
    ]
    aggregate: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for level_idx, (base_noise, margin_noise, neg_noise) in enumerate(levels, start=1):
            level = f"b{base_noise:.3f}_m{margin_noise:.2f}_n{neg_noise}"
            for trial in range(args.n_trials):
                noisy_features = {
                    key: perturb(feat, base_noise, margin_noise, neg_noise)
                    for key, feat in features.items()
                }
                exact_methods = {key: choose(feat) for key, feat in noisy_features.items()}
                family_methods = {key: choose_family_collapse(feat) for key, feat in noisy_features.items()}

                for router_name, methods in (("exact", exact_methods), ("family_collapse", family_methods)):
                    rows = eval_policy(methods)
                    means = dataset_means(rows)
                    exact_stab = sum(1 for key, method in methods.items() if method == clean_exact[key]) / 10.0
                    fam_stab = sum(1 for key, method in methods.items() if family(method) == clean_family[key]) / 10.0
                    changed = [f"{dataset}:{split}:{clean_exact[(dataset, split)]}->{methods[(dataset, split)]}" for dataset, split in methods if methods[(dataset, split)] != clean_exact[(dataset, split)]]
                    record = {
                        "level": level,
                        "trial": trial,
                        "base_noise": base_noise,
                        "margin_noise": margin_noise,
                        "neg_noise": neg_noise,
                        "router": router_name,
                        "exact_stability": exact_stab,
                        "family_stability": fam_stab,
                        "scannet200_HM": means["scannet200"]["HM"],
                        "scannetpp_HM": means["scannetpp"]["HM"],
                        "mean_HM": (means["scannet200"]["HM"] + means["scannetpp"]["HM"]) / 2,
                        "worst_changed_split": ";".join(changed[:3]),
                    }
                    aggregate[(level, router_name)].append(record)
                    writer.writerow(record)

    lines = [
        args.out_prefix,
        f"diag_tag={args.diag_tag}",
        f"n_trials={args.n_trials} seed={args.seed}",
        "uses_dataset_identity=False uses_split_identity=False uses_labels_or_iou=False",
        "",
        "[clean_exact]",
        f"scannet200 HM={clean_exact_means['scannet200']['HM']:.4f}",
        f"scannetpp HM={clean_exact_means['scannetpp']['HM']:.4f}",
        "[clean_family_collapse]",
        f"scannet200 HM={clean_collapse_means['scannet200']['HM']:.4f}",
        f"scannetpp HM={clean_collapse_means['scannetpp']['HM']:.4f}",
        "",
    ]
    for (level, router_name), records in sorted(aggregate.items()):
        fam_stab = mean(records, "family_stability")
        exact_stab = mean(records, "exact_stability")
        hm200 = mean(records, "scannet200_HM")
        hmpp = mean(records, "scannetpp_HM")
        min200 = min(float(row["scannet200_HM"]) for row in records)
        minpp = min(float(row["scannetpp_HM"]) for row in records)
        drop200 = clean_exact_means["scannet200"]["HM"] - hm200
        drop_pp = clean_exact_means["scannetpp"]["HM"] - hmpp
        lines.append(
            f"[{level} {router_name}] exact_stability={exact_stab:.3f} family_stability={fam_stab:.3f} "
            f"scannet200_meanHM={hm200:.4f} minHM={min200:.4f} drop={drop200:+.4f} "
            f"scannetpp_meanHM={hmpp:.4f} minHM={minpp:.4f} drop={drop_pp:+.4f}"
        )
    lines.extend(["", f"WROTE {csv_path}"])
    text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
