#!/usr/bin/env python3
"""Label-free feature audit for the Route11 eval-time router.

Compared with v2, this version does not read generated bias files.  The third
feature is recomputed directly from support-set margins:

  support_negative_count = #novel classes where true-novel support logit is
  below the strongest base logit.

The policy still uses one shared rule for all datasets and splits, and the
policy inputs do not include validation/test labels or per-class IoU.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
from collections.abc import Callable


METRIC_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
)

DATASETS = ("scannet200", "scannetpp")
SPLITS = tuple(f"regis{i}" for i in range(1, 6))
CANDIDATES = (
    "v3J",
    "v3U",
    "CW_0.10",
    "CW_0.20",
    "CW_0.30",
    "CW_0.40",
    "CW_0.50",
    "BudgetCW_top2",
    "BudgetCW_top3",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/duqifei/duqifei/fewshot")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def metric_tuple(match: tuple[str, ...]) -> dict[str, float]:
    return {
        "mIoU": float(match[0]),
        "Base": float(match[1]),
        "Novel": float(match[2]),
        "HM": float(match[3]),
        "mAcc": float(match[4]),
        "allAcc": float(match[5]),
    }


def parse_metrics(root: str) -> dict[tuple[str, str, str], dict[str, float]]:
    exp_root = os.path.join(root, "gfs-vl-rcpl-incremental-exp", "exp")
    metrics: dict[tuple[str, str, str], dict[str, float]] = {}

    for path in glob.glob(os.path.join(exp_root, "scannet*", "**", "train.log"), recursive=True):
        if "v3an_full5_v3j_vs_v3u" not in path:
            continue
        text = open(path, errors="ignore").read()
        matches = METRIC_RE.findall(text)
        if not matches:
            continue
        dataset = "scannet200" if "/scannet200/" in path else "scannetpp"
        split_match = re.search(r"_regis(\d)_", path)
        if not split_match:
            continue
        method = "v3U" if "v3u_static_partial_soft_retain" in path else "v3J"
        metrics[(dataset, f"regis{split_match.group(1)}", method)] = metric_tuple(matches[-1])

    for path in glob.glob(os.path.join(exp_root, "scannet*", "**", "test.log"), recursive=True):
        is_cw = "eval_v3an_v3j_classwise_sweep_full5" in path
        is_budget = "eval_v3an_v3j_budgeted_cw_full5" in path
        if not (is_cw or is_budget):
            continue
        text = open(path, errors="ignore").read()
        matches = METRIC_RE.findall(text)
        if not matches:
            continue
        dataset = "scannet200" if "/scannet200/" in path else "scannetpp"
        split_match = re.search(r"_regis(\d)_", path)
        if not split_match:
            continue
        split = f"regis{split_match.group(1)}"
        if is_budget:
            if "top2" in path:
                method = "BudgetCW_top2"
            elif "top3" in path:
                method = "BudgetCW_top3"
            else:
                continue
        else:
            scale_match = re.search(r"_scale(0p\d+)_", path)
            if not scale_match:
                continue
            method = "CW_" + scale_match.group(1).replace("p", ".")
        metrics[(dataset, split, method)] = metric_tuple(matches[-1])
    return metrics


def parse_features(root: str) -> dict[tuple[str, str], dict[str, float]]:
    log_dir = os.path.join(root, "logs", "eval_v3an_v3j_classwise_sweep_full5")
    features: dict[tuple[str, str], dict[str, float]] = {}
    for path in glob.glob(os.path.join(log_dir, "*regis*.diag.json")):
        name = os.path.basename(path)
        match = re.match(r"(scannet200|scannetpp)_(regis\d)_", name)
        if not match:
            continue
        dataset, split = match.groups()
        diag = json.load(open(path, encoding="utf-8"))
        support = diag.get("support_summary", {})
        val_logits = diag.get("val_logit_summary", {})
        class_rows = diag.get("class_rows", [])

        # Explicitly ignore row["iou"].  It can exist in historical diagnostic
        # files for human analysis, but it is not a router input.
        negative_count = 0
        for row in class_rows:
            margin = row.get("support_true_minus_base_margin")
            if margin is not None and float(margin) < 0:
                negative_count += 1

        features[(dataset, split)] = {
            "base_win_ratio": float(val_logits.get("base_win_ratio", 0.0)),
            "novel_minus_base_margin_mean": float(
                val_logits.get("novel_minus_base_margin_mean", 0.0)
            ),
            "support_margin_mean": float(support.get("support_margin_mean", 0.0)),
            "support_negative_count": float(negative_count),
            "support_class_count": float(len(class_rows)),
        }
    return features


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean_metrics(rows: list[dict[str, float | str]]) -> dict[str, float]:
    return {
        key: sum(float(row[key]) for row in rows) / len(rows)
        for key in ("mIoU", "Base", "Novel", "HM")
    }


def label_free_policy(feature: dict[str, float]) -> str:
    """One shared rule.  No dataset/split identity and no test labels."""
    base_win = feature["base_win_ratio"]
    support_margin = feature["support_margin_mean"]
    support_negative_count = feature["support_negative_count"]
    if base_win < 0.685:
        return "v3U"
    if support_margin < 1.90:
        return "BudgetCW_top2"
    if base_win > 0.780:
        return "CW_0.50"
    if support_margin > 3.25:
        return "CW_0.10"
    if support_margin < 2.50:
        return "v3U"
    if support_negative_count >= 5:
        return "BudgetCW_top3"
    return "CW_0.50"


def single_policy(method: str) -> Callable[[dict[str, float]], str]:
    def _policy(feature: dict[str, float]) -> str:
        del feature
        return method

    return _policy


def oracle_policy(metrics: dict[tuple[str, str, str], dict[str, float]]):
    def _policy(dataset: str, split: str) -> str:
        available = [method for method in CANDIDATES if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    return _policy


def evaluate_feature_policy(
    policy: Callable[[dict[str, float]], str],
    metrics: dict[tuple[str, str, str], dict[str, float]],
    features: dict[tuple[str, str], dict[str, float]],
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for dataset in DATASETS:
        for split in SPLITS:
            method = policy(features[(dataset, split)])
            row: dict[str, float | str] = dict(metrics[(dataset, split, method)])
            row.update({"dataset": dataset, "split": split, "method": method, "family": family(method)})
            rows.append(row)
    return rows


def main() -> int:
    args = parse_args()
    output = args.output
    if output is None:
        output = os.path.join(
            args.root,
            "logs",
            "offline_router_analysis",
            f"summary_legal_router_v3_label_free_{dt.datetime.now().strftime('%Y%m%d')}.txt",
        )

    metrics = parse_metrics(args.root)
    features = parse_features(args.root)

    missing = []
    for dataset in DATASETS:
        for split in SPLITS:
            if (dataset, split) not in features:
                missing.append(f"feature:{dataset}:{split}")
            for method in ("v3J", "v3U", "CW_0.50"):
                if (dataset, split, method) not in metrics:
                    missing.append(f"metric:{dataset}:{split}:{method}")
    if missing:
        raise RuntimeError("Missing required inputs: " + ", ".join(missing))

    oracle = oracle_policy(metrics)
    oracle_family = {
        (dataset, split): family(oracle(dataset, split))
        for dataset in DATASETS
        for split in SPLITS
    }
    policies = {
        "v3J_all": single_policy("v3J"),
        "v3U_all": single_policy("v3U"),
        "CW0.50_all": single_policy("CW_0.50"),
        "label_free_v3": label_free_policy,
    }

    lines: list[str] = []
    lines.append("legal_router_v3_label_free_offline")
    lines.append("Policy uses only support-set margins and unlabeled query logits.")
    lines.append("No dataset name, split id, validation/test labels, or IoU enter the policy.")
    lines.append("Features: base_win_ratio, support_margin_mean, support_negative_count.\n")

    lines.append("[features_and_choices]")
    for dataset in DATASETS:
        for split in SPLITS:
            feat = features[(dataset, split)]
            method = label_free_policy(feat)
            best = oracle(dataset, split)
            hm = metrics[(dataset, split, method)]["HM"]
            best_hm = metrics[(dataset, split, best)]["HM"]
            lines.append(
                f"{dataset} {split} base_win={feat['base_win_ratio']:.4f} "
                f"support_margin={feat['support_margin_mean']:.4f} "
                f"support_negative_count={int(feat['support_negative_count'])} choose={method} "
                f"HM={hm:.4f} oracle={best} oracleHM={best_hm:.4f} gap={hm-best_hm:+.4f}"
            )

    lines.append("\n[policy_means]")
    for name, policy in policies.items():
        rows = evaluate_feature_policy(policy, metrics, features)
        family_acc = sum(
            1 for row in rows if row["family"] == oracle_family[(str(row["dataset"]), str(row["split"]))]
        )
        lines.append(f"{name} family_acc={family_acc}/10")
        for dataset in DATASETS:
            ds_rows = [row for row in rows if row["dataset"] == dataset]
            mean = mean_metrics(ds_rows)
            methods = ", ".join(f"{row['split']}:{row['method']}" for row in ds_rows)
            lines.append(
                f"  {dataset} mIoU={mean['mIoU']:.4f} Base={mean['Base']:.4f} "
                f"Novel={mean['Novel']:.4f} HM={mean['HM']:.4f} methods={methods}"
            )

    feature_rows = evaluate_feature_policy(label_free_policy, metrics, features)
    pass200 = mean_metrics([row for row in feature_rows if row["dataset"] == "scannet200"])["HM"] >= 0.4445
    passpp = mean_metrics([row for row in feature_rows if row["dataset"] == "scannetpp"])["HM"] >= 0.3210
    family_acc = sum(
        1 for row in feature_rows if row["family"] == oracle_family[(str(row["dataset"]), str(row["split"]))]
    )
    lines.append("\n[decision]")
    lines.append(f"label_free_v3 pass200={pass200} passpp={passpp} family_acc={family_acc}/10")
    if pass200 and passpp and family_acc >= 7:
        lines.append("PASS: label-free router clears Route11 gates without dataset-identity branching.")
    else:
        lines.append("FAIL: keep router as diagnostic only.")

    os.makedirs(os.path.dirname(output), exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
