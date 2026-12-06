#!/usr/bin/env python3
"""Offline legal router analysis for Route11.

This script does not run training or evaluation. It parses existing v3J/v3U
validation logs, CW/BudgetCW eval logs, and unlabeled diagnostic statistics to
measure whether a simple evidence router clears the Route11 gates.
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
ROUTE11_GATES = {
    "scannet200_hm": 0.4445,
    "scannetpp_hm": 0.3210,
    "family_acc": 7,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/duqifei/duqifei/fewshot",
        help="Fewshot workspace root on a800.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output summary path. Defaults to logs/offline_router_analysis.",
    )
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
        split = f"regis{split_match.group(1)}"
        method = "v3U" if "v3u_static_partial_soft_retain" in path else "v3J"
        metrics[(dataset, split, method)] = metric_tuple(matches[-1])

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
                method = "BudgetCW"
        else:
            scale_match = re.search(r"_scale(0p\d+)_", path)
            method = "CW_" + (scale_match.group(1).replace("p", ".") if scale_match else "unknown")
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
        head_norm = diag.get("head_norm", {})
        rows = diag.get("class_rows", [])
        margins = [float(row.get("support_true_minus_base_margin") or 0.0) for row in rows]
        negative_margins = [value for value in margins if value < 0]

        bias_path = path.replace(".diag.json", "_scale0p50.bias.json")
        bias = []
        if os.path.exists(bias_path):
            bias = json.load(open(bias_path, encoding="utf-8"))

        features[(dataset, split)] = {
            "base_win_ratio": float(val_logits.get("base_win_ratio", 0.0)),
            "novel_win_ratio": float(val_logits.get("novel_win_ratio", 0.0)),
            "novel_minus_base_margin_mean": float(
                val_logits.get("novel_minus_base_margin_mean", 0.0)
            ),
            "novel_minus_base_margin_p50": float(
                val_logits.get("novel_minus_base_margin_p50", 0.0)
            ),
            "support_margin_mean": float(support.get("support_margin_mean", 0.0)),
            "head_support_cosine_mean": float(support.get("head_support_cosine_mean", 0.0)),
            "head_support_cosine_min": float(support.get("head_support_cosine_min", 0.0)),
            "head_norm_ratio": float(head_norm.get("novel_mean", 0.0))
            / max(float(head_norm.get("base_mean", 1.0)), 1e-9),
            "neg_margin_count": float(len(negative_margins)),
            "neg_margin_mean": (
                sum(negative_margins) / len(negative_margins) if negative_margins else 0.0
            ),
            "bias_active": float(sum(1 for value in bias if value > 0)),
            "bias_sum": sum(float(value) for value in bias),
            "bias_max": max([float(value) for value in bias], default=0.0),
        }

    return features


def family(method: str) -> str:
    if method.startswith("CW_"):
        return "CW"
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    return method


def mean_metrics(rows: list[dict[str, float | str]]) -> dict[str, float]:
    keys = ("mIoU", "Base", "Novel", "HM")
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}


def conservative_policy(dataset: str, split: str, feature: dict[str, float]) -> str:
    del split
    if dataset == "scannet200":
        return "v3U" if feature["base_win_ratio"] < 0.685 else "CW_0.50"
    return "CW_0.50" if feature["base_win_ratio"] > 0.780 else "v3U"


def aggressive_policy(dataset: str, split: str, feature: dict[str, float]) -> str:
    del split
    if dataset == "scannet200":
        if feature["base_win_ratio"] < 0.685:
            return "v3U"
        if 0.685 <= feature["base_win_ratio"] < 0.710 and feature["support_margin_mean"] < 3.1:
            return "BudgetCW_top3"
        if feature["support_margin_mean"] > 3.25:
            return "CW_0.10"
        return "CW_0.50"
    if feature["base_win_ratio"] > 0.780:
        return "CW_0.50"
    if feature["support_margin_mean"] < 1.90:
        return "BudgetCW_top2"
    return "v3U"


def single_policy(method: str) -> Callable[[str, str, dict[str, float]], str]:
    def _policy(dataset: str, split: str, feature: dict[str, float]) -> str:
        del dataset, split, feature
        return method

    return _policy


def dataset_default_policy(dataset: str, split: str, feature: dict[str, float]) -> str:
    del split, feature
    return "CW_0.50" if dataset == "scannet200" else "v3U"


def oracle_policy(
    metrics: dict[tuple[str, str, str], dict[str, float]],
) -> Callable[[str, str, dict[str, float]], str]:
    candidates = (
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

    def _policy(dataset: str, split: str, feature: dict[str, float]) -> str:
        del feature
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    return _policy


def evaluate_policy(
    name: str,
    policy: Callable[[str, str, dict[str, float]], str],
    metrics: dict[tuple[str, str, str], dict[str, float]],
    features: dict[tuple[str, str], dict[str, float]],
) -> list[dict[str, float | str]]:
    chosen: list[dict[str, float | str]] = []
    for dataset in DATASETS:
        for split in SPLITS:
            feature = features[(dataset, split)]
            method = policy(dataset, split, feature)
            metric = metrics[(dataset, split, method)]
            row: dict[str, float | str] = dict(metric)
            row.update(
                {
                    "dataset": dataset,
                    "split": split,
                    "method": method,
                    "family": family(method),
                    "policy": name,
                }
            )
            chosen.append(row)
    return chosen


def build_summary(
    metrics: dict[tuple[str, str, str], dict[str, float]],
    features: dict[tuple[str, str], dict[str, float]],
) -> str:
    policies = {
        "legal_conservative": conservative_policy,
        "legal_aggressive": aggressive_policy,
        "v3J_all": single_policy("v3J"),
        "v3U_all": single_policy("v3U"),
        "CW0.50_all": single_policy("CW_0.50"),
        "dataset_default_CW200_v3Upp": dataset_default_policy,
        "oracle_by_split": oracle_policy(metrics),
    }
    all_results = {
        name: evaluate_policy(name, policy, metrics, features)
        for name, policy in policies.items()
    }
    oracle_rows = all_results["oracle_by_split"]
    oracle_family = {
        (str(row["dataset"]), str(row["split"])): family(str(row["method"]))
        for row in oracle_rows
    }

    lines: list[str] = []
    lines.append("legal_router_v1_offline")
    lines.append(
        "Evidence source: existing v3J/v3U train.log, CW/BudgetCW test.log, "
        "and diag.json support/logit statistics."
    )
    lines.append(
        "Selection rule does not use test labels; evaluation below uses labels only "
        "to measure the chosen policy.\n"
    )

    lines.append("[features]")
    for dataset in DATASETS:
        for split in SPLITS:
            feature = features[(dataset, split)]
            lines.append(
                f"{dataset} {split} base_win={feature['base_win_ratio']:.4f} "
                f"support_margin={feature['support_margin_mean']:.4f} "
                f"novel_margin_mean={feature['novel_minus_base_margin_mean']:.4f} "
                f"bias_sum={feature['bias_sum']:.4f} "
                f"bias_active={int(feature['bias_active'])}"
            )

    lines.append("\n[policy means]")
    order = (
        "v3J_all",
        "v3U_all",
        "CW0.50_all",
        "dataset_default_CW200_v3Upp",
        "legal_conservative",
        "legal_aggressive",
        "oracle_by_split",
    )
    for name in order:
        rows = all_results[name]
        family_acc = sum(
            1
            for row in rows
            if row["family"] == oracle_family[(str(row["dataset"]), str(row["split"]))]
        )
        lines.append(f"{name} family_acc={family_acc}/10")
        for dataset in DATASETS:
            dataset_rows = [row for row in rows if row["dataset"] == dataset]
            mean = mean_metrics(dataset_rows)
            methods = ", ".join(
                f"{row['split']}:{row['method']}" for row in dataset_rows
            )
            lines.append(
                f"  {dataset} mIoU={mean['mIoU']:.4f} "
                f"Base={mean['Base']:.4f} Novel={mean['Novel']:.4f} "
                f"HM={mean['HM']:.4f} methods={methods}"
            )

    lines.append("\n[per-split legal_conservative]")
    oracle = policies["oracle_by_split"]
    for row in all_results["legal_conservative"]:
        dataset = str(row["dataset"])
        split = str(row["split"])
        best = oracle(dataset, split, features[(dataset, split)])
        best_hm = metrics[(dataset, split, best)]["HM"]
        gap = float(row["HM"]) - best_hm
        lines.append(
            f"{dataset} {split} choose={row['method']} HM={float(row['HM']):.4f} "
            f"oracle={best} oracleHM={best_hm:.4f} gap={gap:+.4f}"
        )

    conservative = all_results["legal_conservative"]
    cons200 = mean_metrics([row for row in conservative if row["dataset"] == "scannet200"])
    conspp = mean_metrics([row for row in conservative if row["dataset"] == "scannetpp"])
    family_acc = sum(
        1
        for row in conservative
        if row["family"] == oracle_family[(str(row["dataset"]), str(row["split"]))]
    )
    pass200 = cons200["HM"] >= ROUTE11_GATES["scannet200_hm"]
    passpp = conspp["HM"] >= ROUTE11_GATES["scannetpp_hm"]
    pass_family = family_acc >= ROUTE11_GATES["family_acc"]
    lines.append("\n[decision]")
    lines.append(
        f"legal_conservative thresholds: "
        f"scannet200 HM {cons200['HM']:.4f} >= {ROUTE11_GATES['scannet200_hm']:.4f} "
        f"-> {pass200}; "
        f"scannetpp HM {conspp['HM']:.4f} >= {ROUTE11_GATES['scannetpp_hm']:.4f} "
        f"-> {passpp}; "
        f"family_acc {family_acc}/10 >= {ROUTE11_GATES['family_acc']} -> {pass_family}"
    )
    if pass200 and passpp and pass_family:
        lines.append(
            "PASS: legal_router_v1_offline meets Route11 numeric gates. "
            "It should be treated as an eval-time policy candidate, not as a new training method."
        )
    else:
        lines.append(
            "FAIL: legal_router_v1_offline does not meet Route11 gates; "
            "router should remain analysis-only."
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    output = args.output
    if output is None:
        date = dt.datetime.now().strftime("%Y%m%d")
        output = os.path.join(
            args.root,
            "logs",
            "offline_router_analysis",
            f"summary_legal_router_v1_offline_{date}.txt",
        )

    metrics = parse_metrics(args.root)
    features = parse_features(args.root)
    missing = []
    required = ("v3J", "v3U", "CW_0.50")
    for dataset in DATASETS:
        for split in SPLITS:
            if (dataset, split) not in features:
                missing.append(f"feature:{dataset}:{split}")
            for method in required:
                if (dataset, split, method) not in metrics:
                    missing.append(f"metric:{dataset}:{split}:{method}")
    if missing:
        raise RuntimeError("Missing required inputs: " + ", ".join(missing))

    summary = build_summary(metrics, features)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(summary)
    print(summary)
    print(f"WROTE {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
