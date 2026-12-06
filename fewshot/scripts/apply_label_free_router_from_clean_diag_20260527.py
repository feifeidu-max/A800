#!/usr/bin/env python3
"""Apply label-free router using freshly generated clean diagnostics."""

from __future__ import annotations

import csv
import json
import os
import runpy


ROOT = "/duqifei/duqifei/fewshot"
TAG = "label_free_router_diag_full5_gpu67_20260527_run1"
CLEAN_DIR = os.path.join(ROOT, "logs", "offline_router_analysis", "label_free_router_diag_full5")
OUT_DIR = os.path.join(ROOT, "logs", "offline_router_analysis")


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def load_clean_features() -> dict[tuple[str, str], dict[str, float]]:
    features = {}
    for dataset in ("scannet200", "scannetpp"):
        for i in range(1, 6):
            split = f"regis{i}"
            path = os.path.join(CLEAN_DIR, f"{dataset}_{split}_{TAG}.label_free_diag.json")
            diag = json.load(open(path, encoding="utf-8"))
            if not diag.get("label_free"):
                raise RuntimeError(f"not label-free: {path}")
            if any("iou" in row for row in diag.get("class_rows", [])):
                raise RuntimeError(f"IoU field found in clean diag: {path}")
            features[(dataset, split)] = {
                "base_win_ratio": float(diag["val_logit_summary"]["base_win_ratio"]),
                "support_margin_mean": float(diag["support_summary"]["support_margin_mean"]),
                "support_negative_count": float(diag["support_summary"]["support_negative_count"]),
                "sampled_points": float(diag["val_logit_summary"]["sampled_points"]),
            }
    return features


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


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v3_label_free_offline.py"))
    parse_metrics = helper["parse_metrics"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]
    metrics = parse_metrics(ROOT)
    features = load_clean_features()

    def oracle(dataset: str, split: str) -> str:
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    rows = []
    for dataset in datasets:
        for split in splits:
            feat = features[(dataset, split)]
            method = choose(feat)
            metric = metrics[(dataset, split, method)]
            best = oracle(dataset, split)
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "selected_method": method,
                    "oracle": best,
                    "family_match": family(method) == family(best),
                    "exact_match": method == best,
                    "base_win_ratio": feat["base_win_ratio"],
                    "support_margin_mean": feat["support_margin_mean"],
                    "support_negative_count": feat["support_negative_count"],
                    "mIoU": metric["mIoU"],
                    "Base": metric["Base"],
                    "Novel": metric["Novel"],
                    "HM": metric["HM"],
                    "oracle_HM": metrics[(dataset, split, best)]["HM"],
                    "gap": metric["HM"] - metrics[(dataset, split, best)]["HM"],
                }
            )

    means = {}
    for dataset in datasets:
        ds_rows = [row for row in rows if row["dataset"] == dataset]
        means[dataset] = {
            "mIoU": mean(ds_rows, "mIoU"),
            "Base": mean(ds_rows, "Base"),
            "Novel": mean(ds_rows, "Novel"),
            "HM": mean(ds_rows, "HM"),
            "oracle_HM": mean(ds_rows, "oracle_HM"),
            "gap": mean(ds_rows, "gap"),
        }

    exact = sum(1 for row in rows if row["exact_match"])
    fam = sum(1 for row in rows if row["family_match"])
    status = (
        "PASS"
        if means["scannet200"]["HM"] >= 0.4445
        and means["scannetpp"]["HM"] >= 0.3210
        and fam >= 7
        else "FAIL"
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "label_free_router_clean_diag_20260527_table.csv")
    manifest_path = os.path.join(OUT_DIR, "label_free_router_clean_diag_20260527_manifest.json")
    summary_path = os.path.join(OUT_DIR, "summary_label_free_router_clean_diag_20260527.txt")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "status": status,
                "tag": "label_free_router_clean_diag_20260527",
                "clean_diag_tag": TAG,
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_validation_or_test_labels": False,
                "features": [
                    "base_win_ratio from unlabeled val/query logits",
                    "support_margin_mean from 5-shot support labels",
                    "support_negative_count from 5-shot support labels",
                ],
                "means": means,
                "exact": exact,
                "family": fam,
                "rows": rows,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    lines = [
        "label_free_router_clean_diag_20260527",
        f"status={status} exact={exact}/10 family={fam}/10",
        "Inputs are freshly regenerated by diagnose_router_label_free.py with a fixed seed.",
        "No dataset name, split id, validation/test labels, or IoU are policy inputs.\n",
    ]
    for dataset in datasets:
        m = means[dataset]
        lines.append(
            f"{dataset} mIoU={m['mIoU']:.4f} Base={m['Base']:.4f} Novel={m['Novel']:.4f} "
            f"HM={m['HM']:.4f} oracleHM={m['oracle_HM']:.4f} gap={m['gap']:+.4f}"
        )
    lines.append("")
    for row in rows:
        lines.append(
            f"{row['dataset']} {row['split']} choose={row['selected_method']} "
            f"HM={row['HM']:.4f} oracle={row['oracle']} gap={row['gap']:+.4f} "
            f"base_win={row['base_win_ratio']:.4f} "
            f"support_margin={row['support_margin_mean']:.4f} "
            f"support_neg={int(row['support_negative_count'])}"
        )
    lines.extend(["", f"WROTE {csv_path}", f"WROTE {manifest_path}"])
    text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {summary_path}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
