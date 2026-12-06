#!/usr/bin/env python3
"""Apply label-free router from a given clean diagnostic directory/tag."""

from __future__ import annotations

import argparse
import csv
import json
import os
import runpy


ROOT = "/duqifei/duqifei/fewshot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diag-dir", required=True)
    parser.add_argument("--diag-tag", required=True)
    parser.add_argument("--out-tag", required=True)
    return parser.parse_args()


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def load_features(diag_dir: str, diag_tag: str, datasets, splits) -> dict[tuple[str, str], dict[str, float]]:
    out = {}
    for dataset in datasets:
        for split in splits:
            path = os.path.join(diag_dir, f"{dataset}_{split}_{diag_tag}.label_free_diag.json")
            diag = json.load(open(path, encoding="utf-8"))
            if not diag.get("label_free"):
                raise RuntimeError(f"not label-free: {path}")
            if any("iou" in row for row in diag.get("class_rows", [])):
                raise RuntimeError(f"IoU field found in clean diag: {path}")
            out[(dataset, split)] = {
                "base_win_ratio": float(diag["val_logit_summary"]["base_win_ratio"]),
                "support_margin_mean": float(diag["support_summary"]["support_margin_mean"]),
                "support_negative_count": float(diag["support_summary"]["support_negative_count"]),
                "sampled_points": float(diag["val_logit_summary"]["sampled_points"]),
                "sampled_batches": float(diag["val_logit_summary"]["sampled_batches"]),
            }
    return out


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
    args = parse_args()
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v3_label_free_offline.py"))
    parse_metrics = helper["parse_metrics"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]
    candidates = helper["CANDIDATES"]
    metrics = parse_metrics(ROOT)
    features = load_features(args.diag_dir, args.diag_tag, datasets, splits)

    def oracle(dataset: str, split: str) -> str:
        available = [method for method in candidates if (dataset, split, method) in metrics]
        return max(available, key=lambda method: metrics[(dataset, split, method)]["HM"])

    rows = []
    for dataset in datasets:
        for split in splits:
            feat = features[(dataset, split)]
            method = choose(feat)
            best = oracle(dataset, split)
            metric = metrics[(dataset, split, method)]
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "selected_method": method,
                    "oracle": best,
                    "exact_match": method == best,
                    "family_match": family(method) == family(best),
                    "base_win_ratio": feat["base_win_ratio"],
                    "support_margin_mean": feat["support_margin_mean"],
                    "support_negative_count": feat["support_negative_count"],
                    "sampled_batches": feat["sampled_batches"],
                    "sampled_points": feat["sampled_points"],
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

    out_dir = os.path.join(ROOT, "logs", "offline_router_analysis")
    csv_path = os.path.join(out_dir, f"{args.out_tag}_table.csv")
    manifest_path = os.path.join(out_dir, f"{args.out_tag}_manifest.json")
    summary_path = os.path.join(out_dir, f"summary_{args.out_tag}.txt")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "status": status,
                "out_tag": args.out_tag,
                "diag_dir": args.diag_dir,
                "diag_tag": args.diag_tag,
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_validation_or_test_labels": False,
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
        args.out_tag,
        f"status={status} exact={exact}/10 family={fam}/10",
        f"diag_dir={args.diag_dir}",
        f"diag_tag={args.diag_tag}\n",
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
            f"support_neg={int(row['support_negative_count'])} "
            f"sampled_batches={int(row['sampled_batches'])}"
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
