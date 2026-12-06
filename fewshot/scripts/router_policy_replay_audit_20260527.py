#!/usr/bin/env python3
"""Replay audit for the Route11 feature-only eval-time router.

The router itself only selects among already evaluated policies.  This audit
records which source log supports each selected row, so the final table is
traceable instead of being just a copied metric sheet.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import runpy
from glob import glob


ROOT = "/duqifei/duqifei/fewshot"
METRIC_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
)


def metric_tuple(match: tuple[str, ...]) -> dict[str, float]:
    return {
        "mIoU": float(match[0]),
        "Base": float(match[1]),
        "Novel": float(match[2]),
        "HM": float(match[3]),
        "mAcc": float(match[4]),
        "allAcc": float(match[5]),
    }


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def detect_dataset(path: str) -> str | None:
    if "/scannet200/" in path:
        return "scannet200"
    if "/scannetpp/" in path:
        return "scannetpp"
    return None


def detect_split(path: str) -> str | None:
    match = re.search(r"_regis(\d)_", path)
    return f"regis{match.group(1)}" if match else None


def collect_sources(root: str) -> dict[tuple[str, str, str], list[dict]]:
    exp_root = os.path.join(root, "gfs-vl-rcpl-incremental-exp", "exp")
    sources: dict[tuple[str, str, str], list[dict]] = {}

    def add(dataset: str, split: str, method: str, path: str, metric: dict[str, float]) -> None:
        key = (dataset, split, method)
        sources.setdefault(key, []).append(
            {
                "path": path,
                "metric": metric,
                "mtime": os.path.getmtime(path),
                "sha256": sha256(path),
            }
        )

    for path in glob(os.path.join(exp_root, "scannet*", "**", "train.log"), recursive=True):
        if "v3an_full5_v3j_vs_v3u" not in path:
            continue
        dataset = detect_dataset(path)
        split = detect_split(path)
        if not dataset or not split:
            continue
        method = "v3U" if "v3u_static_partial_soft_retain" in path else "v3J"
        text = open(path, errors="ignore").read()
        matches = METRIC_RE.findall(text)
        if matches:
            add(dataset, split, method, path, metric_tuple(matches[-1]))

    for path in glob(os.path.join(exp_root, "scannet*", "**", "test.log"), recursive=True):
        is_cw = "eval_v3an_v3j_classwise_sweep_full5" in path
        is_budget = "eval_v3an_v3j_budgeted_cw_full5" in path
        if not (is_cw or is_budget):
            continue
        dataset = detect_dataset(path)
        split = detect_split(path)
        if not dataset or not split:
            continue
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
        text = open(path, errors="ignore").read()
        matches = METRIC_RE.findall(text)
        if matches:
            add(dataset, split, method, path, metric_tuple(matches[-1]))

    for entries in sources.values():
        entries.sort(key=lambda item: item["mtime"], reverse=True)
    return sources


def close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-6


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def main() -> int:
    helper = runpy.run_path(os.path.join(ROOT, "scripts", "legal_router_v2_feature_only_offline.py"))
    parse_metrics = helper["parse_metrics"]
    parse_features = helper["parse_features"]
    feature_only_policy = helper["feature_only_policy"]
    datasets = helper["DATASETS"]
    splits = helper["SPLITS"]

    metrics = parse_metrics(ROOT)
    features = parse_features(ROOT)
    sources = collect_sources(ROOT)

    rows = []
    manifest = {
        "tag": "router_policy_replay_audit_20260527",
        "policy": "feature_only_v2",
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "rows": [],
        "missing_sources": [],
        "metric_mismatches": [],
    }

    for dataset in datasets:
        for split in splits:
            feat = features[(dataset, split)]
            method = feature_only_policy(feat)
            metric = metrics[(dataset, split, method)]
            key = (dataset, split, method)
            source_entries = sources.get(key, [])
            if not source_entries:
                manifest["missing_sources"].append({"dataset": dataset, "split": split, "method": method})
                continue
            source = source_entries[0]
            source_metric = source["metric"]
            mismatched = [
                name
                for name in ("mIoU", "Base", "Novel", "HM", "mAcc", "allAcc")
                if not close(metric[name], source_metric[name])
            ]
            if mismatched:
                manifest["metric_mismatches"].append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "method": method,
                        "fields": mismatched,
                        "parsed_metric": metric,
                        "source_metric": source_metric,
                        "source_log": source["path"],
                    }
                )
            row = {
                "dataset": dataset,
                "split": split,
                "selected_method": method,
                "base_win_ratio": feat["base_win_ratio"],
                "support_margin_mean": feat["support_margin_mean"],
                "bias_active": feat["bias_active"],
                "mIoU": metric["mIoU"],
                "Base": metric["Base"],
                "Novel": metric["Novel"],
                "HM": metric["HM"],
                "source_log": source["path"],
                "source_sha256": source["sha256"],
                "source_candidates": len(source_entries),
            }
            rows.append(row)
            manifest["rows"].append(row)

    if manifest["missing_sources"] or manifest["metric_mismatches"]:
        status = "FAIL"
    else:
        status = "PASS"

    means = {}
    for dataset in datasets:
        ds_rows = [row for row in rows if row["dataset"] == dataset]
        means[dataset] = {
            "mIoU": mean(ds_rows, "mIoU"),
            "Base": mean(ds_rows, "Base"),
            "Novel": mean(ds_rows, "Novel"),
            "HM": mean(ds_rows, "HM"),
        }
    manifest["means"] = means
    manifest["status"] = status

    out_dir = os.path.join(ROOT, "logs", "offline_router_analysis")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "router_policy_replay_audit_20260527_manifest.json")
    csv_path = os.path.join(out_dir, "router_policy_replay_audit_20260527_table.csv")
    summary_path = os.path.join(out_dir, "summary_router_policy_replay_audit_20260527.txt")

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "router_policy_replay_audit_20260527",
        f"status={status}",
        "Each selected row is traced to an existing train.log/test.log with SHA256.",
        "",
    ]
    for dataset in datasets:
        mean_row = means[dataset]
        lines.append(
            f"{dataset} mIoU={mean_row['mIoU']:.4f} Base={mean_row['Base']:.4f} "
            f"Novel={mean_row['Novel']:.4f} HM={mean_row['HM']:.4f}"
        )
    lines.append("")
    for row in rows:
        lines.append(
            f"{row['dataset']} {row['split']} {row['selected_method']} "
            f"mIoU={row['mIoU']:.4f} Base={row['Base']:.4f} "
            f"Novel={row['Novel']:.4f} HM={row['HM']:.4f} "
            f"source={row['source_log']}"
        )
    lines.extend(["", f"WROTE {json_path}", f"WROTE {csv_path}"])
    text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {summary_path}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
