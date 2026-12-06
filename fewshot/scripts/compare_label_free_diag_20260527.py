#!/usr/bin/env python3
"""Compare clean label-free diagnostics against historical diag files."""

from __future__ import annotations

import json
import os


ROOT = "/duqifei/duqifei/fewshot"
HIST_DIR = os.path.join(ROOT, "logs", "eval_v3an_v3j_classwise_sweep_full5")
CLEAN_DIR = os.path.join(
    ROOT,
    "logs",
    "offline_router_analysis",
    "label_free_clean_diag_regis1_20260527",
)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def support_negative_count(diag: dict) -> int:
    count = 0
    for row in diag.get("class_rows", []):
        margin = row.get("support_true_minus_base_margin")
        if margin is not None and float(margin) < 0:
            count += 1
    return count


def main() -> int:
    lines = []
    lines.append("compare_label_free_diag_20260527")
    lines.append("Clean diagnostic never parses test.log and has no IoU fields.\n")
    status = "PASS"

    for dataset in ("scannet200", "scannetpp"):
        hist_path = os.path.join(
            HIST_DIR,
            f"{dataset}_regis1_eval_v3an_v3j_classwise_sweep_full5_gpu67_20260526_run1.diag.json",
        )
        clean_path = os.path.join(CLEAN_DIR, f"{dataset}_regis1.label_free_diag.json")
        hist = load(hist_path)
        clean = load(clean_path)

        hist_features = {
            "base_win_ratio": hist["val_logit_summary"]["base_win_ratio"],
            "support_margin_mean": hist["support_summary"]["support_margin_mean"],
            "support_negative_count": support_negative_count(hist),
            "has_iou_field": any("iou" in row for row in hist.get("class_rows", [])),
        }
        clean_features = {
            "base_win_ratio": clean["val_logit_summary"]["base_win_ratio"],
            "support_margin_mean": clean["support_summary"]["support_margin_mean"],
            "support_negative_count": clean["support_summary"]["support_negative_count"],
            "has_iou_field": any("iou" in row for row in clean.get("class_rows", [])),
        }
        diffs = {
            "base_win_ratio": clean_features["base_win_ratio"] - hist_features["base_win_ratio"],
            "support_margin_mean": clean_features["support_margin_mean"] - hist_features["support_margin_mean"],
            "support_negative_count": clean_features["support_negative_count"] - hist_features["support_negative_count"],
        }
        ok = (
            abs(diffs["base_win_ratio"]) < 1e-12
            and abs(diffs["support_margin_mean"]) < 1e-7
            and diffs["support_negative_count"] == 0
            and clean.get("label_free") is True
            and clean_features["has_iou_field"] is False
        )
        if not ok:
            status = "FAIL"
        lines.append(
            f"{dataset} ok={ok} "
            f"hist_base_win={hist_features['base_win_ratio']:.12f} "
            f"clean_base_win={clean_features['base_win_ratio']:.12f} "
            f"diff={diffs['base_win_ratio']:+.3e}"
        )
        lines.append(
            f"{dataset} hist_support_margin={hist_features['support_margin_mean']:.12f} "
            f"clean_support_margin={clean_features['support_margin_mean']:.12f} "
            f"diff={diffs['support_margin_mean']:+.3e}"
        )
        lines.append(
            f"{dataset} hist_support_negative_count={hist_features['support_negative_count']} "
            f"clean_support_negative_count={clean_features['support_negative_count']} "
            f"diff={diffs['support_negative_count']} "
            f"hist_has_iou={hist_features['has_iou_field']} clean_has_iou={clean_features['has_iou_field']}\n"
        )

    lines.append(f"status={status}")
    out = os.path.join(
        ROOT,
        "logs",
        "offline_router_analysis",
        "summary_compare_label_free_diag_20260527.txt",
    )
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
