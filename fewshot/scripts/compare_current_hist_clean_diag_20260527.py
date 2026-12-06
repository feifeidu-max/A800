#!/usr/bin/env python3
"""Compare current historical diagnostic script and clean label-free script."""

from __future__ import annotations

import json
import os


ROOT = "/duqifei/duqifei/fewshot"
DIR = os.path.join(
    ROOT,
    "logs",
    "offline_router_analysis",
    "label_free_current_diag_compare_regis1_20260527",
)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def support_negative_count(diag: dict) -> int:
    out = 0
    for row in diag.get("class_rows", []):
        margin = row.get("support_true_minus_base_margin")
        if margin is not None and float(margin) < 0:
            out += 1
    return out


def main() -> int:
    lines = []
    lines.append("compare_current_hist_clean_diag_20260527")
    lines.append("Both diagnostics were generated in the same run window from the same config/weight.\n")
    status = "PASS"
    for dataset in ("scannet200", "scannetpp"):
        hist = load(os.path.join(DIR, f"{dataset}_regis1.hist_current.json"))
        clean = load(os.path.join(DIR, f"{dataset}_regis1.clean_current.json"))
        rows = [
            (
                "base_win_ratio",
                hist["val_logit_summary"]["base_win_ratio"],
                clean["val_logit_summary"]["base_win_ratio"],
                1e-12,
            ),
            (
                "support_margin_mean",
                hist["support_summary"]["support_margin_mean"],
                clean["support_summary"]["support_margin_mean"],
                1e-7,
            ),
            (
                "support_negative_count",
                support_negative_count(hist),
                clean["support_summary"]["support_negative_count"],
                0,
            ),
        ]
        hist_has_iou = any("iou" in row for row in hist.get("class_rows", []))
        clean_has_iou = any("iou" in row for row in clean.get("class_rows", []))
        ok = clean.get("label_free") is True and not clean_has_iou
        for name, h, c, tol in rows:
            diff = c - h
            if tol == 0:
                field_ok = diff == 0
            else:
                field_ok = abs(diff) <= tol
            ok = ok and field_ok
            lines.append(f"{dataset} {name} hist={h} clean={c} diff={diff:+.6g} ok={field_ok}")
        lines.append(f"{dataset} hist_has_iou={hist_has_iou} clean_has_iou={clean_has_iou}\n")
        if not ok:
            status = "FAIL"
    lines.append(f"status={status}")
    out = os.path.join(
        ROOT,
        "logs",
        "offline_router_analysis",
        "summary_compare_current_hist_clean_diag_20260527.txt",
    )
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
