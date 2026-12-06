#!/usr/bin/env python3
"""Verify seeded label-free diagnostics are reproducible."""

from __future__ import annotations

import json
import os


ROOT = "/duqifei/duqifei/fewshot"
DIR = os.path.join(
    ROOT,
    "logs",
    "offline_router_analysis",
    "label_free_seed_repro_regis1_20260527",
)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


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


def features(diag: dict) -> dict[str, float]:
    return {
        "base_win_ratio": diag["val_logit_summary"]["base_win_ratio"],
        "support_margin_mean": diag["support_summary"]["support_margin_mean"],
        "support_negative_count": diag["support_summary"]["support_negative_count"],
    }


def main() -> int:
    lines = []
    lines.append("compare_label_free_seed_repro_20260527")
    lines.append("Seeded clean diagnostic should be reproducible and label-free.\n")
    status = "PASS"
    for dataset in ("scannet200", "scannetpp"):
        d1 = load(os.path.join(DIR, f"{dataset}_regis1.rep1.json"))
        d2 = load(os.path.join(DIR, f"{dataset}_regis1.rep2.json"))
        f1 = features(d1)
        f2 = features(d2)
        clean = (
            d1.get("label_free") is True
            and d2.get("label_free") is True
            and not any("iou" in row for row in d1.get("class_rows", []))
            and not any("iou" in row for row in d2.get("class_rows", []))
        )
        stable = True
        for key in ("base_win_ratio", "support_margin_mean", "support_negative_count"):
            diff = f2[key] - f1[key]
            ok = diff == 0 if key == "support_negative_count" else abs(diff) < 1e-12
            stable = stable and ok
            lines.append(f"{dataset} {key} rep1={f1[key]} rep2={f2[key]} diff={diff:+.6g} ok={ok}")
        decision1 = choose(f1)
        decision2 = choose(f2)
        ok_all = clean and stable and decision1 == decision2
        if not ok_all:
            status = "FAIL"
        lines.append(
            f"{dataset} clean={clean} stable={stable} "
            f"decision_rep1={decision1} decision_rep2={decision2} ok={ok_all}\n"
        )
    lines.append(f"status={status}")
    out = os.path.join(
        ROOT,
        "logs",
        "offline_router_analysis",
        "summary_compare_label_free_seed_repro_20260527.txt",
    )
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
