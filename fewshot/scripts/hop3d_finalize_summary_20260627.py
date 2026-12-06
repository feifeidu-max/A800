#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path


OUT = Path("/duqifei/duqifei/fewshot/results/hop3d_libra_compare_20260626")
SUMMARY = OUT / "comparison_summary.csv"

HEADER = [
    "dataset",
    "shot",
    "split_scope",
    "comparison",
    "libra_HM",
    "hop3d_HM",
    "delta_HM",
    "libra_gpu_hours",
    "hop3d_gpu_hours",
    "saving_ratio",
    "notes",
]

ROW = [
    "scannet200",
    "5",
    "regis1",
    "HOP3D_bs8_two_candidate_cost_estimate",
    "",
    "0.3755",
    "",
    "",
    "157.22",
    "",
    (
        "official_default_worth0p1_bs8_fallback_HM; "
        "five_candidate_cost_estimated_from_two_completed_candidates; "
        "not_full_exhaustive_best"
    ),
]


def main() -> int:
    if SUMMARY.exists():
        with SUMMARY.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    else:
        rows = []
    if not rows:
        rows = [HEADER]
    rows = [rows[0]] + [
        row
        for row in rows[1:]
        if len(row) < 4 or row[3] != "HOP3D_bs8_two_candidate_cost_estimate"
    ]
    rows.append(ROW)
    with SUMMARY.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(SUMMARY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
