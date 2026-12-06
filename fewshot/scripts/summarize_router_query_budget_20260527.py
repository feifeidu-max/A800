#!/usr/bin/env python3
"""Summarize query-budget experiments for label-free router."""

from __future__ import annotations

import json
import os


ROOT = "/duqifei/duqifei/fewshot"
DIR = os.path.join(ROOT, "logs", "offline_router_analysis")


def load_manifest(name: str) -> dict:
    with open(os.path.join(DIR, name), encoding="utf-8") as handle:
        return json.load(handle)


def fmt_method(rows: list[dict], dataset: str) -> str:
    return ", ".join(
        f"{row['split']}:{row['selected_method']}"
        for row in rows
        if row["dataset"] == dataset
    )


def main() -> int:
    experiments = [
        (
            "full_query_b80",
            "label_free_router_clean_diag_20260527_manifest.json",
            "seeded full clean query diagnostic",
        ),
        (
            "lowquery_first_b10",
            "label_free_router_lowquery_b10_20260527_manifest.json",
            "first 10 query batches",
        ),
        (
            "lowquery_even_b10",
            "label_free_router_lowquery_even_b10_20260527_manifest.json",
            "10 evenly spaced query batches",
        ),
        (
            "lowquery_even_b11",
            "label_free_router_lowquery_even_b11_20260527_manifest.json",
            "11 evenly spaced query batches",
        ),
        (
            "lowquery_even_b12",
            "label_free_router_lowquery_even_b12_20260527_manifest.json",
            "12 evenly spaced query batches",
        ),
        (
            "lowquery_even_b12_seed20260528",
            "label_free_router_lowquery_even_b12_seed20260528_20260527_manifest.json",
            "12 evenly spaced query batches, alternate diagnostic seed",
        ),
        (
            "lowquery_even_b15",
            "label_free_router_lowquery_even_b15_20260527_manifest.json",
            "15 evenly spaced query batches",
        ),
        (
            "lowquery_even_b15_seed20260528",
            "label_free_router_lowquery_even_b15_seed20260528_20260527_manifest.json",
            "15 evenly spaced query batches, alternate diagnostic seed",
        ),
        (
            "lowquery_even_b20",
            "label_free_router_lowquery_even_b20_20260527_manifest.json",
            "20 evenly spaced query batches",
        ),
    ]
    lines = []
    lines.append("summarize_router_query_budget_20260527")
    lines.append("All router variants are label-free and dataset-agnostic.")
    lines.append("Goal: find the minimum query calibration budget that preserves HM.\n")

    for name, manifest_name, note in experiments:
        d = load_manifest(manifest_name)
        lines.append(
            f"[{name}] status={d['status']} exact={d['exact']}/10 family={d['family']}/10 note={note}"
        )
        for dataset in ("scannet200", "scannetpp"):
            m = d["means"][dataset]
            lines.append(
                f"  {dataset} mIoU={m['mIoU']:.4f} Base={m['Base']:.4f} "
                f"Novel={m['Novel']:.4f} HM={m['HM']:.4f} gap={m['gap']:+.4f} "
                f"methods={fmt_method(d['rows'], dataset)}"
            )
        lines.append("")

    lines.append("[mechanism]")
    lines.append(
        "support_only/no_query drops because base_win_ratio is needed to detect when v3U protection is safer than CW."
    )
    lines.append(
        "first-b10 fails because early query batches over/under-estimate base_win_ratio depending on dataset order."
    )
    lines.append(
        "even-b11 still under-estimates ScanNet200 base_win and fails; even-b12 restores exact decisions across two diagnostic seeds."
    )
    lines.append(
        "Current best practical setting: label-free router with 12 evenly spaced unlabeled query batches."
    )

    out = os.path.join(DIR, "summary_router_query_budget_20260527.txt")
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
