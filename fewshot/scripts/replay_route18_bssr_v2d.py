#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "logs" / "route18_bssr_v2_replay"
P0_PATH = ROOT / "logs" / "route18_bssr_p0" / "route18_bssr_p0_per_split.csv"
STRESS_PATH = (
    ROOT
    / "logs"
    / "route18_bssr_k1_baseanchored"
    / "route18_bssr_k1_baseanchored_stress_best_all_actions.csv"
)
ROUTER = "BSSR-v2d_neg4to5_BaseCW0p50"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, object, object], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(row["shot"], row["dataset"], row["router"])].append(row)
    out: list[dict[str, object]] = []
    for (shot, dataset, router), group in sorted(groups.items()):
        has_delta = any(row["delta_vs_baseline"] != "" for row in group)
        out.append(
            {
                "shot": shot,
                "dataset": dataset,
                "router": router,
                "n": len(group),
                "Base": mean(float(row["Base"]) for row in group),
                "Novel": mean(float(row["Novel"]) for row in group),
                "HM": mean(float(row["HM"]) for row in group),
                "delta_vs_baseline": mean(
                    float(row["delta_vs_baseline"])
                    for row in group
                    if row["delta_vs_baseline"] != ""
                )
                if has_delta
                else "",
            }
        )
    return out


def fmt_delta(value: object) -> str:
    return "" if value == "" else f"{float(value):+.4f}"


def main() -> int:
    p0 = read_csv(P0_PATH)
    stress = read_csv(STRESS_PATH)
    rows: list[dict[str, object]] = []

    for row in stress:
        neg = float(row["support_negative_count"])
        use_action = 4.0 <= neg <= 5.0
        if use_action:
            selected_method = "BaseCW_0p50"
            selected_family = "BaseCW"
            base = float(row["Base"])
            novel = float(row["Novel"])
            hm = float(row["HM"])
            bias_sum: object = row["bias_sum"]
            bias_nonzero_count: object = row["bias_nonzero_count"]
        else:
            selected_method = "baseline"
            selected_family = "baseline"
            base = float(row["baseline_Base"])
            novel = float(row["baseline_Novel"])
            hm = float(row["baseline_HM"])
            bias_sum = 0.0
            bias_nonzero_count = 0

        rows.append(
            {
                "shot": 1,
                "dataset": row["dataset"],
                "split": row["split"],
                "router": ROUTER,
                "selected_method": selected_method,
                "selected_family": selected_family,
                "Base": base,
                "Novel": novel,
                "HM": hm,
                "baseline_HM": row["baseline_HM"],
                "frozen5_HM": "",
                "delta_vs_baseline": hm - float(row["baseline_HM"]),
                "base_win_ratio": row["base_win_ratio"],
                "support_margin_mean": row["support_margin_mean"],
                "support_negative_count": row["support_negative_count"],
                "bias_sum": bias_sum,
                "bias_nonzero_count": bias_nonzero_count,
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_metric_feedback": False,
            }
        )

    for row in p0:
        if row["shot"] == "5" and row["router"] == "BSSR-v0":
            rows.append(
                {
                    "shot": 5,
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "router": ROUTER,
                    "selected_method": row["selected_method"],
                    "selected_family": row["selected_family"],
                    "Base": row["Base"],
                    "Novel": row["Novel"],
                    "HM": row["HM"],
                    "baseline_HM": "",
                    "frozen5_HM": "",
                    "delta_vs_baseline": "",
                    "base_win_ratio": "",
                    "support_margin_mean": "",
                    "support_negative_count": "",
                    "bias_sum": "",
                    "bias_nonzero_count": "",
                    "uses_dataset_identity": False,
                    "uses_split_identity": False,
                    "uses_metric_feedback": False,
                }
            )

    OUT.mkdir(parents=True, exist_ok=True)
    regis1_rows = [row for row in rows if row["split"] == "regis1"]
    write_csv(OUT / "route18_bssr_v2d_per_split.csv", rows)
    write_csv(OUT / "route18_bssr_v2d_regis1_per_split.csv", regis1_rows)

    means = summarize(rows)
    regis1_means = summarize(regis1_rows)
    write_csv(OUT / "route18_bssr_v2d_means.csv", means)
    write_csv(OUT / "route18_bssr_v2d_regis1_means.csv", regis1_means)

    counts = Counter((row["shot"], row["dataset"], row["selected_family"]) for row in rows)
    count_rows = [
        {
            "shot": shot,
            "dataset": dataset,
            "selected_family": selected_family,
            "count": count,
        }
        for (shot, dataset, selected_family), count in sorted(counts.items())
    ]
    write_csv(OUT / "route18_bssr_v2d_action_counts.csv", count_rows)

    manifest = {
        "router": ROUTER,
        "rule": (
            "shot==1: choose BaseCW_0p50 iff 4 <= support_negative_count <= 5; "
            "else baseline. shot==5: keep existing family-collapse."
        ),
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_metric_feedback": False,
        "inputs": [str(P0_PATH), str(STRESS_PATH)],
    }
    (OUT / "route18_bssr_v2d_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [ROUTER, ""]
    for row in regis1_means:
        lines.append(
            f"[regis1] shot={row['shot']} dataset={row['dataset']} "
            f"HM={float(row['HM']):.4f} delta={fmt_delta(row['delta_vs_baseline'])}"
        )
    for row in means:
        lines.append(
            f"[full5] shot={row['shot']} dataset={row['dataset']} n={row['n']} "
            f"HM={float(row['HM']):.4f} delta={fmt_delta(row['delta_vs_baseline'])}"
        )
    lines.append("")
    for row in rows:
        if str(row["shot"]) == "1":
            lines.append(
                f"{row['dataset']} {row['split']} choose={row['selected_method']} "
                f"HM={float(row['HM']):.4f} "
                f"d={float(row['delta_vs_baseline']):+.4f} "
                f"neg={row['support_negative_count']} bias={row['bias_sum']}"
            )
    summary = "\n".join(lines) + "\n"
    (OUT / "summary_route18_bssr_v2d.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
