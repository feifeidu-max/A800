#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "logs" / "route21_p3_replay"
BSSR_CSV = ROOT / "logs" / "route18_bssr_v2_replay" / "route18_bssr_v2d_per_split.csv"
P2A_SUMMARY = (
    ROOT
    / "logs"
    / "route21_p2a_nbmix_k1"
    / "summary_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1.txt"
)
ROUTER = "Route21-P3_supportrisk_BSSR_plus_ai095_fgtight"
CANDIDATE = "upr_ai095_nbmix_fgtight"


SUMMARY_RE = re.compile(
    r"^(scannet200|scannetpp)\s+(\S+)\s+test\s+"
    r"mIoU=([0-9.]+)\s+Base=([0-9.]+)\s+Novel=([0-9.]+)\s+HM=([0-9.]+)"
)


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


def parse_summary(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = SUMMARY_RE.search(line)
        if not match:
            continue
        dataset, candidate, miou, base, novel, hm = match.groups()
        out[(dataset, candidate)] = {
            "mIoU": float(miou),
            "Base": float(base),
            "Novel": float(novel),
            "HM": float(hm),
        }
    return out


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, object], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(row["shot"], row["dataset"])].append(row)
    out: list[dict[str, object]] = []
    for (shot, dataset), group in sorted(groups.items()):
        out.append(
            {
                "router": ROUTER,
                "shot": shot,
                "dataset": dataset,
                "n": len(group),
                "Base": mean(float(row["Base"]) for row in group),
                "Novel": mean(float(row["Novel"]) for row in group),
                "HM": mean(float(row["HM"]) for row in group),
                "baseline_HM": mean(float(row["baseline_HM"]) for row in group),
                "bssr_HM": mean(float(row["bssr_HM"]) for row in group),
                "delta_vs_baseline": mean(float(row["delta_vs_baseline"]) for row in group),
                "delta_vs_bssr": mean(float(row["delta_vs_bssr"]) for row in group),
            }
        )
    return out


def main() -> int:
    bssr_rows = [row for row in read_csv(BSSR_CSV) if row["shot"] == "1"]
    p2a = parse_summary(P2A_SUMMARY)
    rows: list[dict[str, object]] = []

    for row in bssr_rows:
        dataset = row["dataset"]
        split = row["split"]
        if split != "regis1":
            continue
        support_negative_count = float(row["support_negative_count"])
        support_risk = 4.0 <= support_negative_count <= 5.0
        bssr_hm = float(row["HM"])
        baseline_hm = float(row["baseline_HM"])

        if support_risk:
            selected = row["selected_method"]
            selected_family = row["selected_family"]
            base = float(row["Base"])
            novel = float(row["Novel"])
            hm = bssr_hm
            source = "BSSR support-risk protection"
        else:
            metrics = p2a[(dataset, CANDIDATE)]
            selected = CANDIDATE
            selected_family = "UPR-NBMix"
            base = metrics["Base"]
            novel = metrics["Novel"]
            hm = metrics["HM"]
            source = "candidate allowed outside support-risk bucket"

        rows.append(
            {
                "router": ROUTER,
                "shot": 1,
                "dataset": dataset,
                "split": split,
                "selected_method": selected,
                "selected_family": selected_family,
                "source": source,
                "Base": base,
                "Novel": novel,
                "HM": hm,
                "baseline_HM": baseline_hm,
                "bssr_HM": bssr_hm,
                "delta_vs_baseline": hm - baseline_hm,
                "delta_vs_bssr": hm - bssr_hm,
                "support_negative_count": support_negative_count,
                "support_margin_mean": row["support_margin_mean"],
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_metric_feedback": False,
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "route21_p3_regis1_per_split.csv", rows)
    means = summarize(rows)
    write_csv(OUT / "route21_p3_regis1_means.csv", means)

    lines = [
        ROUTER,
        "rule: if 4 <= support_negative_count <= 5 choose BSSR-v2d; otherwise choose upr_ai095_nbmix_fgtight.",
        "inputs: standard support-label diagnostics only; no dataset id, split id, query labels, IoU, or HM in deployed rule.",
        "",
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']} {row['split']} choose={row['selected_method']} "
            f"Base={float(row['Base']):.4f} Novel={float(row['Novel']):.4f} "
            f"HM={float(row['HM']):.4f} dBaseLine={float(row['delta_vs_baseline']):+.4f} "
            f"dBSSR={float(row['delta_vs_bssr']):+.4f} neg={row['support_negative_count']}"
        )
    lines.append("")
    for row in means:
        lines.append(
            f"[regis1] dataset={row['dataset']} HM={float(row['HM']):.4f} "
            f"dBaseLine={float(row['delta_vs_baseline']):+.4f} "
            f"dBSSR={float(row['delta_vs_bssr']):+.4f}"
        )
    summary = "\n".join(lines) + "\n"
    (OUT / "summary_route21_p3_regis1.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
