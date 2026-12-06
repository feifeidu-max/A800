#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "logs" / "route21_p5_replay"
BSSR_CSV = ROOT / "logs" / "route18_bssr_v2_replay" / "route18_bssr_v2d_per_split.csv"
SUMMARIES = [
    ROOT / "logs" / "route21_p2a_nbmix_k1" / "summary_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1.txt",
    ROOT / "logs" / "route21_p4_ai095_fgtight" / "summary_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1.txt",
]
ROUTER = "Route21-P5_full5_supportrisk_BSSR_plus_ai095_fgtight"
CANDIDATE = "upr_ai095_nbmix_fgtight"

SUMMARY_RE = re.compile(
    r"^(scannet200|scannetpp)\s+(?:(regis[1-5])\s+)?(\S+)\s+test\s+"
    r"mIoU=([0-9.]+)\s+Base=([0-9.]+)\s+Novel=([0-9.]+)\s+HM=([0-9.]+)"
)
PATH_SPLIT_RE = re.compile(r"_(regis[1-5])_")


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


def parse_candidate_summaries(paths: list[Path]) -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            match = SUMMARY_RE.search(line)
            if not match:
                continue
            dataset, split, candidate, miou, base, novel, hm = match.groups()
            if candidate != CANDIDATE:
                continue
            if not split:
                path_match = PATH_SPLIT_RE.search(line)
                if not path_match:
                    raise RuntimeError(f"cannot infer split from line: {line}")
                split = path_match.group(1)
            out[(dataset, split)] = {
                "mIoU": float(miou),
                "Base": float(base),
                "Novel": float(novel),
                "HM": float(hm),
            }
    return out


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
                "candidate_count": sum(1 for row in group if row["selected_method"] == CANDIDATE),
            }
        )
    return out


def main() -> int:
    bssr_rows = [row for row in read_csv(BSSR_CSV) if row["shot"] == "1"]
    candidate = parse_candidate_summaries(SUMMARIES)
    rows: list[dict[str, object]] = []

    missing = []
    for dataset in ("scannet200", "scannetpp"):
        for idx in range(1, 6):
            split = f"regis{idx}"
            if (dataset, split) not in candidate:
                missing.append((dataset, split))
    if missing:
        raise RuntimeError(f"missing candidate metrics: {missing}")

    for row in bssr_rows:
        dataset = row["dataset"]
        split = row["split"]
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
            metrics = candidate[(dataset, split)]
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
                "candidate_HM": candidate[(dataset, split)]["HM"],
                "delta_vs_baseline": hm - baseline_hm,
                "delta_vs_bssr": hm - bssr_hm,
                "candidate_delta_vs_baseline": candidate[(dataset, split)]["HM"] - baseline_hm,
                "support_negative_count": support_negative_count,
                "support_margin_mean": row["support_margin_mean"],
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_metric_feedback": False,
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "route21_p5_full5_per_split.csv", rows)
    means = summarize(rows)
    write_csv(OUT / "route21_p5_full5_means.csv", means)

    lines = [
        ROUTER,
        "rule: if 4 <= support_negative_count <= 5 choose BSSR-v2d; otherwise choose upr_ai095_nbmix_fgtight.",
        "inputs: standard support-label diagnostics only; no dataset id, split id, query labels, IoU, or HM in deployed rule.",
        "",
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']} {row['split']} choose={row['selected_method']} "
            f"HM={float(row['HM']):.4f} baseLine={float(row['baseline_HM']):.4f} "
            f"bssr={float(row['bssr_HM']):.4f} cand={float(row['candidate_HM']):.4f} "
            f"dBaseLine={float(row['delta_vs_baseline']):+.4f} dBSSR={float(row['delta_vs_bssr']):+.4f} "
            f"candDelta={float(row['candidate_delta_vs_baseline']):+.4f} neg={row['support_negative_count']}"
        )
    lines.append("")
    for row in means:
        lines.append(
            f"[full5] dataset={row['dataset']} n={row['n']} HM={float(row['HM']):.4f} "
            f"baseLine={float(row['baseline_HM']):.4f} bssr={float(row['bssr_HM']):.4f} "
            f"dBaseLine={float(row['delta_vs_baseline']):+.4f} "
            f"dBSSR={float(row['delta_vs_bssr']):+.4f} candCount={row['candidate_count']}"
        )
    summary = "\n".join(lines) + "\n"
    (OUT / "summary_route21_p5_full5.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
