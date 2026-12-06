#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "logs" / "route22_p2_pool_replay"
P0 = ROOT / "logs" / "route22_p0_noharm_diag" / "route22_candidate_vs_baseline_split_diag.csv"

SUMMARY_FILES = [
    ROOT / "logs" / "route21_p2a_nbmix_k1" / "summary_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1.txt",
    ROOT / "logs" / "route22_p2_nbmix_regis1" / "summary_route22_p2_nbmix_k1_regis1_gpu67_20260531_run1.txt",
    ROOT / "logs" / "route22_p2b_nbmix_regis1" / "summary_route22_p2b_nbmix_k1_regis1_gpu67_20260531_run1.txt",
    ROOT / "logs" / "route22_p2c_nbmix_regis1" / "summary_route22_p2c_nbmix_k1_regis1_gpu67_20260531_run1.txt",
]

BASE = {
    ("scannet200", "baseline"): {"Base": 0.6706, "Novel": 0.2948, "HM": 0.4096},
    ("scannet200", "bssr"): {"Base": 0.6704, "Novel": 0.2970, "HM": 0.4117},
    ("scannetpp", "baseline"): {"Base": 0.6213, "Novel": 0.1871, "HM": 0.2876},
    ("scannetpp", "bssr"): {"Base": 0.6213, "Novel": 0.1871, "HM": 0.2876},
}

LINE_RE = re.compile(
    r"^(scannet200|scannetpp)\s+(\S+)\s+test\s+"
    r"mIoU=([0-9.]+)\s+Base=([0-9.]+)\s+Novel=([0-9.]+)\s+HM=([0-9.]+)"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_candidates() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in SUMMARY_FILES:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            match = LINE_RE.search(line)
            if not match:
                continue
            dataset, candidate, miou, base, novel, hm = match.groups()
            rows.append(
                {
                    "dataset": dataset,
                    "split": "regis1",
                    "candidate": candidate,
                    "mIoU": float(miou),
                    "Base": float(base),
                    "Novel": float(novel),
                    "HM": float(hm),
                    "source": str(path),
                }
            )
    return rows


def candidate_family(candidate: str) -> str:
    if candidate.endswith("fgtight"):
        return "original_fgtight"
    return candidate.replace("upr_ai095_nbmix_fgtight_", "")


def main() -> int:
    p0_rows = {(row["dataset"], row["split"]): row for row in read_csv(P0)}
    cand_rows = parse_candidates()
    rows = []
    for row in cand_rows:
        dataset = str(row["dataset"])
        bssr_hm = BASE[(dataset, "bssr")]["HM"]
        baseline_hm = BASE[(dataset, "baseline")]["HM"]
        p0 = p0_rows.get((dataset, "regis1"), {})
        rows.append(
            {
                **row,
                "family": candidate_family(str(row["candidate"])),
                "baseline_HM": baseline_hm,
                "bssr_HM": bssr_hm,
                "delta_vs_baseline": float(row["HM"]) - baseline_hm,
                "delta_vs_bssr": float(row["HM"]) - bssr_hm,
                "frozen_support_negative_count": p0.get("frozen_support_negative_count", ""),
                "delta_novel_mass_original": p0.get("delta_novel_mass", ""),
                "base_to_novel_ratio_original": p0.get("base_to_novel_ratio", ""),
                "uses_dataset_identity": False,
                "uses_split_identity": False,
            }
        )

    by_candidate: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_candidate[str(row["candidate"])].append(row)

    paired = []
    for candidate, group in sorted(by_candidate.items()):
        if len({row["dataset"] for row in group}) != 2:
            continue
        min_dbssr = min(float(row["delta_vs_bssr"]) for row in group)
        mean_dbssr = sum(float(row["delta_vs_bssr"]) for row in group) / len(group)
        paired.append(
            {
                "candidate": candidate,
                "family": candidate_family(candidate),
                "scannet200_HM": next(float(row["HM"]) for row in group if row["dataset"] == "scannet200"),
                "scannetpp_HM": next(float(row["HM"]) for row in group if row["dataset"] == "scannetpp"),
                "scannet200_dBSSR": next(float(row["delta_vs_bssr"]) for row in group if row["dataset"] == "scannet200"),
                "scannetpp_dBSSR": next(float(row["delta_vs_bssr"]) for row in group if row["dataset"] == "scannetpp"),
                "mean_dBSSR": mean_dbssr,
                "min_dBSSR": min_dbssr,
                "passes_regis1_common_gate": (
                    next(float(row["HM"]) for row in group if row["dataset"] == "scannet200") >= 0.4107
                    and next(float(row["HM"]) for row in group if row["dataset"] == "scannetpp") >= 0.2932
                ),
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "route22_p2_pool_regis1_candidates.csv", rows)
    write_csv(OUT / "route22_p2_pool_regis1_paired.csv", paired)

    lines = ["Route22 P2/P2B/P2C regis1 candidate pool replay", ""]
    lines.append("[paired candidates]")
    for row in paired:
        lines.append(
            f"{row['candidate']} s200={float(row['scannet200_HM']):.4f} "
            f"spp={float(row['scannetpp_HM']):.4f} "
            f"d200={float(row['scannet200_dBSSR']):+.4f} "
            f"dpp={float(row['scannetpp_dBSSR']):+.4f} "
            f"minD={float(row['min_dBSSR']):+.4f} "
            f"pass={row['passes_regis1_common_gate']}"
        )
    pass_rows = [row for row in paired if row["passes_regis1_common_gate"]]
    lines.append("")
    if pass_rows:
        best = max(pass_rows, key=lambda row: float(row["mean_dBSSR"]))
        lines.append(f"decision: candidate {best['candidate']} passes the common regis1 gate; consider full5 confirmation.")
    else:
        lines.append(
            "decision: no single NB-Mix mechanism candidate passes the common regis1 gate; do not expand any P2 candidate to full5."
        )
        lines.append(
            "mechanism: ScanNet200 prefers tighter/less contextual patches, while ScanNet++ prefers context-preserving patches."
        )
        lines.append(
            "next: keep Route21-P6 as deployable result; only a future label-free candidate-family router could exploit this pool."
        )
    summary = "\n".join(lines) + "\n"
    (OUT / "summary_route22_p2_pool_regis1.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
