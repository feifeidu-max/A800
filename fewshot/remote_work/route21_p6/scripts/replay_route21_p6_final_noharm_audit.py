#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "logs" / "route21_p6_final"
BSSR_CSV = ROOT / "logs" / "route18_bssr_v2_replay" / "route18_bssr_v2d_per_split.csv"
SUMMARIES = [
    ROOT / "logs" / "route21_p2a_nbmix_k1" / "summary_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1.txt",
    ROOT / "logs" / "route21_p4_ai095_fgtight" / "summary_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1.txt",
]
ROUTER = "Route21-P6_final_BSSR_plus_CleanModerate_ai095_fgtight"
CANDIDATE = "upr_ai095_nbmix_fgtight"
FINAL_ALLOWED_NEG_COUNTS = {1.0, 3.0}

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


def summarize(rows: list[dict[str, object]], router: str) -> list[dict[str, object]]:
    groups: dict[tuple[object, object], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(row["shot"], row["dataset"])].append(row)
    out: list[dict[str, object]] = []
    for (shot, dataset), group in sorted(groups.items()):
        out.append(
            {
                "router": router,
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


def build_rows(
    bssr_rows: list[dict[str, str]],
    candidate: dict[tuple[str, str], dict[str, float]],
    allowed_neg_counts: set[float],
    router: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in bssr_rows:
        dataset = row["dataset"]
        split = row["split"]
        support_negative_count = float(row["support_negative_count"])
        allow_candidate = support_negative_count in allowed_neg_counts
        bssr_hm = float(row["HM"])
        baseline_hm = float(row["baseline_HM"])

        if allow_candidate:
            metrics = candidate[(dataset, split)]
            selected = CANDIDATE
            selected_family = "UPR-NBMix"
            base = metrics["Base"]
            novel = metrics["Novel"]
            hm = metrics["HM"]
            source = "candidate allowed in clean/moderate support-risk bucket"
        else:
            selected = row["selected_method"]
            selected_family = row["selected_family"]
            base = float(row["Base"])
            novel = float(row["Novel"])
            hm = bssr_hm
            source = "BSSR protection outside allowed bucket"

        rows.append(
            {
                "router": router,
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
                "base_win_ratio": row["base_win_ratio"],
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_metric_feedback": False,
            }
        )
    return rows


def negative_control_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["dataset"])].append(row)
    out: list[dict[str, object]] = []
    for dataset, group in sorted(groups.items()):
        k = sum(1 for row in group if row["selected_method"] == CANDIDATE)
        values = []
        for chosen in itertools.combinations(range(len(group)), k):
            chosen_set = set(chosen)
            hm = mean(
                float(row["candidate_HM"]) if idx in chosen_set else float(row["bssr_HM"])
                for idx, row in enumerate(group)
            )
            values.append(hm)
        actual = mean(float(row["HM"]) for row in group)
        bssr = mean(float(row["bssr_HM"]) for row in group)
        baseline = mean(float(row["baseline_HM"]) for row in group)
        out.append(
            {
                "dataset": dataset,
                "candidate_count": k,
                "actual_HM": actual,
                "baseline_HM": baseline,
                "bssr_HM": bssr,
                "actual_delta_vs_bssr": actual - bssr,
                "random_min_HM": min(values),
                "random_mean_HM": mean(values),
                "random_max_HM": max(values),
                "actual_minus_random_mean": actual - mean(values),
                "num_random_combinations": len(values),
            }
        )
    return out


def main() -> int:
    bssr_rows = [row for row in read_csv(BSSR_CSV) if row["shot"] == "1"]
    candidate = parse_candidate_summaries(SUMMARIES)
    for dataset in ("scannet200", "scannetpp"):
        for idx in range(1, 6):
            split = f"regis{idx}"
            if (dataset, split) not in candidate:
                raise RuntimeError(f"missing candidate metrics for {dataset} {split}")

    rows = build_rows(bssr_rows, candidate, FINAL_ALLOWED_NEG_COUNTS, ROUTER)
    means = summarize(rows, ROUTER)
    neg = negative_control_rows(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "route21_p6_final_per_split.csv", rows)
    write_csv(OUT / "route21_p6_final_means.csv", means)
    write_csv(OUT / "route21_p6_negative_control_same_count.csv", neg)

    lines = [
        ROUTER,
        "rule: choose upr_ai095_nbmix_fgtight iff support_negative_count in {1, 3}; otherwise keep BSSR-v2d.",
        "inputs: support diagnostics only; no dataset id, split id, query labels, IoU, or HM in deployed rule.",
        "5-shot branch remains frozen: ScanNet200 HM=0.4469, ScanNet++ HM=0.3274.",
        "",
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']} {row['split']} choose={row['selected_method']} "
            f"HM={float(row['HM']):.4f} baseline={float(row['baseline_HM']):.4f} "
            f"bssr={float(row['bssr_HM']):.4f} cand={float(row['candidate_HM']):.4f} "
            f"dBaseline={float(row['delta_vs_baseline']):+.4f} dBSSR={float(row['delta_vs_bssr']):+.4f} "
            f"neg={row['support_negative_count']} margin={float(row['support_margin_mean']):.3f} "
            f"baseWin={float(row['base_win_ratio']):.3f}"
        )
    lines.append("")
    for row in means:
        lines.append(
            f"[final full5] dataset={row['dataset']} n={row['n']} HM={float(row['HM']):.4f} "
            f"baseline={float(row['baseline_HM']):.4f} bssr={float(row['bssr_HM']):.4f} "
            f"dBaseline={float(row['delta_vs_baseline']):+.4f} dBSSR={float(row['delta_vs_bssr']):+.4f} "
            f"candCount={row['candidate_count']}"
        )
    lines.append("")
    for row in neg:
        lines.append(
            f"[same-count negative control] dataset={row['dataset']} actual={float(row['actual_HM']):.4f} "
            f"randomMean={float(row['random_mean_HM']):.4f} "
            f"randomRange=[{float(row['random_min_HM']):.4f},{float(row['random_max_HM']):.4f}] "
            f"actualMinusRandomMean={float(row['actual_minus_random_mean']):+.4f} "
            f"nComb={row['num_random_combinations']}"
        )
    summary = "\n".join(lines) + "\n"
    (OUT / "summary_route21_p6_final.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
