#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "logs" / "route22_p1_router_replay"
P0 = ROOT / "logs" / "route22_p0_noharm_diag" / "route22_candidate_vs_baseline_split_diag.csv"
ROUTE21 = ROOT / "logs" / "route21_p6_final" / "route21_p6_final_per_split.csv"
CANDIDATE = "upr_ai095_nbmix_fgtight"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fnum(row: dict[str, str], key: str, default: float = math.nan) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def noharm_red_flags(row: dict[str, str]) -> list[str]:
    flags = []
    if fnum(row, "delta_entropy") > 0.0:
        flags.append("entropy_increase")
    if fnum(row, "delta_novel_mass") > 0.0:
        flags.append("novel_mass_increase")
    if fnum(row, "base_to_novel_ratio") > 0.075:
        flags.append("base_to_novel_high")
    if fnum(row, "high_conf_base_flip_ratio") > 0.050:
        flags.append("high_conf_base_flip_high")
    if fnum(row, "candidate_base_win_ratio") < 0.720:
        flags.append("candidate_base_win_low")
    return flags


def choose(router: str, row: dict[str, str]) -> tuple[str, str, str]:
    neg = fnum(row, "frozen_support_negative_count")
    flags = noharm_red_flags(row)
    if router == "R0_route21_p6":
        allow = neg in {1.0, 3.0}
        reason = "route21_support_neg_1_or_3" if allow else "route21_bssr_fallback"
    elif router == "R1_route21_plus_noharm_veto":
        allow = neg in {1.0, 3.0} and not flags
        reason = "support_neg_1_or_3_and_no_red_flags" if allow else (
            "veto_" + ";".join(flags) if neg in {1.0, 3.0} else "support_neg_fallback"
        )
    elif router == "R2_clean_bucket_plus_noharm":
        high_risk_bucket = neg in {2.0, 4.0, 5.0}
        allow = (not high_risk_bucket) and not flags
        reason = "not_high_risk_bucket_and_no_red_flags" if allow else (
            "high_risk_support_bucket" if high_risk_bucket else "veto_" + ";".join(flags)
        )
    else:
        raise ValueError(router)

    if allow:
        return CANDIDATE, "UPR-NBMix", reason
    return row["bssr_selected_method"], "BSSR-fallback", reason


def build_rows(router: str, p0_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in p0_rows:
        method, family, reason = choose(router, row)
        if method == CANDIDATE:
            base = fnum(row, "candidate_Base")
            novel = fnum(row, "candidate_Novel")
            hm = fnum(row, "candidate_HM")
        else:
            base = fnum(row, "bssr_Base")
            novel = fnum(row, "bssr_Novel")
            hm = fnum(row, "bssr_HM")
        rows.append(
            {
                "router": router,
                "shot": 1,
                "dataset": row["dataset"],
                "split": row["split"],
                "selected_method": method,
                "selected_family": family,
                "selection_reason": reason,
                "Base": base,
                "Novel": novel,
                "HM": hm,
                "baseline_HM": fnum(row, "baseline_HM"),
                "bssr_HM": fnum(row, "bssr_HM"),
                "candidate_HM": fnum(row, "candidate_HM"),
                "delta_vs_baseline": hm - fnum(row, "baseline_HM"),
                "delta_vs_bssr": hm - fnum(row, "bssr_HM"),
                "candidate_delta_vs_bssr": fnum(row, "candidate_delta_vs_bssr"),
                "frozen_support_negative_count": fnum(row, "frozen_support_negative_count"),
                "frozen_support_margin_mean": fnum(row, "frozen_support_margin_mean"),
                "delta_novel_mass": fnum(row, "delta_novel_mass"),
                "delta_entropy": fnum(row, "delta_entropy"),
                "candidate_baseline_disagreement_ratio": fnum(row, "candidate_baseline_disagreement_ratio"),
                "base_to_novel_ratio": fnum(row, "base_to_novel_ratio"),
                "high_conf_base_flip_ratio": fnum(row, "high_conf_base_flip_ratio"),
                "red_flags": ";".join(noharm_red_flags(row)),
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_metric_feedback_for_deployed_rule": False,
            }
        )
    return rows


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, object], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(row["router"], row["dataset"])].append(row)
    out = []
    for (router, dataset), group in sorted(groups.items()):
        out.append(
            {
                "router": router,
                "dataset": dataset,
                "n": len(group),
                "Base": mean(float(r["Base"]) for r in group),
                "Novel": mean(float(r["Novel"]) for r in group),
                "HM": mean(float(r["HM"]) for r in group),
                "baseline_HM": mean(float(r["baseline_HM"]) for r in group),
                "bssr_HM": mean(float(r["bssr_HM"]) for r in group),
                "delta_vs_baseline": mean(float(r["delta_vs_baseline"]) for r in group),
                "delta_vs_bssr": mean(float(r["delta_vs_bssr"]) for r in group),
                "candidate_count": sum(1 for r in group if r["selected_method"] == CANDIDATE),
            }
        )
    return out


def action_counts(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, object, object], int] = defaultdict(int)
    for row in rows:
        groups[(row["router"], row["dataset"], row["selected_method"])] += 1
    return [
        {"router": router, "dataset": dataset, "selected_method": method, "count": count}
        for (router, dataset, method), count in sorted(groups.items())
    ]


def negative_control(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    by_router_dataset: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_router_dataset[(str(row["router"]), str(row["dataset"]))].append(row)
    for (router, dataset), group in sorted(by_router_dataset.items()):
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
        out.append(
            {
                "router": router,
                "dataset": dataset,
                "candidate_count": k,
                "actual_HM": actual,
                "bssr_HM": mean(float(row["bssr_HM"]) for row in group),
                "random_min_HM": min(values),
                "random_mean_HM": mean(values),
                "random_max_HM": max(values),
                "actual_minus_random_mean": actual - mean(values),
                "num_random_combinations": len(values),
            }
        )
    return out


def main() -> int:
    p0_rows = read_csv(P0)
    routers = [
        "R0_route21_p6",
        "R1_route21_plus_noharm_veto",
        "R2_clean_bucket_plus_noharm",
    ]
    all_rows: list[dict[str, object]] = []
    for router in routers:
        all_rows.extend(build_rows(router, p0_rows))
    means = summarize(all_rows)
    counts = action_counts(all_rows)
    neg = negative_control(all_rows)
    veto_rows = [
        {
            "dataset": row["dataset"],
            "split": row["split"],
            "frozen_support_negative_count": fnum(row, "frozen_support_negative_count"),
            "candidate_delta_vs_bssr_offline_only": fnum(row, "candidate_delta_vs_bssr"),
            "red_flags": ";".join(noharm_red_flags(row)),
            "delta_novel_mass": fnum(row, "delta_novel_mass"),
            "delta_entropy": fnum(row, "delta_entropy"),
            "base_to_novel_ratio": fnum(row, "base_to_novel_ratio"),
            "high_conf_base_flip_ratio": fnum(row, "high_conf_base_flip_ratio"),
        }
        for row in p0_rows
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "route22_r0_r1_r2_per_split.csv", all_rows)
    write_csv(OUT / "route22_r0_r1_r2_means.csv", means)
    write_csv(OUT / "route22_r0_r1_r2_action_counts.csv", counts)
    write_csv(OUT / "route22_r0_r1_r2_veto_reasons.csv", veto_rows)
    write_csv(OUT / "route22_r0_r1_r2_negative_control_same_count.csv", neg)

    lines = [
        "Route22 P1 no-harm router replay",
        "R0: Route21-P6 support-neg rule.",
        "R1: R0 plus no-harm red-flag veto.",
        "R2: allow candidate in non-high-risk support buckets with no red flags.",
        "All deployed rules use support diagnostics and unlabeled query logits only; offline HM deltas are reported for audit, not routing.",
        "",
        "[means]",
    ]
    for row in means:
        lines.append(
            f"{row['router']} {row['dataset']} HM={float(row['HM']):.4f} "
            f"baseline={float(row['baseline_HM']):.4f} bssr={float(row['bssr_HM']):.4f} "
            f"dBaseline={float(row['delta_vs_baseline']):+.4f} dBSSR={float(row['delta_vs_bssr']):+.4f} "
            f"candCount={row['candidate_count']}"
        )
    lines.append("")
    lines.append("[selected splits]")
    for row in all_rows:
        if row["selected_method"] == CANDIDATE:
            lines.append(
                f"{row['router']} {row['dataset']} {row['split']} choose={row['selected_method']} "
                f"HM={float(row['HM']):.4f} dBSSR={float(row['delta_vs_bssr']):+.4f} "
                f"neg={float(row['frozen_support_negative_count']):.0f} reason={row['selection_reason']}"
            )
    lines.append("")
    lines.append("[same-count negative control]")
    for row in neg:
        lines.append(
            f"{row['router']} {row['dataset']} actual={float(row['actual_HM']):.4f} "
            f"randomMean={float(row['random_mean_HM']):.4f} "
            f"range=[{float(row['random_min_HM']):.4f},{float(row['random_max_HM']):.4f}] "
            f"actualMinusRandomMean={float(row['actual_minus_random_mean']):+.4f}"
        )
    summary = "\n".join(lines) + "\n"
    (OUT / "summary_route22_p1_router_replay.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
