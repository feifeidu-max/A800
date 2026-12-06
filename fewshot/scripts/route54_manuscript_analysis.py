#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean


ROOT = Path(r"D:\Ai\a800")
OUT = ROOT / "tmp" / "route54_manuscript_update"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, ""))
    except ValueError:
        return default


def rule_pass(
    row: dict[str, str],
    *,
    mass_min: float = -0.10,
    ent_min: float = -0.20,
    margin_min: float = 0.0,
    b2n_max: float = 0.08,
    hbf_max: float = 0.05,
    require_core: bool = True,
) -> bool:
    core = str(row.get("core_deployable", "True")).lower() == "true"
    if require_core and not core:
        return False
    return (
        mass_min <= f(row, "delta_novel_mass") < 0
        and ent_min <= f(row, "delta_entropy") < 0
        and f(row, "delta_abs_margin") > margin_min
        and f(row, "base_to_novel_ratio") < b2n_max
        and f(row, "high_conf_base_flip_ratio") < hbf_max
    )


def score(row: dict[str, str]) -> float:
    return (
        -f(row, "delta_novel_mass")
        - f(row, "delta_entropy")
        + f(row, "delta_abs_margin")
        - f(row, "base_to_novel_ratio")
        - f(row, "high_conf_base_flip_ratio")
        - 0.25 * f(row, "disagreement_ratio")
    )


def group_key(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    return (
        row.get("scope", ""),
        row.get("shot", ""),
        row.get("dataset", ""),
        row.get("split", ""),
        row.get("source", ""),
    )


def perturbation_summary() -> None:
    rows = read_csv(ROOT / "tmp" / "route29_current" / "route29_bcs_all_candidate_diag.csv")
    groups: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)

    variants = [
        ("nominal", -0.10, -0.20, 0.00, 0.08, 0.05),
        ("mass_looser_-0.12", -0.12, -0.20, 0.00, 0.08, 0.05),
        ("mass_tighter_-0.08", -0.08, -0.20, 0.00, 0.08, 0.05),
        ("entropy_looser_-0.24", -0.10, -0.24, 0.00, 0.08, 0.05),
        ("entropy_tighter_-0.16", -0.10, -0.16, 0.00, 0.08, 0.05),
        ("b2n_looser_0.10", -0.10, -0.20, 0.00, 0.10, 0.05),
        ("b2n_tighter_0.06", -0.10, -0.20, 0.00, 0.06, 0.05),
        ("hbf_looser_0.06", -0.10, -0.20, 0.00, 0.08, 0.06),
        ("hbf_tighter_0.04", -0.10, -0.20, 0.00, 0.08, 0.04),
        ("margin_tighter_0.01", -0.10, -0.20, 0.01, 0.08, 0.05),
    ]

    decisions: dict[str, list[str]] = {}
    out_rows: list[dict[str, object]] = []
    for name, mass_min, ent_min, margin_min, b2n_max, hbf_max in variants:
        deltas = []
        selected = []
        neg_cases = 0
        for key, group in groups.items():
            passed = [
                row
                for row in group
                if rule_pass(
                    row,
                    mass_min=mass_min,
                    ent_min=ent_min,
                    margin_min=margin_min,
                    b2n_max=b2n_max,
                    hbf_max=hbf_max,
                    require_core=True,
                )
            ]
            chosen = max(passed, key=score) if passed else None
            candidate = chosen["candidate"] if chosen else "reference"
            delta = f(chosen, "delta_HM") if chosen else 0.0
            selected.append(f"{'|'.join(key)}::{candidate}")
            deltas.append(delta)
            if delta < -1e-12:
                neg_cases += 1
        decisions[name] = selected
        out_rows.append(
            {
                "variant": name,
                "groups": len(groups),
                "selected_count": sum(1 for item in selected if not item.endswith("::reference")),
                "min_delta_HM": f"{min(deltas):.4f}",
                "mean_delta_HM": f"{mean(deltas):.4f}",
                "max_delta_HM": f"{max(deltas):.4f}",
                "negative_cases": neg_cases,
                "changed_groups_vs_nominal": "",
            }
        )

    nominal = decisions["nominal"]
    for row in out_rows:
        name = str(row["variant"])
        row["changed_groups_vs_nominal"] = sum(a != b for a, b in zip(decisions[name], nominal))

    write_csv(OUT / "threshold_perturbation_route29.csv", out_rows)

    r54 = read_csv(ROOT / "tmp" / "route54" / "locked_screening_route54_blind_lowtail_diag_p1_20260603_run1.csv")
    r54_rows: list[dict[str, object]] = []
    for name, mass_min, ent_min, margin_min, b2n_max, hbf_max in variants:
        pass_count = 0
        for row in r54:
            if (
                mass_min <= f(row, "delta_novel_mass") < 0
                and ent_min <= f(row, "delta_entropy") < 0
                and f(row, "delta_abs_margin") > margin_min
                and f(row, "base_to_novel_ratio") < b2n_max
                and f(row, "high_conf_base_flip_ratio") < hbf_max
            ):
                pass_count += 1
        r54_rows.append(
            {
                "variant": name,
                "blind_candidates": len(r54),
                "pass_count": pass_count,
                "decision_summary": "all_reject" if pass_count == 0 else "changed",
            }
        )
    write_csv(OUT / "threshold_perturbation_route54_blind.csv", r54_rows)


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    idx = 0
    while idx < len(order):
        j = idx
        while j + 1 < len(order) and values[order[j + 1]] == values[order[idx]]:
            j += 1
        rank = (idx + j + 2) / 2.0
        for k in range(idx, j + 1):
            ranks[order[k]] = rank
        idx = j + 1
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else float("nan")


def budget_summary() -> None:
    cand = read_csv(ROOT / "logs" / "route30_short_epoch" / "route30_ep15_candidate_summary_plus_blks1.csv")
    scopes: list[tuple[str, list[dict[str, str]]]] = [("overall", cand)]
    by_dataset: dict[str, list[dict[str, str]]] = {}
    for row in cand:
        by_dataset.setdefault(row["dataset"], []).append(row)
    scopes.extend(sorted(by_dataset.items()))

    rows: list[dict[str, object]] = []
    for scope, group in scopes:
        short = [f(row, "ep15_HM") for row in group]
        full = [f(row, "full20_HM") for row in group]
        spear = pearson(rankdata(short), rankdata(full))
        pr = pearson(short, full)
        top_full = max(group, key=lambda row: f(row, "full20_HM"))["candidate"]
        short_ranked = sorted(group, key=lambda row: f(row, "ep15_HM"), reverse=True)
        rows.append(
            {
                "scope": scope,
                "candidates": len(group),
                "pearson_short_full_HM": f"{pr:.3f}",
                "spearman_short_full_HM": f"{spear:.3f}",
                "top1_hit": str(short_ranked[0]["candidate"] == top_full),
                "top2_hit": str(top_full in {row["candidate"] for row in short_ranked[:2]}),
                "full_best_candidate": top_full,
                "short_top1_candidate": short_ranked[0]["candidate"],
                "mean_wall_ratio": f"{mean(f(row, 'wall_ratio') for row in group):.3f}",
            }
        )
    write_csv(OUT / "budget_short_full_rank_summary.csv", rows)

    large = read_csv(ROOT / "tmp" / "route29_current" / "route29_bcs_large_pool_summary.csv")
    gate = read_csv(ROOT / "tmp" / "route29_current" / "route29_bcs_gate_summary.csv")
    short_ratio = mean(f(row, "wall_ratio") for row in cand)
    cost_rows: list[dict[str, object]] = []
    for row in large:
        n = f(row, "candidate_count")
        k = f(row, "top_k")
        exhaustive = 1 + n
        diag_only = 1 + k
        short_to_full = 1 + n * short_ratio + k * (1 - short_ratio)
        cost_rows.append(
            {
                "scope": f"large_top{int(k)}_{row['dataset']}_{row['split']}",
                "candidate_count": int(n),
                "selected_count": int(k),
                "reference_included_exhaustive_units": f"{exhaustive:.3f}",
                "reference_included_diag_only_units": f"{diag_only:.3f}",
                "reference_included_short_to_full_units": f"{short_to_full:.3f}",
                "diag_only_end_to_end_reduction": f"{(exhaustive - diag_only) / exhaustive:.3f}",
                "short_to_full_end_to_end_reduction": f"{(exhaustive - short_to_full) / exhaustive:.3f}",
            }
        )
    for row in gate:
        n = f(row, "groups")
        keep = f(row, "keep_count")
        exhaustive = 1 + n
        gated = 1 + keep
        cost_rows.append(
            {
                "scope": row["scope"],
                "candidate_count": int(n),
                "selected_count": int(keep),
                "reference_included_exhaustive_units": f"{exhaustive:.3f}",
                "reference_included_diag_only_units": f"{gated:.3f}",
                "reference_included_short_to_full_units": "",
                "diag_only_end_to_end_reduction": f"{(exhaustive - gated) / exhaustive:.3f}",
                "short_to_full_end_to_end_reduction": "",
            }
        )
    write_csv(OUT / "budget_end_to_end_cost_estimate.csv", cost_rows)


def action_mapping() -> None:
    rows = [
        {
            "action_family": "Reference",
            "operation_object": "No candidate-side correction",
            "public_parameters": "none",
            "changes_training": "no",
            "changes_inference_logits": "no",
            "design_motivation": "Fallback when label-free evidence does not justify intervention",
            "internal_labels": "reference; fgtight; v3U baseline labels",
        },
        {
            "action_family": "Novel evidence expansion with background cap",
            "operation_object": "Pseudo-label/logit support for low-tail novel regions",
            "public_parameters": "expansion factor in {1.25, 1.375}; background cap in {1, 1.5, 2}",
            "changes_training": "yes",
            "changes_inference_logits": "indirectly",
            "design_motivation": "Recover under-recognized novel regions while limiting background absorption",
            "internal_labels": "expand125_bgcap1; expand125_bgcap15; expand125_bgcap2; expand1375_bgcap2",
        },
        {
            "action_family": "Class-wise base-novel calibration",
            "operation_object": "Per-class logits or calibrated classifier scores",
            "public_parameters": "calibration strength alpha in {0.10, 0.50}; budget top-k in {2, 3}",
            "changes_training": "optional",
            "changes_inference_logits": "yes",
            "design_motivation": "Rebalance base-novel logit geometry without changing the backbone",
            "internal_labels": "CW_0.10; CW_0.50; BaseCW_0.50; BudgetCW_top2; BudgetCW_top3",
        },
        {
            "action_family": "Candidate reference variant",
            "operation_object": "Previously validated adaptation variant",
            "public_parameters": "manifest-defined reference variant",
            "changes_training": "yes",
            "changes_inference_logits": "indirectly",
            "design_motivation": "Provide conservative alternatives for stable splits",
            "internal_labels": "v3U; v3J; v3U_vs_v3J",
        },
        {
            "action_family": "Support-balanced low-tail probe",
            "operation_object": "Support balancing plus expansion/background cap",
            "public_parameters": "support-balanced or novel-balanced sampling; expansion/background cap as above",
            "changes_training": "yes",
            "changes_inference_logits": "indirectly",
            "design_motivation": "Audit whether low-tail recovery candidates pass frozen evidence checks",
            "internal_labels": "sbal; nbmix; route44/route48 low-tail probes",
        },
        {
            "action_family": "Ablation-only diagnostic",
            "operation_object": "Disabled or reduced GFS-VL components",
            "public_parameters": "component off or block count",
            "changes_training": "yes",
            "changes_inference_logits": "indirectly",
            "design_motivation": "Stress-test that the router does not accept non-deployable ablations",
            "internal_labels": "aioff; blks1; blks2",
        },
    ]
    write_csv(OUT / "action_family_public_mapping.csv", rows)


def candidate_availability() -> None:
    rows = [
        {
            "setting": "Main 1-shot replay",
            "candidate_families_available": "Reference; novel expansion with background cap; class-wise base-novel calibration; reference variants",
            "reported_candidate_count": "1-10 per split",
            "availability_protocol": "Shared public family super-pool; unavailable candidates reflect completed checkpoints and family applicability",
        },
        {
            "setting": "Main 5-shot replay",
            "candidate_families_available": "Reference variants; class-wise calibration; budget top-k candidates",
            "reported_candidate_count": "1 diagnostic candidate per split; replay manifest also instantiates reference/calibration actions",
            "availability_protocol": "Shared public family super-pool; availability is not determined by final metrics",
        },
        {
            "setting": "Post-freeze low-tail blind replay",
            "candidate_families_available": "Novel expansion with background cap; support-balanced low-tail probe",
            "reported_candidate_count": "4",
            "availability_protocol": "Generated after the rule freeze, with no HM/IoU filtering before screening",
        },
        {
            "setting": "Budget audit",
            "candidate_families_available": "Reference-like candidate; screened best; ablation diagnostic",
            "reported_candidate_count": "6 paired short/full candidates",
            "availability_protocol": "Audit subset selected to test short/full ranking and cost estimates",
        },
    ]
    write_csv(OUT / "candidate_pool_availability.csv", rows)


def route54_blind_summary() -> None:
    locked = read_csv(ROOT / "tmp" / "route54" / "locked_screening_route54_blind_lowtail_diag_p1_20260603_run1.csv")
    audit_paths = [
        ROOT / "tmp" / "route54" / "results_route54_blind_lowtail_audit_topreject_p1_20260603_run1.csv",
        ROOT / "tmp" / "route54" / "results_route54_blind_lowtail_audit_rest_p1_20260603_run1.csv",
    ]
    audit: list[dict[str, str]] = []
    for path in audit_paths:
        if path.is_file():
            audit.extend(read_csv(path))
    rows: list[dict[str, object]] = []
    audit_by_candidate = {row["candidate_id"]: row for row in audit}
    reference_hm_by_pool = {
        "blind_pool_01": 0.3874,
        "blind_pool_02": 0.2942,
    }
    # locked_screening intentionally hides candidate_id. Use training plan only to join audit status.
    plan = read_csv(ROOT / "tmp" / "route54" / "locked_training_plan_route54_blind_lowtail_diag_p1_20260603_run1.csv")
    by_blind = {row["blind_candidate_id"]: row for row in plan}
    for row in locked:
        plan_row = by_blind[row["blind_candidate_id"]]
        audit_row = audit_by_candidate.get(plan_row["candidate_id"], {})
        reference_hm = reference_hm_by_pool.get(row["blind_pool_id"])
        audit_hm = f(audit_row, "HM", float("nan")) if audit_row else float("nan")
        rows.append(
            {
                "blind_pool_id": row["blind_pool_id"],
                "blind_candidate_id": row["blind_candidate_id"],
                "family": row["family"],
                "screen_decision": row["screen_decision"],
                "failure_mode": "not_bounded_evidence_correction",
                "delta_novel_mass": row["delta_novel_mass"],
                "delta_entropy": row["delta_entropy"],
                "delta_abs_margin": row["delta_abs_margin"],
                "base_to_novel_ratio": row["base_to_novel_ratio"],
                "high_conf_base_flip_ratio": row["high_conf_base_flip_ratio"],
                "reference_HM": f"{reference_hm:.4f}" if reference_hm is not None else "",
                "audit_HM_if_trained": audit_row.get("HM", ""),
                "audit_delta_HM": f"{audit_hm - reference_hm:+.4f}" if audit_row and reference_hm is not None else "",
                "audit_note": "audit_only_not_used_for_screening" if audit_row else "not_trained",
            }
        )
    write_csv(OUT / "route54_blind_replay_audit_summary.csv", rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    perturbation_summary()
    budget_summary()
    action_mapping()
    candidate_availability()
    route54_blind_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
