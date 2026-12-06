#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

import route26_ulfr_p2p4 as route26


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "libra3d_reviewer_risk_20260604"
ROUTE54 = ROOT / "tmp" / "route54"
ROUTE54_UPDATE = ROOT / "tmp" / "route54_manuscript_update"

Row = dict[str, object]
Key = tuple[int, str, str]

MASS_NOMINAL = -0.10
ENT_NOMINAL = -0.20
RB2N_NOMINAL = 0.08
RHBF_NOMINAL = 0.05
SHORT15_WALL_RATIO = 0.491


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[Row], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fields.append(key)
                    seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def f(value: object, default: float = 0.0) -> float:
    return route26.f(value, default)


def ref_hm(row: Row) -> float:
    return f(row.get("reference_HM_for_audit", row.get("reference_HM", "")))


def delta_hm(row: Row) -> float:
    if row.get("delta_vs_reference_HM", "") != "":
        return f(row.get("delta_vs_reference_HM"))
    return f(row.get("delta_HM"))


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def boolish(value: object) -> bool:
    return value is True or str(value).lower() == "true"


def group_candidates(candidates: list[Row]) -> dict[Key, list[Row]]:
    grouped: dict[Key, list[Row]] = defaultdict(list)
    for row in candidates:
        grouped[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)
    return grouped


def score(row: Row) -> float:
    return route26.recovery_score(row)


def gate_with_thresholds(
    row: Row,
    *,
    mass_lb: float = MASS_NOMINAL,
    ent_lb: float = ENT_NOMINAL,
    rb2n_bound: float = RB2N_NOMINAL,
    rhbf_bound: float = RHBF_NOMINAL,
    require_core: bool = True,
) -> bool:
    if require_core and not route26.core_action(row):
        return False
    return (
        f(row.get("delta_novel_mass")) < 0.0
        and f(row.get("delta_novel_mass")) >= mass_lb
        and f(row.get("delta_entropy")) < 0.0
        and f(row.get("delta_entropy")) >= ent_lb
        and f(row.get("delta_abs_margin")) > 0.0
        and f(row.get("base_to_novel_ratio")) < rb2n_bound
        and f(row.get("high_conf_base_flip_ratio")) < rhbf_bound
    )


def family_bucket(row: Row) -> str:
    family = str(row.get("family", ""))
    candidate = str(row.get("candidate", ""))
    merged = f"{family} {candidate}".lower()
    if "cw" in merged or "calibration" in merged:
        return "classwise_calibration"
    if "v3u" in merged or "original" in merged or "reference" in merged or "fgtight" == family.lower():
        return "reference_variant"
    if "sbal" in merged or "balanced" in merged or "lowtail" in merged:
        return "low_tail_probe"
    if "expand" in merged or "bgcap" in merged or "tight_bgcap" in merged or "context" in merged:
        return "expansion_cap"
    if "ablation" in merged or "disabled" in merged or "blks" in merged:
        return "ablation_or_disabled"
    return "other"


def oracle_by_group(refs: dict[Key, Row], grouped: dict[Key, list[Row]]) -> dict[Key, Row]:
    oracle: dict[Key, Row] = {}
    for key, ref in refs.items():
        candidates = grouped.get(key, [])
        best = max(candidates, key=lambda row: f(row.get("candidate_HM")), default=None)
        if best is not None and f(best.get("candidate_HM")) > f(ref.get("HM")):
            oracle[key] = {
                "HM": f(best.get("candidate_HM")),
                "delta": f(best.get("candidate_HM")) - f(ref.get("HM")),
                "candidate": best.get("candidate", ""),
                "family": best.get("family", ""),
            }
        else:
            oracle[key] = {
                "HM": f(ref.get("HM")),
                "delta": 0.0,
                "candidate": ref.get("method", ""),
                "family": ref.get("family", ""),
            }
    return oracle


def replay_pool(
    refs: dict[Key, Row],
    candidates: list[Row],
    pass_rule: Callable[[Row], bool],
) -> tuple[list[Row], dict[Key, Row]]:
    grouped = group_candidates(candidates)
    oracle = oracle_by_group(refs, grouped)
    rows: list[Row] = []
    for key in sorted(refs):
        ref = refs[key]
        group = grouped.get(key, [])
        passed = [row for row in group if pass_rule(row)]
        if passed:
            ranked = sorted(passed, key=score, reverse=True)
            selected = ranked[0]
            hm = f(selected.get("candidate_HM"))
            delta = hm - f(ref.get("HM"))
            rows.append(
                {
                    "shot": key[0],
                    "dataset": key[1],
                    "split": key[2],
                    "selected": True,
                    "selected_candidate": selected.get("candidate", ""),
                    "selected_family": selected.get("family", ""),
                    "selected_bucket": family_bucket(selected),
                    "selected_score": score(selected),
                    "selected_HM": hm,
                    "reference_HM": f(ref.get("HM")),
                    "delta_HM": delta,
                    "top2_candidates": ";".join(str(row.get("candidate", "")) for row in ranked[:2]),
                    "top2_contains_oracle": any(
                        str(row.get("candidate", "")) == str(oracle[key].get("candidate", ""))
                        and f(row.get("candidate_HM")) >= f(ref.get("HM"))
                        for row in ranked[:2]
                    ),
                    "top1_is_oracle": str(selected.get("candidate", "")) == str(oracle[key].get("candidate", ""))
                    and f(selected.get("candidate_HM")) >= f(ref.get("HM")),
                }
            )
        else:
            rows.append(
                {
                    "shot": key[0],
                    "dataset": key[1],
                    "split": key[2],
                    "selected": False,
                    "selected_candidate": ref.get("method", ""),
                    "selected_family": ref.get("family", ""),
                    "selected_bucket": "reference_fallback",
                    "selected_score": "",
                    "selected_HM": f(ref.get("HM")),
                    "reference_HM": f(ref.get("HM")),
                    "delta_HM": 0.0,
                    "top2_candidates": "",
                    "top2_contains_oracle": oracle[key]["delta"] == 0.0,
                    "top1_is_oracle": oracle[key]["delta"] == 0.0,
                }
            )
    return rows, oracle


def summarize_replay(rows: list[Row], oracle: dict[Key, Row]) -> Row:
    selected = [row for row in rows if boolish(row.get("selected"))]
    selected_deltas = [f(row.get("delta_HM")) for row in selected]
    all_deltas = [f(row.get("delta_HM")) for row in rows]
    gaps = []
    for row in rows:
        key = (int(row["shot"]), str(row["dataset"]), str(row["split"]))
        gaps.append(f(oracle[key]["HM"]) - f(row["selected_HM"]))
    return {
        "groups": len(rows),
        "selected_count": len(selected),
        "selected_families": "; ".join(
            f"{name}:{count}" for name, count in sorted(Counter(str(row["selected_bucket"]) for row in selected).items())
        ),
        "mean_delta_all_after_fallback": mean(all_deltas),
        "mean_delta_selected": mean(selected_deltas),
        "negative_selected_cases": sum(1 for value in selected_deltas if value < 0),
        "best_hit_top1_count": sum(1 for row in rows if boolish(row.get("top1_is_oracle"))),
        "best_hit_top2_count": sum(1 for row in rows if boolish(row.get("top2_contains_oracle"))),
        "best_hit_top1_rate": mean(1.0 if boolish(row.get("top1_is_oracle")) else 0.0 for row in rows),
        "best_hit_top2_rate": mean(1.0 if boolish(row.get("top2_contains_oracle")) else 0.0 for row in rows),
        "policy_HM": mean(f(row.get("selected_HM")) for row in rows),
        "reference_HM": mean(f(row.get("reference_HM")) for row in rows),
        "oracle_in_pool_HM": mean(f(oracle[(int(row["shot"]), str(row["dataset"]), str(row["split"]))]["HM"]) for row in rows),
        "oracle_gap": mean(gaps),
        "training_cost_units": len(selected),
    }


def dense_threshold_sweeps(refs: dict[Key, Row], candidates: list[Row]) -> None:
    mass_grid = [-0.14, -0.12, -0.10, -0.08, -0.06]
    ent_grid = [-0.28, -0.24, -0.20, -0.16, -0.12]
    flip_grid = [0.04, 0.06, 0.08, 0.10, 0.12]
    hbf_grid = [0.03, 0.04, 0.05, 0.06, 0.07]

    mass_rows: list[Row] = []
    for mass_lb in mass_grid:
        for ent_lb in ent_grid:
            rows, oracle = replay_pool(
                refs,
                candidates,
                lambda row, m=mass_lb, e=ent_lb: gate_with_thresholds(row, mass_lb=m, ent_lb=e),
            )
            summary = summarize_replay(rows, oracle)
            mass_rows.append(
                {
                    "source_scope": "development_audit_all_candidate_diag",
                    "sweep": "mass_entropy",
                    "delta_mass_lower_bound": mass_lb,
                    "delta_entropy_lower_bound": ent_lb,
                    "rb2n_bound": RB2N_NOMINAL,
                    "rhbf_bound": RHBF_NOMINAL,
                    "is_nominal": mass_lb == MASS_NOMINAL and ent_lb == ENT_NOMINAL,
                    **summary,
                }
            )
    write_csv(OUT / "dense_threshold_sweep_mass_entropy.csv", mass_rows)

    flip_rows: list[Row] = []
    for rb2n in flip_grid:
        for rhbf in hbf_grid:
            rows, oracle = replay_pool(
                refs,
                candidates,
                lambda row, r=rb2n, h=rhbf: gate_with_thresholds(row, rb2n_bound=r, rhbf_bound=h),
            )
            summary = summarize_replay(rows, oracle)
            flip_rows.append(
                {
                    "source_scope": "development_audit_all_candidate_diag",
                    "sweep": "flip_risk",
                    "delta_mass_lower_bound": MASS_NOMINAL,
                    "delta_entropy_lower_bound": ENT_NOMINAL,
                    "rb2n_bound": rb2n,
                    "rhbf_bound": rhbf,
                    "is_nominal": rb2n == RB2N_NOMINAL and rhbf == RHBF_NOMINAL,
                    **summary,
                }
            )
    write_csv(OUT / "dense_threshold_sweep_flip_risk.csv", flip_rows)


def filter_pool(name: str, candidates: list[Row]) -> tuple[list[Row], str]:
    if name == "all_diagnostic_candidates":
        return candidates, "ok"
    if name == "drop_expansion_cap":
        return [row for row in candidates if family_bucket(row) != "expansion_cap"], "ok"
    if name == "drop_classwise_calibration":
        kept = [row for row in candidates if family_bucket(row) != "classwise_calibration"]
        return kept, "ok_no_classwise_rows_in_diagnostic_manifest"
    if name == "drop_reference_variants":
        return [row for row in candidates if family_bucket(row) != "reference_variant"], "ok"
    if name == "only_expansion_cap":
        return [row for row in candidates if family_bucket(row) == "expansion_cap"], "ok"
    if name == "only_calibration":
        return [], "not_reroutable_no_classwise_diagnostic_rows"
    if name == "only_reference_variants":
        return [row for row in candidates if family_bucket(row) == "reference_variant"], "ok"
    raise ValueError(name)


def pool_ablation(refs: dict[Key, Row], candidates: list[Row]) -> None:
    pool_names = [
        "all_diagnostic_candidates",
        "drop_expansion_cap",
        "drop_classwise_calibration",
        "drop_reference_variants",
        "only_expansion_cap",
        "only_calibration",
        "only_reference_variants",
    ]
    rows_out: list[Row] = []
    for name in pool_names:
        pool, status = filter_pool(name, candidates)
        if not pool:
            rows_out.append(
                {
                    "source_scope": "development_audit_all_candidate_diag",
                    "pool": name,
                    "status": status,
                    "candidate_count": 0,
                    "pass_count": 0,
                    "selected_families": "",
                    "policy_HM": "",
                    "delta_HM_vs_reference": "",
                    "oracle_in_pool_HM": "",
                    "oracle_gap": "",
                    "training_cost_units": "",
                }
            )
            continue
        replay, oracle = replay_pool(refs, pool, gate_with_thresholds)
        summary = summarize_replay(replay, oracle)
        rows_out.append(
            {
                "source_scope": "development_audit_all_candidate_diag",
                "pool": name,
                "status": status,
                "candidate_count": len(pool),
                "pass_count": sum(1 for row in pool if gate_with_thresholds(row)),
                "delta_HM_vs_reference": summary["mean_delta_all_after_fallback"],
                **summary,
            }
        )
    write_csv(OUT / "candidate_family_pool_ablation.csv", rows_out)


def failure_conditions(row: Row) -> list[str]:
    checks = [
        ("qcore", route26.core_action(row)),
        ("delta_mass_negative", f(row.get("delta_novel_mass")) < 0.0),
        ("delta_mass_lower_bound", f(row.get("delta_novel_mass")) >= MASS_NOMINAL),
        ("delta_entropy_negative", f(row.get("delta_entropy")) < 0.0),
        ("delta_entropy_lower_bound", f(row.get("delta_entropy")) >= ENT_NOMINAL),
        ("delta_margin_positive", f(row.get("delta_abs_margin")) > 0.0),
        ("rb2n_bound", f(row.get("base_to_novel_ratio")) < RB2N_NOMINAL),
        ("rhbf_bound", f(row.get("high_conf_base_flip_ratio")) < RHBF_NOMINAL),
    ]
    return [name for name, ok in checks if not ok]


def near_boundary(row: Row, failures: list[str]) -> bool:
    distances = [
        abs(f(row.get("delta_novel_mass")) - 0.0),
        abs(f(row.get("delta_novel_mass")) - MASS_NOMINAL),
        abs(f(row.get("delta_entropy")) - 0.0),
        abs(f(row.get("delta_entropy")) - ENT_NOMINAL),
        abs(f(row.get("delta_abs_margin")) - 0.0),
        abs(f(row.get("base_to_novel_ratio")) - RB2N_NOMINAL),
        abs(f(row.get("high_conf_base_flip_ratio")) - RHBF_NOMINAL),
    ]
    return len(failures) <= 1 or min(distances) <= 0.01


def reject_category(row: Row, failures: list[str]) -> str:
    risk_heavy = (
        f(row.get("base_to_novel_ratio")) >= RB2N_NOMINAL * 1.25
        or f(row.get("high_conf_base_flip_ratio")) >= RHBF_NOMINAL * 1.25
    )
    if risk_heavy:
        return "risk-heavy reject"
    if near_boundary(row, failures):
        return "near-boundary reject"
    if f(row.get("delta_HM")) > 0:
        return "diagnostic-mismatch reject"
    return "non-improving reject"


def route54_rejected_rows() -> list[Row]:
    summary_path = ROUTE54_UPDATE / "route54_blind_replay_audit_summary.csv"
    if not summary_path.exists():
        return []
    rows: list[Row] = []
    for raw in read_csv(summary_path):
        row: Row = {
            "source_scope": "post_freeze_route54_blind_audit",
            "shot": "1",
            "dataset": "",
            "split": "",
            "candidate": raw.get("blind_candidate_id", ""),
            "family": raw.get("family", ""),
            "candidate_HM": raw.get("audit_HM_if_trained", ""),
            "reference_HM": raw.get("reference_HM", ""),
            "delta_HM": raw.get("audit_delta_HM", "0").replace("+", ""),
            "delta_novel_mass": raw.get("delta_novel_mass", ""),
            "delta_entropy": raw.get("delta_entropy", ""),
            "delta_abs_margin": raw.get("delta_abs_margin", ""),
            "base_to_novel_ratio": raw.get("base_to_novel_ratio", ""),
            "high_conf_base_flip_ratio": raw.get("high_conf_base_flip_ratio", ""),
            "disagreement_ratio": "",
            "screen_decision": raw.get("screen_decision", "reject"),
        }
        failures = failure_conditions(row)
        category = reject_category(row, failures)
        row.update(
            {
                "gate_pass": False,
                "failure_conditions": ";".join(failures),
                "failure_count": len(failures),
                "false_negative": f(row.get("delta_HM")) > 0,
                "reject_category": category,
                "audit_only": True,
            }
        )
        rows.append(row)
    return rows


def rejected_candidate_audit(candidates: list[Row]) -> list[Row]:
    rows: list[Row] = []
    for cand in candidates:
        gate_pass = gate_with_thresholds(cand)
        if gate_pass:
            continue
        failures = failure_conditions(cand)
        row = {
            "source_scope": "development_audit_all_candidate_diag",
            "shot": cand.get("shot", ""),
            "dataset": cand.get("dataset", ""),
            "split": cand.get("split", ""),
            "candidate": cand.get("candidate", ""),
            "family": cand.get("family", ""),
            "candidate_HM": cand.get("candidate_HM", ""),
            "reference_HM": ref_hm(cand),
            "delta_HM": delta_hm(cand),
            "delta_novel_mass": cand.get("delta_novel_mass", ""),
            "delta_entropy": cand.get("delta_entropy", ""),
            "delta_abs_margin": cand.get("delta_abs_margin", ""),
            "base_to_novel_ratio": cand.get("base_to_novel_ratio", ""),
            "high_conf_base_flip_ratio": cand.get("high_conf_base_flip_ratio", ""),
            "disagreement_ratio": cand.get("disagreement_ratio", ""),
            "screen_decision": "reject",
            "gate_pass": False,
            "failure_conditions": ";".join(failures),
            "failure_count": len(failures),
            "false_negative": delta_hm(cand) > 0,
            "reject_category": reject_category(cand, failures),
            "audit_only": True,
        }
        rows.append(row)
    rows.extend(route54_rejected_rows())
    write_csv(OUT / "rejected_candidate_audit_rows.csv", rows)
    summary: list[Row] = []
    for scope in sorted({str(row["source_scope"]) for row in rows}):
        scope_rows = [row for row in rows if str(row["source_scope"]) == scope]
        for category in ["all"] + sorted({str(row["reject_category"]) for row in scope_rows}):
            cat_rows = scope_rows if category == "all" else [row for row in scope_rows if str(row["reject_category"]) == category]
            if not cat_rows:
                continue
            summary.append(
                {
                    "source_scope": scope,
                    "reject_category": category,
                    "rejected_count": len(cat_rows),
                    "false_negative_count": sum(1 for row in cat_rows if boolish(row.get("false_negative"))),
                    "false_negative_rate": mean(1.0 if boolish(row.get("false_negative")) else 0.0 for row in cat_rows),
                    "mean_delta_HM": mean(f(row.get("delta_HM")) for row in cat_rows),
                    "negative_or_zero_count": sum(1 for row in cat_rows if f(row.get("delta_HM")) <= 0),
                }
            )
    write_csv(OUT / "rejected_candidate_audit_summary.csv", summary)
    return rows


def staged_escalation_summary(rejected_rows: list[Row]) -> None:
    for_scope = [row for row in rejected_rows if str(row.get("source_scope")) == "development_audit_all_candidate_diag"]
    strategies = {
        "hard_reject_reference_fallback": lambda row: False,
        "always_escalate_rejected_short15_proxy": lambda row: True,
        "near_boundary_escalate_short15_proxy": lambda row: str(row.get("reject_category")) == "near-boundary reject",
        "near_or_mismatch_escalate_short15_proxy": lambda row: str(row.get("reject_category")) in {
            "near-boundary reject",
            "diagnostic-mismatch reject",
        },
    }
    rows: list[Row] = []
    for scope_name, scope_rows in [
        ("development_audit_all_candidate_diag", for_scope),
        ("post_freeze_route54_blind_audit", [row for row in rejected_rows if str(row.get("source_scope")) == "post_freeze_route54_blind_audit"]),
    ]:
        for strategy, selector in strategies.items():
            chosen = [row for row in scope_rows if selector(row)]
            rows.append(
                {
                    "source_scope": scope_name,
                    "strategy": strategy,
                    "analysis_type": "audit_simulation_using_post_routing_HM_not_router_input",
                    "extra_short15_cost_units": len(chosen) * SHORT15_WALL_RATIO,
                    "escalated_rejects": len(chosen),
                    "recovered_false_negatives": sum(1 for row in chosen if f(row.get("delta_HM")) > 0),
                    "negative_escalations": sum(1 for row in chosen if f(row.get("delta_HM")) <= 0),
                    "net_delta_if_all_escalated_were_deployed": mean(f(row.get("delta_HM")) for row in chosen) if chosen else 0.0,
                    "positive_recovered_delta_sum": sum(max(0.0, f(row.get("delta_HM"))) for row in chosen),
                    "cost_normalized_positive_gain": (
                        sum(max(0.0, f(row.get("delta_HM"))) for row in chosen) / (len(chosen) * SHORT15_WALL_RATIO)
                        if chosen
                        else 0.0
                    ),
                }
            )

    actual_probe_rows: list[Row] = []
    for path in [
        ROOT / "tmp" / "route49" / "results_route49_lowtail_init5_budget_gate_p1_20260603_run1.csv",
        ROOT / "tmp" / "route51" / "results_route51_lowtail_stage2_budget_gate_p1_20260603_run1.csv",
        ROOT / "tmp" / "route53" / "results_route53_lowtail_tiny_stage3_budget_p1_20260603_run1.csv",
    ]:
        if not path.exists():
            continue
        for raw in read_csv(path):
            actual_probe_rows.append(
                {
                    "source_file": str(path),
                    "tag": raw.get("tag", ""),
                    "wave": raw.get("wave", ""),
                    "extra_epochs": raw.get("extra_epochs", ""),
                    "dataset": raw.get("dataset", ""),
                    "split": raw.get("split", ""),
                    "candidate": raw.get("candidate", ""),
                    "HM": raw.get("HM", ""),
                    "source_HM": raw.get("source_HM", raw.get("ep15_HM", "")),
                    "delta_HM_vs_source": raw.get("delta_HM_vs_source", raw.get("delta_HM_vs_ep15", "")),
                    "status": raw.get("status", ""),
                    "audit_note": "actual small-budget/continuation probe; not used to revise frozen gate",
                }
            )
    write_csv(OUT / "staged_escalation_audit_simulation.csv", rows)
    write_csv(OUT / "staged_escalation_existing_probe_rows.csv", actual_probe_rows)


def random_subset_controls(refs: dict[Key, Row], candidates: list[Row]) -> None:
    rng = random.Random(20260604)
    pool_names = ["all_diagnostic_candidates", "only_expansion_cap", "drop_expansion_cap", "drop_reference_variants"]
    rows_out: list[Row] = []
    for pool_name in pool_names:
        pool, status = filter_pool(pool_name, candidates)
        if not pool:
            continue
        replay, oracle = replay_pool(refs, pool, gate_with_thresholds)
        actual = summarize_replay(replay, oracle)
        grouped = group_candidates(pool)
        keys = [key for key in sorted(refs) if grouped.get(key)]
        target = int(actual["selected_count"])
        random_delta_all: list[float] = []
        random_negatives: list[int] = []
        random_best_hits: list[float] = []
        trials = 10000
        for _ in range(trials):
            selected_keys = set(rng.sample(keys, k=min(target, len(keys))))
            total_delta = 0.0
            neg = 0
            best_hits = 0
            for key in sorted(refs):
                if key not in selected_keys or not grouped.get(key):
                    if oracle[key]["delta"] == 0.0:
                        best_hits += 1
                    continue
                choice = rng.choice(grouped[key])
                delta = f(choice.get("candidate_HM")) - f(refs[key].get("HM"))
                total_delta += delta
                if delta < 0:
                    neg += 1
                if str(choice.get("candidate", "")) == str(oracle[key].get("candidate", "")) and f(choice.get("candidate_HM")) >= f(refs[key].get("HM")):
                    best_hits += 1
            random_delta_all.append(total_delta / len(refs))
            random_negatives.append(neg)
            random_best_hits.append(best_hits / len(refs))
        rows_out.append(
            {
                "source_scope": "development_audit_all_candidate_diag",
                "pool": pool_name,
                "status": status,
                "candidate_count": len(pool),
                "same_selected_budget": target,
                "libra_delta_all_after_fallback": actual["mean_delta_all_after_fallback"],
                "libra_negative_selected_cases": actual["negative_selected_cases"],
                "libra_best_hit_top1_rate": actual["best_hit_top1_rate"],
                "random_trials": trials,
                "random_mean_delta_all_after_fallback": mean(random_delta_all),
                "random_best_delta_all_after_fallback": max(random_delta_all),
                "p_random_ge_libra_delta": mean(1.0 if value >= f(actual["mean_delta_all_after_fallback"]) else 0.0 for value in random_delta_all),
                "random_negative_selected_cases_mean": mean(float(value) for value in random_negatives),
                "random_best_hit_rate_mean": mean(random_best_hits),
            }
        )
    write_csv(OUT / "same_size_random_subset_control.csv", rows_out)


def locked_file_forbidden_input_audit() -> None:
    files = [
        ROUTE54 / "locked_screening_route54_blind_lowtail_diag_p1_20260603_run1.csv",
        ROUTE54 / "diagnostics_redacted_route54_blind_lowtail_diag_p1_20260603_run1.csv",
        ROUTE54 / "locked_training_plan_route54_blind_lowtail_diag_p1_20260603_run1.csv",
    ]
    forbidden_names = ["HM", "IoU", "dataset", "split", "query_label", "test_label", "validation_label"]
    rows: list[Row] = []
    for path in files:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
        lower_header = [name.lower() for name in header]
        hits = []
        for forbidden in forbidden_names:
            fl = forbidden.lower()
            if any(fl in name for name in lower_header):
                hits.append(forbidden)
        rows.append(
            {
                "file": str(path),
                "role": (
                    "locked_screening_pre_audit_training"
                    if "locked_screening" in path.name
                    else "redacted_diagnostics_pre_audit_training"
                    if "diagnostics_redacted" in path.name
                    else "locked_training_plan_after_screening"
                ),
                "columns": ";".join(header),
                "forbidden_column_hits": ";".join(hits),
                "passes_locked_screening_contract": "yes"
                if "locked_training_plan" not in path.name and not any(hit in {"HM", "IoU", "dataset", "split"} for hit in hits)
                else "post_screening_plan_contains_identity_for_audit_training"
                if "locked_training_plan" in path.name
                else "no",
            }
        )
    write_csv(OUT / "locked_file_forbidden_input_audit.csv", rows)


def split_level_candidate_accounting(refs: dict[Key, Row], candidates: list[Row]) -> None:
    grouped = group_candidates(candidates)
    rows: list[Row] = []
    for key in sorted(refs):
        group = grouped.get(key, [])
        replay, _ = replay_pool({key: refs[key]}, group, gate_with_thresholds)
        selected = replay[0] if replay else {}
        for cand in group:
            rows.append(
                {
                    "source_scope": "development_diagnostic_manifest",
                    "dataset": key[1],
                    "shot": key[0],
                    "split": key[2],
                    "candidate": cand.get("candidate", ""),
                    "family": cand.get("family", ""),
                    "family_bucket": family_bucket(cand),
                    "entered_diagnostic_audit": True,
                    "entered_deployment_manifest": boolish(selected.get("selected")) and cand.get("candidate") == selected.get("selected_candidate"),
                    "audit_only": True,
                    "missing_or_inapplicable": False,
                    "gate_pass": gate_with_thresholds(cand),
                    "selected_action": boolish(selected.get("selected")) and cand.get("candidate") == selected.get("selected_candidate"),
                    "candidate_HM_audit_only": cand.get("candidate_HM", ""),
                    "reference_HM": ref_hm(cand),
                    "delta_HM_audit_only": delta_hm(cand),
                    "forbidden_metric_available_only_after_audit": True,
                }
            )

    deployed_k5 = ROOT / "tmp" / "route26_current" / "route26_ulfr_replay_k5.csv"
    if deployed_k5.exists():
        for raw in read_csv(deployed_k5):
            rows.append(
                {
                    "source_scope": "main_5shot_deployed_action_manifest",
                    "dataset": raw.get("dataset", ""),
                    "shot": raw.get("shot", "5"),
                    "split": raw.get("split", ""),
                    "candidate": raw.get("selected_method", ""),
                    "family": raw.get("selected_family", ""),
                    "family_bucket": family_bucket({"family": raw.get("selected_family", ""), "candidate": raw.get("selected_method", "")}),
                    "entered_diagnostic_audit": raw.get("selected_by_ulfr", "") == "True",
                    "entered_deployment_manifest": True,
                    "audit_only": False,
                    "missing_or_inapplicable": False,
                    "gate_pass": raw.get("selected_by_ulfr", ""),
                    "selected_action": True,
                    "candidate_HM_audit_only": raw.get("HM", ""),
                    "reference_HM": raw.get("reference_HM", ""),
                    "delta_HM_audit_only": raw.get("delta_vs_reference_HM", ""),
                    "forbidden_metric_available_only_after_audit": True,
                }
            )

    write_csv(OUT / "split_level_candidate_accounting.csv", rows)


def main() -> int:
    refs, candidates = route26.load_inputs()
    candidate_rows = [dict(row) for row in candidates]
    for row in candidate_rows:
        row["family_bucket"] = family_bucket(row)

    dense_threshold_sweeps(refs, candidate_rows)
    pool_ablation(refs, candidate_rows)
    rejected_rows = rejected_candidate_audit(candidate_rows)
    staged_escalation_summary(rejected_rows)
    random_subset_controls(refs, candidate_rows)
    locked_file_forbidden_input_audit()
    split_level_candidate_accounting(refs, candidate_rows)

    manifest = {
        "out_dir": str(OUT),
        "generated_from": [
            str(ROOT / "tmp" / "route26_current"),
            str(ROOT / "tmp" / "route29_current"),
            str(ROUTE54),
            str(ROUTE54_UPDATE),
        ],
        "nominal_gate": {
            "delta_mass_lower_bound": MASS_NOMINAL,
            "delta_entropy_lower_bound": ENT_NOMINAL,
            "rb2n_bound": RB2N_NOMINAL,
            "rhbf_bound": RHBF_NOMINAL,
            "requires_delta_mass_negative": True,
            "requires_delta_entropy_negative": True,
            "requires_delta_margin_positive": True,
            "requires_qcore": True,
        },
        "note": "All HM/IoU fields in these outputs are audit-only measurements read after routing decisions; no table here should be treated as a deployable router input.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
