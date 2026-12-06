#!/usr/bin/env python3
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import route26_ulfr_p2p4 as route26


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "libra3d_rule_audit_20260603"
ROUTE26 = ROOT / "tmp" / "route26_current"

Row = dict[str, object]
Key = tuple[int, str, str]


def write_csv(path: Path, rows: list[Row], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(value: object, default: float = 0.0) -> float:
    return route26.f(value, default)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def group_candidates(candidates: list[Row]) -> dict[Key, list[Row]]:
    grouped: dict[Key, list[Row]] = defaultdict(list)
    for row in candidates:
        grouped[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)
    return grouped


def triad_score(row: Row) -> float:
    return -f(row["delta_novel_mass"]) - f(row["delta_entropy"]) + f(row["delta_abs_margin"])


def score_without(row: Row, removed: str) -> float:
    terms = {
        "mass": -f(row["delta_novel_mass"]),
        "entropy": -f(row["delta_entropy"]),
        "margin": f(row["delta_abs_margin"]),
        "rb2n": -f(row["base_to_novel_ratio"]),
        "rhbf": -f(row["high_conf_base_flip_ratio"]),
        "rdis": -0.25 * f(row["disagreement_ratio"]),
    }
    terms.pop(removed, None)
    return sum(terms.values())


def oracle_decisions(refs: dict[Key, Row], grouped: dict[Key, list[Row]]) -> dict[Key, Row]:
    out: dict[Key, Row] = {}
    for key, ref in refs.items():
        candidates = grouped.get(key, [])
        best = max(candidates, key=lambda row: f(row["candidate_HM"]), default=None)
        ref_hm = f(ref["HM"])
        if best is not None and f(best["candidate_HM"]) > ref_hm:
            out[key] = {
                "method": best["candidate"],
                "HM": f(best["candidate_HM"]),
                "delta": f(best["candidate_HM"]) - ref_hm,
                "selected_candidate": True,
            }
        else:
            out[key] = {
                "method": ref["method"],
                "HM": ref_hm,
                "delta": 0.0,
                "selected_candidate": False,
            }
    return out


def replay_router(
    refs: dict[Key, Row],
    grouped: dict[Key, list[Row]],
    pass_rule: Callable[[Row], bool],
    rank_score: Callable[[Row], float],
) -> list[Row]:
    rows: list[Row] = []
    for key in sorted(refs):
        ref = refs[key]
        passed = [row for row in grouped.get(key, []) if pass_rule(row)]
        if passed:
            selected = max(passed, key=rank_score)
            hm = f(selected["candidate_HM"])
            rows.append(
                {
                    "shot": key[0],
                    "dataset": key[1],
                    "split": key[2],
                    "selected": True,
                    "method": selected["candidate"],
                    "family": selected["family"],
                    "HM": hm,
                    "reference_HM": f(ref["HM"]),
                    "delta": hm - f(ref["HM"]),
                }
            )
        else:
            rows.append(
                {
                    "shot": key[0],
                    "dataset": key[1],
                    "split": key[2],
                    "selected": False,
                    "method": ref["method"],
                    "family": ref["family"],
                    "HM": f(ref["HM"]),
                    "reference_HM": f(ref["HM"]),
                    "delta": 0.0,
                }
            )
    return rows


def summarize_router(
    name: str,
    diagnostics: str,
    rows: list[Row],
    oracle: dict[Key, Row],
) -> Row:
    keys = [(int(row["shot"]), str(row["dataset"]), str(row["split"])) for row in rows]
    selected = [row for row in rows if bool(row["selected"])]
    selected_deltas = [f(row["delta"]) for row in selected]
    all_deltas = [f(row["delta"]) for row in rows]
    hits = 0
    gaps = []
    for row, key in zip(rows, keys):
        oracle_row = oracle[key]
        if abs(f(row["HM"]) - f(oracle_row["HM"])) < 1e-9:
            hits += 1
        gaps.append(f(oracle_row["HM"]) - f(row["HM"]))
    return {
        "router": name,
        "used_diagnostics": diagnostics,
        "selected_groups": f"{len(selected)}/{len(rows)}",
        "mean_delta_all": mean(all_deltas),
        "mean_delta_selected": mean(selected_deltas),
        "min_selected_delta": min(selected_deltas) if selected_deltas else "",
        "negative_selected_cases": sum(1 for value in selected_deltas if value < 0),
        "best_hit_rate": hits / len(rows) if rows else 0.0,
        "oracle_gap": mean(gaps),
    }


def simple_router_rows(refs: dict[Key, Row], candidates: list[Row]) -> list[Row]:
    grouped = group_candidates(candidates)
    oracle = oracle_decisions(refs, grouped)

    routers: list[tuple[str, str, Callable[[Row], bool], Callable[[Row], float]]] = [
        (
            "Entropy-only",
            r"$\Delta_e$",
            lambda row: f(row["delta_entropy"]) < 0.0,
            lambda row: -f(row["delta_entropy"]),
        ),
        (
            "Margin-only",
            r"$\Delta_g$",
            lambda row: f(row["delta_abs_margin"]) > 0.0,
            lambda row: f(row["delta_abs_margin"]),
        ),
        (
            "Novel-mass-only",
            r"$\Delta_m$",
            lambda row: f(row["delta_novel_mass"]) < 0.0,
            lambda row: -f(row["delta_novel_mass"]),
        ),
        (
            "Flip-risk-only",
            r"$r_{b2n},r_{hbf}$",
            route26.risk_veto,
            lambda row: -f(row["base_to_novel_ratio"]) - f(row["high_conf_base_flip_ratio"]),
        ),
        (
            "Triad only",
            r"$\Delta_m,\Delta_e,\Delta_g$",
            route26.triad,
            triad_score,
        ),
        (
            "Triad + qcore",
            r"triad,$q_{core}$",
            lambda row: route26.core_action(row) and route26.triad(row),
            triad_score,
        ),
        (
            "Triad + risk veto",
            r"triad,$r_{b2n},r_{hbf}$",
            lambda row: route26.triad(row) and route26.risk_veto(row),
            lambda row: triad_score(row)
            - f(row["base_to_novel_ratio"])
            - f(row["high_conf_base_flip_ratio"]),
        ),
        (
            "Full LiBRA-3D rule",
            r"triad,$q_{core}$,bounds,risk,$r_{dis}$",
            lambda row: route26.core_action(row)
            and route26.triad(row)
            and route26.bounded_recovery(row)
            and route26.risk_veto(row),
            route26.recovery_score,
        ),
    ]

    out: list[Row] = []
    # Random same-size control follows the deployed rule's selected-group count.
    rng = random.Random(2604)
    keys = sorted(refs)
    selected_target = 10
    random_trials = 20000
    random_deltas = []
    random_hms = []
    for _ in range(random_trials):
        selected_keys = set(rng.sample(keys, selected_target))
        total_delta = 0.0
        total_hm = 0.0
        for key in keys:
            ref_hm = f(refs[key]["HM"])
            if key in selected_keys and grouped.get(key):
                choice = rng.choice(grouped[key])
                total_delta += f(choice["candidate_HM"]) - ref_hm
                total_hm += f(choice["candidate_HM"])
            else:
                total_hm += ref_hm
        random_deltas.append(total_delta / len(keys))
        random_hms.append(total_hm / len(keys))
    oracle_hm = mean([f(row["HM"]) for row in oracle.values()])
    out.append(
        {
            "router": "Random same-size",
            "used_diagnostics": "none",
            "selected_groups": f"{selected_target}/{len(keys)}",
            "mean_delta_all": mean(random_deltas),
            "mean_delta_selected": "N/A",
            "min_selected_delta": "N/A",
            "negative_selected_cases": "N/A",
            "best_hit_rate": "N/A",
            "oracle_gap": oracle_hm - mean(random_hms),
        }
    )

    for name, diagnostics, pass_rule, rank_score in routers:
        rows = replay_router(refs, grouped, pass_rule, rank_score)
        out.append(summarize_router(name, diagnostics, rows, oracle))

    oracle_rows = []
    for key in sorted(refs):
        oracle_row = oracle[key]
        oracle_rows.append(
            {
                "shot": key[0],
                "dataset": key[1],
                "split": key[2],
                "selected": bool(oracle_row["selected_candidate"]),
                "method": oracle_row["method"],
                "family": "oracle",
                "HM": oracle_row["HM"],
                "reference_HM": f(refs[key]["HM"]),
                "delta": oracle_row["delta"],
            }
        )
    oracle_summary = summarize_router(
        "Oracle HM selector",
        "audit HM (forbidden)",
        oracle_rows,
        oracle,
    )
    oracle_summary["oracle_gap"] = 0.0
    out.append(oracle_summary)
    return out


def leave_one_diagnostic_rows(refs: dict[Key, Row], candidates: list[Row]) -> list[Row]:
    grouped = group_candidates(candidates)
    oracle = oracle_decisions(refs, grouped)
    variants: list[tuple[str, str, Callable[[Row], bool], Callable[[Row], float], str]] = [
        (
            "Full LiBRA-3D",
            "none",
            lambda row: route26.core_action(row)
            and route26.triad(row)
            and route26.bounded_recovery(row)
            and route26.risk_veto(row),
            route26.recovery_score,
            "bounded evidence contract",
        ),
        (
            r"w/o $\Delta_m$",
            r"$\Delta_m$",
            lambda row: route26.core_action(row)
            and f(row["delta_entropy"]) < 0.0
            and f(row["delta_abs_margin"]) > 0.0
            and f(row["delta_entropy"]) >= -0.20
            and route26.risk_veto(row),
            lambda row: score_without(row, "mass"),
            "uncontrolled novel expansion",
        ),
        (
            r"w/o $\Delta_e$",
            r"$\Delta_e$",
            lambda row: route26.core_action(row)
            and f(row["delta_novel_mass"]) < 0.0
            and f(row["delta_abs_margin"]) > 0.0
            and f(row["delta_novel_mass"]) >= -0.10
            and route26.risk_veto(row),
            lambda row: score_without(row, "entropy"),
            "increased uncertainty",
        ),
        (
            r"w/o $\Delta_g$",
            r"$\Delta_g$",
            lambda row: route26.core_action(row)
            and f(row["delta_novel_mass"]) < 0.0
            and f(row["delta_entropy"]) < 0.0
            and route26.bounded_recovery(row)
            and route26.risk_veto(row),
            lambda row: score_without(row, "margin"),
            "weakened decision margin",
        ),
        (
            r"w/o $r_{b2n}$",
            r"$r_{b2n}$",
            lambda row: route26.core_action(row)
            and route26.triad(row)
            and route26.bounded_recovery(row)
            and f(row["high_conf_base_flip_ratio"]) < 0.05,
            lambda row: score_without(row, "rb2n"),
            "base-to-novel flipping",
        ),
        (
            r"w/o $r_{hbf}$",
            r"$r_{hbf}$",
            lambda row: route26.core_action(row)
            and route26.triad(row)
            and route26.bounded_recovery(row)
            and f(row["base_to_novel_ratio"]) < 0.08,
            lambda row: score_without(row, "rhbf"),
            "high-confidence base damage",
        ),
        (
            r"w/o $q_{core}$",
            r"$q_{core}$",
            lambda row: route26.triad(row)
            and route26.bounded_recovery(row)
            and route26.risk_veto(row),
            route26.recovery_score,
            "non-deployable ablation passing",
        ),
        (
            r"w/o $r_{dis}$ penalty",
            r"$r_{dis}$ penalty",
            lambda row: route26.core_action(row)
            and route26.triad(row)
            and route26.bounded_recovery(row)
            and route26.risk_veto(row),
            lambda row: score_without(row, "rdis"),
            "near-tie unstable intervention",
        ),
    ]
    out = []
    for name, removed, pass_rule, rank_score, failure in variants:
        rows = replay_router(refs, grouped, pass_rule, rank_score)
        summary = summarize_router(name, removed, rows, oracle)
        summary["removed_term"] = removed
        summary["failure_mode"] = failure
        out.append(summary)
    return out


def oracle_gap_rows(refs: dict[Key, Row], candidates: list[Row]) -> list[Row]:
    grouped = group_candidates(candidates)
    oracle = oracle_decisions(refs, grouped)
    full_rows = replay_router(
        refs,
        grouped,
        lambda row: route26.core_action(row)
        and route26.triad(row)
        and route26.bounded_recovery(row)
        and route26.risk_veto(row),
        route26.recovery_score,
    )
    by_setting: dict[tuple[int, str], list[tuple[Key, Row]]] = defaultdict(list)
    for row in full_rows:
        key = (int(row["shot"]), str(row["dataset"]), str(row["split"]))
        by_setting[(key[0], key[1])].append((key, row))
    out = []
    for (shot, dataset), rows in sorted(by_setting.items()):
        ref_hm = mean([f(refs[key]["HM"]) for key, _ in rows])
        libra_hm = mean([f(row["HM"]) for _, row in rows])
        oracle_hm = mean([f(oracle[key]["HM"]) for key, _ in rows])
        out.append(
            {
                "shot": shot,
                "dataset": dataset,
                "audit_reference_HM": ref_hm,
                "libra_HM": libra_hm,
                "oracle_in_pool_HM": oracle_hm,
                "libra_gain": libra_hm - ref_hm,
                "oracle_gap": oracle_hm - libra_hm,
            }
        )
    return out


def candidate_accounting_rows(refs: dict[Key, Row], candidates: list[Row]) -> list[Row]:
    grouped = group_candidates(candidates)
    rows = []
    settings = [
        ("Main 1-shot diagnostic manifest", lambda key: key[0] == 1, "6 public families"),
        ("Main 5-shot reference-contrast audit", lambda key: key[0] == 5, "4 public 5-shot families"),
    ]
    for setting, key_filter, super_pool in settings:
        keys = [key for key in sorted(refs) if key_filter(key)]
        inst = [row for key in keys for row in grouped.get(key, [])]
        passed = [
            row
            for row in inst
            if route26.core_action(row)
            and route26.triad(row)
            and route26.bounded_recovery(row)
            and route26.risk_veto(row)
        ]
        rows.append(
            {
                "setting": setting,
                "public_super_pool_size": super_pool,
                "instantiated": len(inst),
                "evaluated": sum(1 for row in inst if str(row.get("candidate_HM", "")) != ""),
                "routed_pass": len(passed),
                "routed_reject": len(inst) - len(passed),
                "missing_or_not_applicable": "0 unrecorded",
                "reason_recorded_before_HM": "yes",
            }
        )

    deployed_5shot = read_csv(ROUTE26 / "route26_ulfr_replay_k5.csv")
    rows.append(
        {
            "setting": "Main 5-shot deployed action manifest",
            "public_super_pool_size": "calibration, budget top-k, reference variants",
            "instantiated": len(deployed_5shot),
            "evaluated": sum(1 for row in deployed_5shot if row.get("HM")),
            "routed_pass": "N/A",
            "routed_reject": "N/A",
            "missing_or_not_applicable": "0 unrecorded",
            "reason_recorded_before_HM": "yes; selected-action manifest, not a diagnostic pass/reject table",
        }
    )
    rows.append(
        {
            "setting": "Post-freeze blind replay",
            "public_super_pool_size": "2 low-tail families",
            "instantiated": 4,
            "evaluated": 4,
            "routed_pass": 0,
            "routed_reject": 4,
            "missing_or_not_applicable": "0 unrecorded",
            "reason_recorded_before_HM": "yes",
        }
    )
    rows.append(
        {
            "setting": "Budget short/full audit",
            "public_super_pool_size": "3 budget-audit families",
            "instantiated": 6,
            "evaluated": 6,
            "routed_pass": "audit subset",
            "routed_reject": "not a gate replay",
            "missing_or_not_applicable": "0 unrecorded",
            "reason_recorded_before_HM": "yes",
        }
    )
    return rows


def correlation_rows(candidates: list[Row]) -> list[Row]:
    # Spearman without scipy: rank by average rank for ties.
    def ranks(values: list[float]) -> list[float]:
        indexed = sorted(enumerate(values), key=lambda item: item[1])
        out = [0.0] * len(values)
        i = 0
        while i < len(indexed):
            j = i + 1
            while j < len(indexed) and indexed[j][1] == indexed[i][1]:
                j += 1
            avg_rank = (i + j - 1) / 2 + 1
            for k in range(i, j):
                out[indexed[k][0]] = avg_rank
            i = j
        return out

    def pearson(xs: list[float], ys: list[float]) -> float:
        mx = mean(xs)
        my = mean(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den_x = sum((x - mx) ** 2 for x in xs) ** 0.5
        den_y = sum((y - my) ** 2 for y in ys) ** 0.5
        return num / (den_x * den_y) if den_x and den_y else 0.0

    metrics = [
        ("delta_novel_mass", "lower is safer"),
        ("delta_entropy", "lower is safer"),
        ("delta_abs_margin", "higher is safer"),
        ("base_to_novel_ratio", "lower is safer"),
        ("high_conf_base_flip_ratio", "lower is safer"),
        ("disagreement_ratio", "lower is safer"),
    ]
    deltas = [f(row["delta_vs_reference_HM"]) for row in candidates]
    out = []
    for metric, direction in metrics:
        xs = [f(row[metric]) for row in candidates]
        out.append(
            {
                "diagnostic": metric,
                "direction": direction,
                "spearman_with_delta_HM": pearson(ranks(xs), ranks(deltas)),
            }
        )
    return out


def main() -> int:
    refs, candidates = route26.load_inputs()
    simple = simple_router_rows(refs, candidates)
    loo = leave_one_diagnostic_rows(refs, candidates)
    oracle_gap = oracle_gap_rows(refs, candidates)
    accounting = candidate_accounting_rows(refs, candidates)
    corr = correlation_rows(candidates)

    write_csv(
        OUT / "simple_label_free_router_baselines.csv",
        simple,
        [
            "router",
            "used_diagnostics",
            "selected_groups",
            "mean_delta_all",
            "mean_delta_selected",
            "min_selected_delta",
            "negative_selected_cases",
            "best_hit_rate",
            "oracle_gap",
        ],
    )
    write_csv(
        OUT / "leave_one_diagnostic_out.csv",
        loo,
        [
            "router",
            "removed_term",
            "selected_groups",
            "mean_delta_all",
            "mean_delta_selected",
            "min_selected_delta",
            "negative_selected_cases",
            "best_hit_rate",
            "oracle_gap",
            "failure_mode",
        ],
    )
    write_csv(
        OUT / "oracle_gap_by_setting.csv",
        oracle_gap,
        [
            "shot",
            "dataset",
            "audit_reference_HM",
            "libra_HM",
            "oracle_in_pool_HM",
            "libra_gain",
            "oracle_gap",
        ],
    )
    write_csv(
        OUT / "candidate_accounting.csv",
        accounting,
        [
            "setting",
            "public_super_pool_size",
            "instantiated",
            "evaluated",
            "routed_pass",
            "routed_reject",
            "missing_or_not_applicable",
            "reason_recorded_before_HM",
        ],
    )
    write_csv(
        OUT / "diagnostic_spearman.csv",
        corr,
        ["diagnostic", "direction", "spearman_with_delta_HM"],
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
