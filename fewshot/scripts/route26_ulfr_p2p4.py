#!/usr/bin/env python3
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import route26_ulfr_replay as base


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "route26_current"


Row = dict[str, object]
Key = tuple[int, str, str]


def write_csv(path: Path, rows: list[Row], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def f(value: object, default: float = 0.0) -> float:
    return base.f(value, default)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def core_action(row: Row) -> bool:
    family = str(row.get("family", ""))
    candidate = str(row.get("candidate", ""))
    # These are diagnostic ablations, not deployable recovery actions.
    if family in {"disabled_ai", "block_ablation", "original_fgtight"}:
        return False
    if candidate.endswith("_fgtight") and "expand" not in candidate and "bgcap" not in candidate:
        return False
    return True


def triad(row: Row, *, drop: str = "") -> bool:
    checks = {
        "mass": f(row.get("delta_novel_mass")) < 0.0,
        "entropy": f(row.get("delta_entropy")) < 0.0,
        "margin": f(row.get("delta_abs_margin")) > 0.0,
    }
    if drop:
        checks.pop(drop, None)
    return all(checks.values())


def bounded_recovery(row: Row) -> bool:
    # Avoid over-correction: the useful cases are moderate recovery, not
    # wholesale removal of novel mass or entropy.
    return f(row.get("delta_novel_mass")) >= -0.10 and f(row.get("delta_entropy")) >= -0.20


def risk_veto(row: Row) -> bool:
    return f(row.get("high_conf_base_flip_ratio")) < 0.05 and f(row.get("base_to_novel_ratio")) < 0.08


def recovery_score(row: Row) -> float:
    return (
        -f(row.get("delta_novel_mass"))
        - f(row.get("delta_entropy"))
        + f(row.get("delta_abs_margin"))
        - f(row.get("high_conf_base_flip_ratio"))
        - f(row.get("base_to_novel_ratio"))
        - 0.25 * f(row.get("disagreement_ratio"))
    )


def intervention_size(row: Row) -> float:
    return (
        abs(f(row.get("delta_novel_mass")))
        + abs(f(row.get("delta_entropy")))
        + abs(f(row.get("delta_abs_margin")))
    )


def load_inputs() -> tuple[dict[Key, Row], list[Row]]:
    refs: dict[Key, Row] = {}
    refs.update(base.load_route21_reference())
    refs.update(base.load_k5_reference())
    candidates = base.load_k1_candidates(refs) + base.load_k5_candidates(refs)
    return refs, candidates


def by_key(candidates: list[Row]) -> dict[Key, list[Row]]:
    grouped: dict[Key, list[Row]] = defaultdict(list)
    for row in candidates:
        grouped[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)
    return grouped


def replay(
    refs: dict[Key, Row],
    candidates: list[Row],
    rule: Callable[[Row], bool],
    *,
    policy: str,
) -> list[Row]:
    grouped = by_key(candidates)
    out: list[Row] = []
    for key, ref in sorted(refs.items()):
        passed = [row for row in grouped.get(key, []) if rule(row)]
        if passed:
            selected = max(passed, key=recovery_score)
            selected_by = True
            selected_method = selected["candidate"]
            selected_family = selected["family"]
            selected_source = selected["source"]
            hm = f(selected["candidate_HM"])
            delta = hm - f(ref["HM"])
            details = {
                "recovery_score": recovery_score(selected),
                "intervention_size": intervention_size(selected),
                "delta_novel_mass": selected["delta_novel_mass"],
                "delta_entropy": selected["delta_entropy"],
                "delta_abs_margin": selected["delta_abs_margin"],
                "base_to_novel_ratio": selected["base_to_novel_ratio"],
                "high_conf_base_flip_ratio": selected["high_conf_base_flip_ratio"],
                "disagreement_ratio": selected["disagreement_ratio"],
            }
        else:
            selected_by = False
            selected_method = ref["method"]
            selected_family = ref["family"]
            selected_source = ref["source"]
            hm = f(ref["HM"])
            delta = 0.0
            details = {
                "recovery_score": "",
                "intervention_size": "",
                "delta_novel_mass": "",
                "delta_entropy": "",
                "delta_abs_margin": "",
                "base_to_novel_ratio": "",
                "high_conf_base_flip_ratio": "",
                "disagreement_ratio": "",
            }

        out.append(
            {
                "policy": policy,
                "shot": key[0],
                "dataset": key[1],
                "split": key[2],
                "selected_method": selected_method,
                "selected_family": selected_family,
                "selected_source": selected_source,
                "selected_by_ulfr": selected_by,
                "HM": hm,
                "reference_method": ref["method"],
                "reference_family": ref["family"],
                "reference_HM": ref["HM"],
                "delta_vs_reference_HM": delta,
                "uses_dataset_identity": False,
                "uses_split_identity": False,
                "uses_metric_feedback_for_deployed_rule": False,
                **details,
            }
        )
    return out


def summarize(rows: list[Row], *, split_filter: str | None = None) -> list[Row]:
    if split_filter is not None:
        rows = [row for row in rows if str(row["split"]) == split_filter]
    out: list[Row] = []
    policies = sorted({str(row["policy"]) for row in rows})
    for policy in policies:
        policy_rows = [row for row in rows if str(row["policy"]) == policy]
        for shot in sorted({int(row["shot"]) for row in policy_rows}):
            for dataset in sorted({str(row["dataset"]) for row in policy_rows if int(row["shot"]) == shot}):
                ds_rows = [
                    row
                    for row in policy_rows
                    if int(row["shot"]) == shot and str(row["dataset"]) == dataset
                ]
                hm = mean([f(row["HM"]) for row in ds_rows])
                per_split_ref = mean([f(row["reference_HM"]) for row in ds_rows])
                global_ref = base.REFERENCE_MEAN.get((shot, dataset), per_split_ref)
                ref_hm = per_split_ref if split_filter is not None else global_ref
                out.append(
                    {
                        "policy": policy,
                        "scope": split_filter or "full5",
                        "shot": shot,
                        "dataset": dataset,
                        "n": len(ds_rows),
                        "selected_count": sum(
                            1
                            for row in ds_rows
                            if row["selected_by_ulfr"] is True or str(row["selected_by_ulfr"]) == "True"
                        ),
                        "HM": hm,
                        "reference_mean_HM": ref_hm,
                        "delta_vs_reference_mean": hm - ref_hm,
                        "global_reference_mean": global_ref,
                        "delta_vs_global_reference_mean": hm - global_ref,
                        "per_split_reference_mean": per_split_ref,
                        "delta_vs_per_split_reference": mean(
                            [f(row["delta_vs_reference_HM"]) for row in ds_rows]
                        ),
                    }
                )
    return out


def random_control(
    refs: dict[Key, Row],
    candidates: list[Row],
    actual_rows: list[Row],
    policy: str,
    *,
    trials: int = 20000,
) -> list[Row]:
    rng = random.Random(2604)
    grouped = by_key(candidates)
    out: list[Row] = []
    for shot in sorted({key[0] for key in refs}):
        keys = [key for key in sorted(refs) if key[0] == shot and grouped.get(key)]
        actual_count = sum(
            1
            for row in actual_rows
            if int(row["shot"]) == shot
            and (row["selected_by_ulfr"] is True or str(row["selected_by_ulfr"]) == "True")
        )
        actual_sum = sum(f(row["delta_vs_reference_HM"]) for row in actual_rows if int(row["shot"]) == shot)
        samples: list[float] = []
        for _ in range(trials):
            selected = set(rng.sample(keys, k=min(actual_count, len(keys))))
            total = 0.0
            for key in selected:
                total += f(rng.choice(grouped[key])["delta_vs_reference_HM"])
            samples.append(total)
        out.append(
            {
                "policy": policy,
                "shot": shot,
                "actual_selected_count": actual_count,
                "actual_delta_sum": actual_sum,
                "random_trials": trials,
                "random_mean_delta_sum": mean(samples),
                "random_best_delta_sum": max(samples) if samples else 0.0,
                "p_random_ge_actual": sum(1 for value in samples if value >= actual_sum) / trials,
            }
        )
    return out


def oracle_pool_audit(refs: dict[Key, Row], candidates: list[Row]) -> list[Row]:
    grouped = by_key(candidates)
    out: list[Row] = []
    for key, ref in sorted(refs.items()):
        rows = grouped.get(key, [])
        non_negative = [row for row in rows if f(row["candidate_HM"]) >= f(ref["HM"])]
        best = max(rows, key=lambda row: f(row["candidate_HM"]), default=None)
        best_non_negative = max(non_negative, key=lambda row: f(row["candidate_HM"]), default=None)
        passed = [
            row
            for row in rows
            if core_action(row) and triad(row) and bounded_recovery(row) and risk_veto(row)
        ]
        best_passed = max(passed, key=recovery_score, default=None)
        out.append(
            {
                "shot": key[0],
                "dataset": key[1],
                "split": key[2],
                "reference_method": ref["method"],
                "reference_HM": ref["HM"],
                "candidate_count": len(rows),
                "best_candidate": best["candidate"] if best else "",
                "best_candidate_HM": f(best["candidate_HM"]) if best else "",
                "best_candidate_delta": f(best["candidate_HM"]) - f(ref["HM"]) if best else "",
                "best_non_negative_candidate": best_non_negative["candidate"] if best_non_negative else "",
                "best_non_negative_HM": f(best_non_negative["candidate_HM"]) if best_non_negative else "",
                "best_passed_candidate": best_passed["candidate"] if best_passed else "",
                "best_passed_HM": f(best_passed["candidate_HM"]) if best_passed else "",
                "best_passed_delta": f(best_passed["candidate_HM"]) - f(ref["HM"]) if best_passed else "",
                "candidate_pool_gap": (f(best["candidate_HM"]) - f(ref["HM"]) if best else 0.0)
                - max(0.0, f(best_passed["candidate_HM"]) - f(ref["HM"]) if best_passed else 0.0),
            }
        )
    return out


def leave_one_selected(rows: list[Row], policy: str) -> list[Row]:
    selected_keys = [
        (int(row["shot"]), str(row["dataset"]), str(row["split"]))
        for row in rows
        if row["selected_by_ulfr"] is True or str(row["selected_by_ulfr"]) == "True"
    ]
    out: list[Row] = []
    for removed in selected_keys:
        kept = [
            row
            for row in rows
            if (int(row["shot"]), str(row["dataset"]), str(row["split"])) != removed
        ]
        for summary in summarize(kept):
            if str(summary["policy"]) != policy:
                continue
            out.append(
                {
                    "policy": policy,
                    "removed_shot": removed[0],
                    "removed_dataset": removed[1],
                    "removed_split": removed[2],
                    **summary,
                }
            )
    return out


def main() -> int:
    refs, candidates = load_inputs()

    policy_rules: dict[str, Callable[[Row], bool]] = {
        "p1_strict_triad": lambda row: triad(row),
        "p2_core_triad": lambda row: core_action(row) and triad(row),
        "p2_core_bounded": lambda row: core_action(row) and triad(row) and bounded_recovery(row),
        "p2_core_bounded_risk": lambda row: (
            core_action(row) and triad(row) and bounded_recovery(row) and risk_veto(row)
        ),
        "p3_drop_mass": lambda row: core_action(row)
        and triad(row, drop="mass")
        and bounded_recovery(row)
        and risk_veto(row),
        "p3_drop_entropy": lambda row: core_action(row)
        and triad(row, drop="entropy")
        and bounded_recovery(row)
        and risk_veto(row),
        "p3_drop_margin": lambda row: core_action(row)
        and triad(row, drop="margin")
        and bounded_recovery(row)
        and risk_veto(row),
        "p3_no_bound": lambda row: core_action(row) and triad(row) and risk_veto(row),
        "p3_no_core_veto": lambda row: triad(row) and bounded_recovery(row) and risk_veto(row),
        "p3_no_risk_veto": lambda row: core_action(row) and triad(row) and bounded_recovery(row),
    }

    all_rows: list[Row] = []
    for policy, rule in policy_rules.items():
        all_rows.extend(replay(refs, candidates, rule, policy=policy))

    final_policy = "p2_core_bounded_risk"
    final_rows = [row for row in all_rows if str(row["policy"]) == final_policy]

    write_csv(OUT / "route26_p2p4_policy_replay_all.csv", all_rows)
    write_csv(OUT / "route26_p2_regis1_gate_summary.csv", summarize(all_rows, split_filter="regis1"))
    write_csv(OUT / "route26_p3_rule_stress_summary.csv", summarize(all_rows))
    write_csv(OUT / "route26_p3_random_control.csv", random_control(refs, candidates, final_rows, final_policy))
    write_csv(OUT / "route26_p3_candidate_pool_oracle_audit.csv", oracle_pool_audit(refs, candidates))
    write_csv(OUT / "route26_p3_leave_one_selected_audit.csv", leave_one_selected(final_rows, final_policy))
    write_csv(OUT / "route26_p4_final_ulfr_replay.csv", final_rows)
    write_csv(OUT / "route26_p4_final_ulfr_summary.csv", summarize(final_rows))

    lines = ["Route26 P2-P4 ULFR audit", ""]
    lines.append("P2 regis1 gate:")
    for row in summarize(final_rows, split_filter="regis1"):
        lines.append(
            "  shot={shot} dataset={dataset} HM={HM:.4f} split_ref={per_split_reference_mean:.4f} "
            "delta_split={delta_vs_per_split_reference:+.4f} selected={selected_count}/{n}".format(**row)
        )
    lines.append("")
    lines.append("P4 full5 replay:")
    for row in summarize(final_rows):
        lines.append(
            "  shot={shot} dataset={dataset} HM={HM:.4f} ref={reference_mean_HM:.4f} "
            "delta={delta_vs_reference_mean:+.4f} selected={selected_count}/{n}".format(**row)
        )
    lines.append("")
    lines.append("Selected deployed rule:")
    lines.append("  core_action and delta_novel_mass<0 and delta_entropy<0 and delta_abs_margin>0")
    lines.append("  and delta_novel_mass>=-0.10 and delta_entropy>=-0.20")
    lines.append("  and high_conf_base_flip_ratio<0.05 and base_to_novel_ratio<0.08")
    lines.append("  chooser=max recovery_score")
    lines.append("")
    lines.append("Audit manifest:")
    lines.append("  uses_shot_specific_branch=False")
    lines.append("  uses_dataset_identity=False")
    lines.append("  uses_split_identity=False")
    lines.append("  uses_metric_feedback_for_deployed_rule=False")
    (OUT / "summary_route26_p2p4_ulfr.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
