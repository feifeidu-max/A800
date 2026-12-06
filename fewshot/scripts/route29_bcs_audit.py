#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp" / "route29_current"
LOG_ROOT = ROOT / "logs"
P0 = LOG_ROOT / "route29_bcs_ulfr_p0_freeze"
P1 = LOG_ROOT / "route29_bcs_ulfr_p1_retro"
P2 = LOG_ROOT / "route29_bcs_ulfr_p2_protocol"


def f(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def bounded_pass(row: dict[str, object]) -> bool:
    dnm = f(row.get("delta_novel_mass"))
    dent = f(row.get("delta_entropy"))
    dam = f(row.get("delta_abs_margin"))
    b2n = f(row.get("base_to_novel_ratio"))
    hfb = f(row.get("high_conf_base_flip_ratio"))
    return (
        dnm < 0
        and dent < 0
        and dam > 0
        and dnm >= -0.10
        and dent >= -0.20
        and b2n < 0.08
        and hfb < 0.05
    )


def screen_score(row: dict[str, object]) -> float:
    if not bounded_pass(row):
        return -999.0
    dnm = f(row.get("delta_novel_mass"))
    dent = f(row.get("delta_entropy"))
    dam = f(row.get("delta_abs_margin"))
    b2n = f(row.get("base_to_novel_ratio"))
    hfb = f(row.get("high_conf_base_flip_ratio"))
    dis = f(row.get("disagreement_ratio"))
    return -dnm - dent + dam - b2n - hfb - 0.25 * dis


def core_deployable(row: dict[str, object]) -> bool:
    family = str(row.get("family", ""))
    candidate = str(row.get("candidate", ""))
    if family in {"disabled_ai", "block_ablation", "original_fgtight"}:
        return False
    if candidate.endswith("_fgtight") and "expand" not in candidate and "bgcap" not in candidate:
        return False
    return True


def route26_diag_rows() -> list[dict[str, object]]:
    path = ROOT / "tmp" / "route26_current" / "route26_ulfr_candidate_diagnostics.csv"
    rows: list[dict[str, object]] = []
    for row in read_csv(path):
        # Route26 stores k5 deltas against the already selected ULFR reference.
        # For candidate-screening value we need the pre-router v3U-vs-v3J
        # training candidate delta, loaded below from Route25 pair diagnostics.
        if int(f(row.get("shot"))) == 5:
            continue
        rows.append(
            {
                "scope": "route26_all_candidate_diag",
                "shot": int(f(row.get("shot"))),
                "dataset": row.get("dataset", ""),
                "split": row.get("split", ""),
                "candidate": row.get("candidate", ""),
                "family": row.get("family", row.get("candidate", "")),
                "candidate_HM": f(row.get("candidate_HM")),
                "reference_HM": f(row.get("reference_HM_for_audit")),
                "delta_HM": f(row.get("delta_vs_reference_HM")),
                "delta_novel_mass": f(row.get("delta_novel_mass")),
                "delta_entropy": f(row.get("delta_entropy")),
                "delta_abs_margin": f(row.get("delta_abs_margin")),
                "base_to_novel_ratio": f(row.get("base_to_novel_ratio")),
                "high_conf_base_flip_ratio": f(row.get("high_conf_base_flip_ratio")),
                "disagreement_ratio": f(row.get("disagreement_ratio")),
                "low_margin_change_total_ratio": f(row.get("low_margin_change_total_ratio")),
                "source": row.get("source", ""),
            }
        )
    for dataset in ["scannet200", "scannetpp"]:
        pair_path = ROOT / "tmp" / "route25_current" / f"route25_k5_v3u_vs_v3j_pair_diag_{dataset}_b12.csv"
        for row in read_csv(pair_path):
            rows.append(
                {
                    "scope": "route25_k5_v3u_vs_v3j_pair_diag",
                    "shot": 5,
                    "dataset": row.get("dataset", dataset),
                    "split": row.get("split", ""),
                    "candidate": row.get("candidate", "v3U_vs_v3J"),
                    "family": row.get("candidate_method", "v3U"),
                    "candidate_HM": f(row.get("candidate_HM")),
                    "reference_HM": f(row.get("route21_HM")),
                    "delta_HM": f(row.get("delta_vs_route21")),
                    "delta_novel_mass": f(row.get("delta_novel_mass")),
                    "delta_entropy": f(row.get("delta_entropy")),
                    "delta_abs_margin": f(row.get("delta_abs_margin")),
                    "base_to_novel_ratio": f(row.get("base_to_novel_ratio")),
                    "high_conf_base_flip_ratio": f(row.get("high_conf_base_flip_ratio")),
                    "disagreement_ratio": f(row.get("disagreement_ratio")),
                    "low_margin_change_total_ratio": f(row.get("low_margin_change_total_ratio")),
                    "source": pair_path.name,
                }
            )
    return rows


def p0_freeze() -> None:
    ahr_rows = [
        {
            "action": "proto",
            "shot": 1,
            "dataset": "scannet200",
            "split": "regis1",
            "HM": 0.0773,
            "reference_HM": 0.4096,
            "delta_HM": -0.3323,
            "Base": 0.2981,
            "Novel": 0.0444,
            "decision": "fail_direct_deployment",
        },
        {
            "action": "ridge_anchor",
            "shot": 1,
            "dataset": "scannet200",
            "split": "regis1",
            "HM": 0.0000,
            "reference_HM": 0.4096,
            "delta_HM": -0.4096,
            "Base": 0.6197,
            "Novel": 0.0000,
            "decision": "fail_novel_collapse",
        },
        {
            "action": "ridge_anchor",
            "shot": 1,
            "dataset": "scannetpp",
            "split": "regis1",
            "HM": 0.0016,
            "reference_HM": 0.2876,
            "delta_HM": -0.2860,
            "Base": 0.6209,
            "Novel": 0.0008,
            "decision": "fail_novel_collapse",
        },
    ]
    write_csv(P0 / "route29_ahr_direct_failure_table.csv", ahr_rows)
    write_csv(TMP / "route29_ahr_direct_failure_table.csv", ahr_rows)

    manifest = {
        "method": "BCS-ULFR",
        "rule": {
            "delta_novel_mass": "0 > value >= -0.10",
            "delta_entropy": "0 > value >= -0.20",
            "delta_abs_margin": "value > 0",
            "base_to_novel_ratio": "value < 0.08",
            "high_conf_base_flip_ratio": "value < 0.05",
        },
        "score": "-delta_novel_mass - delta_entropy + delta_abs_margin - base_to_novel_ratio - high_conf_base_flip_ratio - 0.25*disagreement_ratio",
        "forbidden_inputs": ["HM", "IoU", "query labels", "test labels", "dataset id", "split id"],
        "decision": [
            "no AHR direct P2",
            "no AHR direct P4/full5",
            "keep bounded_cleanup screening only",
        ],
    }
    write_text(P0 / "route29_bcs_rule_manifest.txt", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    write_text(TMP / "route29_bcs_rule_manifest.txt", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    write_text(
        P0 / "route29_current_decision.txt",
        "\n".join(
            [
                "Route29 decision:",
                "AHR zero-BP direct deployment is terminated.",
                "BCS bounded_cleanup screening is retained as a training-budget tool.",
                "No training is launched in P0/P1/P2.",
            ]
        )
        + "\n",
    )
    write_text(
        TMP / "route29_current_decision.txt",
        "\n".join(
            [
                "Route29 decision:",
                "AHR zero-BP direct deployment is terminated.",
                "BCS bounded_cleanup screening is retained as a training-budget tool.",
                "No training is launched in P0/P1/P2.",
            ]
        )
        + "\n",
    )


def group_rows(rows: list[dict[str, object]]) -> dict[tuple[int, str, str], list[dict[str, object]]]:
    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)
    return grouped


def rank_row(row: dict[str, object]) -> dict[str, object]:
    out = dict(row)
    out["bounded_cleanup_pass"] = bounded_pass(row)
    out["core_deployable"] = core_deployable(row)
    out["screen_score"] = screen_score(row)
    out["screen_keep"] = bounded_pass(row) and core_deployable(row)
    return out


def audit_large_pools(rows: list[dict[str, object]], min_candidates: int = 6, top_k: int = 2) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    out: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for key, group in sorted(group_rows(rows).items()):
        if len(group) < min_candidates:
            continue
        ranked = sorted([rank_row(row) for row in group], key=lambda r: f(r["screen_score"], -999.0), reverse=True)
        best = max(group, key=lambda r: f(r["delta_HM"]))
        shortlist = ranked[: min(top_k, len(ranked))]
        pass_rows = [row for row in ranked if row["screen_keep"]]
        selected = [row for row in shortlist if row["screen_keep"]]
        top2_contains_best = any(row["candidate"] == best["candidate"] for row in shortlist)
        selected_contains_best = any(row["candidate"] == best["candidate"] for row in selected)
        selected_best_delta = max([f(row["delta_HM"]) for row in selected], default=0.0)
        summary = {
            "scope": "large_candidate_pool_top2",
            "shot": key[0],
            "dataset": key[1],
            "split": key[2],
            "candidate_count": len(group),
            "pass_count": len(pass_rows),
            "top_k": top_k,
            "best_candidate": best["candidate"],
            "best_delta_HM": best["delta_HM"],
            "top2_candidates": ";".join(str(row["candidate"]) for row in shortlist),
            "top2_deltas": ";".join(f"{f(row['delta_HM']):+.4f}" for row in shortlist),
            "top2_contains_best": top2_contains_best,
            "selected_count": len(selected),
            "selected_contains_best": selected_contains_best,
            "selected_best_delta_HM": selected_best_delta,
            "training_reduction_keep_top2": max(0.0, 1.0 - top_k / len(group)),
            "training_reduction_keep_pass": max(0.0, 1.0 - len(pass_rows) / len(group)),
        }
        summaries.append(summary)
        for rank, row in enumerate(ranked, start=1):
            rec = dict(row)
            rec.update(
                {
                    "pool_shot": key[0],
                    "pool_dataset": key[1],
                    "pool_split": key[2],
                    "rank": rank,
                    "is_best": row["candidate"] == best["candidate"],
                    "in_top2": rank <= top_k,
                }
            )
            out.append(rec)
    return out, summaries


def audit_gate_rows(rows: list[dict[str, object]], scope_name: str, filter_fn) -> tuple[list[dict[str, object]], dict[str, object]]:
    selected = [rank_row(row) for row in rows if filter_fn(row)]
    out: list[dict[str, object]] = []
    kept = 0
    correct = 0
    positive_kept = 0
    negative_rejected = 0
    deployed_deltas: list[float] = []
    for row in selected:
        keep = bool(row["screen_keep"])
        delta = f(row["delta_HM"])
        kept += int(keep)
        correct += int((keep and delta > 0) or ((not keep) and delta <= 0))
        positive_kept += int(keep and delta > 0)
        negative_rejected += int((not keep) and delta <= 0)
        deployed_deltas.append(delta if keep else 0.0)
        out.append(
            {
                "scope": scope_name,
                "shot": row["shot"],
                "dataset": row["dataset"],
                "split": row["split"],
                "candidate": row["candidate"],
                "family": row["family"],
                "delta_HM": delta,
                "screen_score": row["screen_score"],
                "bounded_cleanup_pass": row["bounded_cleanup_pass"],
                "core_deployable": row["core_deployable"],
                "screen_keep": keep,
                "decision_correct": (keep and delta > 0) or ((not keep) and delta <= 0),
            }
        )
    total = len(selected)
    summary = {
        "scope": scope_name,
        "groups": total,
        "keep_count": kept,
        "keep_rate": kept / total if total else 0.0,
        "positive_kept_rate": positive_kept / max(kept, 1),
        "negative_rejected_rate": negative_rejected / max(total - kept, 1),
        "decision_accuracy": correct / total if total else 0.0,
        "mean_deployed_delta_HM": mean(deployed_deltas) if deployed_deltas else 0.0,
        "training_reduction_keep_only_pass": 1.0 - kept / total if total else 0.0,
    }
    return out, summary


def p1_retro(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    ranked_rows = [rank_row(row) for row in rows]
    write_csv(P1 / "route29_bcs_all_candidate_diag.csv", ranked_rows)
    write_csv(TMP / "route29_bcs_all_candidate_diag.csv", ranked_rows)

    large_rows, large_summary = audit_large_pools(rows)
    write_csv(P1 / "route29_bcs_topk_audit.csv", large_rows)
    write_csv(P1 / "route29_bcs_large_pool_summary.csv", large_summary)
    write_csv(TMP / "route29_bcs_topk_audit.csv", large_rows)
    write_csv(TMP / "route29_bcs_large_pool_summary.csv", large_summary)

    gate_rows: list[dict[str, object]] = []
    gate_summaries: list[dict[str, object]] = []
    audits = [
        ("k1_small_pool_gate", lambda r: int(r["shot"]) == 1 and len(group_rows(rows)[(int(r["shot"]), str(r["dataset"]), str(r["split"]))]) < 6),
        ("k5_v3u_vs_reference_gate", lambda r: int(r["shot"]) == 5),
        ("all_candidate_pass_gate", lambda r: True),
    ]
    for name, filter_fn in audits:
        part_rows, summary = audit_gate_rows(rows, name, filter_fn)
        gate_rows.extend(part_rows)
        gate_summaries.append(summary)
    write_csv(P1 / "route29_bcs_decision_accuracy.csv", gate_rows)
    write_csv(P1 / "route29_bcs_gate_summary.csv", gate_summaries)
    write_csv(TMP / "route29_bcs_decision_accuracy.csv", gate_rows)
    write_csv(TMP / "route29_bcs_gate_summary.csv", gate_summaries)

    pass_large = []
    if large_summary:
        pass_large.append(mean([1.0 if row["top2_contains_best"] else 0.0 for row in large_summary]) >= 0.80)
        pass_large.append(mean([f(row["selected_best_delta_HM"]) for row in large_summary]) >= 0.0)
        pass_large.append(mean([f(row["training_reduction_keep_top2"]) for row in large_summary]) >= 0.60)
    k5_summary = next((row for row in gate_summaries if row["scope"] == "k5_v3u_vs_reference_gate"), None)
    pass_k5 = bool(
        k5_summary
        and f(k5_summary["decision_accuracy"]) >= 0.80
        and f(k5_summary["mean_deployed_delta_HM"]) >= 0
        and f(k5_summary["training_reduction_keep_only_pass"]) >= 0.50
    )
    summary_lines = [
        "Route29 P1 retrospective BCS audit",
        "",
        "Large candidate pools:",
    ]
    if large_summary:
        for row in large_summary:
            summary_lines.append(
                "  shot={shot} dataset={dataset} split={split} n={candidate_count} "
                "pass={pass_count} top2_contains_best={top2_contains_best} "
                "selected_best_delta={selected_best_delta_HM:+.4f} "
                "reduction_top2={training_reduction_keep_top2:.3f}".format(**row)
            )
        summary_lines.append(
            "  aggregate: top2_contains_best={:.3f} mean_selected_best_delta={:+.4f} reduction_top2={:.3f}".format(
                mean([1.0 if row["top2_contains_best"] else 0.0 for row in large_summary]),
                mean([f(row["selected_best_delta_HM"]) for row in large_summary]),
                mean([f(row["training_reduction_keep_top2"]) for row in large_summary]),
            )
        )
    else:
        summary_lines.append("  none")
    summary_lines.extend(["", "Gate audits:"])
    for row in gate_summaries:
        summary_lines.append(
            "  {scope}: n={groups} keep={keep_count} keep_rate={keep_rate:.3f} "
            "acc={decision_accuracy:.3f} mean_deployed_delta={mean_deployed_delta_HM:+.4f} "
            "reduction={training_reduction_keep_only_pass:.3f}".format(**row)
        )
    summary_lines.extend(
        [
            "",
            "Pass judgement:",
            f"  large_pool_pass={all(pass_large) if pass_large else False}",
            f"  k5_gate_pass={pass_k5}",
            "  route29_P1_pass={}".format((all(pass_large) if pass_large else False) and pass_k5),
        ]
    )
    text = "\n".join(summary_lines) + "\n"
    write_text(P1 / "route29_bcs_screening_replay_summary.txt", text)
    write_text(TMP / "route29_bcs_screening_replay_summary.txt", text)
    screening_summary_rows = [
        {
            "scope": "large_candidate_pool",
            "top2_contains_best": mean([1.0 if row["top2_contains_best"] else 0.0 for row in large_summary]) if large_summary else 0.0,
            "mean_selected_best_delta_HM": mean([f(row["selected_best_delta_HM"]) for row in large_summary]) if large_summary else 0.0,
            "training_reduction_keep_top2": mean([f(row["training_reduction_keep_top2"]) for row in large_summary]) if large_summary else 0.0,
            "pass": all(pass_large) if pass_large else False,
        },
        {
            "scope": "k5_v3u_vs_reference_gate",
            "top2_contains_best": "",
            "mean_selected_best_delta_HM": f(k5_summary["mean_deployed_delta_HM"]) if k5_summary else 0.0,
            "training_reduction_keep_top2": f(k5_summary["training_reduction_keep_only_pass"]) if k5_summary else 0.0,
            "pass": pass_k5,
        },
        {
            "scope": "route29_p1",
            "top2_contains_best": "",
            "mean_selected_best_delta_HM": "",
            "training_reduction_keep_top2": "",
            "pass": (all(pass_large) if pass_large else False) and pass_k5,
        },
    ]
    write_csv(P0 / "route29_bounded_cleanup_screening_summary.csv", screening_summary_rows)
    write_csv(TMP / "route29_bounded_cleanup_screening_summary.csv", screening_summary_rows)
    return gate_summaries + large_summary


def p2_protocol() -> None:
    protocol = {
        "protocol": "BCS-ULFR prospective screening",
        "steps": [
            "Generate candidate configs only; do not full-train all candidates.",
            "Run label-free diagnostic pass for each candidate action.",
            "Apply the frozen bounded_cleanup rule.",
            "If pass_count >= 2, train top2 by screen_score only.",
            "If pass_count == 1, train the pass candidate and keep current reference as fallback.",
            "If pass_count == 0, do not launch new candidate training; fallback to current reference.",
            "After screened training, run ULFR-v1 final router on trained candidates.",
            "Record every rejected candidate with its diagnostics and frozen decision.",
        ],
        "constraints": {
            "batch_size": 12,
            "gpu_ids": [6, 7],
            "first_scale": "regis1",
            "datasets": ["scannet200", "scannetpp"],
            "forbidden_decision_inputs": ["dataset id", "split id", "HM", "IoU", "query label", "test label"],
            "rule_is_frozen": True,
        },
        "promotion_gate": {
            "regis1_training_reduction": ">= 0.60",
            "regis1_HM_preservation": ">= current reference - 0.001",
            "top2_contains_eventual_best": ">= 3/4 shot-dataset cases",
            "no_5shot_scannetpp_degradation": True,
        },
    }
    text = "\n".join(
        [
            "# Route29 BCS-ULFR Prospective Protocol",
            "",
            "This is a protocol artifact, not a new paper markdown.",
            "",
            "1. Generate candidate configs only; do not train the full candidate pool.",
            "2. Run label-free diagnostics for each candidate.",
            "3. Apply the frozen bounded_cleanup rule and screen_score.",
            "4. Train only top2 pass candidates, or pass+reference when only one passes.",
            "5. Use ULFR-v1 for final selection after screened training.",
            "6. Log rejected candidates to audit missed-best risk.",
            "",
            "Forbidden inputs: dataset id, split id, HM, IoU, query/test labels.",
            "Training constraint: batch_size=12, GPU6/GPU7 only.",
        ]
    )
    template_rows = [
        {
            "candidate_id": "",
            "shot": "",
            "dataset": "",
            "split": "",
            "config_path": "",
            "diagnostic_path": "",
            "delta_novel_mass": "",
            "delta_entropy": "",
            "delta_abs_margin": "",
            "base_to_novel_ratio": "",
            "high_conf_base_flip_ratio": "",
            "disagreement_ratio": "",
            "bounded_cleanup_pass": "",
            "core_deployable": "",
            "screen_score": "",
            "screen_decision": "",
            "train_launched": "",
            "gpu_id": "",
            "batch_size": 12,
            "log_dir": "",
            "final_HM_after_training": "",
            "eventual_oracle_rank_for_audit_only": "",
        }
    ]
    for base in [P2, TMP]:
        write_text(base / "route29_bcs_prospective_protocol.md", text + "\n")
        write_text(base / "route29_bcs_manifest_template.json", json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
        write_csv(base / "route29_bcs_candidate_screen_template.csv", template_rows)


def main() -> int:
    for path in [TMP, P0, P1, P2]:
        path.mkdir(parents=True, exist_ok=True)
    p0_freeze()
    rows = route26_diag_rows()
    summaries = p1_retro(rows)
    p2_protocol()
    p0_summary = read_csv(P0 / "route29_ahr_direct_failure_table.csv")
    out_lines = [
        "Route29 BCS-ULFR audit completed",
        f"P0 AHR failure rows: {len(p0_summary)}",
        f"P1 diagnostic rows: {len(rows)}",
        "P1 summaries:",
    ]
    for row in summaries:
        if "candidate_count" in row:
            out_lines.append(
                "  large {shot}/{dataset}/{split}: n={candidate_count} top2_best={top2_contains_best} reduction={training_reduction_keep_top2:.3f}".format(
                    **row
                )
            )
        else:
            out_lines.append(
                "  {scope}: n={groups} acc={decision_accuracy:.3f} mean_delta={mean_deployed_delta_HM:+.4f} reduction={training_reduction_keep_only_pass:.3f}".format(
                    **row
                )
            )
    print("\n".join(out_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
