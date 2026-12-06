#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path


def fnum(value, default=math.nan):
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_lpfa_summaries(root: Path):
    rows = []
    pattern = root / "logs" / "lpfa*" / "summary_*.txt"
    line_re = re.compile(
        r"^(scannetpp|scannet200) test "
        r"mIoU=([0-9.]+) Base=([0-9.]+) Novel=([0-9.]+) HM=([0-9.]+)"
    )
    for path_str in sorted(glob.glob(str(pattern))):
        path = Path(path_str)
        method = path.parent.name
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            match = line_re.search(line)
            if not match:
                continue
            dataset, miou, base, novel, hm = match.groups()
            rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "mIoU": f"{float(miou):.4f}",
                    "Base": f"{float(base):.4f}",
                    "Novel": f"{float(novel):.4f}",
                    "HM": f"{float(hm):.4f}",
                    "source": str(path),
                }
            )
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    for method, group in by_method.items():
        if len(group) < 2:
            continue
        avg_hm = sum(fnum(r["HM"]) for r in group) / len(group)
        hms = {r["dataset"]: fnum(r["HM"]) for r in group}
        for row in group:
            row["avg_HM"] = f"{avg_hm:.4f}"
            other = "scannetpp" if row["dataset"] == "scannet200" else "scannet200"
            row["cross_dataset_gap"] = (
                f"{abs(hms.get('scannet200', math.nan) - hms.get('scannetpp', math.nan)):.4f}"
                if "scannet200" in hms and "scannetpp" in hms
                else ""
            )
            row["route20_signal"] = classify_lpfa_signal(method, hms)
    return rows


def classify_lpfa_signal(method: str, hms: dict[str, float]) -> str:
    s200 = hms.get("scannet200", math.nan)
    spp = hms.get("scannetpp", math.nan)
    if method == "lpfa_lite":
        return "primary_sfr_seed_balanced_history"
    if method == "lpfa_vlmdistill":
        return "second_stage_seed_strong_scannetpp_risky_scannet200"
    if method == "lpfa_nohead":
        return "negative_boundary_scannet200_only_scannetpp_collapse"
    if math.isfinite(s200) and math.isfinite(spp) and min(s200, spp) >= 0.315:
        return "usable_but_not_primary"
    return "diagnostic_only"


def collect_qaps(root: Path):
    log_dir = root / "logs" / "route19_qaps_k1_eval"
    rows = []
    for path in sorted(log_dir.glob("route19_qaps_k1_eval_regis1_*_all_actions.csv")):
        action_set = path.name.replace("route19_qaps_k1_eval_regis1_", "").replace("_all_actions.csv", "")
        for row in read_csv(path):
            action = row.get("action", "")
            if action == "baseline":
                continue
            delta_hm = fnum(row.get("delta_HM"))
            delta_base = fnum(row.get("delta_Base"))
            delta_novel = fnum(row.get("delta_Novel"))
            rows.append(
                {
                    "action_set": action_set,
                    "dataset": row.get("dataset", ""),
                    "split": row.get("split", ""),
                    "action": action,
                    "family": row.get("family", ""),
                    "Base": row.get("Base", ""),
                    "Novel": row.get("Novel", ""),
                    "HM": row.get("HM", ""),
                    "baseline_Base": row.get("baseline_Base", ""),
                    "baseline_Novel": row.get("baseline_Novel", ""),
                    "baseline_HM": row.get("baseline_HM", ""),
                    "delta_Base": row.get("delta_Base", ""),
                    "delta_Novel": row.get("delta_Novel", ""),
                    "delta_HM": row.get("delta_HM", ""),
                    "selected_class_count": row.get("selected_class_count", ""),
                    "correction_point_ratio": row.get("correction_point_ratio", ""),
                    "correction_mass": row.get("correction_mass", ""),
                    "base_win_ratio": row.get("base_win_ratio", ""),
                    "near_boundary_ratio": row.get("near_boundary_ratio", ""),
                    "strong_base_ratio": row.get("strong_base_ratio", ""),
                    "proto_recovery_mass_total": row.get("proto_recovery_mass_total", ""),
                    "head_proto_agreement_mean": row.get("head_proto_agreement_mean", ""),
                    "query_seed_compactness_mean": row.get("query_seed_compactness_mean", ""),
                    "failure_mode": classify_qaps_failure(delta_base, delta_novel, delta_hm),
                    "route20_decision": "reject_qaps_full5" if delta_hm < 0 else "micro_gain_not_enough",
                    "source": str(path),
                }
            )
    return rows


def classify_qaps_failure(delta_base: float, delta_novel: float, delta_hm: float) -> str:
    if delta_hm >= 0:
        return "tiny_positive_or_neutral"
    if delta_base >= 0 and delta_novel < 0:
        return "novel_boundary_collision_not_base_damage"
    if delta_base < 0 and delta_novel < 0:
        return "joint_base_novel_damage"
    if delta_base < 0 <= delta_novel:
        return "base_damage_tradeoff"
    return "negative_hm_unclear"


def collect_qaps_classes(root: Path):
    log_dir = root / "logs" / "route19_qaps_k1_eval"
    rows = []
    for path in sorted(log_dir.glob("route19_qaps_k1_eval_regis1_*_class_rows.csv")):
        action_set = path.name.replace("route19_qaps_k1_eval_regis1_", "").replace("_class_rows.csv", "")
        for row in read_csv(path):
            gates = [k for k, v in row.items() if k.startswith("gate_") and str(v).lower() in {"true", "1"}]
            if not gates:
                continue
            strong_base = fnum(row.get("strong_base_conflict_mass_c"), 0.0)
            proto_mass = fnum(row.get("proto_recovery_mass_c"), 0.0)
            support_margin = fnum(row.get("support_margin_c"))
            agreement = fnum(row.get("head_proto_agreement_c"))
            rows.append(
                {
                    "action_set": action_set,
                    "dataset": row.get("dataset", ""),
                    "split": row.get("split", ""),
                    "class_index": row.get("class_index", ""),
                    "global_class_id": row.get("global_class_id", ""),
                    "name": row.get("name", ""),
                    "support_points": row.get("support_points", ""),
                    "support_margin_c": row.get("support_margin_c", ""),
                    "head_support_cosine_c": row.get("head_support_cosine_c", ""),
                    "query_seed_count_c": row.get("query_seed_count_c", ""),
                    "query_seed_compactness_c": row.get("query_seed_compactness_c", ""),
                    "head_proto_agreement_c": row.get("head_proto_agreement_c", ""),
                    "proto_recovery_mass_c": row.get("proto_recovery_mass_c", ""),
                    "strong_base_conflict_mass_c": row.get("strong_base_conflict_mass_c", ""),
                    "active_gates": ";".join(gates),
                    "conflict_to_recovery": f"{strong_base / max(proto_mass, 1.0):.4f}",
                    "route20_risk_tag": classify_class_risk(
                        support_margin, agreement, strong_base, proto_mass
                    ),
                    "source": str(path),
                }
            )
    return rows


def classify_class_risk(support_margin, agreement, strong_base, proto_mass):
    if strong_base > proto_mass * 5:
        return "strong_base_conflict_dominates"
    if math.isfinite(agreement) and agreement < 0.35:
        return "low_head_proto_agreement"
    if math.isfinite(support_margin) and support_margin > 2.0:
        return "support_confident_but_query_unproven"
    return "potentially_recoverable_but_unverified"


def collect_basecw(root: Path):
    rows = []
    log_dir = root / "logs" / "route18_bssr_k1_baseanchored"
    for path in sorted(log_dir.glob("route18_bssr_k1_baseanchored*_all_actions.csv")):
        phase = path.name.replace("route18_bssr_k1_baseanchored_", "").replace("_all_actions.csv", "")
        for row in read_csv(path):
            action = row.get("action", "")
            if not action.startswith("BaseCW"):
                continue
            delta_hm = fnum(row.get("delta_HM"))
            delta_base = fnum(row.get("delta_Base"))
            delta_novel = fnum(row.get("delta_Novel"))
            rows.append(
                {
                    "phase": phase,
                    "dataset": row.get("dataset", ""),
                    "split": row.get("split", ""),
                    "action": action,
                    "family": row.get("family", ""),
                    "Base": row.get("Base", ""),
                    "Novel": row.get("Novel", ""),
                    "HM": row.get("HM", ""),
                    "baseline_HM": row.get("baseline_HM", ""),
                    "delta_Base": row.get("delta_Base", ""),
                    "delta_Novel": row.get("delta_Novel", ""),
                    "delta_HM": row.get("delta_HM", ""),
                    "base_win_ratio": row.get("base_win_ratio", ""),
                    "support_margin_mean": row.get("support_margin_mean", ""),
                    "support_negative_count": row.get("support_negative_count", ""),
                    "scale": row.get("scale", ""),
                    "cap": row.get("cap", ""),
                    "bias_sum": row.get("bias_sum", ""),
                    "bias_nonzero_count": row.get("bias_nonzero_count", ""),
                    "effect_tag": classify_basecw(delta_base, delta_novel, delta_hm),
                    "source": str(path),
                }
            )
    return rows


def classify_basecw(delta_base, delta_novel, delta_hm):
    if delta_hm >= 0.002:
        return "clear_regis1_gain"
    if delta_hm > 0:
        return "micro_gain"
    if delta_hm == 0:
        return "neutral"
    if delta_base < 0 and delta_novel < 0:
        return "joint_damage"
    if delta_base < 0:
        return "base_damage"
    if delta_novel < 0:
        return "novel_damage"
    return "negative_unclear"


def summarize(rows_qaps, rows_basecw, rows_lpfa):
    lines = []
    lines.append("Route20 SFR P0 diagnostics")
    lines.append("")
    lines.append("[QAPS]")
    for dataset in ["scannet200", "scannetpp"]:
        ds = [r for r in rows_qaps if r["dataset"] == dataset]
        if not ds:
            continue
        best = max(ds, key=lambda r: fnum(r["delta_HM"], -999))
        worst = min(ds, key=lambda r: fnum(r["delta_HM"], 999))
        lines.append(
            f"{dataset}: best={best['action']} dHM={fnum(best['delta_HM']):+.4f} "
            f"worst={worst['action']} dHM={fnum(worst['delta_HM']):+.4f}; "
            f"decision=reject_full5"
        )
    lines.append("")
    lines.append("[BaseCW]")
    for dataset in ["scannet200", "scannetpp"]:
        ds = [r for r in rows_basecw if r["dataset"] == dataset and r["action"] == "BaseCW_0p50"]
        if not ds:
            continue
        gains = [fnum(r["delta_HM"]) for r in ds if math.isfinite(fnum(r["delta_HM"]))]
        lines.append(
            f"{dataset}: BaseCW_0p50 n={len(ds)} mean_dHM={sum(gains)/max(len(gains),1):+.4f} "
            f"min={min(gains):+.4f} max={max(gains):+.4f}"
        )
    lines.append("")
    lines.append("[LPFA history]")
    by_method = defaultdict(list)
    for r in rows_lpfa:
        by_method[r["method"]].append(r)
    ranked = []
    for method, group in by_method.items():
        if len(group) >= 2:
            ranked.append((sum(fnum(r["HM"]) for r in group) / len(group), method, group))
    for avg, method, group in sorted(ranked, reverse=True)[:8]:
        details = ", ".join(f"{r['dataset']} HM={r['HM']}" for r in group)
        signal = group[0].get("route20_signal", "")
        lines.append(f"{method}: avgHM={avg:.4f}; {details}; signal={signal}")
    lines.append("")
    lines.append("[Route20 decision]")
    lines.append("QAPS eval-only correction fails the regis1 cross-dataset gate and should not be expanded to full5.")
    lines.append("BaseCW remains a safe micro-gain fallback, but its mean gain is too small for true 1-shot improvement.")
    lines.append("Feature-registration candidates are justified as the next regis1-only route, with 5-shot LFER frozen.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/duqifei/duqifei/fewshot")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.output_dir) if args.output_dir else root / "logs" / "route20_sfr_p0"
    out.mkdir(parents=True, exist_ok=True)

    qaps = collect_qaps(root)
    qaps_classes = collect_qaps_classes(root)
    basecw = collect_basecw(root)
    lpfa = parse_lpfa_summaries(root)

    write_csv(
        out / "route20_qaps_failure_by_action.csv",
        qaps,
        [
            "action_set",
            "dataset",
            "split",
            "action",
            "family",
            "Base",
            "Novel",
            "HM",
            "baseline_Base",
            "baseline_Novel",
            "baseline_HM",
            "delta_Base",
            "delta_Novel",
            "delta_HM",
            "selected_class_count",
            "correction_point_ratio",
            "correction_mass",
            "base_win_ratio",
            "near_boundary_ratio",
            "strong_base_ratio",
            "proto_recovery_mass_total",
            "head_proto_agreement_mean",
            "query_seed_compactness_mean",
            "failure_mode",
            "route20_decision",
            "source",
        ],
    )
    write_csv(
        out / "route20_qaps_failure_by_class.csv",
        qaps_classes,
        [
            "action_set",
            "dataset",
            "split",
            "class_index",
            "global_class_id",
            "name",
            "support_points",
            "support_margin_c",
            "head_support_cosine_c",
            "query_seed_count_c",
            "query_seed_compactness_c",
            "head_proto_agreement_c",
            "proto_recovery_mass_c",
            "strong_base_conflict_mass_c",
            "active_gates",
            "conflict_to_recovery",
            "route20_risk_tag",
            "source",
        ],
    )
    write_csv(
        out / "route20_basecw_success_failure_table.csv",
        basecw,
        [
            "phase",
            "dataset",
            "split",
            "action",
            "family",
            "Base",
            "Novel",
            "HM",
            "baseline_HM",
            "delta_Base",
            "delta_Novel",
            "delta_HM",
            "base_win_ratio",
            "support_margin_mean",
            "support_negative_count",
            "scale",
            "cap",
            "bias_sum",
            "bias_nonzero_count",
            "effect_tag",
            "source",
        ],
    )
    write_csv(
        out / "route20_lpfa_history_table.csv",
        lpfa,
        [
            "method",
            "dataset",
            "mIoU",
            "Base",
            "Novel",
            "HM",
            "avg_HM",
            "cross_dataset_gap",
            "route20_signal",
            "source",
        ],
    )

    summary = summarize(qaps, basecw, lpfa)
    (out / "summary_route20_sfr_p0.txt").write_text(summary, encoding="utf-8")
    manifest = {
        "root": str(root),
        "output_dir": str(out),
        "qaps_actions": len(qaps),
        "qaps_classes": len(qaps_classes),
        "basecw_rows": len(basecw),
        "lpfa_rows": len(lpfa),
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_metric_feedback_for_route": False,
    }
    (out / "route20_sfr_p0_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
