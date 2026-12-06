#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "route28_current"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(value: object, default: float = 0.0) -> float:
    try:
        return float(str(value).strip())
    except Exception:
        return default


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = read_csv(ROOT / "tmp" / "route28_ahr_p1_rows_route28_ahr_p1_ridge_anchor_20260602_run1.csv")
    replay = read_csv(OUT / "route28_p3_screening_replay_rows.csv")
    audit = read_csv(OUT / "route28_p3_proxy_audit_summary.csv")
    screen = read_csv(OUT / "route28_p3_screening_replay_summary.csv")

    lines = ["Route28 current stage summary", ""]
    lines.append("P1 zero-BP AHR direct deployment:")
    lines.append("  proto smoke ScanNet200: HM=0.0773 ref=0.4096 delta=-0.3323")
    for row in p1:
        lines.append(
            "  ridge_anchor {dataset}: HM={HM:.4f} ref={reference_HM:.4f} "
            "delta={delta_HM:+.4f} Base={Base:.4f} Novel={Novel:.4f}".format(
                dataset=row["dataset"],
                HM=f(row["HM"]),
                reference_HM=f(row["reference_HM"]),
                delta_HM=f(row["delta_HM"]),
                Base=f(row["Base"]),
                Novel=f(row["Novel"]),
            )
        )
    lines.append("  decision: direct AHR deployment fails; do not run P2/P4 full5.")
    lines.append("")
    lines.append("P3 bounded_cleanup screening replay:")
    for row in replay:
        lines.append(
            "  {dataset}: selected={selected_method} delta={selected_delta_HM:+.4f} "
            "best={best_candidate} shortlist=[{shortlist}]".format(
                dataset=row["dataset"],
                selected_method=row["selected_method"],
                selected_delta_HM=f(row["selected_delta_HM"]),
                best_candidate=row["best_candidate"],
                shortlist=row["shortlist"],
            )
        )
    for row in screen:
        lines.append(
            "  summary: selected={selected_count}/{groups} mean_delta={mean_selected_delta_HM:+.4f} "
            "training_reduction_keep_top2={training_reduction_keep_topk}".format(
                selected_count=row["selected_count"],
                groups=row["groups"],
                mean_selected_delta_HM=f(row["mean_selected_delta_HM"]),
                training_reduction_keep_topk=row["training_reduction_keep_topk"],
            )
        )
    lines.append("")
    lines.append("P3 k5 trained-pair external audit:")
    for row in audit:
        if row.get("proxy") == "bounded_cleanup" and row.get("scope", "").startswith("k5_trained_pair_gate"):
            lines.append(
                "  {scope}: keep_rate={keep_rate} decision_accuracy={decision_accuracy} "
                "mean_deployed_delta={mean_deployed_delta_HM} reduction={training_reduction_keep_only_pass}".format(**row)
            )
    lines.append("")
    lines.append("Current decision:")
    lines.append("  Route28 should continue only as candidate-screening / training-budget reduction.")
    lines.append("  Do not claim analytic head replacement. Do not launch more GPU training until a new candidate pool would otherwise be trained.")
    lines.append("  Next useful step is P3 screening protocol integration, not new full BP experiments.")

    (OUT / "summary_route28_current.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
