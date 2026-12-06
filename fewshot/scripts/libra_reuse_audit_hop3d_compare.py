#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "results" / "hop3d_libra_compare_20260626"
META = ROOT / "outputs" / "meta_router" / "active_5ep20ep"


def exists(path: str) -> bool:
    return bool(path) and Path(path).exists()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def main() -> int:
    rows = read_rows(META / "meta_candidates_augmented.csv")
    target = [
        r
        for r in rows
        if r.get("pool_id") == "k5_scannet200_regis1"
        and str(r.get("shot", "")).startswith("5")
        and r.get("dataset") == "scannet200"
        and r.get("split") == "regis1"
    ]
    selected = [
        r for r in target
        if r.get("final_deployed_candidate_id")
        and r.get("final_deployed_candidate_id") == r.get("candidate_id")
    ]

    audit_rows: list[dict[str, object]] = []
    for r in target:
        short_ok = exists(r.get("candidate_checkpoint", ""))
        full_ok = exists(r.get("checkpoint_20ep_path", ""))
        diag_ok = r.get("diag_available") == "True"
        metrics_ok = bool(r.get("candidate_HM_20ep") or r.get("candidate_HM"))
        gpu_ok = bool(r.get("short_candidate_gpu_hours") or r.get("full_candidate_gpu_hours"))
        candidate_pool_match = len(target) >= 5
        reusable = all([
            candidate_pool_match,
            short_ok,
            full_ok,
            diag_ok,
            metrics_ok,
            gpu_ok,
            r.get("uses_metric_feedback_for_route") in ("False", "false", ""),
            "final HM" in r.get("forbidden_inputs_excluded", ""),
        ])
        audit_rows.append({
            "dataset": "scannet200",
            "shot": 5,
            "split": "regis1",
            "candidate_id": r.get("candidate_id"),
            "family": r.get("family"),
            "candidate": r.get("candidate"),
            "candidate_pool_match": candidate_pool_match,
            "short5_available": short_ok,
            "continue5to20_available": full_ok,
            "diagnostics_available": diag_ok,
            "test_metrics_available": metrics_ok,
            "gpu_time_available": gpu_ok,
            "fixed_gate_decision": r.get("fixed_gate_decision"),
            "final_deployed_candidate_id": r.get("final_deployed_candidate_id"),
            "route_locked_before_final_metrics": r.get("route_locked_before_final_metrics"),
            "uses_metric_feedback_for_route": r.get("uses_metric_feedback_for_route"),
            "forbidden_inputs_excluded": r.get("forbidden_inputs_excluded"),
            "candidate_HM_20ep": r.get("candidate_HM_20ep"),
            "candidate_Base_20ep": r.get("candidate_Base_20ep"),
            "candidate_Novel_20ep": r.get("candidate_Novel_20ep"),
            "candidate_mIoU_20ep": r.get("candidate_mIoU_20ep"),
            "short_candidate_gpu_hours": r.get("short_candidate_gpu_hours"),
            "full_candidate_gpu_hours": r.get("full_candidate_gpu_hours"),
            "reusable": reusable,
            "source": str(META / "meta_candidates_augmented.csv"),
            "notes": "reused_existing" if reusable else "partial_or_audit_only",
        })

    fields = [
        "dataset", "shot", "split", "candidate_id", "family", "candidate",
        "candidate_pool_match", "short5_available", "continue5to20_available",
        "diagnostics_available", "test_metrics_available", "gpu_time_available",
        "fixed_gate_decision", "final_deployed_candidate_id",
        "route_locked_before_final_metrics", "uses_metric_feedback_for_route",
        "forbidden_inputs_excluded", "candidate_HM_20ep", "candidate_Base_20ep",
        "candidate_Novel_20ep", "candidate_mIoU_20ep",
        "short_candidate_gpu_hours", "full_candidate_gpu_hours",
        "reusable", "source", "notes",
    ]
    write_csv(OUT / "libra_reuse_audit.csv", audit_rows, fields)

    manifest = {
        "method": "LiBRA-3D",
        "dataset": "scannet200",
        "shot": 5,
        "split": "regis1",
        "source": str(META / "meta_candidates_augmented.csv"),
        "candidate_count_found": len(target),
        "reusable_count": sum(1 for r in audit_rows if r["reusable"]),
        "selected_candidates_from_existing_rows": [r.get("candidate_id") for r in selected],
        "reuse_policy": "Reuse only when short5, continue/full20, diagnostics, metrics, GPU-hours, and no forbidden metric feedback are present.",
        "candidates": audit_rows,
    }
    (OUT / "candidate_manifest_libra.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "target_rows": len(target),
        "reusable_rows": sum(1 for r in audit_rows if r["reusable"]),
        "selected": manifest["selected_candidates_from_existing_rows"],
        "audit": str(OUT / "libra_reuse_audit.csv"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
