#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627")
SPLITS = ["regis1", "regis2"]
VETO_DELTA_NOVEL_MASS = -0.05


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def last_manifest(path: Path) -> dict:
    items = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not items:
        raise RuntimeError(f"empty route manifest: {path}")
    return items[-1]


def metric_by_id(split_dir: Path) -> dict[str, dict[str, str]]:
    metrics: dict[str, dict[str, str]] = {}
    for path in [
        split_dir / "final_metrics.csv",
        split_dir / "same_budget_baselines.csv",
    ]:
        for row in read_csv(path):
            cid = row.get("deployed_candidate_id") or row.get("candidate_id") or row.get("candidate")
            if cid:
                metrics[cid] = row
            action = row.get("deployed_action") or row.get("candidate") or row.get("action")
            if action:
                metrics[action] = row
    return metrics


def parse_final_metric_from_log(exp_dir: str) -> dict[str, str]:
    exp_path = Path(exp_dir)
    candidates = [exp_path]
    candidates.extend(sorted(exp_path.parent.glob(exp_path.name + "_attempt*")))
    path = next((item / "train.log" for item in candidates if (item / "train.log").exists()), None)
    if path is None:
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    metric: dict[str, str] = {}
    pattern = re.compile(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), "
        r"NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
    )
    for match in pattern.finditer(text):
        metric = {
            "mIoU": match.group(1),
            "Base": match.group(2),
            "Novel": match.group(3),
            "HM": match.group(4),
        }
    return metric


def add_reference_full_metric(split_dir: Path, metrics: dict[str, dict[str, str]]) -> None:
    for row in read_csv(split_dir / "training_status.csv"):
        if row.get("stage") == "reference-full" and row.get("status") == "success":
            metric = parse_final_metric_from_log(row.get("exp_dir", ""))
            if metric:
                metrics["reference"] = metric
                metrics[row.get("action_name", "baseline_original_k5")] = metric
            return


def metric_value(row: dict[str, str] | None, key: str) -> str:
    if not row:
        return ""
    return row.get(key) or row.get(key.lower()) or ""


def main() -> int:
    rows: list[dict[str, object]] = []
    for split in SPLITS:
        split_dir = ROOT / f"libra_formal_{split}"
        manifest = last_manifest(split_dir / "route_manifest.jsonl")
        final = read_csv(split_dir / "final_metrics.csv")
        final_row = final[0] if final else {}
        metrics = metric_by_id(split_dir)
        add_reference_full_metric(split_dir, metrics)
        full_diag = read_csv(split_dir / "full_top3_diagnostics.csv")
        candidate_diag = full_diag[0] if full_diag else {}
        dm = float(candidate_diag.get("delta_novel_mass", "nan"))
        old_source = manifest.get("final_deployed_source", "")
        old_candidate = manifest.get("final_deployed_candidate_id", "")
        old_action = manifest.get("final_deployed_action", "")
        veto_trigger = dm < VETO_DELTA_NOVEL_MASS

        if old_source == "full_gate" and veto_trigger:
            new_candidate = "reference"
            new_action = manifest.get("reference_action", "baseline_original_k5")
            new_source = "reference_fallback_novel_contraction_veto"
            reason = f"delta_novel_mass {dm:.6f} < {VETO_DELTA_NOVEL_MASS:.2f}"
        else:
            new_candidate = old_candidate
            new_action = old_action
            new_source = old_source
            reason = "unchanged"

        new_metric = metrics.get(new_candidate) or metrics.get(new_action)
        old_hm = float(final_row.get("HM", "nan"))
        try:
            new_hm = float(metric_value(new_metric, "HM"))
            delta_hm = new_hm - old_hm
        except ValueError:
            new_hm = ""
            delta_hm = ""

        rows.append(
            {
                "split": split,
                "policy": "novel_contraction_veto_v1",
                "threshold_delta_novel_mass": VETO_DELTA_NOVEL_MASS,
                "old_deployed_source": old_source,
                "old_deployed_candidate_id": old_candidate,
                "old_deployed_action": old_action,
                "old_HM": final_row.get("HM", ""),
                "delta_novel_mass": dm,
                "veto_triggered": veto_trigger,
                "new_deployed_source": new_source,
                "new_deployed_candidate_id": new_candidate,
                "new_deployed_action": new_action,
                "new_mIoU": metric_value(new_metric, "mIoU"),
                "new_Base": metric_value(new_metric, "Base"),
                "new_Novel": metric_value(new_metric, "Novel"),
                "new_HM": new_hm,
                "delta_HM_vs_frozen": delta_hm,
                "reason": reason,
                "uses_metric_feedback_for_route": False,
                "note": "Replay only; does not overwrite frozen LiBRA formal result.",
            }
        )

    out = ROOT / "novel_contraction_veto_replay.csv"
    write_csv(out, rows)
    print(out)
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
