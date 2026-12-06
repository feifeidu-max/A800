#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from run_active_5ep20ep_chain import (
    active_exp_name,
    norm_regis,
    parse_final_metric,
    persist_candidate_snapshot,
    read_csv,
    state_path,
)


def build_base_row(queue_row: pd.Series, meta_row: pd.Series, columns: list[str]) -> dict:
    row = {c: "" for c in columns}
    row.update(
        {
            "candidate_id": str(queue_row["candidate_id"]),
            "pool_id": meta_row.get("pool_id", queue_row.get("pool_id", "")),
            "family": meta_row.get("family", queue_row.get("family", "")),
            "qcore": meta_row.get("qcore", queue_row.get("qcore", "")),
            "fixed_gate_decision": meta_row.get("fixed_gate_decision", queue_row.get("fixed_gate_decision", "")),
            "learned_score_before_labeling": queue_row.get("learned_score", meta_row.get("learned_score", "")),
            "learned_score": queue_row.get("learned_score", meta_row.get("learned_score", "")),
            "learned_p_improve": queue_row.get("learned_p_improve", meta_row.get("learned_p_improve", "")),
            "learned_uncertainty": queue_row.get("learned_uncertainty", meta_row.get("learned_uncertainty", "")),
            "delta_novel_mass_5ep": meta_row.get("delta_novel_mass", ""),
            "delta_entropy_5ep": meta_row.get("delta_entropy", ""),
            "delta_abs_margin_5ep": meta_row.get("delta_abs_margin", ""),
            "base_to_novel_ratio_5ep": meta_row.get("base_to_novel_ratio", ""),
            "high_conf_base_flip_ratio_5ep": meta_row.get("high_conf_base_flip_ratio", ""),
            "disagreement_ratio_5ep": meta_row.get("disagreement_ratio", ""),
            "checkpoint_5ep_path": meta_row.get("candidate_checkpoint", ""),
            "candidate_HM_5ep": meta_row.get("candidate_HM", ""),
            "candidate_Base_5ep": meta_row.get("candidate_Base", ""),
            "candidate_Novel_5ep": meta_row.get("candidate_Novel", ""),
            "candidate_mIoU_5ep": meta_row.get("candidate_mIoU", ""),
            "priority_score": queue_row.get("priority_score", ""),
            "budget_tier_label": meta_row.get("budget_tier_label", ""),
        }
    )
    return row


def has_value(value: object) -> bool:
    return pd.notna(value) and str(value).lower() != "nan" and str(value) != ""


def metric_fields_from_meta(meta_row: pd.Series) -> dict:
    return {
        "candidate_mIoU_20ep": meta_row.get("candidate_mIoU", ""),
        "candidate_Base_20ep": meta_row.get("candidate_Base", ""),
        "candidate_Novel_20ep": meta_row.get("candidate_Novel", ""),
        "candidate_HM_20ep": meta_row.get("candidate_HM", ""),
        "delta_HM_20ep": meta_row.get("delta_HM", ""),
        "base_drop_20ep": meta_row.get("base_drop", ""),
        "utility_20ep": meta_row.get("utility", ""),
        "log_path": meta_row.get("candidate_metric_path", ""),
    }


def compute_labels(
    meta_row: pd.Series,
    hm_value: object,
    base_value: object,
    *,
    lambda_gpu: float = 0.001,
    mu_base: float = 0.25,
) -> tuple[object, object, object]:
    try:
        hm = float(hm_value)
        base = float(base_value)
    except Exception:
        return meta_row.get("delta_HM", ""), meta_row.get("base_drop", ""), meta_row.get("utility", "")

    ref_hm = float(meta_row["reference_HM"]) if has_value(meta_row.get("reference_HM")) else math.nan
    ref_base = float(meta_row["reference_Base"]) if has_value(meta_row.get("reference_Base")) else math.nan
    full_gpu = float(meta_row["full_candidate_gpu_hours"]) if has_value(meta_row.get("full_candidate_gpu_hours")) else 0.0

    delta_hm = hm - ref_hm if math.isfinite(ref_hm) else meta_row.get("delta_HM", "")
    base_drop = max(0.0, ref_base - base) if math.isfinite(ref_base) else meta_row.get("base_drop", "")
    if isinstance(delta_hm, float) and math.isfinite(delta_hm) and isinstance(base_drop, float) and math.isfinite(base_drop):
        utility = delta_hm - lambda_gpu * full_gpu - mu_base * base_drop
    else:
        utility = meta_row.get("utility", "")
    return delta_hm, base_drop, utility


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    queue = read_csv(out_dir / "active_5ep20ep_queue.csv")
    meta = read_csv(root / "outputs/meta_router/meta_candidates.csv")
    meta_by_id = meta.set_index("candidate_id", drop=False)

    required_columns = [
        "candidate_id",
        "pool_id",
        "family",
        "qcore",
        "fixed_gate_decision",
        "learned_score_before_labeling",
        "learned_score",
        "learned_p_improve",
        "learned_uncertainty",
        "delta_novel_mass_5ep",
        "delta_entropy_5ep",
        "delta_abs_margin_5ep",
        "base_to_novel_ratio_5ep",
        "high_conf_base_flip_ratio_5ep",
        "disagreement_ratio_5ep",
        "candidate_HM_20ep",
        "candidate_Base_20ep",
        "candidate_Novel_20ep",
        "candidate_mIoU_20ep",
        "delta_HM_20ep",
        "base_drop_20ep",
        "utility_20ep",
        "budget_tier_label",
        "run_status",
        "log_path",
        "checkpoint_5ep_path",
        "checkpoint_20ep_path",
        "candidate_HM_5ep",
        "candidate_Base_5ep",
        "candidate_Novel_5ep",
        "candidate_mIoU_5ep",
        "priority_score",
    ]

    rows: list[dict] = []
    summary: dict[str, int] = {}

    for _, queue_row in queue.iterrows():
        cid = str(queue_row["candidate_id"])
        if cid not in meta_by_id.index:
            row = {c: "" for c in required_columns}
            row["candidate_id"] = cid
            row["run_status"] = "missing_meta"
            rows.append(row)
            summary["missing_meta"] = summary.get("missing_meta", 0) + 1
            continue

        meta_row = meta_by_id.loc[cid]
        row = build_base_row(queue_row, meta_row, required_columns)
        dataset = str(meta_row["dataset"])
        repo = root / "gfs-vl-rcpl-incremental-exp"
        sp = state_path(repo, dataset, cid)

        if sp.is_file():
            state = json.loads(sp.read_text(encoding="utf-8"))
            status = str(state.get("status", "missing"))
            if status == "success":
                ckpt = state.get("final_checkpoint") or ""
                attempt_dir = Path(ckpt).parent.parent if ckpt else (
                    repo / "exp" / dataset / f"{active_exp_name(cid)}_attempt01_bs12_chunk32768"
                )
                train_log = attempt_dir / "train.log"
                metric = parse_final_metric(train_log)
                if metric is not None:
                    miou, base, novel, hm = metric
                    delta_hm, base_drop, utility = compute_labels(meta_row, hm, base)
                    row.update(
                        {
                            "candidate_mIoU_20ep": miou,
                            "candidate_Base_20ep": base,
                            "candidate_Novel_20ep": novel,
                            "candidate_HM_20ep": hm,
                            "delta_HM_20ep": delta_hm,
                            "base_drop_20ep": base_drop,
                            "utility_20ep": utility,
                            "checkpoint_20ep_path": ckpt,
                            "log_path": str(train_log),
                            "run_status": "success",
                        }
                    )
                else:
                    row.update(
                        {
                            "checkpoint_20ep_path": ckpt,
                            "log_path": str(train_log),
                            "run_status": "success_missing_metric",
                        }
                    )
            else:
                row["run_status"] = f"active_{status}"
            rows.append(row)
            summary[row["run_status"]] = summary.get(row["run_status"], 0) + 1
            continue

        has_ckpt = has_value(meta_row.get("candidate_checkpoint"))
        has_full_metrics = all(
            has_value(meta_row.get(col))
            for col in ["candidate_HM", "candidate_Base", "candidate_Novel", "candidate_mIoU"]
        )
        if has_full_metrics:
            row.update(metric_fields_from_meta(meta_row))
            delta_hm, base_drop, utility = compute_labels(
                meta_row,
                meta_row.get("candidate_HM", ""),
                meta_row.get("candidate_Base", ""),
            )
            row["delta_HM_20ep"] = delta_hm
            row["base_drop_20ep"] = base_drop
            row["utility_20ep"] = utility
            row["run_status"] = "meta_backfill_full20" if has_ckpt else "meta_backfill_full20_no5epckpt"
        elif has_ckpt:
            row["run_status"] = "short5_only_missing_full20"
        else:
            row["run_status"] = "not_executed_evidence_missing"

        rows.append(row)
        summary[row["run_status"]] = summary.get(row["run_status"], 0) + 1

    records = pd.DataFrame(rows, columns=required_columns)
    records_path = out_dir / "paired_5ep20ep_records.csv"
    records.to_csv(records_path, index=False)

    augmented_path = out_dir / "meta_candidates_augmented.csv"
    if augmented_path.is_file():
        augmented = pd.read_csv(augmented_path)
        for col in [
            "candidate_HM_20ep",
            "candidate_Base_20ep",
            "candidate_Novel_20ep",
            "candidate_mIoU_20ep",
            "delta_HM_20ep",
            "base_drop_20ep",
            "utility_20ep",
            "budget_tier_label",
            "run_status",
            "checkpoint_20ep_path",
            "log_path",
        ]:
            if col not in augmented.columns:
                augmented[col] = ""
        labeled = records[
            [
                "candidate_id",
                "candidate_HM_20ep",
                "candidate_Base_20ep",
                "candidate_Novel_20ep",
                "candidate_mIoU_20ep",
                "delta_HM_20ep",
                "base_drop_20ep",
                "utility_20ep",
                "budget_tier_label",
                "run_status",
                "checkpoint_20ep_path",
                "log_path",
            ]
        ].drop_duplicates(subset=["candidate_id"], keep="last")
        for col in labeled.columns[1:]:
            mapping = labeled.set_index("candidate_id")[col]
            augmented[col] = augmented["candidate_id"].map(mapping).combine_first(augmented[col])
        augmented.to_csv(augmented_path, index=False)

    queue_by_id = queue.set_index("candidate_id", drop=False)
    for cid in records["candidate_id"].astype(str):
        if cid not in meta_by_id.index:
            continue
        queue_row = queue_by_id.loc[cid]
        meta_row = meta_by_id.loc[cid]
        persist_candidate_snapshot(
            root,
            out_dir,
            records_path,
            meta_by_id,
            cid,
            queue_row=queue_row,
            meta_row=meta_row,
            gpu=str(queue_row["recommended_gpu"]),
            event=f"finalize_{records.loc[records['candidate_id'].astype(str) == cid, 'run_status'].iloc[0]}",
        )

    print({"records_total": len(records), "status_counts": summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
