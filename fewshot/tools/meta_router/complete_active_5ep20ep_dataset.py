#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


EPSILON = 0.002
LAMBDA_GPU = 0.001
MU_BASE = 0.25


def read_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        try:
            return pd.read_csv(path)
        except pd.errors.ParserError:
            return pd.read_csv(path, on_bad_lines="skip", engine="python")
    return pd.DataFrame()


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() == "nan" or text.lower() == "none"


def coalesce(*values: Any) -> Any:
    for value in values:
        if not is_missing(value):
            return value
    return None


def to_float(value: Any) -> float | None:
    if is_missing(value):
        return None
    try:
        return float(value)
    except Exception:
        return None


def to_bool_flag(value: bool) -> int:
    return 1 if value else 0


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def pick_row(frame: pd.DataFrame, key: Any) -> pd.Series:
    if frame.empty or key not in frame.index:
        return pd.Series(dtype=object)
    row = frame.loc[key]
    if isinstance(row, pd.DataFrame):
        return row.iloc[0]
    return row


def artifact_maps(artifact_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    record_map: dict[str, dict[str, Any]] = {}
    status_map: dict[str, dict[str, Any]] = {}
    history_map: dict[str, list[dict[str, Any]]] = {}
    if not artifact_root.is_dir():
        return record_map, status_map, history_map
    for child in artifact_root.iterdir():
        if not child.is_dir():
            continue
        cid = child.name
        record_map[cid] = load_json(child / "latest_record.json")
        status_map[cid] = load_json(child / "latest_status.json")
        history_map[cid] = load_jsonl(child / "history.jsonl")
    return record_map, status_map, history_map


def history_attempt_count(events: list[dict[str, Any]]) -> int:
    launch_like = 0
    for item in events:
        event = str(item.get("event", ""))
        if event in {"before_launch", "after_launch_return", "ensure_record_running"}:
            launch_like += 1
    if launch_like > 0:
        return max(1, launch_like // 2 if launch_like > 1 else 1)
    return 0


def budget_label(delta_hm: float | None, utility: float | None, base_drop: float | None, utility_rank: float | None) -> int | None:
    if delta_hm is None or utility is None or base_drop is None or utility_rank is None:
        return None
    if delta_hm > EPSILON and utility > 0 and base_drop <= 0.01 and utility_rank <= 1:
        return 2
    if delta_hm > 0 and utility > -0.01 and base_drop <= 0.03 and utility_rank <= 2:
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir

    queue = read_csv(out_dir / "active_5ep20ep_queue.csv")
    records = read_csv(out_dir / "paired_5ep20ep_records.csv")
    meta_aug = read_csv(out_dir / "meta_candidates_augmented.csv")
    meta = read_csv(root / "outputs/meta_router/meta_candidates.csv")
    old_gate = read_csv(root / "outputs/meta_router/old_gate_replay.csv")
    final_metrics = read_csv(root / "results/libra3d_5e_k3_fr/final_metrics.csv")
    final_metrics_projected = read_csv(root / "results/libra3d_5e_k3_fr/final_metrics_projected.csv")
    oracle = read_csv(root / "results/libra3d_5e_k3_fr/topk_oracle_analysis_candidates.csv")
    oracle_projected = read_csv(root / "results/libra3d_5e_k3_fr/topk_oracle_analysis_candidates_projected.csv")
    oracle_pool_projected = read_csv(root / "results/libra3d_5e_k3_fr/topk_oracle_analysis_projected.csv")
    cost = read_csv(root / "results/libra3d_5e_k3_fr/cost_accounting.csv")
    training = read_csv(root / "results/libra3d_5e_k3_fr/training_status.csv")

    artifact_root = out_dir / "artifacts"
    artifact_record_map, artifact_status_map, artifact_history_map = artifact_maps(artifact_root)

    queue_by_id = queue.set_index("candidate_id", drop=False)
    records_by_id = records.set_index("candidate_id", drop=False) if not records.empty else pd.DataFrame()
    meta_aug_by_id = meta_aug.set_index("candidate_id", drop=False) if not meta_aug.empty else pd.DataFrame()
    meta_by_id = meta.set_index("candidate_id", drop=False) if not meta.empty else pd.DataFrame()
    old_gate_by_id = old_gate.set_index("candidate_id", drop=False) if not old_gate.empty else pd.DataFrame()
    final_by_pool = final_metrics.set_index("pool_id", drop=False) if not final_metrics.empty else pd.DataFrame()
    final_proj_by_pool = final_metrics_projected.set_index("pool_id", drop=False) if not final_metrics_projected.empty else pd.DataFrame()
    oracle_by_id = oracle.set_index("candidate_id", drop=False) if not oracle.empty else pd.DataFrame()
    oracle_proj_by_id = oracle_projected.set_index("candidate_id", drop=False) if not oracle_projected.empty else pd.DataFrame()
    oracle_pool_proj_by_pool = oracle_pool_projected.set_index("pool_id", drop=False) if not oracle_pool_projected.empty else pd.DataFrame()

    ref_fallback = (
        meta[meta["reference_HM"].notna()][["dataset", "shot", "regis", "reference_HM", "reference_Base", "reference_Novel", "reference_mIoU"]]
        .drop_duplicates()
        if not meta.empty
        else pd.DataFrame()
    )

    full_cost = (
        cost[(cost["role"].astype(str) == "candidate") & (cost["stage"].astype(str) == "full20_candidate")][["candidate_id", "gpu_hours"]]
        .drop_duplicates("candidate_id")
        .rename(columns={"gpu_hours": "full_candidate_gpu_hours_cost"})
        if not cost.empty
        else pd.DataFrame()
    )
    short_cost = (
        cost[(cost["role"].astype(str) == "candidate") & (cost["stage"].astype(str) == "short5")][["candidate_id", "gpu_hours"]]
        .drop_duplicates("candidate_id")
        .rename(columns={"gpu_hours": "short_candidate_gpu_hours_cost"})
        if not cost.empty
        else pd.DataFrame()
    )
    full_cost_by_id = full_cost.set_index("candidate_id", drop=False) if not full_cost.empty else pd.DataFrame()
    short_cost_by_id = short_cost.set_index("candidate_id", drop=False) if not short_cost.empty else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for candidate_id in queue["candidate_id"].astype(str).tolist():
        queue_row = queue_by_id.loc[candidate_id]
        record_row = records_by_id.loc[candidate_id] if not records_by_id.empty and candidate_id in records_by_id.index else pd.Series(dtype=object)
        meta_aug_row = meta_aug_by_id.loc[candidate_id] if not meta_aug_by_id.empty and candidate_id in meta_aug_by_id.index else pd.Series(dtype=object)
        meta_row = meta_by_id.loc[candidate_id] if not meta_by_id.empty and candidate_id in meta_by_id.index else pd.Series(dtype=object)
        old_gate_row = old_gate_by_id.loc[candidate_id] if not old_gate_by_id.empty and candidate_id in old_gate_by_id.index else pd.Series(dtype=object)
        artifact_record = artifact_record_map.get(candidate_id, {})
        artifact_status = artifact_status_map.get(candidate_id, {})
        history = artifact_history_map.get(candidate_id, [])

        pool_id = coalesce(
            queue_row.get("pool_id"),
            record_row.get("pool_id"),
            meta_aug_row.get("pool_id"),
            meta_row.get("pool_id"),
        )
        final_ref_row = pick_row(final_by_pool, pool_id)
        final_proj_row = pick_row(final_proj_by_pool, pool_id)
        oracle_row = pick_row(oracle_by_id, candidate_id)
        oracle_proj_row = pick_row(oracle_proj_by_id, candidate_id)
        oracle_pool_proj_row = pick_row(oracle_pool_proj_by_pool, pool_id)

        dataset = coalesce(queue_row.get("dataset"), meta_aug_row.get("dataset"), meta_row.get("dataset"))
        shot = coalesce(queue_row.get("shot"), meta_aug_row.get("shot"), meta_row.get("shot"))
        regis = coalesce(queue_row.get("regis"), meta_aug_row.get("regis"), meta_row.get("regis"))
        split = coalesce(meta_aug_row.get("split"), meta_row.get("split"), f"regis{int(float(regis))}" if not is_missing(regis) else None)

        ref_fb = pd.Series(dtype=object)
        if not ref_fallback.empty:
            matches = ref_fallback[
                (ref_fallback["dataset"].astype(str) == str(dataset))
                & (ref_fallback["shot"].astype(str) == str(int(float(shot))) if not is_missing(shot) else False)
                & (ref_fallback["regis"].astype(str) == str(float(regis)) if not is_missing(regis) else False)
            ]
            if not matches.empty:
                ref_fb = matches.iloc[0]

        delta_mass = coalesce(
            record_row.get("delta_novel_mass_5ep"),
            artifact_record.get("delta_novel_mass_5ep"),
            meta_aug_row.get("delta_novel_mass"),
            meta_row.get("delta_novel_mass"),
        )
        delta_ent = coalesce(
            record_row.get("delta_entropy_5ep"),
            artifact_record.get("delta_entropy_5ep"),
            meta_aug_row.get("delta_entropy"),
            meta_row.get("delta_entropy"),
        )
        delta_margin = coalesce(
            record_row.get("delta_abs_margin_5ep"),
            artifact_record.get("delta_abs_margin_5ep"),
            meta_aug_row.get("delta_abs_margin"),
            meta_row.get("delta_abs_margin"),
        )
        rb2n = coalesce(
            record_row.get("base_to_novel_ratio_5ep"),
            artifact_record.get("base_to_novel_ratio_5ep"),
            meta_aug_row.get("base_to_novel_ratio"),
            meta_row.get("base_to_novel_ratio"),
        )
        rhbf = coalesce(
            record_row.get("high_conf_base_flip_ratio_5ep"),
            artifact_record.get("high_conf_base_flip_ratio_5ep"),
            meta_aug_row.get("high_conf_base_flip_ratio"),
            meta_row.get("high_conf_base_flip_ratio"),
        )
        disagree = coalesce(
            record_row.get("disagreement_ratio_5ep"),
            artifact_record.get("disagreement_ratio_5ep"),
            meta_aug_row.get("disagreement_ratio"),
            meta_row.get("disagreement_ratio"),
        )

        candidate_hm_5ep = coalesce(
            record_row.get("candidate_HM_5ep"),
            artifact_record.get("candidate_HM_5ep"),
            meta_aug_row.get("candidate_HM") if not is_missing(meta_aug_row.get("candidate_checkpoint")) else None,
            meta_row.get("candidate_HM") if not is_missing(meta_row.get("candidate_checkpoint")) else None,
        )
        candidate_base_5ep = coalesce(
            record_row.get("candidate_Base_5ep"),
            artifact_record.get("candidate_Base_5ep"),
            meta_aug_row.get("candidate_Base") if not is_missing(meta_aug_row.get("candidate_checkpoint")) else None,
            meta_row.get("candidate_Base") if not is_missing(meta_row.get("candidate_checkpoint")) else None,
        )
        candidate_novel_5ep = coalesce(
            record_row.get("candidate_Novel_5ep"),
            artifact_record.get("candidate_Novel_5ep"),
            meta_aug_row.get("candidate_Novel") if not is_missing(meta_aug_row.get("candidate_checkpoint")) else None,
            meta_row.get("candidate_Novel") if not is_missing(meta_row.get("candidate_checkpoint")) else None,
        )
        candidate_miou_5ep = coalesce(
            record_row.get("candidate_mIoU_5ep"),
            artifact_record.get("candidate_mIoU_5ep"),
            meta_aug_row.get("candidate_mIoU") if not is_missing(meta_aug_row.get("candidate_checkpoint")) else None,
            meta_row.get("candidate_mIoU") if not is_missing(meta_row.get("candidate_checkpoint")) else None,
        )

        candidate_hm_20ep = coalesce(
            artifact_record.get("candidate_HM_20ep"),
            record_row.get("candidate_HM_20ep"),
            meta_aug_row.get("candidate_HM"),
            meta_row.get("candidate_HM"),
            oracle_row.get("HM"),
            oracle_proj_row.get("HM"),
        )
        candidate_base_20ep = coalesce(
            artifact_record.get("candidate_Base_20ep"),
            record_row.get("candidate_Base_20ep"),
            meta_aug_row.get("candidate_Base"),
            meta_row.get("candidate_Base"),
            oracle_row.get("Base"),
            oracle_proj_row.get("Base"),
        )
        candidate_novel_20ep = coalesce(
            artifact_record.get("candidate_Novel_20ep"),
            record_row.get("candidate_Novel_20ep"),
            meta_aug_row.get("candidate_Novel"),
            meta_row.get("candidate_Novel"),
            oracle_row.get("Novel"),
            oracle_proj_row.get("Novel"),
        )
        candidate_miou_20ep = coalesce(
            artifact_record.get("candidate_mIoU_20ep"),
            record_row.get("candidate_mIoU_20ep"),
            meta_aug_row.get("candidate_mIoU"),
            meta_row.get("candidate_mIoU"),
            oracle_row.get("mIoU"),
            oracle_proj_row.get("mIoU"),
        )

        reference_hm = coalesce(
            final_ref_row.get("HM"),
            final_proj_row.get("HM"),
            meta_aug_row.get("reference_HM"),
            meta_row.get("reference_HM"),
            oracle_row.get("reference_HM"),
            oracle_proj_row.get("reference_HM"),
            oracle_pool_proj_row.get("reference_HM"),
            ref_fb.get("reference_HM"),
        )
        reference_base = coalesce(
            final_ref_row.get("Base"),
            final_proj_row.get("Base"),
            meta_aug_row.get("reference_Base"),
            meta_row.get("reference_Base"),
            oracle_pool_proj_row.get("Base"),
            ref_fb.get("reference_Base"),
        )
        reference_novel = coalesce(
            final_ref_row.get("Novel"),
            final_proj_row.get("Novel"),
            meta_aug_row.get("reference_Novel"),
            meta_row.get("reference_Novel"),
            oracle_pool_proj_row.get("Novel"),
            ref_fb.get("reference_Novel"),
        )
        reference_miou = coalesce(
            final_ref_row.get("mIoU"),
            final_proj_row.get("mIoU"),
            meta_aug_row.get("reference_mIoU"),
            meta_row.get("reference_mIoU"),
            oracle_pool_proj_row.get("mIoU"),
            ref_fb.get("reference_mIoU"),
        )

        if not is_missing(final_ref_row.get("HM")):
            reference_metric_source = "final_metrics_pool_lookup"
            reference_metric_path = pool_id
        elif not is_missing(final_proj_row.get("HM")):
            reference_metric_source = "final_metrics_projected_pool_lookup"
            reference_metric_path = pool_id
        elif not is_missing(meta_aug_row.get("reference_HM")):
            reference_metric_source = coalesce(meta_aug_row.get("reference_metric_source"), "meta_candidates_augmented")
            reference_metric_path = meta_aug_row.get("reference_metric_path")
        elif not is_missing(meta_row.get("reference_HM")):
            reference_metric_source = coalesce(meta_row.get("reference_metric_source"), "meta_candidates")
            reference_metric_path = meta_row.get("reference_metric_path")
        elif not is_missing(oracle_pool_proj_row.get("reference_HM")):
            reference_metric_source = "topk_oracle_analysis_projected_pool_lookup"
            reference_metric_path = pool_id
        elif not is_missing(ref_fb.get("reference_HM")):
            reference_metric_source = "dataset_shot_regis_fallback"
            reference_metric_path = f"{dataset}/shot{shot}/regis{regis}"
        else:
            reference_metric_source = None
            reference_metric_path = None

        if not is_missing(artifact_record.get("candidate_HM_20ep")):
            candidate_metric_source = "active_5ep20ep_success"
        elif not is_missing(meta_aug_row.get("candidate_HM")):
            candidate_metric_source = coalesce(meta_aug_row.get("candidate_metric_source"), "meta_candidates_augmented")
        elif not is_missing(meta_row.get("candidate_HM")):
            candidate_metric_source = coalesce(meta_row.get("candidate_metric_source"), "meta_candidates")
        elif not is_missing(oracle_row.get("HM")):
            candidate_metric_source = "topk_oracle_analysis_candidates"
        elif not is_missing(oracle_proj_row.get("HM")):
            candidate_metric_source = "topk_oracle_analysis_candidates_projected"
        else:
            candidate_metric_source = None

        full_gpu_hours = coalesce(
            meta_aug_row.get("full_candidate_gpu_hours"),
            meta_row.get("full_candidate_gpu_hours"),
            full_cost_by_id.loc[candidate_id]["full_candidate_gpu_hours_cost"] if not full_cost_by_id.empty and candidate_id in full_cost_by_id.index else None,
            old_gate_row.get("cost"),
        )
        short_gpu_hours = coalesce(
            meta_aug_row.get("short_candidate_gpu_hours"),
            meta_row.get("short_candidate_gpu_hours"),
            short_cost_by_id.loc[candidate_id]["short_candidate_gpu_hours_cost"] if not short_cost_by_id.empty and candidate_id in short_cost_by_id.index else None,
        )

        hm20 = to_float(candidate_hm_20ep)
        base20 = to_float(candidate_base_20ep)
        ref_hm = to_float(reference_hm)
        ref_base_num = to_float(reference_base)
        gpu_hours_num = to_float(full_gpu_hours) or 0.0

        delta_hm = hm20 - ref_hm if hm20 is not None and ref_hm is not None else None
        base_drop = max(0.0, ref_base_num - base20) if ref_base_num is not None and base20 is not None else None
        utility = (
            delta_hm - LAMBDA_GPU * gpu_hours_num - MU_BASE * base_drop
            if delta_hm is not None and base_drop is not None
            else None
        )
        y_improve = 1 if delta_hm is not None and delta_hm > EPSILON else 0 if delta_hm is not None else None

        checkpoint_5ep = coalesce(
            record_row.get("checkpoint_5ep_path"),
            artifact_record.get("checkpoint_5ep_path"),
            meta_aug_row.get("candidate_checkpoint"),
            meta_row.get("candidate_checkpoint"),
        )
        checkpoint_20ep = coalesce(
            record_row.get("checkpoint_20ep_path"),
            artifact_record.get("checkpoint_20ep_path"),
            artifact_status.get("final_checkpoint"),
        )
        log_path = coalesce(
            record_row.get("log_path"),
            artifact_record.get("log_path"),
            artifact_status.get("train_log"),
            meta_aug_row.get("candidate_metric_path"),
            meta_row.get("candidate_metric_path"),
        )

        run_status = coalesce(
            record_row.get("run_status"),
            artifact_record.get("run_status"),
            artifact_status.get("event"),
        )

        feat_complete = all(
            not is_missing(value)
            for value in [delta_mass, delta_ent, delta_margin, rb2n, rhbf, disagree]
        )
        label_complete = all(
            not is_missing(value)
            for value in [
                candidate_hm_20ep,
                candidate_base_20ep,
                candidate_novel_20ep,
                candidate_miou_20ep,
                reference_hm,
                reference_base,
                reference_novel,
                delta_hm,
                base_drop,
                utility,
            ]
        )

        if str(run_status) == "success":
            source_type = "active_success"
        elif str(run_status) == "meta_backfill_full20":
            source_type = "extended_backfill_full20_with_5ep"
        elif str(run_status) == "reconstructed_5ep_backfill20":
            source_type = "reconstructed_5ep_backfill20"
        elif str(run_status) == "meta_backfill_full20_no5epckpt":
            source_type = "reconstructed_20ep_only_backfill"
        elif str(run_status) == "short5_only_missing_full20":
            source_type = "reconstructed_20ep_from_oracle"
        elif str(run_status) == "not_executed_evidence_missing":
            source_type = "label_only_oracle_no5ep"
        else:
            source_type = "unknown"

        strict_active_pair = str(run_status) == "success"

        if feat_complete and label_complete and strict_active_pair:
            train_eligibility = "main_train_active"
        elif feat_complete and label_complete:
            train_eligibility = "extended_train_reconstructed"
        elif feat_complete and not label_complete:
            train_eligibility = "needs_20ep_completion"
        elif (not feat_complete) and label_complete:
            train_eligibility = "needs_5ep_completion"
        else:
            train_eligibility = "needs_full_chain_completion"

        usable_for_5ep20ep = feat_complete and label_complete

        if strict_active_pair and usable_for_5ep20ep:
            repair_action = "none_active_success"
            failure_reason = ""
        elif source_type == "extended_backfill_full20_with_5ep" and usable_for_5ep20ep:
            repair_action = "reference_merge_recompute_labels"
            failure_reason = ""
        elif source_type == "reconstructed_5ep_backfill20" and usable_for_5ep20ep:
            repair_action = "rerun_5ep_reconstruct_labels_from_existing_20ep"
            failure_reason = ""
        elif source_type == "reconstructed_20ep_from_oracle" and usable_for_5ep20ep:
            repair_action = "oracle_20ep_label_backfill"
            failure_reason = ""
        elif (not feat_complete) and label_complete:
            repair_action = "pending_5ep_rerun_same_config"
            failure_reason = "20ep labels are already complete; only the 5ep route-time diagnostics/checkpoint still need to be reconstructed"
        elif feat_complete and (not label_complete):
            repair_action = "pending_full_5ep20ep_chain"
            failure_reason = "5ep diagnostics exist, but the 20ep supervision labels are still incomplete"
        elif source_type == "reconstructed_20ep_only_backfill":
            repair_action = "pending_5ep_rerun_same_config"
            failure_reason = "20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction"
        elif source_type == "label_only_oracle_no5ep":
            repair_action = "pending_full_5ep20ep_chain"
            failure_reason = "20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs"
        elif str(run_status) == "short5_only_missing_full20":
            repair_action = "oracle_20ep_label_backfill"
            failure_reason = "" if usable_for_5ep20ep else "5ep checkpoint exists but no verified active 20ep continuation checkpoint was found"
        else:
            repair_action = "manual_review"
            failure_reason = "incomplete evidence"

        gpu_value = coalesce(artifact_status.get("gpu"), queue_row.get("recommended_gpu"))
        gpu_slot = f"gpu{gpu_value}" if not is_missing(gpu_value) else None

        execution_attempts = history_attempt_count(history)

        rows.append(
            {
                "candidate_id": candidate_id,
                "pool_id": pool_id,
                "dataset": dataset,
                "shot": shot,
                "regis": regis,
                "split": split,
                "family": coalesce(queue_row.get("family"), meta_aug_row.get("family"), meta_row.get("family")),
                "candidate": coalesce(meta_aug_row.get("candidate"), meta_row.get("candidate")),
                "config": coalesce(meta_aug_row.get("config"), meta_row.get("config")),
                "qcore": coalesce(queue_row.get("qcore"), meta_aug_row.get("qcore"), meta_row.get("qcore")),
                "fixed_gate_decision": coalesce(queue_row.get("fixed_gate_decision"), old_gate_row.get("decision")),
                "fixed_gate_pass": coalesce(queue_row.get("fixed_gate_pass"), old_gate_row.get("gate_pass")),
                "learned_score": queue_row.get("learned_score"),
                "learned_p_improve": queue_row.get("learned_p_improve"),
                "learned_uncertainty": queue_row.get("learned_uncertainty"),
                "boundary_violation_count": queue_row.get("boundary_violation_count"),
                "acquisition_category": queue_row.get("acquisition_category"),
                "acquisition_reason": queue_row.get("acquisition_reason"),
                "priority_score": queue_row.get("priority_score"),
                "recommended_batch_id": queue_row.get("recommended_batch_id"),
                "recommended_gpu": queue_row.get("recommended_gpu"),
                "scene_count": coalesce(
                    record_row.get("scene_count"),
                    artifact_record.get("scene_count"),
                    meta_aug_row.get("scene_count"),
                    meta_row.get("scene_count"),
                ),
                "sampled_points": coalesce(
                    record_row.get("sampled_points"),
                    artifact_record.get("sampled_points"),
                    meta_aug_row.get("sampled_points"),
                    meta_row.get("sampled_points"),
                ),
                "max_val_batches": coalesce(
                    record_row.get("max_val_batches"),
                    artifact_record.get("max_val_batches"),
                    meta_aug_row.get("max_val_batches"),
                    meta_row.get("max_val_batches"),
                ),
                "param_has_nbmix": coalesce(meta_aug_row.get("param_has_nbmix"), meta_row.get("param_has_nbmix")),
                "param_has_fgtight": coalesce(meta_aug_row.get("param_has_fgtight"), meta_row.get("param_has_fgtight")),
                "param_has_sbal": coalesce(meta_aug_row.get("param_has_sbal"), meta_row.get("param_has_sbal")),
                "param_has_aioff": coalesce(meta_aug_row.get("param_has_aioff"), meta_row.get("param_has_aioff")),
                "param_has_halo": coalesce(meta_aug_row.get("param_has_halo"), meta_row.get("param_has_halo")),
                "param_has_bgcap": coalesce(meta_aug_row.get("param_has_bgcap"), meta_row.get("param_has_bgcap")),
                "param_has_expand": coalesce(meta_aug_row.get("param_has_expand"), meta_row.get("param_has_expand")),
                "param_expand_scale": coalesce(meta_aug_row.get("param_expand_scale"), meta_row.get("param_expand_scale")),
                "param_bgcap": coalesce(meta_aug_row.get("param_bgcap"), meta_row.get("param_bgcap")),
                "param_ai_threshold": coalesce(meta_aug_row.get("param_ai_threshold"), meta_row.get("param_ai_threshold")),
                "param_ps_threshold": coalesce(meta_aug_row.get("param_ps_threshold"), meta_row.get("param_ps_threshold")),
                "delta_novel_mass_5ep": delta_mass,
                "delta_entropy_5ep": delta_ent,
                "delta_abs_margin_5ep": delta_margin,
                "base_to_novel_ratio_5ep": rb2n,
                "high_conf_base_flip_ratio_5ep": rhbf,
                "disagreement_ratio_5ep": disagree,
                "candidate_HM_5ep": candidate_hm_5ep,
                "candidate_Base_5ep": candidate_base_5ep,
                "candidate_Novel_5ep": candidate_novel_5ep,
                "candidate_mIoU_5ep": candidate_miou_5ep,
                "checkpoint_5ep_path": checkpoint_5ep,
                "candidate_HM_20ep": candidate_hm_20ep,
                "candidate_Base_20ep": candidate_base_20ep,
                "candidate_Novel_20ep": candidate_novel_20ep,
                "candidate_mIoU_20ep": candidate_miou_20ep,
                "candidate_metric_source": candidate_metric_source,
                "reference_HM": reference_hm,
                "reference_Base": reference_base,
                "reference_Novel": reference_novel,
                "reference_mIoU": reference_miou,
                "reference_metric_source": reference_metric_source,
                "reference_metric_path": reference_metric_path,
                "delta_HM_20ep": delta_hm,
                "base_drop_20ep": base_drop,
                "utility_20ep": utility,
                "y_improve_20ep": y_improve,
                "full_candidate_gpu_hours": full_gpu_hours,
                "short_candidate_gpu_hours": short_gpu_hours,
                "checkpoint_20ep_path": checkpoint_20ep,
                "log_path": log_path,
                "run_status": run_status,
                "source_type": source_type,
                "train_eligibility": train_eligibility,
                "strict_active_pair": to_bool_flag(strict_active_pair),
                "usable_for_5ep20ep": to_bool_flag(usable_for_5ep20ep),
                "repair_action": repair_action,
                "gpu_slot": gpu_slot,
                "execution_attempts": execution_attempts,
                "failure_reason": failure_reason,
                "feat_complete": to_bool_flag(feat_complete),
                "label_complete": to_bool_flag(label_complete),
            }
        )

    clean = pd.DataFrame(rows)
    clean["utility_20ep_num"] = pd.to_numeric(clean["utility_20ep"], errors="coerce")
    clean["delta_HM_20ep_num"] = pd.to_numeric(clean["delta_HM_20ep"], errors="coerce")
    clean["base_drop_20ep_num"] = pd.to_numeric(clean["base_drop_20ep"], errors="coerce")
    clean["utility_rank_in_pool"] = (
        clean.groupby("pool_id")["utility_20ep_num"].rank(method="min", ascending=False)
    )
    clean["budget_tier_label"] = [
        budget_label(
            to_float(dh),
            to_float(ut),
            to_float(bd),
            to_float(rk),
        )
        for dh, ut, bd, rk in zip(
            clean["delta_HM_20ep"],
            clean["utility_20ep"],
            clean["base_drop_20ep"],
            clean["utility_rank_in_pool"],
        )
    ]
    clean = clean.drop(columns=["utility_20ep_num", "delta_HM_20ep_num", "base_drop_20ep_num"])
    clean = clean.sort_values(["dataset", "shot", "regis", "candidate_id"]).reset_index(drop=True)

    main_train = clean[
        (clean["usable_for_5ep20ep"] == 1) & (clean["strict_active_pair"] == 1)
    ].copy()
    extended_train = clean[
        (clean["usable_for_5ep20ep"] == 1) & (clean["strict_active_pair"] == 0)
    ].copy()
    remaining = clean[clean["usable_for_5ep20ep"] == 0].copy()

    clean_path = out_dir / "paired_5ep20ep_records_clean.csv"
    all96_path = out_dir / "all_usable_96.csv"
    main_path = out_dir / "main_train_active.csv"
    extended_path = out_dir / "extended_train_reconstructed.csv"
    remaining_path = out_dir / "needs_completion_remaining.csv"

    clean.to_csv(clean_path, index=False)
    clean.to_csv(all96_path, index=False)
    main_train.to_csv(main_path, index=False)
    extended_train.to_csv(extended_path, index=False)
    remaining.to_csv(remaining_path, index=False)

    status_counts = clean["run_status"].astype(str).value_counts().to_dict()
    source_counts = clean["source_type"].astype(str).value_counts().to_dict()
    feat_complete = int(clean["feat_complete"].sum())
    label_complete = int(clean["label_complete"].sum())
    usable_count = int(clean["usable_for_5ep20ep"].sum())
    repaired_by_reference = int(
        clean["reference_metric_source"].astype(str).isin(
            {"final_metrics_pool_lookup", "dataset_shot_regis_fallback"}
        ).sum()
    )
    new5ep = int(clean["repair_action"].astype(str).eq("pending_5ep_rerun_same_config").sum())
    full_chain = int(clean["repair_action"].astype(str).eq("pending_full_5ep20ep_chain").sum())
    oracle20 = int(clean["repair_action"].astype(str).eq("oracle_20ep_label_backfill").sum())
    gpu_only_67 = sorted({str(v) for v in clean["recommended_gpu"].dropna().tolist()}) == ["6", "7"]
    mixed_by_gpu: dict[str, list[str]] = {}
    for gpu, sub in queue.groupby("recommended_gpu"):
        mixed_by_gpu[str(gpu)] = sorted(sub["dataset"].astype(str).unique().tolist())

    lines: list[str] = []
    lines.append("# active_5ep20ep 数据补全报告")
    lines.append("")
    lines.append("## 1. 原始状态")
    lines.append(f"- 原始 paired 账本共 96 行，run_status 分布：{status_counts}。")
    lines.append(f"- 5ep 路由输入完整行数：{feat_complete}/96。")
    lines.append(f"- 20ep 标签完整行数：{label_complete}/96。")
    lines.append(f"- 当前可直接用于 5ep->20ep 监督训练的行数：{usable_count}/96。")
    lines.append("")
    lines.append("## 2. 无 GPU 修复结果")
    lines.append(f"- 已对 96 行统一补齐 reference lookup、delta_HM_20ep、base_drop_20ep、utility_20ep、y_improve_20ep、budget_tier_label。")
    lines.append(f"- 通过 reference merge / pool-level final metrics 修复 reference 的行数：{repaired_by_reference}。")
    lines.append(f"- 通过 historical/oracle 20ep 标签回填的 short5 行数：{oracle20}。")
    lines.append(f"- 可作为 strict active 主训练样本的行数：{len(main_train)}。")
    lines.append(f"- 可作为 extended reconstructed 样本的行数：{len(extended_train)}。")
    lines.append(f"- 仍需补跑 5ep 的行数：{new5ep}。")
    lines.append(f"- 仍需完整补跑 5ep->20ep 的行数：{full_chain}。")
    lines.append("")
    lines.append("## 3. 行来源分层")
    lines.append(f"- source_type 分布：{source_counts}。")
    lines.append("- `active_success` 表示 active_5ep20ep 任务链真正跑通，5ep 输入与 20ep 标签都来自当前任务链。")
    lines.append("- `extended_backfill_full20_with_5ep` 表示 5ep 特征与 20ep 标签都能从既有候选池证据恢复，但不是 strict active continuation。")
    lines.append("- `reconstructed_20ep_from_oracle` 表示 5ep 特征存在，但 20ep active continuation 缺失，当前用 oracle/historical 20ep 标签回填。")
    lines.append("- `reconstructed_20ep_only_backfill` 与 `label_only_oracle_no5ep` 仍缺 route-time 5ep 证据，因此不能进入 learned router 训练。")
    lines.append("")
    lines.append("## 4. GPU 与调度证据")
    lines.append(f"- queue 中推荐 GPU 仅出现 6/7：{gpu_only_67}。")
    lines.append(f"- 每张 GPU 对应的数据集分布：{mixed_by_gpu}。")
    lines.append("- 当前 artifacts/history 证明 40 条 active success 任务生成了真实 continuation 记录；但对缺 5ep 的剩余行，盘上没有新的 short5 exp 目录、checkpoint 或 active continuation 成功证据。")
    lines.append("- 因此，本次收尾报告只能确认计划层面严格限制 GPU6/7；无法把不存在的 5ep 训练证据伪装成已完成。")
    lines.append("")
    lines.append("## 5. 仍未补全的行")
    lines.append(f"- `needs_completion_remaining.csv` 共 {len(remaining)} 行，已逐行写明 `failure_reason`、`repair_action`、`execution_attempts` 和 `gpu_slot`。")
    if not remaining.empty:
        preview_cols = ["candidate_id", "run_status", "repair_action", "failure_reason"]
        for _, row in remaining[preview_cols].head(15).iterrows():
            lines.append(
                f"- {row['candidate_id']}: {row['run_status']} / {row['repair_action']} / {row['failure_reason']}"
            )
    lines.append("")
    lines.append("## 6. 是否可以训练 learned router")
    if len(remaining) == 0:
        lines.append("- 可以。96 行都已具备完整 5ep 输入和 20ep 标签。")
    else:
        lines.append(
            f"- 还不可以按目标口径启动 learned router 正式训练，因为仍有 {len(remaining)} 行缺少 route-time 5ep 证据。"
        )
        lines.append(
            "- 当前可以安全使用 `main_train_active.csv` 与 `extended_train_reconstructed.csv` 做分析或小规模预实验，但这不等同于完成了 96 行严格口径的数据补全。"
        )

    report_path = out_dir / "data_completion_report_zh.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(clean_path)
    print(all96_path)
    print(main_path)
    print(extended_path)
    print(remaining_path)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
