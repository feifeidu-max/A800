#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


F1 = [
    "delta_novel_mass_5ep",
    "delta_entropy_5ep",
    "delta_abs_margin_5ep",
    "base_to_novel_ratio_5ep",
    "high_conf_base_flip_ratio_5ep",
    "disagreement_ratio_5ep",
]

META = [
    "shot",
    "family",
    "candidate",
    "config",
    "param_has_nbmix",
    "param_has_fgtight",
    "param_has_sbal",
    "param_has_aioff",
    "param_has_halo",
    "param_has_bgcap",
    "param_has_expand",
    "param_expand_scale",
    "param_bgcap",
    "param_ai_threshold",
    "param_ps_threshold",
]

SUPPORT_QUERY = [
    "scene_count",
    "sampled_points",
    "max_val_batches",
]

SHORT_COST_FLAGS = [
    "short_candidate_gpu_hours",
    "checkpoint_5ep_exists",
    "log_exists",
]

TARGETS = [
    "delta_HM_20ep",
    "utility_20ep",
    "y_improve_20ep",
    "budget_tier_label",
]

FORBIDDEN = {
    "candidate_id",
    "pool_id",
    "dataset",
    "split",
    "regis",
    "recommended_gpu",
    "recommended_batch_id",
    "fixed_gate_decision",
    "fixed_gate_pass",
    "learned_score",
    "learned_p_improve",
    "learned_uncertainty",
    "candidate_HM_5ep",
    "candidate_Base_5ep",
    "candidate_Novel_5ep",
    "candidate_mIoU_5ep",
    "candidate_HM_20ep",
    "candidate_Base_20ep",
    "candidate_Novel_20ep",
    "candidate_mIoU_20ep",
    "reference_HM",
    "reference_Base",
    "reference_Novel",
    "reference_mIoU",
    "delta_HM_20ep",
    "base_drop_20ep",
    "utility_20ep",
    "y_improve_20ep",
    "budget_tier_label",
    "utility_rank_in_pool",
    "checkpoint_5ep_path",
    "checkpoint_20ep_path",
    "log_path",
    "failure_reason",
}


def existing(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns and df[c].notna().any()]


def build_whitelists(df: pd.DataFrame) -> dict[str, list[str]]:
    f1 = existing(df, F1)
    f2 = existing(df, f1 + META)
    f3 = existing(df, f2 + SUPPORT_QUERY)
    f4 = existing(df, f3 + SHORT_COST_FLAGS)
    return {"F1": f1, "F2": f2, "F3": f3, "F4": f4}


def clean_status(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["source_type_audit_original"] = out.get("source_type", "").astype(str)
    out["run_status_audit_original"] = out.get("run_status", "").astype(str)
    complete = (
        out["feat_complete"].fillna(0).astype(int).eq(1)
        & out["label_complete"].fillna(0).astype(int).eq(1)
        & out["usable_for_5ep20ep"].fillna(0).astype(int).eq(1)
    )
    dirty_source = out["source_type"].astype(str).eq("unknown")
    dirty_run = out["run_status"].astype(str).eq("running")
    out.loc[complete & dirty_source, "source_type"] = "manual_repaired_usable"
    out.loc[complete & dirty_run, "run_status"] = "repaired_complete"
    out.loc[complete & (dirty_source | dirty_run), "repair_action"] = "manual_status_cleanup_complete"
    out.loc[complete & (dirty_source | dirty_run), "failure_reason"] = ""
    return out


def feature_audit(df: pd.DataFrame, whitelists: dict[str, list[str]]) -> pd.DataFrame:
    allowed = {c for cols in whitelists.values() for c in cols}
    rows = []
    for col in df.columns:
        if col in allowed:
            status = "allowed_route_time_feature"
            reason = "explicit whitelist"
        elif col in TARGETS:
            status = "offline_label_only"
            reason = "20ep supervision target, never route-time input"
        elif col == "qcore":
            status = "deployment_hard_mask_only"
            reason = "qcore is used only to force fallback when qcore=0"
        elif col in FORBIDDEN or col.endswith("_20ep"):
            status = "forbidden_feature"
            reason = "identifier, split key, fixed/old-router output, checkpoint path, or final metric"
        else:
            status = "unused"
            reason = "not part of active96 whitelist"
        rows.append(
            {
                "column": col,
                "status": status,
                "reason": reason,
                "non_null": int(df[col].notna().sum()),
                "dtype": str(df[col].dtype),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/meta_router/active_5ep20ep/all_usable_96.csv")
    parser.add_argument("--out-dir", default="outputs/meta_router/active96_training")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    df["checkpoint_5ep_exists"] = df.get("checkpoint_5ep_path", "").astype(str).str.len().gt(0).astype(int)
    df["log_exists"] = df.get("log_path", "").astype(str).str.len().gt(0).astype(int)
    df = clean_status(df)
    whitelists = build_whitelists(df)
    audit = feature_audit(df, whitelists)

    df.to_csv(out_dir / "clean_active96_training_table.csv", index=False)
    audit.to_csv(out_dir / "feature_audit.csv", index=False)
    (out_dir / "feature_whitelists.json").write_text(json.dumps(whitelists, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(df), "whitelists": {k: len(v) for k, v in whitelists.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
