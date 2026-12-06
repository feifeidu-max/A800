#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

ROUTE_TIME_SCORE_COLS = [
    "learned_score",
    "learned_p_improve",
    "learned_uncertainty",
    "priority_score",
    "boundary_violation_count",
    "delta_novel_mass",
    "delta_entropy",
    "delta_abs_margin",
    "base_to_novel_ratio",
    "high_conf_base_flip_ratio",
    "disagreement_ratio",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def norm_regis(value: object) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text if text.startswith("regis") else f"regis{text}"


def num(row: pd.Series, col: str, default: float = 0.0) -> float:
    try:
        value = row.get(col, default)
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def strval(row: pd.Series, col: str, default: str = "") -> str:
    value = row.get(col, default)
    if pd.isna(value):
        return default
    return str(value)


def merge_reference_metrics(meta: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    if support.empty:
        return meta
    ref_cols = ["pool_id", "reference_HM", "reference_Base", "reference_Novel", "reference_mIoU"]
    if not set(ref_cols).issubset(support.columns):
        return meta
    pool_ref = support[ref_cols].dropna(subset=["reference_HM", "reference_Base"]).drop_duplicates("pool_id")
    out = meta.merge(pool_ref, on="pool_id", how="left", suffixes=("", "_poolfill"))
    for col in ref_cols[1:]:
        fill = f"{col}_poolfill"
        if fill in out.columns:
            out[col] = out[col].where(out[col].notna(), out[fill])
            out = out.drop(columns=[fill])
    return out


def source_priority(row: pd.Series, missed_pools: set[str], missed_ids: set[str]) -> tuple[float, str]:
    reasons: list[str] = []
    score = 0.0
    decision = strval(row, "fixed_gate_decision").upper()
    if decision in {"REJECT", "RESERVE"}:
        score += 0.30
        reasons.append("fixed gate reject/reserve")
    if strval(row, "candidate_id") in missed_ids:
        score += 0.35
        reasons.append("unique missed-positive candidate")
    if strval(row, "pool_id") in missed_pools:
        score += 0.18
        reasons.append("same pool as missed-positive")
    score += min(max(num(row, "learned_score"), 0.0), 1.0) * 0.20
    score += min(max(num(row, "learned_p_improve"), 0.0), 1.0) * 0.20
    score += min(max(num(row, "learned_uncertainty"), 0.0), 1.0) * 0.12
    vio = num(row, "boundary_violation_count", num(row, "violation_count", 0.0))
    if 0 < vio <= 2:
        score += 0.10
        reasons.append("near fixed boundary")
    fam = strval(row, "family")
    if fam in {"background_cap_only", "expansion_cap", "reference_form", "classwise_calibration"}:
        score += 0.05
        reasons.append(f"family coverage:{fam}")
    if not reasons:
        reasons.append("coverage balancing")
    return score, "; ".join(reasons)


def pick_gpu(dataset: str, index: int) -> int:
    # Alternate cards while keeping both datasets represented on each GPU when possible.
    return 6 + (index % 2)


def make_queue_row(src: pd.Series, *, rank: int, replicate: int, role: str, score: float, reason: str) -> dict:
    source_id = strval(src, "candidate_id")
    cid = source_id if replicate == 0 else f"{source_id}__strictrep{replicate:02d}"
    seed0 = int(num(src, "seed", 59130000))
    seed = seed0 if replicate == 0 else seed0 + replicate * 1000003
    dataset = strval(src, "dataset")
    split = norm_regis(strval(src, "split", strval(src, "regis", "1")))
    gpu = pick_gpu(dataset, rank)
    out = {
        "queue_role": role,
        "queue_rank": rank,
        "candidate_id": cid,
        "source_candidate_id": source_id,
        "replicate_index": replicate,
        "pool_id": strval(src, "pool_id"),
        "dataset": dataset,
        "shot": int(num(src, "shot", 0)),
        "regis": split.replace("regis", ""),
        "split": split,
        "family": strval(src, "family"),
        "candidate": strval(src, "candidate"),
        "config": strval(src, "config"),
        "qcore": int(num(src, "qcore", 0)),
        "seed": seed,
        "available": bool(src.get("available", True)),
        "reference_checkpoint": strval(src, "reference_checkpoint"),
        "reference_log": strval(src, "reference_log", ""),
        "reference_HM": src.get("reference_HM", ""),
        "reference_Base": src.get("reference_Base", ""),
        "reference_Novel": src.get("reference_Novel", ""),
        "reference_mIoU": src.get("reference_mIoU", ""),
        "full_candidate_gpu_hours": src.get("full_candidate_gpu_hours", ""),
        "scene_count": src.get("scene_count", ""),
        "sampled_points": src.get("sampled_points", ""),
        "max_val_batches": int(num(src, "max_val_batches", 12)),
        "fixed_gate_decision": strval(src, "fixed_gate_decision"),
        "fixed_gate_pass": src.get("fixed_gate_pass", ""),
        "learned_score": src.get("learned_score", ""),
        "learned_p_improve": src.get("learned_p_improve", ""),
        "learned_uncertainty": src.get("learned_uncertainty", ""),
        "boundary_violation_count": src.get("boundary_violation_count", src.get("violation_count", "")),
        "queue_priority_score": score,
        "queue_reason": reason,
        "recommended_gpu": gpu,
        "strict_active_pair": replicate == 0 and role == "existing_strict",
        "train_eligibility": "existing_main_train" if role == "existing_strict" else "pending_main_train",
        "notes": "existing strict active pair" if role == "existing_strict" else "new same-run 5ep-to-20ep strict continuation",
    }
    for col in ROUTE_TIME_SCORE_COLS:
        if col in src.index and col not in out:
            out[col] = src.get(col, "")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--target-total", type=int, default=200)
    ap.add_argument("--reserve-total", type=int, default=80)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/strict_active_200"))
    args = ap.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    strict = read_csv(root / "outputs/meta_router/active_5ep20ep/main_train_active.csv")
    all96 = read_csv(root / "outputs/meta_router/active_5ep20ep/all_usable_96.csv")
    meta = read_csv(root / "outputs/meta_router/active_5ep20ep/meta_candidates_augmented.csv")
    base_meta = read_csv(root / "outputs/meta_router/meta_candidates.csv")
    missed = read_csv(root / "outputs/meta_router/active96_audit/unique_missed_positive_candidates.csv")

    if meta.empty:
        meta = base_meta.copy()
    else:
        base_extra = base_meta[~base_meta["candidate_id"].astype(str).isin(set(meta["candidate_id"].astype(str)))]
        meta = pd.concat([meta, base_extra], ignore_index=True, sort=False)
    meta = merge_reference_metrics(meta, pd.concat([strict, all96, base_meta], ignore_index=True, sort=False))
    meta = meta[meta["candidate_id"].notna()].drop_duplicates("candidate_id", keep="first").copy()
    meta = meta[meta.get("available", True).fillna(True).astype(bool)].copy()

    missed_ids = set(missed.get("candidate_id", pd.Series(dtype=str)).astype(str))
    missed_pools = set(missed.get("pool_id", pd.Series(dtype=str)).astype(str))
    existing_ids = set(strict.get("candidate_id", pd.Series(dtype=str)).astype(str))

    scored = []
    for _, row in meta.iterrows():
        score, reason = source_priority(row, missed_pools, missed_ids)
        scored.append((score, reason))
    meta["_queue_score"] = [x[0] for x in scored]
    meta["_queue_reason"] = [x[1] for x in scored]
    meta = meta.sort_values(["_queue_score", "dataset", "shot", "split", "family"], ascending=[False, True, True, True, True])

    rows: list[dict] = []
    rank = 1
    valid_strict = strict.copy()
    if not valid_strict.empty:
        required = ["candidate_id", "delta_novel_mass_5ep", "candidate_HM_20ep", "reference_HM"]
        valid_strict = valid_strict.dropna(subset=[c for c in required if c in valid_strict.columns])
    for _, old in valid_strict.iterrows():
        rows.append(make_queue_row(old, rank=rank, replicate=0, role="existing_strict", score=1.0, reason="retained valid old strict active pair"))
        rank += 1

    source_rows = [r for _, r in meta.iterrows()]
    rep = 0
    while len(rows) < args.target_total and rep <= 20:
        for src in source_rows:
            sid = strval(src, "candidate_id")
            if rep == 0 and sid in existing_ids:
                continue
            if pd.isna(src.get("reference_HM", math.nan)) or pd.isna(src.get("reference_Base", math.nan)):
                continue
            role = "new_primary"
            score = float(src["_queue_score"]) - rep * 0.015
            reason = str(src["_queue_reason"])
            rows.append(make_queue_row(src, rank=rank, replicate=rep, role=role, score=score, reason=reason))
            rank += 1
            if len(rows) >= args.target_total:
                break
        rep += 1

    reserve_rows: list[dict] = []
    reserve_rank = 1
    while len(reserve_rows) < args.reserve_total and rep <= 60:
        for src in source_rows:
            if pd.isna(src.get("reference_HM", math.nan)) or pd.isna(src.get("reference_Base", math.nan)):
                continue
            score = float(src["_queue_score"]) - rep * 0.015
            reserve_rows.append(make_queue_row(src, rank=reserve_rank, replicate=rep, role="reserve", score=score, reason=str(src["_queue_reason"])))
            reserve_rank += 1
            if len(reserve_rows) >= args.reserve_total:
                break
        rep += 1

    queue = pd.DataFrame(rows)
    reserve = pd.DataFrame(reserve_rows)
    queue.to_csv(out_dir / "strict_active_200_queue.csv", index=False)
    reserve.to_csv(out_dir / "strict_active_200_reserve_queue.csv", index=False)
    manifest = {
        "target_total": args.target_total,
        "queue_rows": int(len(queue)),
        "reserve_rows": int(len(reserve)),
        "old_valid_strict_rows": int(len(valid_strict)),
        "base_candidate_templates": int(len(meta)),
        "replicate_expansion_used": bool((queue["replicate_index"] > 0).any()) if not queue.empty else False,
        "scoring_inputs": "route-time diagnostics, candidate metadata, learned-router score/uncertainty, fixed gate decision, and coverage only; final metrics are not used for queue priority",
    }
    (out_dir / "strict_active_200_queue_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
