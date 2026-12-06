#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path("/duqifei/duqifei/fewshot")
OUT_DIR = ROOT / "outputs/meta_router/strict_5shot_91"
BASE_QC = ROOT / "outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv"
META_FILES = [
    ROOT / "outputs/meta_router/active_5ep20ep/meta_candidates_augmented.csv",
    ROOT / "outputs/meta_router/meta_candidates.csv",
    ROOT / "outputs/meta_router/active_5ep20ep/all_usable_96.csv",
]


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
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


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


def ref_ckpt(dataset: str, split: str) -> str:
    split = norm_regis(split)
    return str(
        ROOT
        / "gfs-vl-rcpl-incremental-exp"
        / "exp"
        / dataset
        / f"active_5ep20ep_ref_{dataset}_{split}_k5_short5_attempt01_bs12_chunk32768"
        / "model"
        / f"{split}_model_last.pth"
    )


def ref_log(dataset: str, split: str) -> str:
    split = norm_regis(split)
    return str(
        ROOT
        / "gfs-vl-rcpl-incremental-exp"
        / "exp"
        / dataset
        / f"active_5ep20ep_ref_{dataset}_{split}_k5_short5_attempt01_bs12_chunk32768"
        / "train.log"
    )


def collect_meta() -> pd.DataFrame:
    frames = [read_csv(path) for path in META_FILES]
    frames = [df for df in frames if not df.empty]
    if not frames:
        raise SystemExit("no metadata files found")
    meta = pd.concat(frames, ignore_index=True, sort=False)
    meta = meta[meta["candidate_id"].notna()].copy()
    if "shot" not in meta.columns:
        raise SystemExit("metadata has no shot column")
    meta["shot_norm"] = pd.to_numeric(meta["shot"], errors="coerce")
    meta = meta[meta["shot_norm"].eq(5)].copy()
    if "available" in meta.columns:
        meta = meta[meta["available"].fillna(True).astype(bool)].copy()
    meta["split"] = meta["split"].fillna(meta.get("regis", "1")).map(norm_regis)
    meta["regis"] = meta["split"].str.replace("regis", "", regex=False)
    meta["pool_id"] = meta["pool_id"].fillna(
        "k5_" + meta["dataset"].astype(str) + "_" + meta["split"].astype(str)
    )
    meta = meta.drop_duplicates(["candidate_id"], keep="last").copy()

    support = read_csv(ROOT / "outputs/meta_router/active_5ep20ep/all_usable_96.csv")
    if not support.empty:
        ref_cols = ["pool_id", "reference_HM", "reference_Base", "reference_Novel", "reference_mIoU"]
        if set(ref_cols).issubset(support.columns):
            ref = support[ref_cols].dropna(subset=["reference_HM", "reference_Base"]).drop_duplicates("pool_id")
            meta = meta.merge(ref, on="pool_id", how="left", suffixes=("", "_fill"))
            for col in ref_cols[1:]:
                fill = f"{col}_fill"
                if fill in meta.columns:
                    meta[col] = meta[col].where(meta[col].notna(), meta[fill])
                    meta = meta.drop(columns=[fill])

    for idx, row in meta.iterrows():
        dataset = str(row["dataset"])
        split = norm_regis(row["split"])
        meta.at[idx, "reference_checkpoint"] = ref_ckpt(dataset, split)
        meta.at[idx, "reference_log"] = ref_log(dataset, split)
    return meta


def source_priority(row: pd.Series, qc: pd.DataFrame) -> tuple[float, str]:
    score = 0.0
    reasons: list[str] = []
    dataset = strval(row, "dataset")
    family = strval(row, "family")
    existing_5 = qc[qc["shot"].eq(5)]
    ds_counts = existing_5["dataset"].astype(str).value_counts().to_dict()
    fam_counts = existing_5["family"].astype(str).value_counts().to_dict()
    if dataset == "scannet200":
        score += 0.40
        reasons.append("prioritize underrepresented ScanNet200 5-shot")
    score += max(0, 18 - int(ds_counts.get(dataset, 0))) * 0.015
    score += max(0, 12 - int(fam_counts.get(family, 0))) * 0.015
    decision = strval(row, "fixed_gate_decision").upper()
    if decision in {"REJECT", "RESERVE"}:
        score += 0.20
        reasons.append("fixed gate reject/reserve")
    score += min(max(num(row, "learned_score"), 0.0), 1.0) * 0.12
    score += min(max(num(row, "learned_p_improve"), 0.0), 1.0) * 0.12
    score += min(max(num(row, "learned_uncertainty"), 0.0), 1.0) * 0.08
    if not reasons:
        reasons.append("5-shot coverage balancing")
    return score, "; ".join(reasons)


def make_row(src: pd.Series, *, rank: int, replicate: int, role: str, score: float, reason: str) -> dict:
    source_id = strval(src, "candidate_id")
    cid = source_id if replicate == 0 else f"{source_id}__k5rep{replicate:02d}"
    seed0 = int(num(src, "seed", 59130000))
    seed = seed0 if replicate == 0 else seed0 + replicate * 1000003
    dataset = strval(src, "dataset")
    split = norm_regis(strval(src, "split", strval(src, "regis", "1")))
    gpu = 6 + (rank % 2)
    out = {
        "queue_role": role,
        "queue_rank": rank,
        "candidate_id": cid,
        "source_candidate_id": source_id,
        "replicate_index": replicate,
        "pool_id": strval(src, "pool_id", f"k5_{dataset}_{split}"),
        "dataset": dataset,
        "shot": 5,
        "regis": split.replace("regis", ""),
        "split": split,
        "family": strval(src, "family"),
        "candidate": strval(src, "candidate"),
        "config": strval(src, "config"),
        "qcore": int(num(src, "qcore", 0)),
        "seed": seed,
        "available": True,
        "reference_checkpoint": ref_ckpt(dataset, split),
        "reference_log": ref_log(dataset, split),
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
        "strict_active_pair": False,
        "train_eligibility": "pending_main_train",
        "notes": "new same-run 5ep-to-20ep strict continuation for 5-shot balancing",
    }
    for col in ROUTE_TIME_SCORE_COLS:
        if col in src.index and col not in out:
            out[col] = src.get(col, "")
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qc = read_csv(BASE_QC)
    if qc.empty:
        raise SystemExit(f"missing base QC table: {BASE_QC}")
    qc["shot"] = pd.to_numeric(qc["shot"], errors="coerce").astype("Int64")
    current_5 = int(qc["shot"].eq(5).sum())
    current_1 = int(qc["shot"].eq(1).sum())
    target_5 = current_1
    need = max(0, target_5 - current_5)

    meta = collect_meta()
    done_ids = set(qc["candidate_id"].astype(str))
    existing_sources = set(s.split("__", 1)[0] for s in done_ids)
    meta = meta[~meta["candidate_id"].astype(str).isin(existing_sources)].copy()
    meta = meta.dropna(subset=["config", "reference_HM", "reference_Base"]).copy()
    missing_ref = []
    for _, row in meta.iterrows():
        p = Path(str(row["reference_checkpoint"]))
        if not p.is_file():
            missing_ref.append(str(p))
    if missing_ref:
        raise SystemExit("missing reference checkpoints:\n" + "\n".join(sorted(set(missing_ref))[:20]))

    scored = []
    for _, row in meta.iterrows():
        score, reason = source_priority(row, qc)
        scored.append((score, reason))
    meta["_queue_score"] = [x[0] for x in scored]
    meta["_queue_reason"] = [x[1] for x in scored]
    meta = meta.sort_values(["_queue_score", "dataset", "split", "family"], ascending=[False, True, True, True])

    rows: list[dict] = []
    rank = 1
    source_rows = [r for _, r in meta.iterrows()]
    replicate = 0
    while len(rows) < need and replicate <= 20:
        for src in source_rows:
            if len(rows) >= need:
                break
            sid = strval(src, "candidate_id")
            if replicate == 0 and sid in existing_sources:
                continue
            score = float(src["_queue_score"]) - replicate * 0.01
            reason = strval(src, "_queue_reason") + ("" if replicate == 0 else f"; replicate seed {replicate}")
            rows.append(make_row(src, rank=rank, replicate=replicate, role="new_5shot", score=score, reason=reason))
            rank += 1
        replicate += 1

    reserve_rows: list[dict] = []
    for reserve_rep in range(replicate, replicate + 6):
        for src in source_rows:
            sid = strval(src, "candidate_id")
            score = float(src["_queue_score"]) - reserve_rep * 0.01
            reason = strval(src, "_queue_reason") + f"; reserve replicate seed {reserve_rep}"
            reserve_rows.append(
                make_row(src, rank=rank, replicate=reserve_rep, role="reserve_5shot", score=score, reason=reason)
            )
            rank += 1
            if len(reserve_rows) >= 60:
                break
        if len(reserve_rows) >= 60:
            break

    queue = pd.DataFrame(rows)
    reserve = pd.DataFrame(reserve_rows)
    queue.to_csv(OUT_DIR / "strict_5shot_91_queue.csv", index=False)
    reserve.to_csv(OUT_DIR / "strict_5shot_91_reserve_queue.csv", index=False)
    qc.to_csv(OUT_DIR / "main_train_active_v2_seed113.csv", index=False)
    qc.to_csv(OUT_DIR / "main_train_active_v2.csv", index=False)
    manifest = {
        "base_qc_rows": int(len(qc)),
        "current_1shot": current_1,
        "current_5shot": current_5,
        "target_5shot": target_5,
        "needed_new_5shot": need,
        "queue_rows": int(len(queue)),
        "reserve_rows": int(len(reserve)),
        "source_candidates": int(len(source_rows)),
        "output_dir": str(OUT_DIR),
    }
    (OUT_DIR / "strict_5shot_91_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if len(queue) < need:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
