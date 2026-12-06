#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd


FINAL_RE = re.compile(
    r"(?:Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
    r"|Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/)"
)


def parse_final_metric(path: Path) -> tuple[float, float, float, float] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    matches = FINAL_RE.findall(text)
    if not matches:
        return None
    last = matches[-1]
    if last[0]:
        return tuple(float(x) for x in last[:4])
    return tuple(float(x) for x in last[4:8])


def active_exp_name(candidate_id: str) -> str:
    return f"active_5ep20ep_20260612_{candidate_id}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--lambda-gpu", type=float, default=0.001)
    parser.add_argument("--mu-base", type=float, default=0.25)
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    records_path = out_dir / "paired_5ep20ep_records.csv"
    augmented_path = out_dir / "meta_candidates_augmented.csv"
    records = pd.read_csv(records_path)
    meta = pd.read_csv(root / "outputs/meta_router/meta_candidates.csv")
    meta_by_id = meta.set_index("candidate_id")

    for col in [
        "candidate_HM_20ep",
        "candidate_Base_20ep",
        "candidate_Novel_20ep",
        "candidate_mIoU_20ep",
        "delta_HM_20ep",
        "base_drop_20ep",
        "utility_20ep",
        "checkpoint_20ep_path",
        "log_path",
    ]:
        if col not in records.columns:
            records[col] = ""

    updates = []
    for idx, row in records.iterrows():
        if str(row.get("run_status", "")) == "success":
            continue
        cid = str(row["candidate_id"])
        if cid not in meta_by_id.index:
            continue
        m = meta_by_id.loc[cid]
        dataset = str(m["dataset"])
        exp_name = active_exp_name(cid)
        state_path = root / "gfs-vl-rcpl-incremental-exp" / "exp" / dataset / exp_name / "supervisor_state.json"
        if not state_path.is_file():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") != "success":
            records.loc[idx, "run_status"] = state.get("status", "running")
            continue
        ckpt = state.get("final_checkpoint") or ""
        attempt_dir = Path(ckpt).parent.parent if ckpt else (
            root / "gfs-vl-rcpl-incremental-exp" / "exp" / dataset / f"{exp_name}_attempt01_bs12_chunk32768"
        )
        train_log = attempt_dir / "train.log"
        metric = parse_final_metric(train_log)
        if metric is None:
            records.loc[idx, "run_status"] = "success_missing_metric"
            continue
        miou, base, novel, hm = metric
        ref_hm = float(m["reference_HM"]) if pd.notna(m.get("reference_HM")) else math.nan
        ref_base = float(m["reference_Base"]) if pd.notna(m.get("reference_Base")) else math.nan
        full_gpu = float(m["full_candidate_gpu_hours"]) if pd.notna(m.get("full_candidate_gpu_hours")) else 0.0
        delta_hm = hm - ref_hm if math.isfinite(ref_hm) else math.nan
        base_drop = max(0.0, ref_base - base) if math.isfinite(ref_base) else math.nan
        utility = delta_hm - args.lambda_gpu * full_gpu - args.mu_base * base_drop if math.isfinite(delta_hm) else math.nan

        records.loc[idx, "candidate_mIoU_20ep"] = miou
        records.loc[idx, "candidate_Base_20ep"] = base
        records.loc[idx, "candidate_Novel_20ep"] = novel
        records.loc[idx, "candidate_HM_20ep"] = hm
        records.loc[idx, "delta_HM_20ep"] = delta_hm
        records.loc[idx, "base_drop_20ep"] = base_drop
        records.loc[idx, "utility_20ep"] = utility
        records.loc[idx, "checkpoint_20ep_path"] = ckpt
        records.loc[idx, "log_path"] = str(train_log)
        records.loc[idx, "run_status"] = "success"
        updates.append(cid)

    records.to_csv(records_path, index=False)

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

        keep = [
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
        labeled = records[keep].copy()
        labeled = labeled.drop_duplicates(subset=["candidate_id"], keep="last")
        for col in keep[1:]:
            mapping = labeled.set_index("candidate_id")[col]
            augmented[col] = augmented["candidate_id"].map(mapping).combine_first(augmented[col])
        augmented.to_csv(augmented_path, index=False)

    print(f"updated={len(updates)} ids={updates}")
    print(records[["candidate_id", "run_status", "candidate_HM_20ep", "delta_HM_20ep", "utility_20ep"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
