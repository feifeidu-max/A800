#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        try:
            return pd.read_csv(path)
        except pd.errors.ParserError:
            return pd.read_csv(path, on_bad_lines="skip", engine="python")
    raise FileNotFoundError(path)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--diag-json", type=Path, required=True)
    parser.add_argument("--candidate-ckpt", required=True)
    parser.add_argument("--reference-ckpt", required=True)
    parser.add_argument("--run-status", default="reconstructed_5ep_backfill20")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    diag_json = args.diag_json if args.diag_json.is_absolute() else root / args.diag_json

    payload = load_json(diag_json)
    records_path = out_dir / "paired_5ep20ep_records.csv"
    meta_aug_path = out_dir / "meta_candidates_augmented.csv"

    records = read_csv(records_path)
    mask = records["candidate_id"].astype(str) == str(args.candidate_id)
    if not mask.any():
        raise RuntimeError(f"candidate_id not found in records: {args.candidate_id}")

    mapping = {
        "delta_novel_mass_5ep": payload.get("delta_novel_mass"),
        "delta_entropy_5ep": payload.get("delta_entropy"),
        "delta_abs_margin_5ep": payload.get("delta_abs_margin"),
        "base_to_novel_ratio_5ep": payload.get("base_to_novel_ratio"),
        "high_conf_base_flip_ratio_5ep": payload.get("high_conf_base_flip_ratio"),
        "disagreement_ratio_5ep": payload.get("disagreement_ratio"),
        "candidate_HM_5ep": payload.get("candidate_HM_5ep"),
        "candidate_Base_5ep": payload.get("candidate_Base_5ep"),
        "candidate_Novel_5ep": payload.get("candidate_Novel_5ep"),
        "candidate_mIoU_5ep": payload.get("candidate_mIoU_5ep"),
        "checkpoint_5ep_path": args.candidate_ckpt,
        "run_status": args.run_status,
        "scene_count": payload.get("scene_count"),
        "sampled_points": payload.get("sampled_points"),
        "max_val_batches": payload.get("max_val_batches"),
    }
    for col, value in mapping.items():
        if col not in records.columns:
            records[col] = ""
        records.loc[mask, col] = value

    records.to_csv(records_path, index=False)

    if meta_aug_path.is_file():
        meta_aug = pd.read_csv(meta_aug_path)
        mmask = meta_aug["candidate_id"].astype(str) == str(args.candidate_id)
        if mmask.any():
            aug_mapping = {
                "delta_novel_mass": payload.get("delta_novel_mass"),
                "delta_entropy": payload.get("delta_entropy"),
                "delta_abs_margin": payload.get("delta_abs_margin"),
                "base_to_novel_ratio": payload.get("base_to_novel_ratio"),
                "high_conf_base_flip_ratio": payload.get("high_conf_base_flip_ratio"),
                "disagreement_ratio": payload.get("disagreement_ratio"),
                "candidate_checkpoint": args.candidate_ckpt,
                "reference_checkpoint": args.reference_ckpt,
                "diag_available": True,
                "diag_stage": "short",
                "cand_abs_margin": payload.get("cand_abs_margin"),
                "cand_base_win_ratio": payload.get("cand_base_win_ratio"),
                "cand_entropy": payload.get("cand_entropy"),
                "cand_novel_mass": payload.get("cand_novel_mass"),
                "ref_abs_margin": payload.get("ref_abs_margin"),
                "ref_base_win_ratio": payload.get("ref_base_win_ratio"),
                "ref_entropy": payload.get("ref_entropy"),
                "ref_novel_mass": payload.get("ref_novel_mass"),
                "scene_count": payload.get("scene_count"),
                "sampled_points": payload.get("sampled_points"),
                "max_val_batches": payload.get("max_val_batches"),
            }
            for col, value in aug_mapping.items():
                if col not in meta_aug.columns:
                    meta_aug[col] = ""
                meta_aug.loc[mmask, col] = value
            meta_aug.to_csv(meta_aug_path, index=False)

    print(
        json.dumps(
            {
                "candidate_id": args.candidate_id,
                "diag_json": str(diag_json),
                "candidate_ckpt": args.candidate_ckpt,
                "reference_ckpt": args.reference_ckpt,
                "run_status": args.run_status,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
