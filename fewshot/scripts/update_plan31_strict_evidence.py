#!/usr/bin/env python3
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "paired_5ep20ep_records_clean_remote_20260705.csv"
OUT_DIR = ROOT / "outputs" / "plan31_strict_continuation_20260705"


def main() -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = INPUT.with_name(f"{INPUT.stem}.bak_{stamp}{INPUT.suffix}")
    shutil.copy2(INPUT, backup)

    frame = pd.read_csv(INPUT)
    mask = frame["candidate_id"].astype(str).eq("k5_scannetpp_regis5_c04")
    if int(mask.sum()) != 1:
        raise RuntimeError(f"expected one k5_scannetpp_regis5_c04 row, found {int(mask.sum())}")

    exp_dir = (
        "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/"
        "plan31_strict_20260705_k5_scannetpp_regis5_c04_full20_rerun1_attempt01_bs12_chunk32768"
    )
    updates = {
        "candidate_HM_20ep": 0.3530,
        "candidate_Base_20ep": 0.6346,
        "candidate_Novel_20ep": 0.2445,
        "candidate_mIoU_20ep": 0.4005,
        "candidate_metric_source": "plan31_strict_newly_completed_final_eval",
        "checkpoint_20ep_path": f"{exp_dir}/model/regis5_model_last.pth",
        "log_path": f"{exp_dir}/train.log",
        "run_status": "success",
        "source_type": "plan31_strict_newly_completed",
        "repair_action": "completed_plan31_strict_full20_rerun1",
        # Single-GPU elapsed from Start Training 2026-07-06 06:18:42.865
        # to final Eval 2026-07-06 10:48:48.901 in train.log.
        "full_candidate_gpu_hours": 4.501677777777778,
    }
    before = frame.loc[mask, list(updates)].iloc[0].to_dict()
    for key, value in updates.items():
        frame.loc[mask, key] = value
    after = frame.loc[mask, list(updates)].iloc[0].to_dict()

    frame.to_csv(INPUT, index=False, encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "candidate_id": "k5_scannetpp_regis5_c04",
                "field": key,
                "before": before.get(key, ""),
                "after": after.get(key, ""),
                "backup": str(backup),
            }
            for key in updates
        ]
    ).to_csv(OUT_DIR / "strict_evidence_update_20260706.csv", index=False, encoding="utf-8")
    print(f"backup={backup}")
    print(f"updated={INPUT}")
    print(f"diff={OUT_DIR / 'strict_evidence_update_20260706.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
