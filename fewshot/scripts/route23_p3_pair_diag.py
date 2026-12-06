#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.route23_p2_pair_diag as pair_diag


ROUTE21_HM = {
    ("scannet200", "regis3"): 0.3994,
    ("scannet200", "regis4"): 0.3874,
    ("scannetpp", "regis2"): 0.2695,
    ("scannetpp", "regis4"): 0.2677,
}

pair_diag.ROUTE21.update(
    {
        ("scannet200", "regis3"): {
            "method": "upr_ai095_nbmix_fgtight",
            "hm": 0.3994,
            "config": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis3_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
            "weight": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis3_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis3_model_last.pth",
        },
        ("scannet200", "regis4"): {
            "method": "upr_ai095_nbmix_fgtight",
            "hm": 0.3874,
            "config": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
            "weight": "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_regis4_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis4_model_last.pth",
        },
        ("scannetpp", "regis2"): {
            "method": "upr_ai095_nbmix_fgtight",
            "hm": 0.2695,
            "config": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
            "weight": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis2_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis2_model_last.pth",
        },
        ("scannetpp", "regis4"): {
            "method": "upr_ai095_nbmix_fgtight",
            "hm": 0.2677,
            "config": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis4_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/config.py",
            "weight": "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_regis4_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/model/regis4_model_last.pth",
        },
    }
)


P3 = [
    (
        "scannet200",
        "regis3",
        "expand125_bgcap1",
        0.3981,
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis3_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis3_model_last.pth",
    ),
    (
        "scannet200",
        "regis4",
        "expand125_bgcap1",
        0.3871,
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannet200/scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth",
    ),
    (
        "scannetpp",
        "regis2",
        "expand125_bgcap1",
        0.2685,
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis2_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis2_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis2_model_last.pth",
    ),
    (
        "scannetpp",
        "regis4",
        "expand125_bgcap1",
        0.2733,
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/config.py",
        "exp/scannetpp/scannetpp_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1_regis4_route23_p3_balanced_missing_gpu67_20260601_run1_bs12_attempt01_bs12_chunk32768/model/regis4_model_last.pth",
    ),
]


def main() -> int:
    rows = []
    for dataset, split, candidate, hm, cfg, weight in P3:
        print(f"diag {dataset} {split} {candidate}", flush=True)
        row = pair_diag.run_pair(dataset, split, candidate, hm, cfg, weight, max_batches=12)
        row["route21_HM"] = ROUTE21_HM[(dataset, split)]
        row["delta_vs_route21"] = hm - ROUTE21_HM[(dataset, split)]
        rows.append(row)
        torch.cuda.empty_cache()

    out_dir = Path("/duqifei/duqifei/fewshot/logs/route23_p3_diag")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "route23_p3_pair_diag_balanced_missing_b12.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
