#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.route23_p2_pair_diag as pair_diag


HM = {
    ("scannet200", "regis1"): {"v3J": 0.4329, "v3U": 0.4444},
    ("scannetpp", "regis1"): {"v3J": 0.3374, "v3U": 0.3241},
}


def rel(dataset: str, method: str, regis: str) -> tuple[str, str]:
    exp = (
        f"exp/{dataset}/{dataset}_k5_rcpl_cqg_{method}_{regis}"
        "_v3an_full5_v3j_vs_v3u_dual_dataset_20260521_attempt01_bs12_chunk32768"
    )
    return f"{exp}/config.py", f"{exp}/model/{regis}_model_last.pth"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scannet200", "scannetpp"], required=True)
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    regis = "regis1"
    ref_cfg, ref_weight = rel(args.dataset, "v3_base_singleton_guard", regis)
    cand_cfg, cand_weight = rel(args.dataset, "v3u_static_partial_soft_retain", regis)
    pair_diag.ROUTE21.clear()
    pair_diag.ROUTE21[(args.dataset, regis)] = {
        "method": "v3J",
        "hm": HM[(args.dataset, regis)]["v3J"],
        "config": ref_cfg,
        "weight": ref_weight,
    }

    row = pair_diag.run_pair(
        args.dataset,
        regis,
        "v3U_vs_v3J",
        HM[(args.dataset, regis)]["v3U"],
        cand_cfg,
        cand_weight,
        max_batches=args.max_val_batches,
    )
    row["shot"] = 5
    row["reference_method"] = "v3J"
    row["candidate_method"] = "v3U"
    row["delta_vs_reference_HM"] = row["candidate_HM"] - row["route21_HM"]
    row["uses_dataset_identity"] = False
    row["uses_split_identity"] = False
    row["uses_metric_feedback_for_deployed_rule"] = False
    torch.cuda.empty_cache()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"route26_k5_v3u_vs_v3j_pair_diag_{args.dataset}_regis1_b{args.max_val_batches}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
