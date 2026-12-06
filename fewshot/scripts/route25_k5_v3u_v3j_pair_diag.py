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
    ("scannet200", "regis2"): {"v3J": 0.4466, "v3U": 0.4307},
    ("scannet200", "regis3"): {"v3J": 0.4571, "v3U": 0.4477},
    ("scannet200", "regis4"): {"v3J": 0.4428, "v3U": 0.4394},
    ("scannet200", "regis5"): {"v3J": 0.4329, "v3U": 0.4413},
    ("scannetpp", "regis1"): {"v3J": 0.3374, "v3U": 0.3241},
    ("scannetpp", "regis2"): {"v3J": 0.3288, "v3U": 0.3392},
    ("scannetpp", "regis3"): {"v3J": 0.3374, "v3U": 0.3135},
    ("scannetpp", "regis4"): {"v3J": 0.2947, "v3U": 0.3184},
    ("scannetpp", "regis5"): {"v3J": 0.2908, "v3U": 0.3013},
}


def rel(dataset: str, method: str, regis: str) -> tuple[str, str]:
    exp = (
        f"exp/{dataset}/{dataset}_k5_rcpl_cqg_{method}_{regis}"
        "_v3an_full5_v3j_vs_v3u_dual_dataset_20260521_attempt01_bs12_chunk32768"
    )
    return f"{exp}/config.py", f"{exp}/model/{regis}_model_last.pth"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scannet200", "scannetpp", "all"], default="all")
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument(
        "--output-dir",
        default="/duqifei/duqifei/fewshot/logs/route25_mer_unified_p0",
    )
    args = parser.parse_args()

    pair_diag.ROUTE21.clear()
    p3 = []
    for dataset in ["scannet200", "scannetpp"]:
        if args.dataset != "all" and dataset != args.dataset:
            continue
        for regis in ["regis1", "regis2", "regis3", "regis4", "regis5"]:
            ref_cfg, ref_weight = rel(dataset, "v3_base_singleton_guard", regis)
            cand_cfg, cand_weight = rel(dataset, "v3u_static_partial_soft_retain", regis)
            pair_diag.ROUTE21[(dataset, regis)] = {
                "method": "v3J",
                "hm": HM[(dataset, regis)]["v3J"],
                "config": ref_cfg,
                "weight": ref_weight,
            }
            p3.append(
                (
                    dataset,
                    regis,
                    "v3U_vs_v3J",
                    HM[(dataset, regis)]["v3U"],
                    cand_cfg,
                    cand_weight,
                )
            )

    rows = []
    for dataset, regis, candidate, hm, cfg, weight in p3:
        print(f"diag {dataset} {regis} {candidate}", flush=True)
        row = pair_diag.run_pair(
            dataset,
            regis,
            candidate,
            hm,
            cfg,
            weight,
            max_batches=args.max_val_batches,
        )
        row["shot"] = 5
        row["reference_method"] = "v3J"
        row["candidate_method"] = "v3U"
        row["delta_vs_reference_HM"] = hm - pair_diag.ROUTE21[(dataset, regis)]["hm"]
        rows.append(row)
        torch.cuda.empty_cache()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.dataset if args.dataset != "all" else "all"
    out = out_dir / f"route25_k5_v3u_vs_v3j_pair_diag_{suffix}_b{args.max_val_batches}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
