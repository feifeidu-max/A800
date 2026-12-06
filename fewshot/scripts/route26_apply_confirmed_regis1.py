#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import route26_ulfr_p2p4 as ulfr
import route26_ulfr_replay as base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag-root", required=True)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[1] / "tmp" / "route26_confirm"))
    args = parser.parse_args()

    diag_root = Path(args.diag_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    refs: dict[ulfr.Key, ulfr.Row] = {}
    refs.update(base.load_route21_reference())
    refs.update(base.load_k5_reference())
    refs = {key: value for key, value in refs.items() if key[2] == "regis1"}

    candidates: list[ulfr.Row] = []
    for dataset in ["scannet200", "scannetpp"]:
        k1_path = diag_root / f"k1_{dataset}" / f"route23_family_diag_regis1_{dataset}.csv"
        for row in base.read_csv(k1_path):
            candidates.append(
                base.normalize_diag_row(
                    row,
                    shot=1,
                    reference_hm=ulfr.f(refs[(1, dataset, "regis1")]["HM"]),
                    source=str(k1_path),
                )
            )

        k5_path = (
            diag_root
            / f"k5_{dataset}"
            / f"route26_k5_v3u_vs_v3j_pair_diag_{dataset}_regis1_b12.csv"
        )
        for row in base.read_csv(k5_path):
            candidates.append(
                base.normalize_diag_row(
                    row,
                    shot=5,
                    reference_hm=ulfr.f(refs[(5, dataset, "regis1")]["HM"]),
                    source=str(k5_path),
                )
            )

    rule = lambda row: (
        ulfr.core_action(row)
        and ulfr.triad(row)
        and ulfr.bounded_recovery(row)
        and ulfr.risk_veto(row)
    )
    rows = ulfr.replay(refs, candidates, rule, policy="confirmed_regis1_ulfr_v1")
    ulfr.write_csv(out_dir / "route26_confirmed_regis1_replay.csv", rows)
    ulfr.write_csv(out_dir / "route26_confirmed_regis1_summary.csv", ulfr.summarize(rows, split_filter="regis1"))

    print("Route26 confirmed regis1 ULFR-v1")
    for row in ulfr.summarize(rows, split_filter="regis1"):
        print(
            "shot={shot} dataset={dataset} HM={HM:.4f} split_ref={per_split_reference_mean:.4f} "
            "delta={delta_vs_per_split_reference:+.4f} selected={selected_count}/{n}".format(**row)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
