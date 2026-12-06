#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run_active_5ep20ep_chain import (
    persist_candidate_snapshot,
    read_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--only-status", default="")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    queue = read_csv(out_dir / "active_5ep20ep_queue.csv")
    records = read_csv(out_dir / "paired_5ep20ep_records.csv")
    meta = read_csv(root / "outputs/meta_router/meta_candidates.csv")
    if records.empty:
        print("no records")
        return 0

    queue_by_id = queue.set_index("candidate_id", drop=False) if not queue.empty else pd.DataFrame()
    meta_by_id = meta.set_index("candidate_id", drop=False)

    only_status = {x.strip() for x in args.only_status.split(",") if x.strip()}
    count = 0
    for _, record in records.iterrows():
        cid = str(record["candidate_id"])
        status = str(record.get("run_status", ""))
        if only_status and status not in only_status:
            continue
        if cid not in meta_by_id.index:
            continue
        queue_row = queue_by_id.loc[cid] if not queue_by_id.empty and cid in queue_by_id.index else None
        meta_row = meta_by_id.loc[cid]
        persist_candidate_snapshot(
            root,
            out_dir,
            out_dir / "paired_5ep20ep_records.csv",
            meta_by_id,
            cid,
            queue_row=queue_row,
            meta_row=meta_row,
            gpu=str(queue_row["recommended_gpu"]) if queue_row is not None and "recommended_gpu" in queue_row else "",
            event=f"backfill_{status or 'unknown'}",
        )
        count += 1

    print(f"backfilled={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
