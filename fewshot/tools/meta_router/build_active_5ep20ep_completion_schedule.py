#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


SLOTS = ["gpu6_slot0", "gpu6_slot1", "gpu7_slot0", "gpu7_slot1"]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def candidate_sort_key(row: pd.Series) -> tuple:
    task_rank = 0 if str(row["repair_action"]) == "pending_full_5ep20ep_chain" else 1
    return (task_rank, -float(row["priority_score"]), str(row["candidate_id"]))


def build_slot_assignments(df: pd.DataFrame) -> pd.DataFrame:
    rows = [row for _, row in df.sort_values(["recommended_gpu", "dataset", "priority_score"], ascending=[True, True, False]).iterrows()]
    slot_states = {slot: {"dataset_counts": {}, "order": 0} for slot in SLOTS}
    assigned = []

    for row in sorted(rows, key=candidate_sort_key):
        gpu = int(row["recommended_gpu"])
        dataset = str(row["dataset"])
        candidate_slots = [slot for slot in SLOTS if slot.startswith(f"gpu{gpu}_")]
        best_slot = None
        best_score = None
        for slot in candidate_slots:
            state = slot_states[slot]
            dataset_count = int(state["dataset_counts"].get(dataset, 0))
            score = (dataset_count, state["order"], slot)
            if best_score is None or score < best_score:
                best_score = score
                best_slot = slot
        assert best_slot is not None
        slot_states[best_slot]["dataset_counts"][dataset] = slot_states[best_slot]["dataset_counts"].get(dataset, 0) + 1
        slot_states[best_slot]["order"] += 1
        slot_order = slot_states[best_slot]["order"]

        label_complete = bool(int(row.get("label_complete", 0))) if pd.notna(row.get("label_complete", 0)) else False
        task_kind = "short5_backfill_only" if label_complete else "full_chain"
        assigned.append(
            {
                **row.to_dict(),
                "task_kind": task_kind,
                "needs_reference_short5": 1,
                "schedule_slot": best_slot,
                "schedule_order": slot_order,
                "pool_reference_key": f"{row['dataset']}_k5_{row['split']}_reference_short5",
            }
        )

    return pd.DataFrame(assigned).sort_values(["schedule_slot", "schedule_order", "priority_score"], ascending=[True, True, False]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--output-name", default="completion_schedule.csv")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    remaining = read_csv(out_dir / "needs_completion_remaining.csv")
    queue = read_csv(out_dir / "active_5ep20ep_queue.csv")
    meta = read_csv(out_dir / "meta_candidates_augmented.csv")

    keep_queue = ["candidate_id", "recommended_gpu", "priority_score", "acquisition_category", "acquisition_reason"]
    keep_meta = ["candidate_id", "dataset", "shot", "regis", "split", "pool_id", "family", "config", "candidate", "seed"]
    merged = remaining[["candidate_id", "run_status", "repair_action", "failure_reason", "feat_complete", "label_complete"]].merge(
        queue[keep_queue], on="candidate_id", how="left"
    ).merge(
        meta[keep_meta], on="candidate_id", how="left"
    )

    schedule = build_slot_assignments(merged)
    output_path = out_dir / args.output_name
    schedule.to_csv(output_path, index=False)

    ref_schedule = (
        schedule[["dataset", "split", "recommended_gpu", "schedule_slot"]]
        .drop_duplicates()
        .sort_values(["recommended_gpu", "dataset", "split", "schedule_slot"])
        .reset_index(drop=True)
    )
    ref_schedule["reference_config"] = "semseg-pt-v3m1-0-gfsregistrain_k5"
    ref_schedule["reference_name"] = "baseline_original_k5"
    ref_schedule["reference_exp_name"] = ref_schedule.apply(
        lambda row: f"active_5ep20ep_ref_{row['dataset']}_{row['split']}_k5_short5", axis=1
    )
    ref_output_path = out_dir / "reference_short5_schedule.csv"
    ref_runtime_output_path = out_dir / "reference_runtime_plan.csv"
    ref_schedule.to_csv(ref_output_path, index=False)

    print(f"wrote {output_path}")
    print(f"wrote {ref_output_path}")
    runtime_builder = Path(__file__).with_name("run_active_5ep20ep_completion.py")
    proc = subprocess.run(
        [
            sys.executable,
            str(runtime_builder),
            "--root",
            str(root),
            "--out-dir",
            str(out_dir),
            "--schedule-name",
            args.output_name,
        ],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit(proc.returncode)
    print(proc.stdout.strip())
    print(f"wrote {ref_runtime_output_path}")
    for slot, part in schedule.groupby("schedule_slot"):
        dataset_mix = part["dataset"].value_counts().to_dict()
        print(f"{slot}: rows={len(part)} mix={dataset_mix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
