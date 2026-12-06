#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

THIS_FILE = Path(__file__).resolve()
WORKSPACE_ROOT = THIS_FILE.parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from tools.meta_router.run_active_5ep20ep_completion_slot import (
    LOCAL_PLAN_SYNC_LOCK_DIR,
    REMOTE_OUT_DIR,
    REMOTE_ROOT,
    ROOT,
    append_jsonl,
    ensure_local_copy,
    hold_local_gpu_launch_lock,
    hold_local_named_lock,
    inspect_remote_task,
    launch_remote_bg,
    path_exists,
    read_csv,
    remote_release_lock,
    remote_file_exists,
    remote_file_mtime,
    run_remote,
    task_has_live_progress,
    task_is_complete,
    wait_for_task_start,
    wait_until_resolved_after_start,
)


def ensure_local_copy_resilient(local_path: Path, remote_path: str) -> None:
    try:
        ensure_local_copy(local_path, remote_path)
        return
    except Exception:
        pass
    local_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["ssh", "800", f"python - <<'PY'\nfrom pathlib import Path\nprint(Path({remote_path!r}).read_text(encoding='utf-8', errors='ignore'))\nPY"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or f"ssh fallback failed: {remote_path}")
    tmp_path = local_path.with_name(local_path.name + f".tmp.{int(time.time())}")
    tmp_path.write_text(proc.stdout, encoding="utf-8", newline="")
    tmp_path.replace(local_path)


def sync_runtime_files(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runtime_local = out_dir / "completion_runtime_plan.csv"
    records_local = out_dir / "paired_5ep20ep_records_clean.csv"
    try:
        with hold_local_named_lock(LOCAL_PLAN_SYNC_LOCK_DIR, "runtime_plan_sync", "backfill_chain"):
            ensure_local_copy_resilient(runtime_local, f"{REMOTE_OUT_DIR}/completion_runtime_plan.csv")
            ensure_local_copy_resilient(records_local, f"{REMOTE_OUT_DIR}/paired_5ep20ep_records_clean.csv")
    except Exception:
        if not runtime_local.is_file() or not records_local.is_file():
            raise
    runtime = read_csv(out_dir / "completion_runtime_plan.csv")
    records = read_csv(out_dir / "paired_5ep20ep_records_clean.csv")
    return runtime, records


def remaining_for_gpu(runtime: pd.DataFrame, records: pd.DataFrame, gpu: int) -> pd.DataFrame:
    usable = records["usable_for_5ep20ep"].fillna(False).astype(bool)
    remaining_ids = set(records.loc[~usable, "candidate_id"].astype(str))
    sub = runtime[
        runtime["candidate_id"].astype(str).isin(remaining_ids)
        & (runtime["recommended_gpu"].astype(str) == str(gpu))
    ].copy()
    sub["_order"] = pd.to_numeric(sub["schedule_order"], errors="coerce").fillna(10**9)
    sub = sub.sort_values(["_order", "candidate_id"]).drop(columns="_order")
    return sub


def remaining_all(runtime: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    usable = records["usable_for_5ep20ep"].fillna(False).astype(bool)
    remaining_ids = set(records.loc[~usable, "candidate_id"].astype(str))
    sub = runtime[runtime["candidate_id"].astype(str).isin(remaining_ids)].copy()
    sub["_order"] = pd.to_numeric(sub["schedule_order"], errors="coerce").fillna(10**9)
    sub = sub.sort_values(["_order", "candidate_id"]).drop(columns="_order")
    return sub


def rewrite_train_cmd_for_gpu(cmd: str, gpu: int) -> str:
    cmd = re.sub(r"CUDA_VISIBLE_DEVICES=\d+", f"CUDA_VISIBLE_DEVICES={gpu}", cmd)
    cmd = re.sub(r"(?<=\s)--gpu\s+\d+(?=\s|$)", f"--gpu {gpu}", cmd)
    return cmd


def count_remote_train_procs_strict(gpu: int) -> int | None:
    remote_py = f"""
import subprocess
gpu = {gpu}
proc = subprocess.run(['ps', '-eo', 'pid=,cmd='], text=True, capture_output=True, check=False)
if proc.returncode != 0:
    raise SystemExit(2)
count = 0
for line in proc.stdout.splitlines():
    if f' --gpu {{gpu}} ' in f' {{line}} ' and 'python scripts/auto_resume_train.py ' in line:
        count += 1
print(count)
"""
    proc = subprocess.run(["ssh", "800", f"python - <<'PY'\n{remote_py}\nPY"], text=True, capture_output=True)
    if proc.returncode != 0:
        return None
    try:
        return int(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return None


def wait_for_gpu_slot_available_strict(gpu: int, max_train_procs: int = 1, timeout_s: int = 43200) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        count = count_remote_train_procs_strict(gpu)
        if count is None:
            time.sleep(15)
            continue
        if count < max_train_procs:
            return True
        time.sleep(20)
    return False


def merge_and_rebuild(row: pd.Series) -> tuple[int, int]:
    candidate_id = str(row["candidate_id"])
    candidate_ckpt = str(row["candidate_short5_weight"])
    reference_ckpt = str(row["reference_short5_weight"])
    diag_json = str(row["pair_diag_json"])
    run_status = "reconstructed_5ep_backfill20" if str(row["task_kind"]) == "short5_backfill_only" else "running"
    merge_cmd = (
        "python tools/meta_router/merge_active_5ep_pair_diag.py "
        f"--root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR} "
        f"--candidate-id {candidate_id} --diag-json {diag_json} "
        f"--candidate-ckpt {candidate_ckpt} --reference-ckpt {reference_ckpt} "
        f"--run-status {run_status}"
    )
    merge_rc = run_remote(merge_cmd)
    rebuild_rc = run_remote(
        f"python tools/meta_router/complete_active_5ep20ep_dataset.py --root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR}"
    )
    return merge_rc, rebuild_rc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--gpu", type=int, required=True, choices=[6, 7])
    parser.add_argument("--max-train-procs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--candidate-ids", default="", help="comma-separated candidate ids to prioritize/order explicitly")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    slot_log = out_dir / "logs" / f"backfill_gpu{args.gpu}.jsonl"
    launch_dir = out_dir / "logs" / "launch_scripts"

    runtime, records = sync_runtime_files(out_dir)
    explicit_ids = bool(args.candidate_ids.strip())
    queue = remaining_all(runtime, records) if explicit_ids else remaining_for_gpu(runtime, records, args.gpu)
    if args.candidate_ids.strip():
        wanted = [x.strip() for x in args.candidate_ids.split(",") if x.strip()]
        rank = {cid: idx for idx, cid in enumerate(wanted)}
        queue = queue[queue["candidate_id"].astype(str).isin(rank)].copy()
        queue["_rank"] = queue["candidate_id"].astype(str).map(rank)
        queue = queue.sort_values(["_rank", "candidate_id"]).drop(columns="_rank")
    if args.limit > 0:
        queue = queue.head(args.limit)
    append_jsonl(slot_log, {"event": "queue_loaded", "gpu": args.gpu, "count": int(len(queue))})

    for _, row in queue.iterrows():
        candidate_id = str(row["candidate_id"])
        exp_name = str(row["candidate_short5_exp_name"])
        log_path = str(row["candidate_short5_log"])
        ckpt_path = str(row["candidate_short5_weight"])
        diag_json = str(row["pair_diag_json"])
        payload = {"event_base": "candidate", "gpu": args.gpu, "candidate_id": candidate_id, "exp_name": exp_name}

        runtime, records = sync_runtime_files(out_dir)
        fresh_remaining = remaining_all(runtime, records) if explicit_ids else remaining_for_gpu(runtime, records, args.gpu)
        if candidate_id not in set(fresh_remaining["candidate_id"].astype(str)):
            append_jsonl(slot_log, {**payload, "event": "skip_already_usable"})
            continue

        if path_exists(diag_json):
            merge_rc, rebuild_rc = merge_and_rebuild(row)
            append_jsonl(slot_log, {**payload, "event": "merged_existing_diag", "merge_rc": merge_rc, "rebuild_rc": rebuild_rc})
            continue

        state = inspect_remote_task(exp_name, log_path, ckpt_path, args.gpu)
        append_jsonl(slot_log, {**payload, "event": "inspect", "state": state})

        if task_is_complete(state):
            diag_rc = run_remote(str(row["pair_diag_cmd"]))
            merge_rc, rebuild_rc = (999, 999)
            if diag_rc == 0 and path_exists(diag_json):
                merge_rc, rebuild_rc = merge_and_rebuild(row)
            append_jsonl(
                slot_log,
                {**payload, "event": "harvest_completed", "diag_rc": diag_rc, "merge_rc": merge_rc, "rebuild_rc": rebuild_rc},
            )
            continue

        if task_has_live_progress(state):
            wait_rc, post_state = wait_until_resolved_after_start(
                gpu=args.gpu,
                cwd=root,
                exp_name=exp_name,
                log_path=log_path,
                ckpt_path=ckpt_path,
                slot_log=slot_log,
                log_payload={"gpu": args.gpu, "candidate_id": candidate_id, "task": "candidate_short5", "resume": True},
            )
            append_jsonl(slot_log, {**payload, "event": "wait_existing_done", "wait_rc": wait_rc, "state": post_state})
            if wait_rc != 0:
                remote_release_lock(exp_name)
                continue
            diag_rc = run_remote(str(row["pair_diag_cmd"]))
            merge_rc, rebuild_rc = (999, 999)
            if diag_rc == 0 and path_exists(diag_json):
                merge_rc, rebuild_rc = merge_and_rebuild(row)
            append_jsonl(
                slot_log,
                {**payload, "event": "harvest_after_wait", "diag_rc": diag_rc, "merge_rc": merge_rc, "rebuild_rc": rebuild_rc},
            )
            continue

        try:
            with hold_local_gpu_launch_lock(args.gpu, f"backfill_gpu{args.gpu}"):
                if not wait_for_gpu_slot_available_strict(args.gpu, max_train_procs=args.max_train_procs, timeout_s=43200):
                    append_jsonl(slot_log, {**payload, "event": "gpu_slot_timeout"})
                    continue
                baseline_log_mtime = remote_file_mtime(log_path)
                train_cmd = rewrite_train_cmd_for_gpu(str(row["candidate_short5_cmd"]), args.gpu)
                rc, remote_log = launch_remote_bg(train_cmd, f"backfill_gpu{args.gpu}_{candidate_id}_short5", launch_dir)
        except TimeoutError:
            append_jsonl(slot_log, {**payload, "event": "local_launch_lock_timeout"})
            continue

        append_jsonl(slot_log, {**payload, "event": "launch", "rc": rc, "remote_log": remote_log})
        if rc != 0:
            continue
        if not wait_for_task_start(
            gpu=args.gpu,
            exp_name=exp_name,
            log_path=log_path,
            ckpt_path=ckpt_path,
            baseline_log_mtime=baseline_log_mtime,
            timeout_s=240,
        ):
            append_jsonl(slot_log, {**payload, "event": "failed_to_start"})
            continue

        wait_rc, post_state = wait_until_resolved_after_start(
            gpu=args.gpu,
            cwd=root,
            exp_name=exp_name,
            log_path=log_path,
            ckpt_path=ckpt_path,
            slot_log=slot_log,
            log_payload={"gpu": args.gpu, "candidate_id": candidate_id, "task": "candidate_short5", "resume": False},
        )
        append_jsonl(slot_log, {**payload, "event": "wait_after_launch", "wait_rc": wait_rc, "state": post_state})
        if wait_rc != 0:
            continue

        # Give the filesystem a moment to expose the final checkpoint consistently.
        for _ in range(12):
            if path_exists(ckpt_path) or remote_file_exists(log_path):
                break
            time.sleep(5)

        diag_rc = run_remote(str(row["pair_diag_cmd"]))
        merge_rc, rebuild_rc = (999, 999)
        if diag_rc == 0 and path_exists(diag_json):
            merge_rc, rebuild_rc = merge_and_rebuild(row)
        append_jsonl(
            slot_log,
            {**payload, "event": "harvest_after_launch", "diag_rc": diag_rc, "merge_rc": merge_rc, "rebuild_rc": rebuild_rc},
        )

    append_jsonl(slot_log, {"event": "queue_done", "gpu": args.gpu})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
