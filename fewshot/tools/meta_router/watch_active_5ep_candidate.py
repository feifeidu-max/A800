#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
WORKSPACE_ROOT = THIS_FILE.parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from tools.meta_router.run_active_5ep20ep_completion_slot import (  # noqa: E402
    REMOTE_OUT_DIR,
    REMOTE_ROOT,
    append_jsonl,
    ensure_local_copy,
    inspect_remote_task,
    path_exists,
    read_csv,
    run_remote,
)


def ensure_local_copy_resilient(local_path: Path, remote_path: str) -> None:
    try:
        ensure_local_copy(local_path, remote_path)
        return
    except Exception:
        pass
    proc = subprocess.run(
        [
            "ssh",
            "800",
            (
                "python - <<'PY'\n"
                "from pathlib import Path\n"
                f"print(Path({remote_path!r}).read_text(encoding='utf-8', errors='ignore'))\n"
                "PY"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or f"ssh fallback failed: {remote_path}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(proc.stdout, encoding="utf-8", newline="")


def load_runtime_row(root: Path, out_dir: Path, candidate_id: str) -> dict:
    runtime_local = out_dir / "completion_runtime_plan.csv"
    try:
        ensure_local_copy_resilient(runtime_local, f"{REMOTE_OUT_DIR}/completion_runtime_plan.csv")
    except Exception:
        if not runtime_local.is_file():
            raise
    runtime = read_csv(runtime_local)
    sub = runtime[runtime["candidate_id"].astype(str) == candidate_id]
    if sub.empty:
        raise RuntimeError(f"candidate not found in runtime plan: {candidate_id}")
    return sub.iloc[0].to_dict()


def harvest(row: dict, log_path: Path) -> tuple[bool, str]:
    candidate_id = str(row["candidate_id"])
    diag_json = str(row["pair_diag_json"])
    diag_rc = run_remote(str(row["pair_diag_cmd"]))
    append_jsonl(log_path, {"event": "diag_attempt", "candidate_id": candidate_id, "diag_rc": diag_rc})
    if diag_rc != 0 or not path_exists(diag_json):
        return False, "diag_failed"

    merge_cmd = (
        "python tools/meta_router/merge_active_5ep_pair_diag.py "
        f"--root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR} "
        f"--candidate-id {candidate_id} --diag-json {diag_json} "
        f"--candidate-ckpt {row['candidate_short5_weight']} "
        f"--reference-ckpt {row['reference_short5_weight']} "
        "--run-status reconstructed_5ep_backfill20"
    )
    merge_rc = run_remote(merge_cmd)
    append_jsonl(log_path, {"event": "merge_attempt", "candidate_id": candidate_id, "merge_rc": merge_rc})
    if merge_rc != 0:
        return False, "merge_failed"

    rebuild_rc = run_remote(
        f"python tools/meta_router/complete_active_5ep20ep_dataset.py --root {REMOTE_ROOT} --out-dir {REMOTE_OUT_DIR}"
    )
    append_jsonl(log_path, {"event": "rebuild_attempt", "candidate_id": candidate_id, "rebuild_rc": rebuild_rc})
    if rebuild_rc != 0:
        return False, "rebuild_failed"
    return True, "harvested"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=WORKSPACE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-ssh-errors", type=int, default=20)
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    watch_log = out_dir / "logs" / f"watch_{args.candidate_id}.jsonl"
    row = load_runtime_row(root, out_dir, args.candidate_id)
    exp_name = str(row["candidate_short5_exp_name"])
    log_path = str(row["candidate_short5_log"])
    ckpt_path = str(row["candidate_short5_weight"])
    diag_json = str(row["pair_diag_json"])

    append_jsonl(
        watch_log,
        {"event": "watch_start", "candidate_id": args.candidate_id, "gpu": args.gpu, "exp_name": exp_name},
    )

    consecutive_ssh_errors = 0
    while True:
        try:
            state = inspect_remote_task(exp_name, log_path, ckpt_path, args.gpu)
        except Exception as exc:
            consecutive_ssh_errors += 1
            append_jsonl(
                watch_log,
                {
                    "event": "inspect_exception",
                    "candidate_id": args.candidate_id,
                    "error": str(exc),
                    "consecutive_ssh_errors": consecutive_ssh_errors,
                },
            )
            if consecutive_ssh_errors >= args.max_ssh_errors:
                append_jsonl(watch_log, {"event": "watch_abort_too_many_ssh_errors", "candidate_id": args.candidate_id})
                return 2
            time.sleep(args.poll_seconds)
            continue

        inspect_error = state.get("inspect_error")
        if inspect_error:
            consecutive_ssh_errors += 1
            append_jsonl(
                watch_log,
                {
                    "event": "inspect_error_state",
                    "candidate_id": args.candidate_id,
                    "inspect_error": inspect_error,
                    "consecutive_ssh_errors": consecutive_ssh_errors,
                },
            )
            if consecutive_ssh_errors >= args.max_ssh_errors:
                append_jsonl(watch_log, {"event": "watch_abort_too_many_ssh_errors", "candidate_id": args.candidate_id})
                return 2
            time.sleep(args.poll_seconds)
            continue

        consecutive_ssh_errors = 0

        append_jsonl(watch_log, {"event": "inspect_state", "candidate_id": args.candidate_id, "state": state})

        if path_exists(diag_json):
            ok, msg = harvest(row, watch_log)
            append_jsonl(watch_log, {"event": "harvest_result", "candidate_id": args.candidate_id, "ok": ok, "msg": msg})
            return 0 if ok else 1

        if state.get("completed"):
            ok, msg = harvest(row, watch_log)
            append_jsonl(watch_log, {"event": "harvest_result", "candidate_id": args.candidate_id, "ok": ok, "msg": msg})
            return 0 if ok else 1

        if not state.get("proc_active") and not state.get("worker_active") and not state.get("log_exists") and not state.get("ckpt_exists"):
            append_jsonl(watch_log, {"event": "inactive_no_artifacts", "candidate_id": args.candidate_id})
            return 3

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
