#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd


FINAL_RE = re.compile(
    r"(?:Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
    r"|Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/)"
)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(path: Path, msg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def norm_regis(value: object) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    if text.startswith("regis"):
        return text
    return f"regis{text}"


def active_exp_name(candidate_id: str) -> str:
    return f"active_5ep20ep_20260612_{candidate_id}"


def read_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        for _ in range(30):
            try:
                return pd.read_csv(path)
            except pd.errors.EmptyDataError:
                time.sleep(1)
        return pd.read_csv(path)
    return pd.DataFrame()


@contextmanager
def file_lock(path: Path, timeout: int = 600):
    lock_path = path.with_suffix(path.suffix + ".lock")
    start = time.time()
    fd = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {now()}\n".encode("utf-8"))
            break
        except FileExistsError:
            if time.time() - start > timeout:
                raise TimeoutError(f"timeout waiting for lock {lock_path}")
            time.sleep(1)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_text_atomic(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(payload: dict, path: Path) -> None:
    write_text_atomic(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", path)


def artifact_dir(out_dir: Path, candidate_id: str) -> Path:
    return out_dir / "artifacts" / candidate_id


def normalize_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def normalize_mapping(mapping: dict) -> dict:
    return {str(k): normalize_value(v) for k, v in mapping.items()}


def read_record_row(records_path: Path, candidate_id: str) -> dict:
    records = read_csv(records_path)
    if records.empty or "candidate_id" not in records.columns:
        return {}
    mask = records["candidate_id"].astype(str) == candidate_id
    if not mask.any():
        return {}
    row = records.loc[mask].iloc[-1].to_dict()
    return normalize_mapping(row)


def tail_text(path: Path, lines: int = 80) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(text[-lines:])


def persist_candidate_snapshot(
    root: Path,
    out_dir: Path,
    records_path: Path,
    meta_by_id: pd.DataFrame,
    candidate_id: str,
    *,
    queue_row: pd.Series | None = None,
    meta_row: pd.Series | None = None,
    gpu: str = "",
    event: str = "",
    command: list[str] | None = None,
    extra: dict | None = None,
) -> None:
    art_dir = artifact_dir(out_dir, candidate_id)
    art_dir.mkdir(parents=True, exist_ok=True)

    if queue_row is not None:
        write_json_atomic(normalize_mapping(queue_row.to_dict()), art_dir / "queue_row.json")
    if meta_row is not None:
        write_json_atomic(normalize_mapping(meta_row.to_dict()), art_dir / "meta_row.json")
    if command:
        write_text_atomic(" ".join(shlex.quote(x) for x in command) + "\n", art_dir / "launch_command.txt")

    record_row = read_record_row(records_path, candidate_id)
    if record_row:
        write_json_atomic(record_row, art_dir / "latest_record.json")

    payload = {
        "timestamp": now(),
        "event": event,
        "candidate_id": candidate_id,
        "gpu": gpu,
        "record": record_row,
    }

    if candidate_id in meta_by_id.index:
        meta = meta_row if meta_row is not None else meta_by_id.loc[candidate_id]
        dataset = str(meta["dataset"])
        repo = root / "gfs-vl-rcpl-incremental-exp"
        sp = state_path(repo, dataset, candidate_id)
        state = load_state(sp)
        payload.update(
            {
                "dataset": dataset,
                "state_path": str(sp),
                "supervisor_status": str(state.get("status", "missing")),
                "progress_summary": state_progress_summary(root, meta_by_id, candidate_id),
                "progress": normalize_value(state.get("progress", {})),
                "final_checkpoint": normalize_value(state.get("final_checkpoint", "")),
                "checkpoint_5ep_path": normalize_value(meta.get("candidate_checkpoint", "")),
            }
        )
        ckpt_20ep = str(record_row.get("checkpoint_20ep_path", "") or state.get("final_checkpoint", "") or "")
        attempt_dir = attempt_dir_from_state(repo, dataset, candidate_id, ckpt_20ep)
        train_log = attempt_dir / "train.log"
        payload["train_log"] = str(train_log)
        log_tail = tail_text(train_log)
        if log_tail:
            write_text_atomic(log_tail + "\n", art_dir / "latest_train_tail.txt")

    if extra:
        payload["extra"] = normalize_mapping(extra)

    write_json_atomic(payload, art_dir / "latest_status.json")
    with (art_dir / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")

    run_status = str(record_row.get("run_status", ""))
    if run_status == "success":
        write_text_atomic(f"{now()} success\n", art_dir / "SUCCESS.flag")
    elif run_status and run_status != "running":
        write_json_atomic(payload, art_dir / "last_non_success.json")


def parse_final_metric(path: Path) -> tuple[float, float, float, float] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    matches = FINAL_RE.findall(text)
    if not matches:
        return None
    last = matches[-1]
    if last[0]:
        return tuple(float(x) for x in last[:4])
    return tuple(float(x) for x in last[4:8])


def state_path(repo: Path, dataset: str, candidate_id: str) -> Path:
    return repo / "exp" / dataset / active_exp_name(candidate_id) / "supervisor_state.json"


def load_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def state_status(root: Path, meta_by_id: pd.DataFrame, candidate_id: str) -> str:
    if candidate_id not in meta_by_id.index:
        return "missing_meta"
    meta = meta_by_id.loc[candidate_id]
    dataset = str(meta["dataset"])
    repo = root / "gfs-vl-rcpl-incremental-exp"
    state = load_state(state_path(repo, dataset, candidate_id))
    return str(state.get("status", "missing"))


def state_progress_summary(root: Path, meta_by_id: pd.DataFrame, candidate_id: str) -> str:
    if candidate_id not in meta_by_id.index:
        return "missing_meta"
    meta = meta_by_id.loc[candidate_id]
    dataset = str(meta["dataset"])
    repo = root / "gfs-vl-rcpl-incremental-exp"
    state = load_state(state_path(repo, dataset, candidate_id))
    progress = state.get("progress", {})
    if isinstance(progress, dict):
        summary = progress.get("summary")
        if summary:
            return str(summary)
    return "no_progress"


def attempt_dir_from_state(repo: Path, dataset: str, candidate_id: str, ckpt: str = "") -> Path:
    if ckpt:
        return Path(ckpt).parent.parent
    return repo / "exp" / dataset / f"{active_exp_name(candidate_id)}_attempt01_bs12_chunk32768"


def ensure_record(records_path: Path, queue_row: pd.Series, meta_row: pd.Series, status: str) -> None:
    with file_lock(records_path):
        records = read_csv(records_path)
        if records.empty:
            raise RuntimeError(f"records CSV does not exist or is empty: {records_path}")
        cid = str(queue_row["candidate_id"])
        if cid in set(records["candidate_id"].astype(str)):
            records.loc[records["candidate_id"].astype(str) == cid, "run_status"] = status
            write_csv_atomic(records, records_path)
            return

        row = {c: "" for c in records.columns}
        row.update(
            {
                "candidate_id": cid,
                "pool_id": meta_row.get("pool_id", queue_row.get("pool_id", "")),
                "family": meta_row.get("family", queue_row.get("family", "")),
                "qcore": meta_row.get("qcore", queue_row.get("qcore", "")),
                "fixed_gate_decision": meta_row.get("fixed_gate_decision", queue_row.get("fixed_gate_decision", "")),
                "learned_score_before_labeling": queue_row.get("learned_score", meta_row.get("learned_score", "")),
                "learned_score": queue_row.get("learned_score", meta_row.get("learned_score", "")),
                "learned_p_improve": queue_row.get("learned_p_improve", meta_row.get("learned_p_improve", "")),
                "learned_uncertainty": queue_row.get("learned_uncertainty", meta_row.get("learned_uncertainty", "")),
                "delta_novel_mass_5ep": meta_row.get("delta_novel_mass", ""),
                "delta_entropy_5ep": meta_row.get("delta_entropy", ""),
                "delta_abs_margin_5ep": meta_row.get("delta_abs_margin", ""),
                "base_to_novel_ratio_5ep": meta_row.get("base_to_novel_ratio", ""),
                "high_conf_base_flip_ratio_5ep": meta_row.get("high_conf_base_flip_ratio", ""),
                "disagreement_ratio_5ep": meta_row.get("disagreement_ratio", ""),
                "checkpoint_5ep_path": meta_row.get("candidate_checkpoint", ""),
                "candidate_HM_5ep": meta_row.get("candidate_HM", ""),
                "candidate_Base_5ep": meta_row.get("candidate_Base", ""),
                "candidate_Novel_5ep": meta_row.get("candidate_Novel", ""),
                "candidate_mIoU_5ep": meta_row.get("candidate_mIoU", ""),
                "priority_score": queue_row.get("priority_score", ""),
                "run_status": status,
            }
        )
        records = pd.concat([records, pd.DataFrame([row])], ignore_index=True)
        write_csv_atomic(records, records_path)


def update_record_from_state(
    root: Path,
    records_path: Path,
    meta_by_id: pd.DataFrame,
    candidate_id: str,
    lambda_gpu: float,
    mu_base: float,
) -> str:
    with file_lock(records_path):
        records = read_csv(records_path)
        if candidate_id not in set(records["candidate_id"].astype(str)):
            return "missing_record"
        if candidate_id not in meta_by_id.index:
            records.loc[records["candidate_id"].astype(str) == candidate_id, "run_status"] = "failed_missing_meta"
            write_csv_atomic(records, records_path)
            return "failed_missing_meta"

        meta = meta_by_id.loc[candidate_id]
        dataset = str(meta["dataset"])
        repo = root / "gfs-vl-rcpl-incremental-exp"
        sp = state_path(repo, dataset, candidate_id)
        state = load_state(sp)
        status = str(state.get("status", "missing"))
        mask = records["candidate_id"].astype(str) == candidate_id
        if status != "success":
            records.loc[mask, "run_status"] = status if status != "missing" else "running"
            write_csv_atomic(records, records_path)
            return str(records.loc[mask, "run_status"].iloc[0])

        ckpt = state.get("final_checkpoint") or ""
        attempt_dir = attempt_dir_from_state(repo, dataset, candidate_id, ckpt)
        train_log = attempt_dir / "train.log"
        metric = parse_final_metric(train_log)
        if metric is None:
            records.loc[mask, "run_status"] = "success_missing_metric"
            records.loc[mask, "checkpoint_20ep_path"] = ckpt
            records.loc[mask, "log_path"] = str(train_log)
            write_csv_atomic(records, records_path)
            return "success_missing_metric"

        miou, base, novel, hm = metric
        ref_hm = float(meta["reference_HM"]) if pd.notna(meta.get("reference_HM")) else math.nan
        ref_base = float(meta["reference_Base"]) if pd.notna(meta.get("reference_Base")) else math.nan
        full_gpu = float(meta["full_candidate_gpu_hours"]) if pd.notna(meta.get("full_candidate_gpu_hours")) else 0.0
        delta_hm = hm - ref_hm if math.isfinite(ref_hm) else math.nan
        base_drop = max(0.0, ref_base - base) if math.isfinite(ref_base) else math.nan
        utility = delta_hm - lambda_gpu * full_gpu - mu_base * base_drop if math.isfinite(delta_hm) else math.nan

        records.loc[mask, "candidate_mIoU_20ep"] = miou
        records.loc[mask, "candidate_Base_20ep"] = base
        records.loc[mask, "candidate_Novel_20ep"] = novel
        records.loc[mask, "candidate_HM_20ep"] = hm
        records.loc[mask, "delta_HM_20ep"] = delta_hm
        records.loc[mask, "base_drop_20ep"] = base_drop
        records.loc[mask, "utility_20ep"] = utility
        records.loc[mask, "checkpoint_20ep_path"] = ckpt
        records.loc[mask, "log_path"] = str(train_log)
        records.loc[mask, "run_status"] = "success"
        write_csv_atomic(records, records_path)
        return "success"


def build_command(repo: Path, row: pd.Series, meta: pd.Series, gpu: str) -> list[str]:
    dataset = str(meta["dataset"])
    regis = norm_regis(meta["regis"])
    cid = str(meta["candidate_id"])
    ckpt = str(meta["candidate_checkpoint"])
    if not ckpt or ckpt.lower() == "nan" or not Path(ckpt).is_file():
        raise FileNotFoundError(f"missing 5ep checkpoint for {cid}: {ckpt}")
    seed = ""
    command_template = str(row.get("command_template", ""))
    seed_match = re.search(r"--option\s+seed=(\d+)", command_template)
    if seed_match:
        seed = seed_match.group(1)
    elif str(row.get("seed", meta.get("seed", ""))) not in {"", "nan"}:
        seed = str(int(float(row.get("seed", meta.get("seed", 0)))))
    if not seed:
        # Deterministic fallback matching the queue builder pattern enough for reproducibility.
        seed = "59130000"
    return [
        sys.executable,
        str(repo / "scripts" / "auto_resume_train.py"),
        "--dataset",
        dataset,
        "--config",
        str(meta["config"]),
        "--exp-name",
        active_exp_name(cid),
        "--gpu",
        gpu,
        "--num-gpus",
        "1",
        "--python",
        "/duqifei/duqifei/.conda/envs/pointcept/bin/python",
        "--bs-list",
        "12",
        "--regis",
        regis,
        "--resume-from",
        ckpt,
        "--option",
        f"regis_train_list=[{regis}]",
        "--option",
        f"backbone_weight=/duqifei/duqifei/fewshot/exp/{dataset}/ptv3_bk/model/model_best.pth",
        "--option",
        "epoch=20",
        "--option",
        "eval_epoch=20",
        "--option",
        "batch_size=12",
        "--option",
        "batch_size_val=1",
        "--option",
        "batch_size_test=1",
        "--option",
        "num_worker=0",
        "--option",
        f"seed={seed}",
        "--poll-seconds",
        "30",
        "--max-attempts",
        "1",
        "--no-auto-speedup-on-idle",
        "--no-epoch-rebatch",
        "--rcpl-chunk-list",
        "32768",
    ]


def already_success(root: Path, records_path: Path, meta_by_id: pd.DataFrame, cid: str, lambda_gpu: float, mu_base: float) -> bool:
    records = read_csv(records_path)
    if cid in set(records["candidate_id"].astype(str)):
        status = str(records.loc[records["candidate_id"].astype(str) == cid, "run_status"].iloc[0])
        if status == "success":
            return True
    return update_record_from_state(root, records_path, meta_by_id, cid, lambda_gpu, mu_base) == "success"


def wait_existing_running(
    root: Path,
    out_dir: Path,
    records_path: Path,
    meta_by_id: pd.DataFrame,
    candidate_id: str,
    chain_log: Path,
    lambda_gpu: float,
    mu_base: float,
    poll_seconds: int = 120,
) -> str:
    while True:
        status = update_record_from_state(root, records_path, meta_by_id, candidate_id, lambda_gpu, mu_base)
        raw_status = state_status(root, meta_by_id, candidate_id)
        if status == "success":
            persist_candidate_snapshot(
                root,
                out_dir,
                records_path,
                meta_by_id,
                candidate_id,
                gpu="",
                event="existing_running_success",
            )
            return "success"
        if raw_status not in {"running", "missing"}:
            persist_candidate_snapshot(
                root,
                out_dir,
                records_path,
                meta_by_id,
                candidate_id,
                gpu="",
                event="existing_running_non_success",
                extra={"raw_status": raw_status, "resolved_status": status},
            )
            return status
        progress = state_progress_summary(root, meta_by_id, candidate_id)
        log(
            chain_log,
            f"{candidate_id}: existing supervisor status={raw_status}; progress={progress}; sleep {poll_seconds}s",
        )
        persist_candidate_snapshot(
            root,
            out_dir,
            records_path,
            meta_by_id,
            candidate_id,
            gpu="",
            event="existing_running_poll",
            extra={"raw_status": raw_status, "resolved_status": status, "poll_seconds": poll_seconds},
        )
        time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--gpu", required=True, choices=["6", "7"])
    parser.add_argument("--batches", default="1")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lambda-gpu", type=float, default=0.001)
    parser.add_argument("--mu-base", type=float, default=0.25)
    args = parser.parse_args()
    if args.shard_count < 1:
        raise ValueError("--shard-count must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < shard-count")

    root = args.root.resolve()
    repo = root / "gfs-vl-rcpl-incremental-exp"
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    records_path = out_dir / "paired_5ep20ep_records.csv"
    shard_suffix = f"_s{args.shard_index}of{args.shard_count}" if args.shard_count > 1 else ""
    chain_log = out_dir / "logs" / f"chain_gpu{args.gpu}{shard_suffix}.log"
    queue = read_csv(out_dir / "active_5ep20ep_queue.csv")
    meta = read_csv(root / "outputs/meta_router/meta_candidates.csv")
    meta_by_id = meta.set_index("candidate_id", drop=False)

    batches = {item.strip() for item in args.batches.split(",") if item.strip()}
    q = queue[
        (queue["recommended_batch_id"].astype(str).isin(batches))
        & (queue["recommended_gpu"].astype(str) == args.gpu)
    ].copy()
    q["_priority"] = pd.to_numeric(q["priority_score"], errors="coerce").fillna(-999)
    q = q.sort_values("_priority", ascending=False)
    if args.shard_count > 1:
        q = q.reset_index(drop=True)
        q = q[q.index % args.shard_count == args.shard_index].copy()
    if args.limit > 0:
        q = q.head(args.limit)

    log(
        chain_log,
        f"chain start gpu={args.gpu} batches={sorted(batches)} shard={args.shard_index}/{args.shard_count} candidates={len(q)}",
    )
    for _, row in q.iterrows():
        cid = str(row["candidate_id"])
        if cid not in meta_by_id.index:
            log(chain_log, f"{cid}: skip missing meta")
            continue
        m = meta_by_id.loc[cid]
        if already_success(root, records_path, meta_by_id, cid, args.lambda_gpu, args.mu_base):
            persist_candidate_snapshot(
                root,
                out_dir,
                records_path,
                meta_by_id,
                cid,
                queue_row=row,
                meta_row=m,
                gpu=args.gpu,
                event="skip_success",
            )
            log(chain_log, f"{cid}: skip success")
            continue

        ensure_record(records_path, row, m, "running")
        persist_candidate_snapshot(
            root,
            out_dir,
            records_path,
            meta_by_id,
            cid,
            queue_row=row,
            meta_row=m,
            gpu=args.gpu,
            event="ensure_record_running",
        )
        status = update_record_from_state(root, records_path, meta_by_id, cid, args.lambda_gpu, args.mu_base)
        if status == "success":
            persist_candidate_snapshot(
                root,
                out_dir,
                records_path,
                meta_by_id,
                cid,
                queue_row=row,
                meta_row=m,
                gpu=args.gpu,
                event="recovered_success_from_state",
            )
            log(chain_log, f"{cid}: recovered success from existing supervisor")
            continue
        if state_status(root, meta_by_id, cid) == "running":
            final_status = wait_existing_running(
                root,
                out_dir,
                records_path,
                meta_by_id,
                cid,
                chain_log,
                args.lambda_gpu,
                args.mu_base,
            )
            log(chain_log, f"{cid}: existing run final_status={final_status}")
            if final_status == "success":
                continue
            persist_candidate_snapshot(
                root,
                out_dir,
                records_path,
                meta_by_id,
                cid,
                queue_row=row,
                meta_row=m,
                gpu=args.gpu,
                event="stop_after_existing_non_success",
                extra={"final_status": final_status},
            )
            log(chain_log, f"{cid}: stop chain after existing non-success status={final_status}")
            return 2

        cmd = build_command(repo, row, m, args.gpu)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
        persist_candidate_snapshot(
            root,
            out_dir,
            records_path,
            meta_by_id,
            cid,
            queue_row=row,
            meta_row=m,
            gpu=args.gpu,
            event="before_launch",
            command=cmd,
        )
        log(chain_log, f"{cid}: launch {' '.join(shlex.quote(x) for x in cmd)}")
        proc = subprocess.run(cmd, cwd=repo, env=env)
        log(chain_log, f"{cid}: auto_resume returncode={proc.returncode}")
        persist_candidate_snapshot(
            root,
            out_dir,
            records_path,
            meta_by_id,
            cid,
            queue_row=row,
            meta_row=m,
            gpu=args.gpu,
            event="after_launch_return",
            command=cmd,
            extra={"returncode": proc.returncode},
        )
        final_status = update_record_from_state(root, records_path, meta_by_id, cid, args.lambda_gpu, args.mu_base)
        log(chain_log, f"{cid}: final_status={final_status}")
        persist_candidate_snapshot(
            root,
            out_dir,
            records_path,
            meta_by_id,
            cid,
            queue_row=row,
            meta_row=m,
            gpu=args.gpu,
            event="after_update_record",
            command=cmd,
            extra={"returncode": proc.returncode, "final_status": final_status},
        )
        if final_status != "success":
            log(chain_log, f"{cid}: stop chain after non-success status={final_status}")
            return 2

    log(chain_log, "chain complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
