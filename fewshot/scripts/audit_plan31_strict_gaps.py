#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"


def run_ssh(host: str, command: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["ssh", host, command], text=True, capture_output=True, timeout=timeout)


def q(value: str) -> str:
    return shlex.quote(value)


def candidate_dirs(dataset: str, candidate_id: str) -> list[str]:
    base = f"{REMOTE_REPO}/exp/{dataset}"
    return [
        f"{base}/strict_active200_full20_{candidate_id}_attempt01_bs12_chunk32768",
        f"{base}/strict_active200_full20_{candidate_id}__strictrep01_attempt01_bs12_chunk32768",
        f"{base}/strict_active200_full20_{candidate_id}__k5rep01_attempt01_bs12_chunk32768",
        f"{base}/plan31_strict_20260705_{candidate_id}_full20_attempt01_bs12_chunk32768",
        f"{base}/plan31_strict_20260705_{candidate_id}_full20_rerun1_attempt01_bs12_chunk32768",
    ]


def build_remote_check(
    dataset: str,
    split: str,
    candidate_id: str,
    checkpoint_20ep_path: str = "",
    log_path: str = "",
) -> str:
    parts = []
    if checkpoint_20ep_path and checkpoint_20ep_path != "nan":
        log_candidates = []
        if log_path and log_path != "nan":
            log_candidates.append(log_path)
            if not log_path.endswith(".log"):
                log_candidates.append(f"{log_path}/train.log")
                log_candidates.append(f"{log_path}/test.log")
        parent = checkpoint_20ep_path.rsplit("/model/", 1)[0] if "/model/" in checkpoint_20ep_path else ""
        if parent:
            log_candidates.extend([f"{parent}/train.log", f"{parent}/test.log"])
        log_check = " || ".join(
            f"grep -q 'Eval result: Final' {q(path)} 2>/dev/null"
            for path in dict.fromkeys(log_candidates)
        )
        if log_check:
            parts.append(
                "if [ -f {ckpt} ] && ({log_check}); then echo OK:{source}; fi".format(
                    ckpt=q(checkpoint_20ep_path),
                    log_check=log_check,
                    source=checkpoint_20ep_path.rsplit("/model/", 1)[0],
                )
            )

    for directory in candidate_dirs(dataset, candidate_id):
        ckpt = f"{directory}/model/{split}_model_last.pth"
        train_log = f"{directory}/train.log"
        test_log = f"{directory}/test.log"
        parts.append(
            "if [ -f {ckpt} ] && "
            "(grep -q 'Eval result: Final' {train_log} 2>/dev/null || "
            "grep -q 'Eval result: Final' {test_log} 2>/dev/null); "
            "then echo OK:{directory}; fi".format(
                ckpt=q(ckpt),
                train_log=q(train_log),
                test_log=q(test_log),
                directory=directory,
            )
        )
    return "; ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="800")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs" / "selector_baseline_p2_full5_20260705" / "reuse_audit_full5.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "plan31_strict_continuation_20260705" / "strict_gap_audit.csv",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    rows = []
    for _, row in frame.iterrows():
        dataset = str(row["dataset"])
        split = str(row["split"])
        candidate_id = str(row["candidate_id"])
        proc = run_ssh(
            args.host,
            build_remote_check(
                dataset,
                split,
                candidate_id,
                str(row.get("checkpoint_20ep_path", "")),
                str(row.get("log_path", "")),
            ),
        )
        hits = [line.replace("OK:", "", 1) for line in proc.stdout.splitlines() if line.startswith("OK:")]
        payload = {
            "pool_id": row.get("pool_id", ""),
            "candidate_id": candidate_id,
            "dataset": dataset,
            "shot": row.get("shot", ""),
            "split": split,
            "family": row.get("family", ""),
            "reuse_status": row.get("reuse_status", ""),
            "candidate_HM_20ep": row.get("candidate_HM_20ep", ""),
            "run_status": row.get("run_status", ""),
            "source_type": row.get("source_type", ""),
            "equiv_strict_final_eval": bool(hits),
            "equiv_path": hits[0] if hits else "",
            "ssh_rc": proc.returncode,
            "ssh_stderr": (proc.stderr or "").strip()[:300],
        }
        rows.append(payload)

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8")

    missing = out[~out["equiv_strict_final_eval"]].copy()
    print(f"wrote={args.output}")
    print(f"total={len(out)} missing_equiv_strict_final_eval={len(missing)}")
    if missing.empty:
        print("missing_by_group=none")
    else:
        print("missing_by_group:")
        print(missing.groupby(["shot", "dataset", "reuse_status"]).size().to_string())
        cols = [
            "pool_id",
            "candidate_id",
            "dataset",
            "shot",
            "split",
            "family",
            "reuse_status",
            "candidate_HM_20ep",
            "run_status",
            "source_type",
        ]
        print(missing[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
