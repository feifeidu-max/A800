#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REMOTE_ROOT = PurePosixPath("/duqifei/duqifei/fewshot")
REMOTE_REPO = REMOTE_ROOT / "gfs-vl-rcpl-incremental-exp"
REMOTE_PY = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def short5_candidate_exp_name(candidate_id: str) -> str:
    return f"active_5ep20ep_short5_20260614_{candidate_id}"


def short5_reference_exp_name(dataset: str, split: str) -> str:
    return f"active_5ep20ep_ref_{dataset}_{split}_k5_short5"


def full20_candidate_exp_name(candidate_id: str) -> str:
    return f"active_5ep20ep_20260612_{candidate_id}"


def attempt_dir(dataset: str, exp_name: str) -> PurePosixPath:
    return REMOTE_REPO / "exp" / dataset / f"{exp_name}_attempt01_bs12_chunk32768"


def final_ckpt(dataset: str, exp_name: str, split: str) -> PurePosixPath:
    return attempt_dir(dataset, exp_name) / "model" / f"{split}_model_last.pth"


def train_log(dataset: str, exp_name: str) -> PurePosixPath:
    return attempt_dir(dataset, exp_name) / "train.log"


def shell_join(parts: list[str]) -> str:
    out = []
    for item in parts:
        if not item:
            continue
        if any(ch in item for ch in " []{}()'\";:$&|<>*?"):
            out.append("'" + item.replace("'", "'\"'\"'") + "'")
        else:
            out.append(item)
    return " ".join(out)


def build_train_cmd(
    *,
    gpu: int,
    dataset: str,
    config: str,
    exp_name: str,
    split: str,
    seed: int,
    epoch: int,
    resume_from: str = "",
) -> str:
    run = [
        "CUDA_VISIBLE_DEVICES=" + str(gpu),
        "python",
        "scripts/auto_resume_train.py",
        "--dataset",
        dataset,
        "--config",
        config,
        "--exp-name",
        exp_name,
        "--gpu",
        str(gpu),
        "--num-gpus",
        "1",
        "--python",
        REMOTE_PY,
        "--bs-list",
        "12",
        "--regis",
        split,
        "--option",
        f"regis_train_list=[{split}]",
        "--option",
        f"backbone_weight={REMOTE_ROOT}/exp/{dataset}/ptv3_bk/model/model_best.pth",
        "--option",
        f"epoch={epoch}",
        "--option",
        f"eval_epoch={epoch}",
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
    if resume_from:
        exp_name_idx = run.index("--exp-name")
        insert_at = exp_name_idx + 2
        run[insert_at:insert_at] = ["--resume-from", resume_from]
    return f"cd {REMOTE_REPO} && {shell_join(run)}"


def build_diag_cmd(
    *,
    candidate_id: str,
    dataset: str,
    split: str,
    gpu: int,
    candidate_config: str,
    candidate_weight: str,
    candidate_log: str,
    reference_config: str,
    reference_weight: str,
    reference_log: str,
    output_json: str,
) -> str:
    run = [
        "/duqifei/duqifei/.conda/envs/pointcept/bin/python",
        "tools/meta_router/extract_active_5ep_pair_diag.py",
        "--candidate-id",
        candidate_id,
        "--dataset",
        dataset,
        "--split",
        split,
        "--candidate-config",
        candidate_config,
        "--candidate-weight",
        candidate_weight,
        "--candidate-log",
        candidate_log,
        "--reference-config",
        reference_config,
        "--reference-weight",
        reference_weight,
        "--reference-log",
        reference_log,
        "--max-val-batches",
        "12",
        "--device",
        "cuda",
        "--output-json",
        output_json,
    ]
    return f"cd {REMOTE_ROOT} && CUDA_VISIBLE_DEVICES={gpu} {shell_join(run)}"


def build_wait_cmd(gpu: int) -> str:
    cmd = [
        "python",
        "scripts/wait_remote_experiment.py",
        "--host",
        "800",
        "--root",
        str(REMOTE_ROOT),
        "--gpu-ids",
        str(gpu),
        "--interval",
        "60",
        "--idle-confirmations",
        "1",
        "--gpu-idle-exits",
        "--gpu-load-blocks",
        "--oom-exits",
    ]
    return shell_join(cmd)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    parser.add_argument("--schedule-name", default="completion_schedule.csv")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir

    schedule = read_csv(out_dir / args.schedule_name)
    ref_schedule = read_csv(out_dir / "reference_short5_schedule.csv")

    runtime_rows: list[dict[str, object]] = []
    ref_rows: list[dict[str, object]] = []

    for _, row in ref_schedule.iterrows():
        dataset = str(row["dataset"])
        split = str(row["split"])
        gpu = int(row["recommended_gpu"])
        exp_name = str(row["reference_exp_name"])
        ref_rows.append(
            {
                "dataset": dataset,
                "split": split,
                "gpu": gpu,
                "schedule_slot": row["schedule_slot"],
                "reference_exp_name": exp_name,
                "reference_weight": str(final_ckpt(dataset, exp_name, split)),
                "reference_log": str(train_log(dataset, exp_name)),
                "reference_short5_cmd": build_train_cmd(
                    gpu=gpu,
                    dataset=dataset,
                    config=str(row["reference_config"]),
                    exp_name=exp_name,
                    split=split,
                    seed=59520000 + int(split.replace("regis", "")),
                    epoch=5,
                ),
                "wait_cmd": build_wait_cmd(gpu),
            }
        )

    for _, row in schedule.iterrows():
        candidate_id = str(row["candidate_id"])
        dataset = str(row["dataset"])
        split = str(row["split"])
        gpu = int(row["recommended_gpu"])
        seed = int(row["seed"])
        candidate_short5_exp = short5_candidate_exp_name(candidate_id)
        candidate_full20_exp = full20_candidate_exp_name(candidate_id)
        reference_exp = short5_reference_exp_name(dataset, split)
        diag_json = (
            REMOTE_ROOT
            / "outputs"
            / "meta_router"
            / "active_5ep20ep"
            / "artifacts"
            / candidate_id
            / "pair_diag_5ep.json"
        )

        candidate_short5_cmd = build_train_cmd(
            gpu=gpu,
            dataset=dataset,
            config=str(row["config"]),
            exp_name=candidate_short5_exp,
            split=split,
            seed=seed,
            epoch=5,
        )
        candidate_full20_cmd = ""
        if str(row["task_kind"]) == "full_chain":
            candidate_full20_cmd = build_train_cmd(
                gpu=gpu,
                dataset=dataset,
                config=str(row["config"]),
                exp_name=candidate_full20_exp,
                split=split,
                seed=seed,
                epoch=20,
                resume_from=str(final_ckpt(dataset, candidate_short5_exp, split)),
            )

        diag_cmd = build_diag_cmd(
            candidate_id=candidate_id,
            dataset=dataset,
            split=split,
            gpu=gpu,
            candidate_config=str(row["config"]),
            candidate_weight=str(final_ckpt(dataset, candidate_short5_exp, split)),
            candidate_log=str(train_log(dataset, candidate_short5_exp)),
            reference_config="semseg-pt-v3m1-0-gfsregistrain_k5",
            reference_weight=str(final_ckpt(dataset, reference_exp, split)),
            reference_log=str(train_log(dataset, reference_exp)),
            output_json=str(diag_json),
        )

        runtime_rows.append(
            {
                **row.to_dict(),
                "candidate_short5_exp_name": candidate_short5_exp,
                "candidate_short5_weight": str(final_ckpt(dataset, candidate_short5_exp, split)),
                "candidate_short5_log": str(train_log(dataset, candidate_short5_exp)),
                "candidate_short5_cmd": candidate_short5_cmd,
                "reference_short5_exp_name": reference_exp,
                "reference_short5_weight": str(final_ckpt(dataset, reference_exp, split)),
                "reference_short5_log": str(train_log(dataset, reference_exp)),
                "candidate_full20_exp_name": candidate_full20_exp,
                "candidate_full20_weight": str(final_ckpt(dataset, candidate_full20_exp, split)),
                "candidate_full20_log": str(train_log(dataset, candidate_full20_exp)),
                "candidate_full20_cmd": candidate_full20_cmd,
                "pair_diag_json": str(diag_json),
                "pair_diag_cmd": diag_cmd,
                "wait_cmd": build_wait_cmd(gpu),
            }
        )

    runtime = pd.DataFrame(runtime_rows)
    refs = pd.DataFrame(ref_rows)
    runtime_path = out_dir / "completion_runtime_plan.csv"
    refs_path = out_dir / "reference_runtime_plan.csv"
    runtime.to_csv(runtime_path, index=False)
    refs.to_csv(refs_path, index=False)

    manifest = {
        "runtime_plan": str(runtime_path),
        "reference_plan": str(refs_path),
        "candidate_rows": len(runtime),
        "reference_rows": len(refs),
        "slots": runtime.groupby("schedule_slot").size().to_dict(),
    }
    (out_dir / "completion_runtime_plan.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
