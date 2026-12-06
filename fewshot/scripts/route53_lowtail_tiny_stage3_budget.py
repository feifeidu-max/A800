#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import route50_regis35_init5_budget_gate as base


TAG = "route53_lowtail_tiny_stage3_budget_p1_20260603_run1"
LOG_DIR = Path("/duqifei/duqifei/fewshot/logs/route53_lowtail_tiny_stage3_budget")


def stage_epochs(task: base.Task) -> int:
    if task.wave == "stage3e2":
        return 2
    if task.wave == "stage3e3":
        return 3
    raise ValueError(f"unknown wave for route53: {task.wave}")


def train_cmd(task: base.Task) -> list[str]:
    epochs = stage_epochs(task)
    return [
        base.PYTHON,
        "scripts/auto_resume_train.py",
        "--dataset",
        task.dataset,
        "--config",
        task.config_name,
        "--exp-name",
        task.exp_name,
        "--gpu",
        str(task.gpu),
        "--num-gpus",
        "1",
        "--python",
        base.PYTHON,
        "--bs-list",
        "12",
        "--regis",
        task.regis,
        "--init-from",
        task.init_checkpoint,
        "--option",
        f"regis_train_list=[{task.regis}]",
        "--option",
        f"backbone_weight={task.backbone_weight}",
        "--option",
        f"epoch={epochs}",
        "--option",
        f"eval_epoch={epochs}",
        "--option",
        "batch_size=12",
        "--option",
        "batch_size_val=1",
        "--option",
        "batch_size_test=1",
        "--option",
        f"seed={task.seed}",
        "--poll-seconds",
        "30",
        "--max-attempts",
        "1",
        "--no-auto-speedup-on-idle",
        "--no-epoch-rebatch",
        "--rcpl-chunk-list",
        "32768",
    ]


def configure() -> None:
    base.TAG = TAG
    base.LOG_DIR = LOG_DIR
    base.train_cmd = train_cmd
    init_checkpoint = (
        "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
        "scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis4_"
        "route51_lowtail_stage2_budget_gate_p1_20260603_run1_stage2_init5_bs12_"
        "attempt01_bs12_chunk32768/model/regis4_model_last.pth"
    )
    base.TASKS = [
        base.Task(
            wave="stage3e2",
            dataset="scannet200",
            regis="regis4",
            candidate="upr_ai095_nbmix_fgtight_expand125_bgcap2",
            config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
            gpu=6,
            init_checkpoint=init_checkpoint,
            seed=59546064,
            source_hm=0.4030,
            current_best_hm=0.4032,
            paper_hm=0.4092,
        ),
        base.Task(
            wave="stage3e3",
            dataset="scannet200",
            regis="regis4",
            candidate="upr_ai095_nbmix_fgtight_expand125_bgcap2",
            config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
            gpu=7,
            init_checkpoint=init_checkpoint,
            seed=59546064,
            source_hm=0.4030,
            current_best_hm=0.4032,
            paper_hm=0.4092,
        ),
    ]


def summarize() -> int:
    rows = []
    for task in base.TASKS:
        metric = base.task_metric(task)
        rows.append(
            {
                "tag": TAG,
                "wave": task.wave,
                "extra_epochs": stage_epochs(task),
                "dataset": task.dataset,
                "split": task.regis,
                "candidate": task.candidate,
                "seed": task.seed,
                "batch_size": 12,
                "gpu": task.gpu,
                "source_HM": f"{task.source_hm:.4f}",
                "current_best_HM": f"{task.current_best_hm:.4f}",
                "paper_HM": f"{task.paper_hm:.4f}",
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "delta_HM_vs_source": f"{metric[3] - task.source_hm:+.4f}" if metric else "",
                "delta_HM_vs_current_best": f"{metric[3] - task.current_best_hm:+.4f}" if metric else "",
                "delta_HM_vs_paper": f"{metric[3] - task.paper_hm:+.4f}" if metric else "",
                "checkpoint": str(task.checkpoint),
                "init_checkpoint": task.init_checkpoint,
                "status": "ok" if metric else "missing_final",
            }
        )

    csv_path = LOG_DIR / f"results_{TAG}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best = max((row for row in rows if row["status"] == "ok"), key=lambda row: float(row["HM"]), default=None)
    lines = [
        f"Route53 ScanNet200 regis4 tiny stage3 budget probe {TAG}",
        "Route52 eval-only micro-bias was too weak; this tests whether a tiny ACIL-inspired extra budget can recover Novel without a Base collapse.",
        "ScanNet++ and 5-shot remain protected by the LFER/base-floor veto and are not trained in this probe.",
    ]
    for row in rows:
        lines.append(
            "{wave} e={extra_epochs} {dataset} {split} {candidate}: HM={HM} source={source_HM} "
            "dSource={delta_HM_vs_source} currentBest={current_best_HM} "
            "dCurrent={delta_HM_vs_current_best} paper={paper_HM} dPaper={delta_HM_vs_paper} "
            "Base={Base} Novel={Novel} status={status}".format(**row)
        )
    if best:
        mean_if_deployed = (0.4136 + 0.4128 + 0.4053 + float(best["HM"]) + 0.4094) / 5.0
        lines.append(
            "Best deploy candidate: {wave} HM={HM}; projected 1-shot ScanNet200 full5 HM={mean:.5f}; "
            "delta_vs_paper={delta:+.5f}".format(
                mean=mean_if_deployed,
                delta=mean_if_deployed - 0.4092,
                **best,
            )
        )
    summary_path = LOG_DIR / f"summary_{TAG}.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    base.log(f"summary written {summary_path}")
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def main() -> int:
    configure()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "tag": TAG,
        "method": "LFER-aware ACIL-inspired tiny stage3 budget probe",
        "batch_size": 12,
        "gpu_ids": [6, 7],
        "purpose": (
            "Route51 showed ScanNet200 regis4 can recover under extra budget, while Route52 showed eval-only "
            "micro-bias is insufficient. This probes two tiny continuation budgets from the route51 checkpoint. "
            "Deployment is gated: only this recoverable ScanNet200 low-tail split may use the result; ScanNet++ "
            "and 5-shot keep the current LFER/base-floor actions."
        ),
        "load_guard": {
            "train_memory_mb": base.TRAIN_ACTIVE_MEMORY_MB,
            "train_util_percent": base.TRAIN_ACTIVE_UTIL_PERCENT,
            "eval_memory_mb": base.EVAL_ACTIVE_MEMORY_MB,
            "eval_util_percent": base.EVAL_ACTIVE_UTIL_PERCENT,
            "confirmations": base.ACTIVE_CONFIRMATIONS,
        },
        "tasks": [
            {**task.__dict__, "extra_epochs": stage_epochs(task)}
            for task in base.TASKS
        ],
    }
    (LOG_DIR / f"manifest_{TAG}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    base.log(f"start tag={TAG} batch_size=12 waves={','.join(task.wave for task in base.TASKS)}")
    rc = base.run_train(base.TASKS)
    if rc != 0:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    rc = base.run_eval(base.TASKS)
    if rc != 0:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    rc = summarize()
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    base.log(f"finish rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
