#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import route50_regis35_init5_budget_gate as base


TAG = "route51_lowtail_stage2_budget_gate_p1_20260603_run1"
LOG_DIR = Path("/duqifei/duqifei/fewshot/logs/route51_lowtail_stage2_budget_gate")


def configure() -> None:
    base.TAG = TAG
    base.LOG_DIR = LOG_DIR
    base.TASKS = [
        base.Task(
            wave="stage2",
            dataset="scannet200",
            regis="regis3",
            candidate="baseline_original",
            config_name="semseg-pt-v3m1-0-gfsregistrain_k1",
            gpu=6,
            init_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
                "scannet200_k1_baseline_original_regis3_"
                "route50_regis35_init5_budget_gate_p1_20260603_run1_regis3_init5_bs12_"
                "attempt01_bs12_chunk32768/model/regis3_model_last.pth"
            ),
            seed=16361608,
            source_hm=0.4053,
            current_best_hm=0.4053,
            paper_hm=0.4092,
        ),
        base.Task(
            wave="stage2",
            dataset="scannet200",
            regis="regis4",
            candidate="upr_ai095_nbmix_fgtight_expand125_bgcap2",
            config_name="semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
            gpu=7,
            init_checkpoint=(
                "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/"
                "scannet200_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2_regis4_"
                "route49_lowtail_init5_budget_gate_p1_20260603_run1_nbmix_init5_bs12_"
                "attempt01_bs12_chunk32768/model/regis4_model_last.pth"
            ),
            seed=59546064,
            source_hm=0.3967,
            current_best_hm=0.3967,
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

    lines = [
        f"Route51 ScanNet200 low-tail stage2 budget gate {TAG}",
        "ScanNet++ is intentionally protected by LFER veto in this probe: no extra training is deployed for it.",
    ]
    for row in rows:
        lines.append(
            "{wave} {dataset} {split} {candidate}: HM={HM} source={source_HM} "
            "dSource={delta_HM_vs_source} currentBest={current_best_HM} "
            "dCurrent={delta_HM_vs_current_best} paper={paper_HM} dPaper={delta_HM_vs_paper} "
            "Base={Base} Novel={Novel} status={status}".format(**row)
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
        "method": "LFER-aware ACIL-inspired stage2 budget gate",
        "batch_size": 12,
        "gpu_ids": [6, 7],
        "purpose": (
            "Continue only the recoverable ScanNet200 1-shot low-tail splits from Route49/Route50 "
            "for another 5 epochs. ScanNet++ is protected by a no-extra-training LFER veto because "
            "Route50 showed stage2 budget damages ScanNet++ regis3/regis5."
        ),
        "load_guard": {
            "train_memory_mb": base.TRAIN_ACTIVE_MEMORY_MB,
            "train_util_percent": base.TRAIN_ACTIVE_UTIL_PERCENT,
            "eval_memory_mb": base.EVAL_ACTIVE_MEMORY_MB,
            "eval_util_percent": base.EVAL_ACTIVE_UTIL_PERCENT,
            "confirmations": base.ACTIVE_CONFIRMATIONS,
        },
        "tasks": [task.__dict__ for task in base.TASKS],
    }
    (LOG_DIR / f"manifest_{TAG}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    base.log(f"start tag={TAG} batch_size=12 wave=stage2")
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
