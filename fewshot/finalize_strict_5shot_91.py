#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/duqifei/duqifei/fewshot")
OUT_DIR = ROOT / "outputs/meta_router/strict_5shot_91"
BACKUP_DIR = ROOT / "outputs/meta_router/strict_5shot_91_backup_snapshot"

REQ_5EP = [
    "delta_novel_mass_5ep",
    "delta_entropy_5ep",
    "delta_abs_margin_5ep",
    "base_to_novel_ratio_5ep",
    "high_conf_base_flip_ratio_5ep",
    "disagreement_ratio_5ep",
]
REQ_20EP = [
    "candidate_HM_20ep",
    "candidate_Base_20ep",
    "candidate_Novel_20ep",
    "candidate_mIoU_20ep",
    "reference_HM",
    "reference_Base",
    "reference_Novel",
    "reference_mIoU",
    "delta_HM_20ep",
    "base_drop_20ep",
    "utility_20ep",
    "budget_tier_label",
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> int:
    main = read_csv(OUT_DIR / "main_train_active_v2.csv")
    status = read_csv(OUT_DIR / "strict_active_200_status.csv")
    failures = read_csv(OUT_DIR / "strict_active_200_failures.csv")
    gpu = read_csv(OUT_DIR / "gpu_load_checks.csv")
    queue = read_csv(OUT_DIR / "strict_5shot_91_queue.csv")
    reserve = read_csv(OUT_DIR / "strict_5shot_91_reserve_queue.csv")
    manifest = {}
    manifest_path = OUT_DIR / "strict_5shot_91_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if main.empty:
        raise SystemExit("main_train_active_v2.csv is empty or missing")
    main["shot"] = pd.to_numeric(main["shot"], errors="coerce")

    required = [c for c in REQ_5EP + REQ_20EP if c in main.columns]
    qc_mask = pd.Series(True, index=main.index)
    for col in required:
        qc_mask &= main[col].notna()
    if "strict_active_pair" in main.columns:
        qc_mask &= main["strict_active_pair"].astype(str).str.lower().eq("true")
    if "usable_for_5ep20ep" in main.columns:
        qc_mask &= main["usable_for_5ep20ep"].astype(str).str.lower().eq("true")
    if "train_eligibility" in main.columns:
        qc_mask &= main["train_eligibility"].astype(str).eq("main_train")
    qc = main[qc_mask].copy()
    invalid = main[~qc_mask].copy()
    write_csv(qc, OUT_DIR / "main_train_active_v2_qc_pass.csv")
    write_csv(invalid, OUT_DIR / "strict_5shot_91_invalid_audit.csv")

    coverage_rows = []
    for name, df in [("all_raw", main), ("qc_pass", qc)]:
        for col in ["dataset", "shot", "split", "family", "fixed_gate_decision", "source_type"]:
            if col in df.columns:
                for key, val in df[col].astype(str).value_counts(dropna=False).to_dict().items():
                    coverage_rows.append({"table": name, "field": col, "value": key, "count": val})
    coverage = pd.DataFrame(coverage_rows)
    write_csv(coverage, OUT_DIR / "strict_5shot_91_coverage_summary.csv")

    status_summary = status["status"].value_counts(dropna=False).reset_index() if "status" in status.columns else pd.DataFrame()
    if not status_summary.empty:
        status_summary.columns = ["status", "count"]
    write_csv(status_summary, OUT_DIR / "strict_5shot_91_status_summary.csv")
    fail_summary = failures["status"].value_counts(dropna=False).reset_index() if "status" in failures.columns else pd.DataFrame()
    if not fail_summary.empty:
        fail_summary.columns = ["status", "count"]
    write_csv(fail_summary, OUT_DIR / "strict_5shot_91_failure_summary.csv")

    load_checks = len(gpu)
    confirmed = int(gpu.get("load_confirmed", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").sum()) if not gpu.empty else 0
    current_1 = int(qc["shot"].eq(1).sum())
    current_5 = int(qc["shot"].eq(5).sum())
    lines = [
        "# strict 5-shot 补齐到 91 条收尾报告",
        "",
        "## 1. 任务定位",
        "",
        "本阶段只为 learned meta-router 补齐最严格 same-run 5ep->20ep 的 5-shot strict active 监督数据，不训练 learned router，不启动无关 segmentation benchmark。",
        "",
        "## 2. 当前规模",
        "",
        f"- 初始 QC-pass 行数：{manifest.get('base_qc_rows', 'NA')}。",
        f"- 初始 1-shot / 5-shot：{manifest.get('current_1shot', 'NA')} / {manifest.get('current_5shot', 'NA')}。",
        f"- 目标 5-shot：{manifest.get('target_5shot', 91)}。",
        f"- 当前 raw 行数：{len(main)}。",
        f"- 当前 QC-pass 行数：{len(qc)}。",
        f"- 当前 QC-pass 1-shot / 5-shot：{current_1} / {current_5}。",
        f"- 距离 5-shot=91 还差：{max(0, 91-current_5)}。",
        "",
        "## 3. 质量控制",
        "",
        f"- QC invalid 行数：{len(invalid)}。",
        f"- QC-pass 记录要求：5ep diagnostics 完整、20ep HM/Base/Novel/mIoU 完整、reference metrics 完整、delta/base_drop/utility/budget label 可计算、strict_active_pair=true、usable_for_5ep20ep=true、train_eligibility=main_train。",
        "- 20ep final metrics 只作为离线监督标签，不作为 route-time feature。",
        "",
        "## 4. 覆盖",
        "",
    ]
    for col in ["dataset", "shot", "split", "family", "fixed_gate_decision"]:
        if col in qc.columns:
            lines.append(f"- QC-pass {col}: {qc[col].astype(str).value_counts(dropna=False).to_dict()}")
    lines += [
        "",
        "## 5. 执行与 GPU 边界",
        "",
        "- 训练命令限定 GPU6/GPU7，调度边界为每卡最多 2 个任务、全局最多 4 个 candidate chain。",
        f"- gpu_load_checks 记录：{load_checks}；confirmed load：{confirmed}。",
        "- 每个 stage 先确认训练 PID、显存占用和 train.log 推进，再允许阻塞等待。",
        "",
        "## 6. 状态与失败摘要",
        "",
    ]
    if not status_summary.empty:
        lines.append(status_summary.to_markdown(index=False))
    else:
        lines.append("- 暂无 status 记录。")
    lines.append("")
    if not fail_summary.empty:
        lines.append(fail_summary.to_markdown(index=False))
    else:
        lines.append("- 暂无 failure 记录。")
    lines += [
        "",
        "## 7. 是否达到目标",
        "",
        "- 已达到 5-shot=91，可以进入 learned router v2 训练。" if current_5 >= 91 else "- 尚未达到 5-shot=91；继续运行同一队列即可断点续跑。",
    ]
    (OUT_DIR / "strict_5shot_91_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for name in [
        "strict_5shot_91_queue.csv",
        "strict_5shot_91_reserve_queue.csv",
        "main_train_active_v2.csv",
        "main_train_active_v2_qc_pass.csv",
        "strict_active_200_status.csv",
        "strict_active_200_failures.csv",
        "gpu_load_checks.csv",
        "strict_5shot_91_report_zh.md",
        "strict_5shot_91_coverage_summary.csv",
    ]:
        src = OUT_DIR / name
        if src.is_file():
            shutil.copy2(src, BACKUP_DIR / name)
    print(json.dumps({"qc_rows": len(qc), "qc_1shot": current_1, "qc_5shot": current_5, "backup": str(BACKUP_DIR)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
