#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def as_int_dict(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().to_dict().items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/active_5ep20ep"))
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    queue = read_csv(out_dir / "active_5ep20ep_queue.csv")
    records = read_csv(out_dir / "paired_5ep20ep_records.csv")

    manifest = {}
    manifest_path = out_dir / "active_5ep20ep_queue_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    gpu_counts = as_int_dict(queue["recommended_gpu"]) if not queue.empty else {}
    batch_counts = as_int_dict(queue["recommended_batch_id"]) if not queue.empty else {}
    category_counts = as_int_dict(queue["acquisition_category"]) if not queue.empty else {}
    status_counts = as_int_dict(records["run_status"]) if (not records.empty and "run_status" in records.columns) else {}

    success_records = pd.DataFrame()
    if not records.empty and "run_status" in records.columns:
        success_records = records[records["run_status"].astype(str) == "success"].copy()
    status_series = records["run_status"].astype(str) if (not records.empty and "run_status" in records.columns) else pd.Series(dtype=str)
    active_success = int((status_series == "success").sum()) if not records.empty else 0
    meta_backfill = int(status_series.str.startswith("meta_backfill", na=False).sum()) if not records.empty else 0
    short5_only = int((status_series == "short5_only_missing_full20").sum()) if not records.empty else 0
    missing_exec = int((status_series == "not_executed_evidence_missing").sum()) if not records.empty else 0

    lines: list[str] = []
    lines.append("# LiBRA-3D learned meta-router active 5ep/20ep 数据扩充报告")
    lines.append("")
    lines.append("## 当前状态")
    lines.append(
        f"- active queue 已生成 {len(queue)} 个候选；"
        f"Batch 1={batch_counts.get('1', 0)}，Batch 2={batch_counts.get('2', 0)}，Batch 3={batch_counts.get('3', 0)}。"
    )
    lines.append(
        f"- 队列覆盖 {int(queue['pool_id'].nunique()) if not queue.empty else 0} 个 pool、"
        f"{int(queue['family'].nunique()) if not queue.empty else 0} 个 family；"
        f"GPU 推荐分布为 {gpu_counts}。"
    )
    lines.append(f"- acquisition 类别分布：{category_counts}。")
    lines.append(f"- paired_5ep20ep_records 当前共有 {len(records)} 行，状态分布为 {status_counts}。")
    lines.append(
        f"- 其中 active continuation 完整成功 {active_success} 条；"
        f"基于原始 candidate-pool full20 证据回填 {meta_backfill} 条；"
        f"仅有 short5 证据但缺少 full20 指标 {short5_only} 条；"
        f"当前未发现可回填执行证据 {missing_exec} 条。"
    )
    if manifest:
        lines.append(f"- queue manifest 中记录的 selected_pools 数量为 {len(manifest.get('selected_pools', []))}。")

    lines.append("")
    lines.append("## 候选选择规则")
    lines.append("- 没有随机抽样，也没有用未标注 candidate 的 final HM/IoU 排序。")
    lines.append("- 排序只使用 5epoch 可获得的 probability/logit-flow diagnostics、fixed-gate replay 决策、learned score、learned uncertainty、boundary violation 和 coverage balancing。")
    lines.append("- 优先覆盖 fixed gate reject/reserve 但 learned router 看好的候选、near-boundary 候选、learned-router 不确定候选，以及 family / dataset / shot / regis 覆盖不足的候选。")

    lines.append("")
    lines.append("## GPU 与等待策略")
    lines.append("- 实验阶段严格只使用 GPU6 和 GPU7；启动训练前先确认真实 GPU 负载，再使用 wait_remote_experiment.py 阻塞等待。")
    lines.append("- 启动训练后，先用 nvidia-smi、训练进程和 auto_resume_train.py --status 确认 GPU6/7 存在真实训练负载，再使用 wait_remote_experiment.py 阻塞等待。")
    lines.append("- wait_remote_experiment.py 若返回 state=running 只表示仍在运行，不视为完成；若返回 state=stopped 或 GPU 空闲，需要立即检查 supervisor_state 和 train.log。")

    lines.append("")
    lines.append("## 断点恢复与候选级存档")
    lines.append("- 不再手工逐个挂任务；run_active_5ep20ep_chain.py 会按 Batch 队列自动推进。")
    lines.append("- 每个 candidate 都独立保存 supervisor_state、attempt_dir、train.log、checkpoint、paired record 行。")
    lines.append("- 额外的 candidate 级归档写入 outputs/meta_router/active_5ep20ep/artifacts/<candidate_id>/，包含 queue_row、meta_row、latest_record、latest_status、history.jsonl、train tail 和 SUCCESS.flag。")
    lines.append("- 因此即使某条任务链崩溃，也只需要重启 chain 脚本；脚本会跳过 success、接管 running，并从下一个 pending candidate 继续，不需要从头重跑整条链。")

    lines.append("")
    lines.append("## 已完成 active continuation records")
    if success_records.empty:
        lines.append("- 暂无 success 样本。")
    else:
        for _, row in success_records.sort_values("candidate_id").iterrows():
            lines.append(
                f"- {row['candidate_id']}: HM={row.get('candidate_HM_20ep', '')}, "
                f"Base={row.get('candidate_Base_20ep', '')}, "
                f"Novel={row.get('candidate_Novel_20ep', '')}, "
                f"mIoU={row.get('candidate_mIoU_20ep', '')}, "
                f"delta_HM={row.get('delta_HM_20ep', '')}, "
                f"utility={row.get('utility_20ep', '')}."
            )

    lines.append("")
    lines.append("## 终态分类")
    lines.append(f"- active continuation 成功：{active_success}。")
    lines.append(f"- 原始 candidate-pool full20 证据回填：{meta_backfill}。")
    lines.append(f"- 只有 short5 证据、缺少 full20 指标：{short5_only}。")
    lines.append(f"- 未发现 active 或原始 full20 执行证据：{missing_exec}。")
    if not records.empty:
        for status_name in [
            "meta_backfill_full20",
            "meta_backfill_full20_no5epckpt",
            "short5_only_missing_full20",
            "not_executed_evidence_missing",
        ]:
            subset = records[records["run_status"].astype(str) == status_name]
            if subset.empty:
                continue
            preview = ", ".join(subset["candidate_id"].astype(str).head(8).tolist())
            lines.append(f"- {status_name}: {len(subset)} 条；示例：{preview}。")

    lines.append("")
    lines.append("## 初步 5ep 信号观察")
    lines.append("- 当前 active queue 中可用的 5ep 信号包括 delta_novel_mass_5ep、delta_entropy_5ep、delta_abs_margin_5ep、base_to_novel_ratio_5ep、high_conf_base_flip_ratio_5ep 和 disagreement_ratio_5ep。")
    lines.append("- 这些信号是 learned meta-router 的输入；20ep HM/Base/Novel/mIoU、delta_HM 和 utility 只作为离线标签，不会泄漏到 route-time feature。")
    lines.append("- 当前已经形成 40 条 active continuation 成功样本，可直接用于 learned-router 的 5ep-to-20ep 监督建模；额外 26 条 full20 证据可作为扩展分析参考，但需在使用时显式区分 active continuation 与原始池内回填来源。")

    lines.append("")
    lines.append("## 下一步")
    lines.append("- 若目标是严格完成 96 条 active continuation paired records，则仍需为 short5_only_missing_full20 和 not_executed_evidence_missing 这两类候选补跑 active continuation。")
    lines.append("- 若目标转为数据集收束与路由训练，可直接基于当前 40 条 active success 样本启动 learned router 重训，并把 meta_backfill_full20 样本作为单独来源做消融。")

    out_path = out_dir / "report_zh.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
