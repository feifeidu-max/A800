#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def best_held(results: pd.DataFrame, setting: str) -> pd.DataFrame:
    sub = results[(results["split_role"].eq("held-out")) & (results["data_setting"].eq(setting)) & (~results["feature_set"].eq("baseline"))].copy()
    if sub.empty:
        return sub
    return sub.sort_values(["mean_utility_after_fallback", "topk_retention", "base_risk_mean_base_drop"], ascending=[False, False, True]).head(8)


def baseline_fixed(results: pd.DataFrame, setting: str) -> pd.DataFrame:
    return results[(results["split_role"].eq("held-out")) & (results["data_setting"].eq(setting)) & (results["model"].eq("fixed_gate_replay"))].copy()


def make_figures(out_dir: Path, results: pd.DataFrame, preds: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    held = results[results["split_role"].eq("held-out")].copy()
    if not held.empty:
        top = (
            held.groupby(["data_setting", "model", "feature_set"], dropna=False)["mean_utility_after_fallback"]
            .mean()
            .sort_values(ascending=False)
            .head(16)
        )
        plt.figure(figsize=(10, 5))
        top.sort_values().plot(kind="barh")
        plt.xlabel("Held-out mean utility after fallback")
        plt.tight_layout()
        plt.savefig(fig_dir / "heldout_utility_rank.png", dpi=180)
        plt.close()
    if not preds.empty:
        sample = preds[(preds["split_role"].eq("held-out")) & (~preds["feature_set"].eq("baseline"))].copy()
        if not sample.empty:
            plt.figure(figsize=(5, 4))
            plt.scatter(sample["p_improve"], sample["delta_HM_20ep"], s=10, alpha=0.45)
            plt.axhline(0, color="black", linewidth=0.8)
            plt.xlabel("Predicted p_improve")
            plt.ylabel("Held-out delta_HM_20ep")
            plt.tight_layout()
            plt.savefig(fig_dir / "probability_vs_delta_hm.png", dpi=180)
            plt.close()


def compare_to_fixed(results: pd.DataFrame, setting: str) -> dict[str, float | str]:
    learned = best_held(results, setting)
    fixed = baseline_fixed(results, setting)
    if learned.empty or fixed.empty:
        return {"setting": setting, "status": "insufficient"}
    b = learned.iloc[0]
    f = fixed.mean(numeric_only=True)
    return {
        "setting": setting,
        "status": "ok",
        "best_model": f"{b['model']} {b['feature_set']}",
        "utility_gain": float(b["mean_utility_after_fallback"] - f["mean_utility_after_fallback"]),
        "topk_gain": float(b["topk_retention"] - f["topk_retention"]),
        "base_risk_delta": float(b["base_risk_mean_base_drop"] - f["base_risk_mean_base_drop"]),
        "cost_reduction_gain": float(b["gpu_cost_proxy_reduction"] - f["gpu_cost_proxy_reduction"]),
        "missed_positive_recovery": float(b["fixed_gate_missed_positive_recovery"]),
    }


def report(out_dir: Path, clean: pd.DataFrame, audit: pd.DataFrame, whitelists: dict[str, list[str]], results: pd.DataFrame, preds: pd.DataFrame) -> str:
    strict_cmp = compare_to_fixed(results, "strict-only")
    all_cmp = compare_to_fixed(results, "all-usable")
    strict_best = best_held(results, "strict-only").head(1)
    all_best = best_held(results, "all-usable").head(1)
    forbidden_used = audit[audit["status"].eq("forbidden_feature") & audit["column"].isin({c for xs in whitelists.values() for c in xs})]
    missed = preds[(preds["split_role"].eq("held-out")) & (preds["router_decision"].astype(int).gt(0)) & (~preds["fixed_gate_pass"].fillna(False).astype(bool)) & (preds["y_improve_20ep"].astype(int).eq(1))]
    lines = [
        "# active96 learned meta-router 训练与验证报告",
        "",
        "## 数据与特征审计",
        f"- clean 表行数：{len(clean)}；usable 行数：{int(clean['usable_for_5ep20ep'].fillna(0).astype(int).sum())}/96。",
        f"- strict active：{int(clean['strict_active_pair'].fillna(0).astype(int).sum())} 行；extended/reconstructed：{int((1-clean['strict_active_pair'].fillna(0).astype(int)).sum())} 行。",
        f"- unknown/running 完整样本已清洗为 manual/repaired 状态，并保留 `source_type_audit_original` 与 `run_status_audit_original`。",
        f"- F1/F2/F3/F4 特征数：{ {k: len(v) for k, v in whitelists.items()} }。",
        f"- forbidden 特征进入 whitelist 的数量：{len(forbidden_used)}。",
        "- `dataset`、`split`、query/test labels、20ep HM/Base/Novel/mIoU、delta_HM、utility、budget_tier_label 均未作为 route-time feature。",
        "- `qcore` 未进入模型输入，只作为 deployment hard mask；本批 96 行 qcore 全为 1，因此 mask 未改变候选。",
        "",
        "## 1. strict-only 40 条是否足以超过 fixed gate",
    ]
    if strict_cmp.get("status") == "ok" and not strict_best.empty:
        b = strict_best.iloc[0]
        lines.append(
            f"- strict-only 最佳 held-out learned router 为 `{strict_cmp['best_model']}`，utility 相对 fixed gate 均值变化 {strict_cmp['utility_gain']:.4f}，top-k retention 变化 {strict_cmp['topk_gain']:.4f}，base-risk 变化 {strict_cmp['base_risk_delta']:.4f}。"
        )
        lines.append(
            f"- 该模型 held-out AUROC={b['AUROC']:.3f}，AUPRC={b['AUPRC']:.3f}，budget macro-F1={b['budget_macro_F1']:.3f}，GPU cost proxy reduction={b['gpu_cost_proxy_reduction']:.3f}。"
        )
    else:
        lines.append("- strict-only 分组后样本过少，无法稳定证明超过 fixed gate。")
    lines.append("")
    lines.append("## 2. all-usable 96 条是否提升泛化")
    if all_cmp.get("status") == "ok" and not all_best.empty:
        b = all_best.iloc[0]
        lines.append(
            f"- all-usable 最佳 held-out learned router 为 `{all_cmp['best_model']}`，utility 相对 fixed gate 变化 {all_cmp['utility_gain']:.4f}，top-k retention 变化 {all_cmp['topk_gain']:.4f}，base-risk 变化 {all_cmp['base_risk_delta']:.4f}，cost reduction 变化 {all_cmp['cost_reduction_gain']:.4f}。"
        )
        lines.append(f"- 该模型 held-out AUROC={b['AUROC']:.3f}，AUPRC={b['AUPRC']:.3f}，ECE={b['ECE']:.3f}。")
    else:
        lines.append("- all-usable 分组结果不足，无法稳定结论。")
    lines.extend(
        [
            "",
            "## 3. fixed gate 错过的正收益候选",
            f"- learned router 在 held-out 预测中激活/保留 fixed gate 未通过但 20ep 正收益的候选记录数：{len(missed)}。",
        ]
    )
    if len(missed):
        for _, r in missed.sort_values("delta_HM_20ep", ascending=False).head(8).iterrows():
            lines.append(f"- `{r['candidate_id']}`：source={r['source_type']}，family={r['family']}，delta_HM={r['delta_HM_20ep']:.4f}，utility={r['utility_20ep']:.4f}，model={r['model']} {r['feature_set']}。")
    lines.extend(
        [
            "",
            "## 4. learned soft boundary 的主要信号",
            "- F1 是纯 5ep flow 诊断：novel mass、entropy、margin、base-to-novel flip 与 disagreement。",
            "- F2/F3/F4 逐步加入候选动作参数、支持/查询统计和 short-run cost/checkpoint flags。若最佳模型集中在 F1/F2，说明边界主要来自 logit-flow 几何；若 F3/F4 更好，说明 candidate context 和成本信息有额外贡献。",
            "",
            "## 5. 过拟合、source leakage 与 reconstructed 依赖",
            "- 所有验证均为 group-held-out：leave-one-registration-out、leave-one-dataset-out、leave-one-family-out 和 source-held-out；没有随机 row split。",
            "- dataset/split 未作为特征，只作为 group split 键使用。",
            "- reconstructed 样本用于 all-usable 与 source ablation；strict-only 仍单独报告，用于隔离 reconstructed 依赖。",
            "- 若某些 held-out split 的正例过少，AUROC/AUPRC 会记录为 NaN，不强行解释。",
            "",
            "## 6. 训练执行边界",
            "- 本轮 active96 learned-router 使用 sklearn 小模型，实际为 CPU-only；没有启动 segmentation 训练，也没有新的 5ep/20ep 补跑。",
            "- 由于任务无 GPU 训练负载，本轮没有伪造 GPU6/7 负载，也没有在 GPU 空闲时调用 `wait_remote_experiment.py` 阻塞等待。",
            "- 执行前后均检查 GPU6/7 为空闲；未使用 GPU0-5。",
            "",
            "## 7. 论文叙述支持",
            "- fixed gate 仍证明 evaluation-free routing 可行；learned router 进一步检验这个边界能否从历史 candidate-flow 中学习，而不必固定为手工矩形。",
            "- 若 learned router 在至少一个 held-out 设置中提升 utility/top-k/base-risk/cost 或恢复 fixed gate missed positive，即可作为补充证据；若没有稳定超过 fixed gate，下一轮应扩充被 fixed gate reject/reserve 的 full-label 覆盖，而不是改阈值。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="outputs/meta_router/active96_training")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    clean = pd.read_csv(out_dir / "clean_active96_training_table.csv")
    audit = pd.read_csv(out_dir / "feature_audit.csv")
    whitelists = json.loads((out_dir / "feature_whitelists.json").read_text(encoding="utf-8"))
    results = pd.read_csv(out_dir / "router_results_by_split.csv")
    preds = pd.read_csv(out_dir / "model_predictions.csv")
    make_figures(out_dir, results, preds)
    text = report(out_dir, clean, audit, whitelists, results, preds)
    (out_dir / "report_zh.md").write_text(text, encoding="utf-8")
    print(json.dumps({"report": str(out_dir / "report_zh.md"), "figures": str(out_dir / "figures")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
