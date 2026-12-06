#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import replay_selector_baselines_p0_20260705 as p0


P0_DIR = ROOT / "outputs" / "selector_baseline_p0_replay_20260705"
P1_DIR = ROOT / "outputs" / "selector_baseline_p1_regis1_20260705"
P2_DIR = ROOT / "outputs" / "selector_baseline_p2_full5_20260705"
P3_DIR = ROOT / "outputs" / "selector_baseline_p3_robustness_20260705"
STAMP = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def read_p0() -> dict[str, pd.DataFrame]:
    return {
        "registry": pd.read_csv(P0_DIR / "candidate_pool_registry.csv"),
        "features": pd.read_csv(P0_DIR / "selector_feature_table.csv"),
        "per_candidate": pd.read_csv(P0_DIR / "selector_replay_per_candidate.csv"),
        "per_task": pd.read_csv(P0_DIR / "selector_replay_per_task.csv"),
        "summary": pd.read_csv(P0_DIR / "selector_cost_accuracy_summary.csv"),
        "random_summary": pd.read_csv(P0_DIR / "random_topk_1000x_summary.csv"),
        "compliance": pd.read_csv(P0_DIR / "oracle_compliance_audit.csv"),
        "missing": pd.read_csv(P0_DIR / "missing_fields_report.csv"),
    }


def mkdirs(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(exist_ok=True)
    (path / "configs_snapshot").mkdir(exist_ok=True)


def task_common(row: pd.Series) -> dict[str, object]:
    return {
        "pool_id": row["pool_id"],
        "dataset": row["dataset"],
        "shot": int(row["shot"]),
        "split": row["split"],
    }


def reuse_status(row: pd.Series) -> str:
    ckpt20 = str(row.get("checkpoint_20ep_path", "")).strip()
    source = str(row.get("source_type", "")).strip()
    run_status = str(row.get("run_status", "")).strip()
    if run_status == "success" and ckpt20 and ckpt20.lower() != "nan":
        return "reused_existing_active_success"
    if "reconstructed" in source or "reconstructed" in run_status:
        return "reused_reconstructed_metric_evidence"
    return "reused_existing_metric_evidence"


def make_candidate_manifest(registry: pd.DataFrame, pools: list[str]) -> dict[str, object]:
    tasks = []
    for pool_id, g in registry[registry["pool_id"].isin(pools)].groupby("pool_id", sort=True):
        first = g.iloc[0]
        tasks.append(
            {
                "task_id": pool_id,
                "dataset": first["dataset"],
                "shot": int(first["shot"]),
                "regis": first["split"],
                "freeze_time": STAMP,
                "candidate_pool_size": int(len(g)),
                "candidate_family_policy": "reused from frozen active_5ep20ep candidate pool; current LiBRA/LFER method is not modified",
                "forbidden_selection_inputs": [
                    "final_HM",
                    "final_IoU",
                    "query_label",
                    "test_label",
                    "validation_metric",
                    "dataset_id_branch",
                    "split_id_branch",
                ],
                "candidates": [
                    {
                        "candidate_id": row["candidate_id"],
                        "family": row.get("family", ""),
                        "candidate": row.get("candidate", ""),
                        "config": row.get("config", ""),
                        "fixed_gate_decision": row.get("fixed_gate_decision", ""),
                        "short5_checkpoint": row.get("checkpoint_5ep_path", ""),
                        "full20_checkpoint": row.get("checkpoint_20ep_path", ""),
                        "status": reuse_status(row),
                        "run_status": row.get("run_status", ""),
                        "source_type": row.get("source_type", ""),
                    }
                    for _, row in g.iterrows()
                ],
            }
        )
    return {
        "created_at": STAMP,
        "scope": "P1 regis1 true-closure reuse audit" if len(pools) == 4 else "P2 full5 reuse audit",
        "method_frozen": True,
        "tasks": tasks,
    }


def make_frozen_selection(per_task: pd.DataFrame, pools: list[str]) -> dict[str, object]:
    records = []
    for pool_id, g in per_task[per_task["pool_id"].isin(pools)].groupby("pool_id", sort=True):
        selectors = []
        for _, row in g.sort_values("selector").iterrows():
            selectors.append(
                {
                    "selector": row["selector"],
                    "selected_candidates": [x for x in str(row.get("selected_candidate_ids", "")).split(";") if x and x != "nan"],
                    "top1_by_route_score": "" if pd.isna(row.get("top1_by_route_score")) else row.get("top1_by_route_score"),
                    "selected_count": int(row.get("selected_count", 0)),
                    "score_field": row.get("notes", ""),
                    "forbidden_inputs_used": bool(row.get("uses_final_metric_for_selection", False)),
                    "deployable": bool(row.get("deployable", False)),
                }
            )
        first = g.iloc[0]
        records.append(
            {
                "task_id": pool_id,
                "dataset": first["dataset"],
                "shot": int(first["shot"]),
                "split": first["split"],
                "selection_time": STAMP,
                "full_metric_available_at_selection": False,
                "retrospective_replay_from_frozen_records": True,
                "selectors": selectors,
            }
        )
    return {
        "created_at": STAMP,
        "selection_rule_frozen": True,
        "note": "Selections are replayed from frozen route-time fields. Exhaustive_Full_oracle is explicitly non-deployable.",
        "tasks": records,
    }


def comparison_summary(per_task: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (selector, shot, dataset), g in per_task.groupby(["selector", "shot", "dataset"], sort=True):
        route32 = p0.LOCAL_ROUTE32_BASELINE.get((int(shot), str(dataset)), np.nan)
        rows.append(
            {
                "selector": selector,
                "shot": int(shot),
                "dataset": dataset,
                "n_pools": int(len(g)),
                "mean_deployed_top1_HM": float(g["deployed_top1_HM"].mean()),
                "mean_selected_set_best_HM": float(g["selected_set_best_HM"].mean()),
                "mean_reference_HM": float(g["reference_HM"].mean()),
                "route32_local_baseline_HM": route32,
                "delta_deployed_top1_vs_route32": float(g["deployed_top1_HM"].mean() - route32),
                "delta_selected_set_upper_vs_route32": float(g["selected_set_best_HM"].mean() - route32),
                "mean_gap_deployed_top1_to_exhaustive_HM": float(g["gap_deployed_top1_to_exhaustive_HM"].mean()),
                "mean_gap_set_upper_to_exhaustive_HM": float(g["gap_set_upper_to_exhaustive_HM"].mean()),
                "total_deployable_gpu_hours": float(g["deployable_gpu_hours"].sum()),
                "total_exhaustive_gpu_hours": float(g["exhaustive_full_gpu_hours"].sum()),
                "saving_vs_exhaustive": 1.0 - float(g["deployable_gpu_hours"].sum()) / float(g["exhaustive_full_gpu_hours"].sum()),
                "mean_selected_count": float(g["selected_count"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_stage_report(path: Path, stage: str, comp: pd.DataFrame, reuse: pd.DataFrame) -> None:
    lfer = comp[comp["selector"].eq("LiBRA_LFER_fixed")].copy()
    lines = [f"# {stage} selector baseline report", "", f"生成时间：{STAMP}", ""]
    lines.append("## Scope")
    lines.append("- 当前 LiBRA/LFER 方法冻结；本阶段只补齐对比实验和复用审计，不改候选池、不改阈值。")
    lines.append("- `deployed_top1` 为不读 final HM/IoU 的可部署口径；`selected_set_best` 为事后集合上界，只作审计。")
    lines.append("")
    lines.append("## LiBRA/LFER")
    for _, row in lfer.sort_values(["shot", "dataset"]).iterrows():
        lines.append(
            f"- {int(row['shot'])}-shot {row['dataset']}: top1 HM={row['mean_deployed_top1_HM']:.4f}, "
            f"set-upper HM={row['mean_selected_set_best_HM']:.4f}, Route32={row['route32_local_baseline_HM']:.4f}, "
            f"top1 delta={row['delta_deployed_top1_vs_route32']:+.4f}, saving={row['saving_vs_exhaustive']*100:.1f}%."
        )
    lines.append("")
    lines.append("## Strong Selector Baselines")
    generic = comp[
        ~comp["selector"].isin(["LiBRA_LFER_fixed", "Exhaustive_Full_oracle", "RandomTopK_1000x_set_upper"])
    ].copy()
    for (shot, dataset), g in generic.groupby(["shot", "dataset"], sort=True):
        best = g.sort_values("mean_deployed_top1_HM", ascending=False).iloc[0]
        lrow = lfer[(lfer["shot"].eq(shot)) & (lfer["dataset"].eq(dataset))].iloc[0]
        lines.append(
            f"- {int(shot)}-shot {dataset}: best generic top1 = {best['selector']} "
            f"HM={best['mean_deployed_top1_HM']:.4f}; "
            f"LiBRA/LFER - best generic = {lrow['mean_deployed_top1_HM'] - best['mean_deployed_top1_HM']:+.4f}."
        )
    lines.append("")
    lines.append("## Exhaustive Gap")
    for _, row in lfer.sort_values(["shot", "dataset"]).iterrows():
        lines.append(
            f"- {int(row['shot'])}-shot {row['dataset']}: top1 gap to Exhaustive={row['mean_gap_deployed_top1_to_exhaustive_HM']:.4f}, "
            f"set-upper gap={row['mean_gap_set_upper_to_exhaustive_HM']:.4f}."
        )
    lines.append("")
    lines.append("## Reuse Audit")
    status_counts = reuse["reuse_status"].value_counts(dropna=False).to_dict()
    lines.append(f"- 复用状态分布：{status_counts}")
    if "checkpoint_20ep_exists" in reuse.columns:
        missing = reuse[~reuse["checkpoint_20ep_exists"].fillna(False)]
        if len(missing):
            lines.append(f"- full20 checkpoint 路径未统一可验证的记录数：{len(missing)}；这些记录只作为 `reused_reconstructed_metric_evidence` 或 metric-evidence audit 使用。")
    lines.append("")
    lines.append("## Decision")
    if stage.startswith("P1"):
        ok_route32 = int((lfer["delta_deployed_top1_vs_route32"] >= 0).sum())
        avg_saving = float(lfer["saving_vs_exhaustive"].mean()) if len(lfer) else np.nan
        lines.append(f"- P1 gate：LiBRA/LFER top1 高于 Route32 的 regis1 settings = {ok_route32}/{len(lfer)}；平均节省 = {avg_saving*100:.1f}%。")
        lines.append("- 结论：P1 不是无条件通过。1-shot ScanNet++ top1 与 1-shot ScanNet200 成本口径是主要弱点；后续 full5/P3 应作为审计补充，而不是宣称 P1 已强通过。")
    else:
        lines.append("- 本阶段使用 full5 已有证据做补齐审计；若论文主张部署效率，应优先引用 deployable top1 口径，并把 set-upper 标为 analysis-only。")
    (path / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_stage(path: Path, data: dict[str, pd.DataFrame], pools: list[str], stage: str) -> None:
    mkdirs(path)
    registry = data["registry"]
    features = data["features"]
    per_task = data["per_task"]
    per_candidate = data["per_candidate"]
    compliance = data["compliance"]
    reg = registry[registry["pool_id"].isin(pools)].copy()
    feat = features[features["pool_id"].isin(pools)].copy()
    task = per_task[per_task["pool_id"].isin(pools)].copy()
    cand = per_candidate[per_candidate["pool_id"].isin(pools)].copy()

    reuse = reg.copy()
    reuse["reuse_status"] = reuse.apply(reuse_status, axis=1)
    reuse["checkpoint_5ep_exists_or_recorded"] = reuse["checkpoint_5ep_path"].notna() & reuse["checkpoint_5ep_path"].astype(str).ne("")
    reuse["checkpoint_20ep_exists"] = reuse["checkpoint_20ep_path"].notna() & reuse["checkpoint_20ep_path"].astype(str).ne("")
    reuse["has_20ep_metric"] = reuse["candidate_HM_20ep"].notna()
    reuse["has_short5_cost"] = reuse["short_candidate_gpu_hours"].notna()
    reuse["has_full20_cost"] = reuse["full_candidate_gpu_hours"].notna()
    reuse["selection_fields_present"] = reuse["fixed_gate_decision"].notna()
    reuse.to_csv(path / ("reuse_audit_full5.csv" if "P2" in stage else "reuse_audit_regis1.csv"), index=False)

    run_manifest_cols = [
        "pool_id",
        "candidate_id",
        "dataset",
        "shot",
        "split",
        "family",
        "candidate",
        "config",
        "run_status",
        "source_type",
        "reuse_status",
        "checkpoint_5ep_path",
        "checkpoint_20ep_path",
        "log_path",
        "short_candidate_gpu_hours",
        "full_candidate_gpu_hours",
    ]
    reuse[[c for c in run_manifest_cols if c in reuse.columns]].to_csv(path / "run_manifest.csv", index=False)
    reuse[
        [
            "pool_id",
            "candidate_id",
            "dataset",
            "shot",
            "split",
            "short_candidate_gpu_hours",
            "full_candidate_gpu_hours",
            "reuse_status",
        ]
    ].to_csv(path / "gpu_hours.csv", index=False)
    feat.to_csv(path / "diagnostics_per_candidate.csv", index=False)
    reg.to_csv(path / "metrics_per_candidate.csv", index=False)
    task.to_csv(path / "metrics_per_selector.csv", index=False)
    comp = comparison_summary(task)
    comp.to_csv(path / "comparison_summary.csv", index=False)
    compliance.to_csv(path / "oracle_compliance_audit.csv", index=False)
    (path / "candidate_manifest_all.json").write_text(json.dumps(make_candidate_manifest(registry, pools), ensure_ascii=False, indent=2), encoding="utf-8")
    (path / "frozen_selection_all.json").write_text(json.dumps(make_frozen_selection(per_task, pools), ensure_ascii=False, indent=2), encoding="utf-8")
    write_stage_report(path, stage, comp, reuse)


def replay_threshold_free(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pool_id, g in df.groupby("pool_id", sort=True):
        lfer_k = max(1, int(g["fixed_gate_pass_bool"].sum()))
        selected = p0.top_rows(g, "score_libra_lfer", lfer_k)
        ids = selected["candidate_id"].astype(str).tolist()
        metrics = p0.selected_metrics(g, ids, ids[0] if ids else None)
        exhaustive_ids, exhaustive_top1 = p0.select_exhaustive(g, 0)
        exhaustive_hm = float(p0.selected_metrics(g, exhaustive_ids, exhaustive_top1)["selected_set_best_HM"])
        first = g.iloc[0]
        rows.append(
            {
                "pool_id": pool_id,
                "dataset": first["dataset"],
                "shot": int(first["shot"]),
                "split": first["split"],
                "k": lfer_k,
                "selected_candidate_ids": ";".join(ids),
                **metrics,
                "exhaustive_best_HM": exhaustive_hm,
                "gap_deployed_top1_to_exhaustive": exhaustive_hm - float(metrics["deployed_top1_HM"]),
                "gap_set_upper_to_exhaustive": exhaustive_hm - float(metrics["selected_set_best_HM"]),
            }
        )
    return pd.DataFrame(rows)


def replay_lfer_on_df(df: pd.DataFrame, selector_name: str) -> pd.DataFrame:
    _, per_task = p0.replay_selectors(df)
    out = per_task[per_task["selector"].eq("LiBRA_LFER_fixed")].copy()
    out["variant"] = selector_name
    return out


def build_p3(data: dict[str, pd.DataFrame]) -> None:
    mkdirs(P3_DIR)
    input_csv = P0_DIR / "input_snapshot" / "paired_5ep20ep_records_clean_remote_20260705.csv"
    df, _ = p0.load_and_prepare(input_csv, remote_host="")
    feature = data["features"]
    for col in [c for c in feature.columns if c.startswith("score_") or c.startswith("loss_")]:
        if col in feature.columns:
            df = df.drop(columns=[col], errors="ignore").merge(feature[["candidate_id", col]], on="candidate_id", how="left")
    df = p0.add_scores(df)

    same_cost = data["summary"][
        data["summary"]["selector"].isin(
            [
                "LiBRA_LFER_fixed",
                "EntropyOnly",
                "MarginOnly",
                "ConfidenceOnly",
                "InfoMax",
                "LossCurve",
                "RandomTopK_1000x_set_upper",
            ]
        )
    ].copy()
    same_cost.to_csv(P3_DIR / "same_cost_topk_summary.csv", index=False)
    replay_threshold_free(df).to_csv(P3_DIR / "threshold_free_bec_ranking.csv", index=False)

    leave_rows = []
    for family in sorted(df["family"].dropna().astype(str).unique()):
        sub = df[df["family"].astype(str) != family].copy()
        if sub["pool_id"].nunique() < df["pool_id"].nunique():
            continue
        leave_rows.append(replay_lfer_on_df(sub, f"leave_out_{family}"))
    if leave_rows:
        pd.concat(leave_rows, ignore_index=True).to_csv(P3_DIR / "leave_one_family_out.csv", index=False)
    else:
        pd.DataFrame().to_csv(P3_DIR / "leave_one_family_out.csv", index=False)

    rng = np.random.default_rng(20260705)
    neg_rows = []
    for variant in ["random_score", "shuffled_scores", "sign_flipped_flow"]:
        work = df.copy()
        if variant == "random_score":
            work["score_libra_lfer"] = rng.normal(size=len(work))
            work["fixed_gate_pass_bool"] = True
        elif variant == "shuffled_scores":
            work["score_libra_lfer"] = rng.permutation(work["score_libra_lfer"].to_numpy())
        elif variant == "sign_flipped_flow":
            for col in ["delta_novel_mass_5ep", "delta_entropy_5ep", "delta_abs_margin_5ep"]:
                work[col] = -pd.to_numeric(work[col], errors="coerce")
            work = p0.add_scores(work)
        replay = replay_threshold_free(work)
        replay["negative_control"] = variant
        neg_rows.append(replay)
    pd.concat(neg_rows, ignore_index=True).to_csv(P3_DIR / "negative_control_summary.csv", index=False)

    # Lightweight replay placeholders for post-2020 HPO baselines, using only frozen short-stage fields.
    data["per_task"][data["per_task"]["selector"].eq("LF_ASHA_Entropy")].assign(method_note="DEHB-lite not run as differential evolution; ASHA-style replay is the comparable small-K allocation proxy.").to_csv(P3_DIR / "dehb_lite_replay.csv", index=False)
    data["per_task"][data["per_task"]["selector"].eq("LF_PASHA_LossCurve")].assign(method_note="DyHPO-lite not learned because current task count is only 20; PASHA/loss-curve replay is reported as conservative dynamic-budget proxy.").to_csv(P3_DIR / "dyhpo_lite_leave_one_task.csv", index=False)

    report = f"""# P3 robustness replay report

生成时间：{STAMP}

本阶段只做 replay，不改当前 frozen LiBRA/LFER 方法。

已输出：
- `same_cost_topk_summary.csv`
- `threshold_free_bec_ranking.csv`
- `leave_one_family_out.csv`
- `negative_control_summary.csv`
- `dehb_lite_replay.csv`
- `dyhpo_lite_leave_one_task.csv`

注意：DEHB-lite / DyHPO-lite 在当前 20 个小候选池上只做 conservative replay placeholder，不训练新的 HPO 模型；这避免把小样本拟合伪装成强泛化结论。
"""
    (P3_DIR / "final_report.md").write_text(report, encoding="utf-8")


def main() -> int:
    data = read_p0()
    p1_pools = ["k5_scannet200_regis1", "k5_scannetpp_regis1", "k1_scannet200_regis1", "k1_scannetpp_regis1"]
    all_pools = sorted(data["registry"]["pool_id"].unique().tolist())
    build_stage(P1_DIR, data, p1_pools, "P1 regis1")
    build_stage(P2_DIR, data, all_pools, "P2 full5")
    build_p3(data)
    print(json.dumps({"p1": str(P1_DIR), "p2": str(P2_DIR), "p3": str(P3_DIR)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
