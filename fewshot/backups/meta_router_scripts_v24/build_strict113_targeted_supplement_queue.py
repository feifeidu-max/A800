#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

TARGET_POOLS = {
    "k1_scannetpp_regis1",
    "k1_scannetpp_regis4",
    "k1_scannetpp_regis5",
    "k5_scannetpp_regis1",
    "k5_scannetpp_regis5",
    "k1_scannet200_regis1",
    "k1_scannet200_regis3",
    "k1_scannet200_regis4",
}

RESCUE_ALLOWLIST = {"background_cap_only", "expansion_cap", "reference_form"}
RESERVE_ONLY = {"classwise_calibration"}
F1 = [
    "delta_novel_mass_5ep",
    "delta_entropy_5ep",
    "delta_abs_margin_5ep",
    "base_to_novel_ratio_5ep",
    "high_conf_base_flip_ratio_5ep",
    "disagreement_ratio_5ep",
]


def read_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path)
    return pd.DataFrame()


def to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def fixed_active(df: pd.DataFrame) -> pd.Series:
    if "fixed_gate_pass" in df.columns:
        return to_bool(df["fixed_gate_pass"])
    return df["fixed_gate_decision"].astype(str).str.upper().isin(["ACTIVATE", "PASS", "FULL"])


def norm_num(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    lo, hi = x.quantile(0.05), x.quantile(0.95)
    if pd.isna(lo) or pd.isna(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(0.0, index=s.index)
    return ((x - lo) / (hi - lo)).clip(0, 1).fillna(0)


def summarize_current(qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = qc.copy()
    df["_fixed_active"] = fixed_active(df)
    df["_nonpass"] = ~df["_fixed_active"]
    df["_pos"] = pd.to_numeric(df["utility_20ep"], errors="coerce") > 0
    df["_low_base_drop"] = pd.to_numeric(df["base_drop_20ep"], errors="coerce").fillna(999) <= 0.003
    df["_hard_negative"] = (
        df["_nonpass"]
        & (pd.to_numeric(df["utility_20ep"], errors="coerce").fillna(0) <= 0)
        & (pd.to_numeric(df["base_drop_20ep"], errors="coerce").fillna(0) >= 0.003)
    )
    pool_rows = []
    for pool, g in df.groupby("pool_id"):
        nonpass = g[g["_nonpass"]]
        row = {
            "pool_id": pool,
            "dataset": g["dataset"].mode().iloc[0] if "dataset" in g else "",
            "shot": g["shot"].mode().iloc[0] if "shot" in g else "",
            "regis": g["regis"].mode().iloc[0] if "regis" in g else "",
            "n": int(len(g)),
            "fixed_active_n": int(g["_fixed_active"].sum()),
            "nonpass_n": int(nonpass.shape[0]),
            "nonpass_positive_n": int((nonpass["_pos"]).sum()),
            "nonpass_low_base_positive_n": int((nonpass["_pos"] & nonpass["_low_base_drop"]).sum()),
            "hard_negative_n": int(g["_hard_negative"].sum()),
            "mean_utility": float(pd.to_numeric(g["utility_20ep"], errors="coerce").mean()),
            "best_utility": float(pd.to_numeric(g["utility_20ep"], errors="coerce").max()),
            "mean_base_drop": float(pd.to_numeric(g["base_drop_20ep"], errors="coerce").mean()),
            "target_pool": pool in TARGET_POOLS,
        }
        pool_rows.append(row)
    pools = pd.DataFrame(pool_rows).sort_values(
        ["target_pool", "nonpass_low_base_positive_n", "nonpass_positive_n", "best_utility"],
        ascending=[False, False, False, False],
    )

    fam = (
        df.groupby("family")
        .agg(
            n=("candidate_id", "size"),
            positive_n=("_pos", "sum"),
            nonpass_positive_n=("_pos", lambda s: int((s & df.loc[s.index, "_nonpass"]).sum())),
            low_base_positive_n=("_low_base_drop", lambda s: int((s & df.loc[s.index, "_pos"]).sum())),
            hard_negative_n=("_hard_negative", "sum"),
            mean_utility=("utility_20ep", "mean"),
            mean_base_drop=("base_drop_20ep", "mean"),
            best_utility=("utility_20ep", "max"),
        )
        .reset_index()
    )
    fam["routing_role"] = np.where(
        fam["family"].isin(RESCUE_ALLOWLIST),
        "rescue_allowlist",
        np.where(fam["family"].isin(RESERVE_ONLY), "reserve_only_by_default", "coverage_only"),
    )
    fam = fam.sort_values(["routing_role", "low_base_positive_n", "mean_base_drop"], ascending=[True, False, True])
    return pools, fam


def score_pending(queue: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    if queue.empty:
        return queue
    done = set(qc.get("candidate_id", pd.Series(dtype=str)).astype(str))
    done_base = {x.split("__strictrep")[0] for x in done}
    q = queue.copy()
    q["base_candidate_id"] = q["source_candidate_id"].fillna(q["candidate_id"]).astype(str).str.replace(
        r"__strictrep\d+$", "", regex=True
    )
    q = q[~q["candidate_id"].astype(str).isin(done)].copy()
    q = q[~q["base_candidate_id"].isin(done_base) | (pd.to_numeric(q.get("replicate_index", 0), errors="coerce").fillna(0) > 0)].copy()
    if q.empty:
        return q

    q["_target_pool"] = q["pool_id"].astype(str).isin(TARGET_POOLS)
    q["_allow_family"] = q["family"].astype(str).isin(RESCUE_ALLOWLIST)
    q["_reserve_family"] = q["family"].astype(str).isin(RESERVE_ONLY)
    q["_nonpass"] = q["fixed_gate_decision"].astype(str).str.upper().isin(["REJECT", "RESERVE", "NO_DIAGNOSTIC"])
    q["_reject_reserve"] = q["fixed_gate_decision"].astype(str).str.upper().isin(["REJECT", "RESERVE"])
    q["_near_boundary"] = pd.to_numeric(q.get("boundary_violation_count", 0), errors="coerce").fillna(0).between(1, 2)
    q["_score"] = 0.0
    q["_score"] += q["_target_pool"].astype(float) * 2.0
    q["_score"] += q["_allow_family"].astype(float) * 0.9
    q["_score"] += q["_reject_reserve"].astype(float) * 0.7
    q["_score"] += q["_near_boundary"].astype(float) * 0.4
    q["_score"] += norm_num(q.get("learned_score", pd.Series(0, index=q.index))) * 0.5
    q["_score"] += norm_num(q.get("learned_p_improve", pd.Series(0, index=q.index))) * 0.4
    q["_score"] += norm_num(q.get("learned_uncertainty", pd.Series(0, index=q.index))) * 0.2
    q["_score"] -= q["_reserve_family"].astype(float) * 0.45

    reasons = []
    for _, r in q.iterrows():
        bits = []
        if r["_target_pool"]:
            bits.append("target no-pass/low-base-positive pool")
        if r["_allow_family"]:
            bits.append("rescue allowlist family")
        if r["_reserve_family"]:
            bits.append("classwise reserve-only hard negative/control")
        if r["_reject_reserve"]:
            bits.append("fixed gate reject/reserve")
        if r["_near_boundary"]:
            bits.append("near fixed boundary")
        if not bits:
            bits.append("coverage/hard-negative balance")
        reasons.append("; ".join(bits))
    q["targeted_reason"] = reasons
    q["recommended_role"] = np.where(
        q["_reserve_family"],
        "hard_negative_or_reserve_control",
        np.where(q["_allow_family"] & q["_target_pool"], "rescue_positive_neighborhood", "coverage_balance"),
    )
    q = q.sort_values(["_score", "_target_pool", "_allow_family", "dataset", "shot", "pool_id"], ascending=[False, False, False, True, True, True])
    q["targeted_rank"] = np.arange(1, len(q) + 1)
    keep = [
        "targeted_rank",
        "candidate_id",
        "source_candidate_id",
        "base_candidate_id",
        "pool_id",
        "dataset",
        "shot",
        "regis",
        "family",
        "fixed_gate_decision",
        "learned_score",
        "learned_p_improve",
        "learned_uncertainty",
        "boundary_violation_count",
        "queue_priority_score",
        "_score",
        "recommended_role",
        "targeted_reason",
        "config",
        "reference_checkpoint",
    ]
    return q[[c for c in keep if c in q.columns]].rename(columns={"_score": "targeted_priority_score"})


def write_report(out: Path, qc: pd.DataFrame, pools: pd.DataFrame, fam: pd.DataFrame, pending: pd.DataFrame) -> None:
    active = fixed_active(qc)
    pos = pd.to_numeric(qc["utility_20ep"], errors="coerce") > 0
    nonpass_pos = int(((~active) & pos).sum())
    target_pending = int(pending["pool_id"].astype(str).isin(TARGET_POOLS).sum()) if not pending.empty else 0
    lines = [
        "# strict113 targeted supplement plan",
        "",
        "本文件只做数据补充队列规划，不启动 segmentation 训练。",
        "",
        "## 当前数据诊断",
        f"- QC-pass strict active rows: {len(qc)}。",
        f"- fixed gate active rows: {int(active.sum())}；non-active rows: {int((~active).sum())}。",
        f"- utility>0 rows: {int(pos.sum())}；其中 fixed gate non-active positive rows: {nonpass_pos}。",
        f"- 目标补充池: {', '.join(sorted(TARGET_POOLS))}。",
        "",
        "## 补充原则",
        "- 优先补 no-pass 但低 base-drop 的正收益候选周边。",
        "- 同一批中必须加入 hard negatives，尤其同 pool 或同 family 的负收益/高 base-drop 候选。",
        "- background_cap_only、expansion_cap、reference_form 作为 rescue allowlist 主力。",
        "- classwise_calibration 默认作为 reserve-only 或 hard-negative/control，不作为普通 rescue 主力。",
        "",
        "## 队列输出",
        f"- pending targeted candidates: {len(pending)}。",
        f"- candidates from target pools: {target_pending}。",
        "- 该队列只使用 route-time diagnostics、fixed-gate decision、learned score/uncertainty 与 metadata 排序；不使用未完成候选的 final metrics。",
        "",
        "## 最高优先级 pool 摘要",
    ]
    show = pools.head(12)
    lines.append(show.to_markdown(index=False))
    lines.extend(["", "## family 摘要", fam.to_markdown(index=False), ""])
    (out / "targeted_supplement_report_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--qc", type=Path, default=Path("outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv"))
    ap.add_argument("--queue", type=Path, default=Path("outputs/meta_router/strict_active_200/strict_active_200_queue.csv"))
    ap.add_argument("--reserve", type=Path, default=Path("outputs/meta_router/strict_active_200/strict_active_200_reserve_queue.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/strict113_targeted_supplement_v1"))
    args = ap.parse_args()

    root = args.root.resolve()
    out = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    qc = read_csv(root / args.qc)
    if qc.empty:
        raise SystemExit(f"missing qc table: {root / args.qc}")
    pools, fam = summarize_current(qc)
    queue = read_csv(root / args.queue)
    reserve = read_csv(root / args.reserve)
    queue["queue_source"] = "primary" if not queue.empty else ""
    reserve["queue_source"] = "reserve" if not reserve.empty else ""
    pending = score_pending(pd.concat([queue, reserve], ignore_index=True, sort=False), qc)

    pools.to_csv(out / "target_pool_diagnosis.csv", index=False)
    fam.to_csv(out / "family_strategy_summary.csv", index=False)
    pending.to_csv(out / "targeted_supplement_queue.csv", index=False)
    manifest = {
        "qc_rows": int(len(qc)),
        "target_pools": sorted(TARGET_POOLS),
        "pending_rows": int(len(pending)),
        "route_time_priority_only": True,
        "output_dir": str(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(out, qc, pools, fam, pending)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
