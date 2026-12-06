#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "paired_5ep20ep_records_clean_remote_20260705.csv"
DEFAULT_OUT = ROOT / "outputs" / "selector_baseline_p0_replay_20260705"
DEFAULT_META_AUG = ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "meta_candidates_augmented_remote_20260705.csv"
DEFAULT_QUERY_STATS = [
    ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "query_stats_shard0_remote_20260705.csv",
    ROOT / "outputs" / "selector_baseline_p0_replay_20260705" / "input_snapshot" / "query_stats_shard1_remote_20260705.csv",
]
RNG_SEED = 20260705
RANDOM_TRIALS = 1000

LOCAL_ROUTE32_BASELINE = {
    (1, "scannet200"): 0.3965,
    (1, "scannetpp"): 0.2878,
    (5, "scannet200"): 0.4242,
    (5, "scannetpp"): 0.3063,
}


NUMERIC_FEATURES = [
    "delta_novel_mass_5ep",
    "delta_entropy_5ep",
    "delta_abs_margin_5ep",
    "base_to_novel_ratio_5ep",
    "high_conf_base_flip_ratio_5ep",
    "disagreement_ratio_5ep",
    "candidate_HM_20ep",
    "candidate_Base_20ep",
    "candidate_Novel_20ep",
    "candidate_mIoU_20ep",
    "reference_HM",
    "reference_Base",
    "reference_Novel",
    "reference_mIoU",
    "short_candidate_gpu_hours",
    "full_candidate_gpu_hours",
]


def to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "activate", "pass"}


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def zscore(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    if values.notna().sum() == 0:
        return pd.Series(0.0, index=values.index)
    filled = values.fillna(values.median())
    std = float(filled.std(ddof=0))
    if not np.isfinite(std) or std < 1e-12:
        return pd.Series(0.0, index=values.index)
    return (filled - float(filled.mean())) / std


def zscore_by_pool(df: pd.DataFrame, values: pd.Series) -> pd.Series:
    out = pd.Series(0.0, index=df.index, dtype=float)
    for _, idx in df.groupby("pool_id").groups.items():
        out.loc[idx] = zscore(values.loc[idx])
    return out


def top_rows(g: pd.DataFrame, score_col: str, k: int) -> pd.DataFrame:
    k = max(0, min(int(k), len(g)))
    if k == 0:
        return g.iloc[0:0].copy()
    return g.sort_values([score_col, "candidate_id"], ascending=[False, True]).head(k).copy()


def fallback_row(pool_id: str, g: pd.DataFrame) -> dict[str, object]:
    first = g.iloc[0]
    return {
        "candidate_id": f"{pool_id}::reference_fallback",
        "family": "local_gfsvl_reference",
        "candidate": "local_gfsvl_reference",
        "HM": float(first["reference_HM"]),
        "Base": float(first["reference_Base"]) if pd.notna(first.get("reference_Base")) else np.nan,
        "Novel": float(first["reference_Novel"]) if pd.notna(first.get("reference_Novel")) else np.nan,
        "mIoU": float(first["reference_mIoU"]) if pd.notna(first.get("reference_mIoU")) else np.nan,
    }


def candidate_metric(row: pd.Series) -> dict[str, object]:
    return {
        "candidate_id": clean_text(row["candidate_id"]),
        "family": clean_text(row.get("family")),
        "candidate": clean_text(row.get("candidate")),
        "HM": float(row["candidate_HM_20ep"]),
        "Base": float(row["candidate_Base_20ep"]) if pd.notna(row.get("candidate_Base_20ep")) else np.nan,
        "Novel": float(row["candidate_Novel_20ep"]) if pd.notna(row.get("candidate_Novel_20ep")) else np.nan,
        "mIoU": float(row["candidate_mIoU_20ep"]) if pd.notna(row.get("candidate_mIoU_20ep")) else np.nan,
    }


def best_by_hm(items: list[dict[str, object]]) -> dict[str, object]:
    return max(items, key=lambda item: float(item["HM"]))


def selected_metrics(g: pd.DataFrame, selected_ids: list[str], top1_id: str | None) -> dict[str, object]:
    fallback = fallback_row(str(g["pool_id"].iloc[0]), g)
    selected = g[g["candidate_id"].astype(str).isin(selected_ids)].copy()
    if top1_id:
        top_match = g[g["candidate_id"].astype(str).eq(top1_id)]
        deployed = candidate_metric(top_match.iloc[0]) if not top_match.empty else fallback
    else:
        deployed = fallback
    upper_items = [fallback] + [candidate_metric(row) for _, row in selected.iterrows()]
    upper = best_by_hm(upper_items)
    return {
        "deployed_candidate_id": deployed["candidate_id"],
        "deployed_family": deployed["family"],
        "deployed_candidate": deployed["candidate"],
        "deployed_top1_HM": deployed["HM"],
        "deployed_top1_Base": deployed["Base"],
        "deployed_top1_Novel": deployed["Novel"],
        "deployed_top1_mIoU": deployed["mIoU"],
        "selected_set_best_candidate_id": upper["candidate_id"],
        "selected_set_best_HM": upper["HM"],
        "selected_set_best_Base": upper["Base"],
        "selected_set_best_Novel": upper["Novel"],
        "selected_set_best_mIoU": upper["mIoU"],
    }


def cost_for_selection(g: pd.DataFrame, selected_ids: list[str], include_short: bool = True) -> float:
    short = float(g["short_candidate_gpu_hours"].sum()) if include_short else 0.0
    selected = g[g["candidate_id"].astype(str).isin(selected_ids)]
    full = float(selected["full_candidate_gpu_hours"].sum()) if len(selected) else 0.0
    return short + full


def full_cost(g: pd.DataFrame) -> float:
    return float(g["full_candidate_gpu_hours"].sum())


def derive_short5_log_path(weight_path: object) -> str:
    path = clean_text(weight_path)
    if not path:
        return ""
    return re.sub(r"/model/[^/]+$", "/train.log", path)


REMOTE_LOSS_CODE = r"""
import json
import math
import os
import re
import sys

paths = __PATHS__
pat = re.compile(r"Train:\s*\[(\d+)/(\d+)\]\[(\d+)/(\d+)\].*?loss:\s*([0-9.eE+-]+)")
out = []
for path in paths:
    by_epoch = {}
    exists = os.path.isfile(path)
    if exists:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    m = pat.search(line)
                    if not m:
                        continue
                    epoch = int(m.group(1))
                    loss = float(m.group(5))
                    by_epoch.setdefault(epoch, []).append(loss)
        except OSError:
            exists = False
    row = {"short5_log_path": path, "log_exists": bool(exists), "loss_line_count": int(sum(len(v) for v in by_epoch.values()))}
    for epoch in range(1, 6):
        values = by_epoch.get(epoch, [])
        row[f"loss_ep{epoch}"] = sum(values) / len(values) if values else None
    vals = [row.get(f"loss_ep{epoch}") for epoch in range(1, 6)]
    vals = [v for v in vals if v is not None and math.isfinite(float(v))]
    if vals:
        row["loss_first"] = vals[0]
        row["loss_final"] = vals[-1]
        row["loss_delta_1_5"] = vals[0] - vals[-1]
        tail = vals[-3:]
        row["loss_tail_mean"] = sum(tail) / len(tail)
        if len(tail) >= 2:
            mean = row["loss_tail_mean"]
            row["loss_tail_std"] = (sum((v - mean) ** 2 for v in tail) / len(tail)) ** 0.5
        else:
            row["loss_tail_std"] = 0.0
    else:
        row["loss_first"] = None
        row["loss_final"] = None
        row["loss_delta_1_5"] = None
        row["loss_tail_mean"] = None
        row["loss_tail_std"] = None
    out.append(row)
print(json.dumps(out, ensure_ascii=False))
"""


def fetch_remote_loss_features(host: str, paths: list[str]) -> pd.DataFrame:
    unique = sorted({p for p in paths if p})
    if not unique:
        return pd.DataFrame()
    code = REMOTE_LOSS_CODE.replace("__PATHS__", repr(unique))
    proc = subprocess.run(["ssh", host, "python3 -"], input=code, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip() or f"ssh exited with {proc.returncode}")
    return pd.DataFrame(json.loads(proc.stdout))


def load_and_prepare(input_csv: Path, remote_host: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_csv)
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["candidate_id"] = df["candidate_id"].astype(str).str.strip()
    df["pool_id"] = df["pool_id"].astype(str).str.strip()
    df["dataset"] = df["dataset"].astype(str).str.strip()
    df["shot"] = pd.to_numeric(df["shot"], errors="coerce").astype(int)
    df["split"] = df["split"].astype(str).str.strip()
    df["fixed_gate_pass_bool"] = df["fixed_gate_pass"].map(to_bool)
    df["short5_log_path"] = df["checkpoint_5ep_path"].map(derive_short5_log_path)

    if DEFAULT_META_AUG.is_file():
        meta = pd.read_csv(DEFAULT_META_AUG)
        keep = [
            "candidate_id",
            "ref_base_win_ratio",
            "cand_base_win_ratio",
            "delta_base_win_ratio",
            "ref_novel_mass",
            "cand_novel_mass",
            "ref_entropy",
            "cand_entropy",
            "ref_abs_margin",
            "cand_abs_margin",
        ]
        keep = [c for c in keep if c in meta.columns]
        meta = meta[keep].dropna(subset=["candidate_id"]).drop_duplicates("candidate_id")
        df = df.merge(meta, on="candidate_id", how="left")

    query_frames = [pd.read_csv(p) for p in DEFAULT_QUERY_STATS if p.is_file()]
    if query_frames:
        query = pd.concat(query_frames, ignore_index=True)
        query = query.dropna(subset=["candidate_id"]).drop_duplicates("candidate_id")
        keep = [
            "candidate_id",
            "mean_max_probability_5e",
            "conditional_entropy_5e",
            "query_entropy_5e",
            "query_abs_margin_5e",
            "query_base_win_ratio_5e",
            "query_novel_mass_5e",
            "marginal_prediction_diversity_5e",
            "infomax_score_raw_5e",
            "status",
        ]
        keep = [c for c in keep if c in query.columns]
        query = query[keep].rename(columns={"status": "query_stats_status"})
        df = df.merge(query, on="candidate_id", how="left")

    missing_rows: list[dict[str, object]] = []
    required = ["candidate_HM_20ep", "reference_HM", "short_candidate_gpu_hours", "full_candidate_gpu_hours"]
    for col in required:
        n = int(df[col].isna().sum()) if col in df.columns else len(df)
        missing_rows.append({"feature_group": "core_required", "field": col, "missing_count": n, "status": "ok" if n == 0 else "missing"})

    legal_core = [
        "delta_novel_mass_5ep",
        "delta_entropy_5ep",
        "delta_abs_margin_5ep",
        "base_to_novel_ratio_5ep",
        "high_conf_base_flip_ratio_5ep",
        "disagreement_ratio_5ep",
    ]
    for col in legal_core:
        n = int(df[col].isna().sum()) if col in df.columns else len(df)
        missing_rows.append({"feature_group": "legal_probability_flow", "field": col, "missing_count": n, "status": "ok" if n == 0 else "partial"})

    if remote_host:
        loss_df = fetch_remote_loss_features(remote_host, df["short5_log_path"].tolist())
        if not loss_df.empty:
            df = df.merge(loss_df, on="short5_log_path", how="left")
    else:
        for col in ["log_exists", "loss_line_count", "loss_ep1", "loss_ep2", "loss_ep3", "loss_ep4", "loss_ep5", "loss_first", "loss_final", "loss_delta_1_5", "loss_tail_mean", "loss_tail_std"]:
            df[col] = np.nan

    for col in ["loss_ep1", "loss_ep2", "loss_ep3", "loss_ep4", "loss_ep5", "loss_final", "loss_delta_1_5", "loss_tail_mean", "loss_tail_std"]:
        n = int(df[col].isna().sum()) if col in df.columns else len(df)
        missing_rows.append({"feature_group": "loss_curve", "field": col, "missing_count": n, "status": "ok" if n == 0 else "partial"})
    for group, field in [
        ("confidence_only", "mean_max_probability_5e"),
        ("infomax", "conditional_entropy_5e"),
        ("infomax", "marginal_prediction_diversity_5e"),
        ("entropy_only", "query_entropy_5e"),
        ("meta_augmented", "cand_entropy"),
        ("meta_augmented", "cand_abs_margin"),
    ]:
        n = int(df[field].isna().sum()) if field in df.columns else len(df)
        missing_rows.append({"feature_group": group, "field": field, "missing_count": n, "status": "ok" if n == 0 else "partial_or_missing"})
    return df, pd.DataFrame(missing_rows)


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score_libra_lfer"] = (
        -pd.to_numeric(df["delta_novel_mass_5ep"], errors="coerce").fillna(0.0)
        - pd.to_numeric(df["delta_entropy_5ep"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["delta_abs_margin_5ep"], errors="coerce").fillna(0.0)
        - pd.to_numeric(df["base_to_novel_ratio_5ep"], errors="coerce").fillna(0.0)
        - pd.to_numeric(df["high_conf_base_flip_ratio_5ep"], errors="coerce").fillna(0.0)
        - 0.25 * pd.to_numeric(df["disagreement_ratio_5ep"], errors="coerce").fillna(0.0)
    )
    df["score_entropy"] = zscore_by_pool(df, -df["delta_entropy_5ep"])
    if "query_entropy_5e" in df.columns:
        df["score_entropy"] = zscore_by_pool(df, -df["query_entropy_5e"])
    df["score_margin"] = zscore_by_pool(df, df["delta_abs_margin_5ep"])
    if "query_abs_margin_5e" in df.columns:
        df["score_margin"] = zscore_by_pool(df, df["query_abs_margin_5e"])
    df["score_confidence"] = zscore_by_pool(df, df["mean_max_probability_5e"]) if "mean_max_probability_5e" in df.columns else np.nan
    if {"conditional_entropy_5e", "marginal_prediction_diversity_5e"}.issubset(df.columns):
        df["score_infomax"] = -zscore_by_pool(df, df["conditional_entropy_5e"]) + zscore_by_pool(df, df["marginal_prediction_diversity_5e"])
    else:
        df["score_infomax"] = np.nan
    df["score_entropy_margin"] = zscore_by_pool(df, -df["delta_entropy_5ep"]) + zscore_by_pool(df, df["delta_abs_margin_5ep"])
    df["score_losscurve"] = (
        -zscore_by_pool(df, df["loss_final"])
        - zscore_by_pool(df, df["loss_tail_mean"])
        + zscore_by_pool(df, df["loss_delta_1_5"])
        - zscore_by_pool(df, df["loss_tail_std"])
    )
    has_loss = df[["loss_final", "loss_tail_mean", "loss_delta_1_5", "loss_tail_std"]].notna().any(axis=1)
    df.loc[~has_loss, "score_losscurve"] = np.nan
    df["score_pasha"] = 0.5 * zscore_by_pool(df, df["score_losscurve"]) + 0.5 * zscore_by_pool(df, df["score_entropy_margin"])
    return df


@dataclass(frozen=True)
class SelectorSpec:
    name: str
    score_col: str
    selection_fn: Callable[[pd.DataFrame, int], tuple[list[str], str | None]]
    deployable: bool
    uses_final_metric_for_selection: bool
    notes: str


def select_lfer(g: pd.DataFrame, _: int) -> tuple[list[str], str | None]:
    selected = g[g["fixed_gate_pass_bool"]].copy()
    ids = selected["candidate_id"].astype(str).tolist()
    if selected.empty:
        return [], None
    top = selected.sort_values(["score_libra_lfer", "candidate_id"], ascending=[False, True]).iloc[0]
    return ids, str(top["candidate_id"])


def select_topk(score_col: str) -> Callable[[pd.DataFrame, int], tuple[list[str], str | None]]:
    def inner(g: pd.DataFrame, k: int) -> tuple[list[str], str | None]:
        scored = g[pd.to_numeric(g[score_col], errors="coerce").notna()].copy()
        if scored.empty:
            return [], None
        chosen = top_rows(scored, score_col, max(1, k))
        ids = chosen["candidate_id"].astype(str).tolist()
        return ids, ids[0] if ids else None

    return inner


def select_asha(g: pd.DataFrame, _: int) -> tuple[list[str], str | None]:
    keep = max(1, math.ceil(len(g) / 3.0))
    chosen = top_rows(g, "score_entropy_margin", keep)
    ids = chosen["candidate_id"].astype(str).tolist()
    return ids, ids[0] if ids else None


def select_pasha(g: pd.DataFrame, _: int) -> tuple[list[str], str | None]:
    scored = g[pd.to_numeric(g["score_pasha"], errors="coerce").notna()].copy()
    if scored.empty:
        return [], None
    ordered = scored.sort_values(["score_pasha", "candidate_id"], ascending=[False, True]).copy()
    values = ordered["score_pasha"].tolist()
    gap12 = values[0] - values[1] if len(values) >= 2 else float("inf")
    gap23 = values[1] - values[2] if len(values) >= 3 else float("inf")
    if gap12 >= 0.50:
        keep = 1
    elif gap23 >= 0.25:
        keep = 2
    else:
        keep = 3
    chosen = ordered.head(min(keep, len(ordered)))
    ids = chosen["candidate_id"].astype(str).tolist()
    return ids, ids[0] if ids else None


def select_exhaustive(g: pd.DataFrame, _: int) -> tuple[list[str], str | None]:
    ids = g["candidate_id"].astype(str).tolist()
    best_candidate = g.sort_values(["candidate_HM_20ep", "candidate_id"], ascending=[False, True]).iloc[0]
    fallback = fallback_row(str(g["pool_id"].iloc[0]), g)
    top1 = str(best_candidate["candidate_id"]) if float(best_candidate["candidate_HM_20ep"]) >= float(fallback["HM"]) else None
    return ids, top1


def selector_specs() -> list[SelectorSpec]:
    return [
        SelectorSpec("LiBRA_LFER_fixed", "score_libra_lfer", select_lfer, True, False, "Frozen fixed_gate_pass/ACTIVATE rule; no threshold changes in this replay."),
        SelectorSpec("Exhaustive_Full_oracle", "candidate_HM_20ep", select_exhaustive, False, True, "Oracle-like upper envelope; reads final HM and is not deployable."),
        SelectorSpec("EntropyOnly", "score_entropy", select_topk("score_entropy"), True, False, "Uses candidate query entropy from frozen short5 checkpoint when available; falls back to delta_entropy score only if absent."),
        SelectorSpec("MarginOnly", "score_margin", select_topk("score_margin"), True, False, "Uses delta_abs_margin_5ep only."),
        SelectorSpec("ConfidenceOnly", "score_confidence", select_topk("score_confidence"), True, False, "Uses mean max probability from unlabeled query forward pass."),
        SelectorSpec("InfoMax", "score_infomax", select_topk("score_infomax"), True, False, "Uses -conditional entropy + marginal prediction diversity from unlabeled query forward pass."),
        SelectorSpec("LossCurve", "score_losscurve", select_topk("score_losscurve"), True, False, "Uses parsed short5 train loss curve when logs are available."),
        SelectorSpec("LF_ASHA_Entropy", "score_entropy_margin", select_asha, True, False, "ASHA-style top ceil(K/3) promotion using entropy/margin flow score."),
        SelectorSpec("LF_PASHA_LossCurve", "score_pasha", select_pasha, True, False, "PASHA-style dynamic frontier using loss-curve and entropy/margin score."),
    ]


def libra_k_per_pool(df: pd.DataFrame) -> dict[str, int]:
    out = {}
    for pool_id, g in df.groupby("pool_id"):
        k = int(g["fixed_gate_pass_bool"].sum())
        out[str(pool_id)] = max(1, k)
    return out


def replay_selectors(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    k_map = libra_k_per_pool(df)
    per_task_rows: list[dict[str, object]] = []
    per_candidate_rows: list[dict[str, object]] = []
    for pool_id, g0 in df.groupby("pool_id", sort=True):
        g = g0.copy()
        exhaustive_ids, exhaustive_top1 = select_exhaustive(g, 0)
        exhaustive_metrics = selected_metrics(g, exhaustive_ids, exhaustive_top1)
        exhaustive_best_hm = float(exhaustive_metrics["selected_set_best_HM"])
        exhaustive_cost = full_cost(g)
        reference_hm = float(g["reference_HM"].iloc[0])
        common = {
            "pool_id": pool_id,
            "task_id": pool_id,
            "dataset": g["dataset"].iloc[0],
            "shot": int(g["shot"].iloc[0]),
            "split": g["split"].iloc[0],
            "pool_size": int(len(g)),
            "reference_HM": reference_hm,
            "exhaustive_best_HM": exhaustive_best_hm,
            "exhaustive_full_gpu_hours": exhaustive_cost,
            "lfer_selected_count": int(g["fixed_gate_pass_bool"].sum()),
        }
        for spec in selector_specs():
            selected_ids, top1_id = spec.selection_fn(g, k_map[pool_id])
            metrics = selected_metrics(g, selected_ids, top1_id)
            cost = full_cost(g) if spec.name == "Exhaustive_Full_oracle" else cost_for_selection(g, selected_ids, include_short=True)
            row = {
                **common,
                "selector": spec.name,
                "selected_candidate_ids": ";".join(selected_ids),
                "selected_count": int(len(selected_ids)),
                "top1_by_route_score": top1_id or "",
                "deployable": spec.deployable,
                "uses_final_metric_for_selection": spec.uses_final_metric_for_selection,
                "notes": spec.notes,
                "deployable_gpu_hours": cost,
                "saving_vs_exhaustive": 1.0 - cost / exhaustive_cost if exhaustive_cost > 0 else np.nan,
                **metrics,
            }
            row["gap_deployed_top1_to_exhaustive_HM"] = exhaustive_best_hm - float(row["deployed_top1_HM"])
            row["gap_set_upper_to_exhaustive_HM"] = exhaustive_best_hm - float(row["selected_set_best_HM"])
            row["delta_deployed_top1_vs_reference_HM"] = float(row["deployed_top1_HM"]) - reference_hm
            row["delta_set_upper_vs_reference_HM"] = float(row["selected_set_best_HM"]) - reference_hm
            per_task_rows.append(row)
            score_col = spec.score_col
            ranks = g[score_col].rank(method="first", ascending=False) if score_col in g else pd.Series(np.nan, index=g.index)
            for idx, cand in g.iterrows():
                per_candidate_rows.append(
                    {
                        "selector": spec.name,
                        "pool_id": pool_id,
                        "candidate_id": cand["candidate_id"],
                        "dataset": cand["dataset"],
                        "shot": int(cand["shot"]),
                        "split": cand["split"],
                        "family": cand.get("family", ""),
                        "candidate": cand.get("candidate", ""),
                        "score": cand.get(score_col, np.nan),
                        "rank_by_score": ranks.loc[idx] if idx in ranks.index else np.nan,
                        "selected": str(cand["candidate_id"]) in selected_ids,
                        "top1_by_route_score": str(cand["candidate_id"]) == (top1_id or ""),
                        "candidate_HM_20ep": cand["candidate_HM_20ep"],
                        "reference_HM": cand["reference_HM"],
                        "delta_HM_20ep": cand.get("delta_HM_20ep", np.nan),
                        "short_candidate_gpu_hours": cand["short_candidate_gpu_hours"],
                        "full_candidate_gpu_hours": cand["full_candidate_gpu_hours"],
                    }
                )
    return pd.DataFrame(per_candidate_rows), pd.DataFrame(per_task_rows)


def random_topk(df: pd.DataFrame, trials: int = RANDOM_TRIALS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RNG_SEED)
    k_map = libra_k_per_pool(df)
    task_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for pool_id, g in df.groupby("pool_id", sort=True):
        k = max(1, min(k_map[pool_id], len(g)))
        reference_hm = float(g["reference_HM"].iloc[0])
        exhaustive_ids, exhaustive_top1 = select_exhaustive(g, 0)
        exhaustive_best = float(selected_metrics(g, exhaustive_ids, exhaustive_top1)["selected_set_best_HM"])
        exhaustive_cost = full_cost(g)
        hms = []
        costs = []
        hit_best = []
        for trial in range(trials):
            chosen_idx = rng.choice(g.index.to_numpy(), size=k, replace=False)
            chosen = g.loc[chosen_idx]
            selected_ids = chosen["candidate_id"].astype(str).tolist()
            set_best = max([reference_hm] + chosen["candidate_HM_20ep"].astype(float).tolist())
            cost = cost_for_selection(g, selected_ids, include_short=True)
            hms.append(set_best)
            costs.append(cost)
            hit_best.append(abs(set_best - exhaustive_best) < 1e-12)
            task_rows.append(
                {
                    "selector": "RandomTopK_1000x_set_upper",
                    "pool_id": pool_id,
                    "trial": trial,
                    "dataset": g["dataset"].iloc[0],
                    "shot": int(g["shot"].iloc[0]),
                    "split": g["split"].iloc[0],
                    "k": k,
                    "selected_candidate_ids": ";".join(selected_ids),
                    "selected_set_best_HM": set_best,
                    "reference_HM": reference_hm,
                    "exhaustive_best_HM": exhaustive_best,
                    "deployable_gpu_hours": cost,
                    "saving_vs_exhaustive": 1.0 - cost / exhaustive_cost if exhaustive_cost else np.nan,
                    "hit_exhaustive_best": bool(hit_best[-1]),
                }
            )
        summary_rows.append(
            {
                "selector": "RandomTopK_1000x_set_upper",
                "pool_id": pool_id,
                "dataset": g["dataset"].iloc[0],
                "shot": int(g["shot"].iloc[0]),
                "split": g["split"].iloc[0],
                "k": k,
                "random_mean_HM": float(np.mean(hms)),
                "random_std_HM": float(np.std(hms, ddof=0)),
                "random_p05_HM": float(np.quantile(hms, 0.05)),
                "random_p50_HM": float(np.quantile(hms, 0.50)),
                "random_p95_HM": float(np.quantile(hms, 0.95)),
                "random_best_hit_rate": float(np.mean(hit_best)),
                "random_mean_gpu_hours": float(np.mean(costs)),
                "reference_HM": reference_hm,
                "exhaustive_best_HM": exhaustive_best,
                "random_mean_gap_to_exhaustive": exhaustive_best - float(np.mean(hms)),
            }
        )
    return pd.DataFrame(task_rows), pd.DataFrame(summary_rows)


def summarize_cost_accuracy(per_task: pd.DataFrame, random_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (selector, shot, dataset), g in per_task.groupby(["selector", "shot", "dataset"], sort=True):
        route32 = LOCAL_ROUTE32_BASELINE.get((int(shot), str(dataset)), np.nan)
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
                "delta_deployed_top1_vs_reference": float((g["deployed_top1_HM"] - g["reference_HM"]).mean()),
                "delta_set_upper_vs_reference": float((g["selected_set_best_HM"] - g["reference_HM"]).mean()),
                "delta_deployed_top1_vs_route32": float(g["deployed_top1_HM"].mean() - route32) if pd.notna(route32) else np.nan,
                "delta_set_upper_vs_route32": float(g["selected_set_best_HM"].mean() - route32) if pd.notna(route32) else np.nan,
                "mean_gap_deployed_top1_to_exhaustive_HM": float(g["gap_deployed_top1_to_exhaustive_HM"].mean()),
                "mean_gap_set_upper_to_exhaustive_HM": float(g["gap_set_upper_to_exhaustive_HM"].mean()),
                "total_deployable_gpu_hours": float(g["deployable_gpu_hours"].sum()),
                "total_exhaustive_gpu_hours": float(g["exhaustive_full_gpu_hours"].sum()),
                "saving_vs_exhaustive": 1.0 - float(g["deployable_gpu_hours"].sum()) / float(g["exhaustive_full_gpu_hours"].sum()),
                "mean_selected_count": float(g["selected_count"].mean()),
                "pools_deployed_top1_above_reference": int((g["deployed_top1_HM"] >= g["reference_HM"]).sum()),
                "pools_set_upper_above_reference": int((g["selected_set_best_HM"] >= g["reference_HM"]).sum()),
            }
        )
    for (shot, dataset), g in random_summary.groupby(["shot", "dataset"], sort=True):
        route32 = LOCAL_ROUTE32_BASELINE.get((int(shot), str(dataset)), np.nan)
        rows.append(
            {
                "selector": "RandomTopK_1000x_set_upper",
                "shot": int(shot),
                "dataset": dataset,
                "n_pools": int(len(g)),
                "mean_deployed_top1_HM": np.nan,
                "mean_selected_set_best_HM": float(g["random_mean_HM"].mean()),
                "mean_reference_HM": float(g["reference_HM"].mean()),
                "route32_local_baseline_HM": route32,
                "delta_deployed_top1_vs_reference": np.nan,
                "delta_set_upper_vs_reference": float((g["random_mean_HM"] - g["reference_HM"]).mean()),
                "delta_deployed_top1_vs_route32": np.nan,
                "delta_set_upper_vs_route32": float(g["random_mean_HM"].mean() - route32) if pd.notna(route32) else np.nan,
                "mean_gap_deployed_top1_to_exhaustive_HM": np.nan,
                "mean_gap_set_upper_to_exhaustive_HM": float(g["random_mean_gap_to_exhaustive"].mean()),
                "total_deployable_gpu_hours": float(g["random_mean_gpu_hours"].sum()),
                "total_exhaustive_gpu_hours": np.nan,
                "saving_vs_exhaustive": np.nan,
                "mean_selected_count": float(g["k"].mean()),
                "pools_deployed_top1_above_reference": np.nan,
                "pools_set_upper_above_reference": np.nan,
            }
        )
    return pd.DataFrame(rows)


def compliance_table() -> pd.DataFrame:
    rows = []
    for spec in selector_specs():
        rows.append(
            {
                "selector": spec.name,
                "selection_uses_final_HM_or_IoU": spec.uses_final_metric_for_selection,
                "selection_uses_query_or_test_label": False,
                "selection_uses_validation_metric": False,
                "selection_uses_dataset_id_branch": False,
                "selection_uses_split_id_branch": False,
                "uses_standard_support_labels": True,
                "selection_is_deployable": spec.deployable,
                "reported_selected_set_upper_uses_final_HM_after_selection": True,
                "notes": spec.notes,
            }
        )
    rows.extend(
        [
            {
                "selector": "RandomTopK_1000x_set_upper",
                "selection_uses_final_HM_or_IoU": False,
                "selection_uses_query_or_test_label": False,
                "selection_uses_validation_metric": False,
                "selection_uses_dataset_id_branch": False,
                "selection_uses_split_id_branch": False,
                "uses_standard_support_labels": False,
                "selection_is_deployable": True,
                "reported_selected_set_upper_uses_final_HM_after_selection": True,
                "notes": "Random selection is deployable as a control; the set-upper HM is an audit value after training selected candidates.",
            },
        ]
    )
    return pd.DataFrame(rows)


def write_report(out_dir: Path, df: pd.DataFrame, per_task: pd.DataFrame, summary: pd.DataFrame, missing: pd.DataFrame, random_summary: pd.DataFrame) -> None:
    lfer = summary[summary["selector"].eq("LiBRA_LFER_fixed")].copy()
    comp_lines = []
    for _, row in lfer.sort_values(["shot", "dataset"]).iterrows():
        comp_lines.append(
            f"- {int(row['shot'])}-shot {row['dataset']}: deployed_top1 HM={row['mean_deployed_top1_HM']:.4f}, "
            f"set_upper HM={row['mean_selected_set_best_HM']:.4f}, Route32={row['route32_local_baseline_HM']:.4f}, "
            f"deployed delta={row['delta_deployed_top1_vs_route32']:+.4f}, saving={row['saving_vs_exhaustive']*100:.1f}%."
        )
    no_diag = (
        df.groupby("pool_id")["fixed_gate_decision"]
        .apply(lambda s: int((s.astype(str).str.upper() == "NO_DIAGNOSTIC").all()))
        .reset_index(name="all_no_diagnostic")
    )
    no_diag_pools = no_diag[no_diag["all_no_diagnostic"].eq(1)]["pool_id"].tolist()
    loss_missing = int(missing[(missing["feature_group"].eq("loss_curve")) & (missing["field"].eq("loss_final"))]["missing_count"].iloc[0])
    conf_missing = int(missing[(missing["feature_group"].eq("confidence_only")) & (missing["field"].eq("mean_max_probability_5e"))]["missing_count"].iloc[0])
    infomax_missing = int(missing[(missing["feature_group"].eq("infomax")) & (missing["field"].eq("marginal_prediction_diversity_5e"))]["missing_count"].iloc[0])
    random_join = lfer[["shot", "dataset", "mean_selected_set_best_HM"]].merge(
        summary[summary["selector"].eq("RandomTopK_1000x_set_upper")][["shot", "dataset", "mean_selected_set_best_HM"]],
        on=["shot", "dataset"],
        how="left",
        suffixes=("_lfer", "_random"),
    )
    random_lines = []
    for _, row in random_join.iterrows():
        if pd.notna(row.get("mean_selected_set_best_HM_random")):
            random_lines.append(
                f"- {int(row['shot'])}-shot {row['dataset']}: LiBRA set_upper - RandomTopK mean = "
                f"{row['mean_selected_set_best_HM_lfer'] - row['mean_selected_set_best_HM_random']:+.4f}."
            )
    text = f"""# P0 selector baseline replay report

生成时间：2026-07-05

## Scope
- 输入：`{out_dir / 'input_snapshot' / Path(DEFAULT_INPUT).name}`
- 候选行数：{len(df)}
- candidate pool：{df['pool_id'].nunique()} 个；覆盖 ScanNet200 / ScanNet++、1-shot / 5-shot、regis1-regis5。
- 本阶段只做离线 replay，不启动 GPU 训练；当前方法保持冻结，不修改阈值或候选池。

## Frozen LiBRA/LFER Summary
{chr(10).join(comp_lines)}

说明：这里的 `reference_HM` 是当前 frozen pipeline 在对应 pool 的 fallback/reference 结果，不等同于 Route32 local GFS-VL baseline。Route32 只作为本地原流程 baseline 对照列。

## Random Control
{chr(10).join(random_lines)}

## Diagnostic Completeness
- `fixed_gate_decision` 全为 `NO_DIAGNOSTIC` 的 pool 数：{len(no_diag_pools)}。
- 这些 pool 会触发 LiBRA/LFER reference fallback，或只能作为缺诊断审计：{'; '.join(no_diag_pools) if no_diag_pools else 'none'}。
- LossCurve 从 short5 train log 解析；`loss_final` 缺失行数：{loss_missing}/{len(df)}。
- ConfidenceOnly / InfoMax 由补充的 short5 unlabeled-query forward 统计得到；`mean_max_probability_5e` 缺失 {conf_missing}/{len(df)}，`marginal_prediction_diversity_5e` 缺失 {infomax_missing}/{len(df)}。

## Interpretation
- `deployed_top1` 是真正不读取 final HM/IoU 的可部署 top1 选择。
- `selected_set_upper` 是训练被选集合后，事后用 final HM 取集合内最好候选的审计上界；它不能直接当作部署选择规则，也不能替代 frozen selector 主结果。
- Exhaustive-Full 是 oracle-like upper envelope，用 final HM 选最好候选，只作为成本/精度上界。
- 本轮 P0 的严格结论是：5-shot fallback/reference 很稳，但 1-shot ScanNet++ 的 frozen top1 选择弱于 Route32；RandomTopK 的 set-upper 在若干设置上接近或略高，说明后续 P1/P2 必须把 Random/ASHA/PASHA 作为强 baseline 保留，而不是只作为陪跑。

## Outputs
- `candidate_pool_registry.csv`
- `selector_feature_table.csv`
- `selector_replay_per_candidate.csv`
- `selector_replay_per_task.csv`
- `random_topk_1000x_summary.csv`
- `selector_cost_accuracy_summary.csv`
- `oracle_compliance_audit.csv`
- `missing_fields_report.csv`
"""
    (out_dir / "final_report.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="P0 offline replay for 2020+ selector baselines.")
    parser.add_argument("--input-csv", default=str(DEFAULT_INPUT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--remote-host", default="", help="SSH host used to parse short5 train logs for LossCurve.")
    parser.add_argument("--random-trials", type=int, default=RANDOM_TRIALS)
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "input_snapshot").mkdir(exist_ok=True)
    df, missing = load_and_prepare(input_csv, args.remote_host)
    df = add_scores(df)

    registry_cols = [
        "pool_id",
        "candidate_id",
        "dataset",
        "shot",
        "split",
        "family",
        "candidate",
        "config",
        "fixed_gate_decision",
        "fixed_gate_pass",
        "candidate_HM_20ep",
        "candidate_Base_20ep",
        "candidate_Novel_20ep",
        "candidate_mIoU_20ep",
        "candidate_metric_source",
        "reference_HM",
        "reference_Base",
        "reference_Novel",
        "reference_mIoU",
        "reference_metric_source",
        "short_candidate_gpu_hours",
        "full_candidate_gpu_hours",
        "run_status",
        "source_type",
        "usable_for_5ep20ep",
        "checkpoint_5ep_path",
        "checkpoint_20ep_path",
        "log_path",
        "short5_log_path",
        "log_exists",
        "loss_line_count",
    ]
    df[[c for c in registry_cols if c in df.columns]].to_csv(out_dir / "candidate_pool_registry.csv", index=False)

    feature_cols = [
        "pool_id",
        "candidate_id",
        "dataset",
        "shot",
        "split",
        "delta_novel_mass_5ep",
        "delta_entropy_5ep",
        "delta_abs_margin_5ep",
        "base_to_novel_ratio_5ep",
        "high_conf_base_flip_ratio_5ep",
        "disagreement_ratio_5ep",
        "loss_ep1",
        "loss_ep2",
        "loss_ep3",
        "loss_ep4",
        "loss_ep5",
        "loss_final",
        "loss_delta_1_5",
        "loss_tail_mean",
        "loss_tail_std",
        "score_libra_lfer",
        "score_entropy",
        "score_margin",
        "score_entropy_margin",
        "score_losscurve",
        "score_pasha",
    ]
    df[[c for c in feature_cols if c in df.columns]].to_csv(out_dir / "selector_feature_table.csv", index=False)

    per_candidate, per_task = replay_selectors(df)
    random_trials, random_summary = random_topk(df, args.random_trials)
    summary = summarize_cost_accuracy(per_task, random_summary)
    compliance = compliance_table()

    per_candidate.to_csv(out_dir / "selector_replay_per_candidate.csv", index=False)
    per_task.to_csv(out_dir / "selector_replay_per_task.csv", index=False)
    random_trials.to_csv(out_dir / "random_topk_1000x_trials.csv", index=False)
    random_summary.to_csv(out_dir / "random_topk_1000x_summary.csv", index=False)
    summary.to_csv(out_dir / "selector_cost_accuracy_summary.csv", index=False)
    compliance.to_csv(out_dir / "oracle_compliance_audit.csv", index=False)
    missing.to_csv(out_dir / "missing_fields_report.csv", index=False)
    write_report(out_dir, df, per_task, summary, missing, random_summary)
    print(json.dumps({"out_dir": str(out_dir), "rows": len(df), "pools": int(df["pool_id"].nunique())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
