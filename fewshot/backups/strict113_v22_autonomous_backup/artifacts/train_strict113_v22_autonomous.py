#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, QuantileRegressor, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


SEED = 59009
RNG = np.random.default_rng(SEED)

OUTER_PROTOCOLS = [
    ("leave-one-registration-out", "split", 4),
    ("leave-one-dataset-out", "dataset", 4),
    ("leave-one-family-out", "family", 4),
    ("leave-one-shot-out", "shot", 4),
    ("leave-one-pool-out", "pool_id", 2),
]
PRIMARY_PROTOCOLS = [
    "leave-one-registration-out",
    "leave-one-dataset-out",
    "leave-one-family-out",
    "leave-one-shot-out",
    "leave-one-pool-out",
]

F1 = [
    "delta_novel_mass_5ep",
    "delta_entropy_5ep",
    "delta_abs_margin_5ep",
    "base_to_novel_ratio_5ep",
    "high_conf_base_flip_ratio_5ep",
    "disagreement_ratio_5ep",
]

FORBIDDEN = {
    "dataset",
    "split",
    "regis",
    "pool_id",
    "candidate_id",
    "base_candidate_id",
    "candidate",
    "config",
    "source_candidate_id",
    "source_type",
    "queue_role",
    "queue_rank",
    "queue_reason",
    "notes",
    "reference_checkpoint",
    "reference_log",
    "checkpoint_5ep_path",
    "checkpoint_20ep_path",
    "log_path",
    "reference_metric_path",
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
    "delta_HM_20ep",
    "base_drop_20ep",
    "utility_20ep",
    "budget_tier_label",
    "y_improve_20ep",
    "rescue_utility_gain",
    "qcore",
    "fixed_gate_pass",
    "fixed_gate_decision",
    "learned_score",
    "learned_p_improve",
    "learned_uncertainty",
    "utility_rank_in_pool",
    "recommended_gpu",
    "recommended_batch_id",
    "repair_action",
    "failure_reason",
    "run_status",
    "train_eligibility",
    "strict_active_pair",
    "usable_for_5ep20ep",
    "available",
    "sampled_points",
    "feat_complete",
    "label_complete",
    "short_candidate_gpu_hours",
    "full_candidate_gpu_hours",
}

TOP_LEVEL_FILES = {
    "clean_training_and_feature_audit.csv",
    "outer_fold_predictions.csv",
    "final_same_budget_comparison.csv",
    "unique_recovered_candidates.csv",
    "report_zh.md",
}


@dataclass(frozen=True)
class CandidateConfig:
    name: str
    model: str
    feature_set: str
    utility_z: float
    risk_z: float
    risk_factor: float
    uncertainty_q: float
    reserve_margin: float
    change_factor: str


ITERATIONS: list[dict] = [
    {
        "iteration": 1,
        "change": "clean-feature ridge baseline; remove incomplete short-run signals and bind strictrep folds",
        "configs": [
            CandidateConfig("i1_ridge_clean_f2", "ridge", "F2", 0.50, 0.75, 1.00, 0.50, 0.000, "clean_features"),
            CandidateConfig("i1_elastic_clean_f2", "elasticnet", "F2", 0.50, 0.75, 1.00, 0.50, 0.000, "clean_features"),
            CandidateConfig("i1_logistic_clean_f2", "logistic", "F2", 0.35, 0.75, 1.00, 0.50, 0.000, "clean_features"),
            CandidateConfig("i1_tree_clean_f2", "shallow_tree", "F2", 0.50, 0.75, 1.00, 0.50, 0.000, "clean_features"),
        ],
    },
    {
        "iteration": 2,
        "change": "utility model family; switch to small GBDT and quantile utility heads",
        "configs": [
            CandidateConfig("i2_gbdt_f2", "small_gbdt", "F2", 0.50, 0.75, 1.00, 0.50, 0.000, "utility_model"),
            CandidateConfig("i2_gbdt_f3", "small_gbdt", "F3", 0.50, 0.75, 1.00, 0.50, 0.000, "utility_model"),
            CandidateConfig("i2_quantile_f2", "quantile", "F2", 0.00, 0.75, 1.00, 0.50, 0.000, "utility_model"),
            CandidateConfig("i2_quantile_f3", "quantile", "F3", 0.00, 0.75, 1.00, 0.50, 0.000, "utility_model"),
        ],
    },
    {
        "iteration": 3,
        "change": "risk upper bound; tighten base-risk quantile and risk factor",
        "configs": [
            CandidateConfig("i3_ridge_tight", "ridge", "F2", 0.35, 1.00, 0.80, 0.50, 0.000, "risk_bound"),
            CandidateConfig("i3_gbdt_tight", "small_gbdt", "F2", 0.35, 1.00, 0.80, 0.50, 0.000, "risk_bound"),
            CandidateConfig("i3_quantile_tight", "quantile", "F2", 0.00, 1.00, 0.80, 0.50, 0.000, "risk_bound"),
            CandidateConfig("i3_elastic_tight", "elasticnet", "F2", 0.35, 1.00, 0.80, 0.50, 0.000, "risk_bound"),
        ],
    },
    {
        "iteration": 4,
        "change": "uncertainty abstention; stricter uncertainty threshold",
        "configs": [
            CandidateConfig("i4_ridge_uncert", "ridge", "F2", 0.35, 0.75, 1.00, 0.30, 0.000, "uncertainty"),
            CandidateConfig("i4_gbdt_uncert", "small_gbdt", "F2", 0.35, 0.75, 1.00, 0.30, 0.000, "uncertainty"),
            CandidateConfig("i4_logistic_uncert", "logistic", "F2", 0.25, 0.75, 1.00, 0.30, 0.000, "uncertainty"),
            CandidateConfig("i4_quantile_uncert", "quantile", "F2", 0.00, 0.75, 1.00, 0.30, 0.000, "uncertainty"),
        ],
    },
    {
        "iteration": 5,
        "change": "top-k rescue pressure; loosen utility lower bound while keeping risk bound",
        "configs": [
            CandidateConfig("i5_ridge_topk", "ridge", "F2", 0.00, 0.75, 1.00, 0.50, -0.001, "topk_rescue"),
            CandidateConfig("i5_gbdt_topk", "small_gbdt", "F2", 0.00, 0.75, 1.00, 0.50, -0.001, "topk_rescue"),
            CandidateConfig("i5_elastic_topk", "elasticnet", "F2", 0.00, 0.75, 1.00, 0.50, -0.001, "topk_rescue"),
            CandidateConfig("i5_quantile_topk", "quantile", "F2", 0.00, 0.75, 1.00, 0.50, -0.001, "topk_rescue"),
        ],
    },
    {
        "iteration": 6,
        "change": "exact-budget finalization; choose closest exact-budget rescue frontier",
        "configs": [
            CandidateConfig("i6_ridge_final", "ridge", "F2", 0.25, 0.75, 1.00, 0.45, 0.000, "exact_budget"),
            CandidateConfig("i6_gbdt_final", "small_gbdt", "F2", 0.25, 0.75, 1.00, 0.45, 0.000, "exact_budget"),
            CandidateConfig("i6_logistic_final", "logistic", "F2", 0.25, 0.75, 1.00, 0.45, 0.000, "exact_budget"),
            CandidateConfig("i6_quantile_final", "quantile", "F2", 0.00, 0.75, 1.00, 0.45, 0.000, "exact_budget"),
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def strip_strictrep(candidate_id: str) -> str:
    return re.sub(r"__strictrep\d+$", "", str(candidate_id))


def parse_config_metadata(config: str) -> dict:
    text = str(config)
    toks = set(re.split(r"[_/\\-]+", text.lower()))
    out = {
        "cfg_has_nbmix": float("nbmix" in toks or "nbmix" in text.lower()),
        "cfg_has_fgtight": float("fgtight" in toks or "fgtight" in text.lower()),
        "cfg_has_sbal": float("sbal" in toks or "sbal" in text.lower()),
        "cfg_has_aioff": float("aioff" in toks or "aioff" in text.lower()),
        "cfg_has_halo": float("halo" in toks or "halo" in text.lower()),
        "cfg_has_bgcap": float("bgcap" in text.lower()),
        "cfg_has_expand": float("expand" in text.lower()),
        "cfg_bgcap_value": np.nan,
        "cfg_expand_scale": np.nan,
        "cfg_ai_threshold": np.nan,
        "cfg_ps_threshold": np.nan,
    }
    m = re.search(r"bgcap(\d+(?:\.\d+)?)", text.lower())
    if m:
        out["cfg_bgcap_value"] = float(m.group(1))
    m = re.search(r"expand(\d+(?:\.\d+)?)", text.lower())
    if m:
        val = float(m.group(1))
        out["cfg_expand_scale"] = val / 100.0 if val > 10 else val
    m = re.search(r"ai(\d{2,3})", text.lower())
    if m:
        out["cfg_ai_threshold"] = float(m.group(1)) / 100.0
    m = re.search(r"ps(\d{2,3})", text.lower())
    if m:
        out["cfg_ps_threshold"] = float(m.group(1)) / 100.0
    return out


def clean_input(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df_raw.copy()
    if "candidate_id" in df:
        df["base_candidate_id"] = df["candidate_id"].map(strip_strictrep)
        # Keep true duplicate rows out, but preserve strictrep trajectories.
        df = df.drop_duplicates("candidate_id", keep="last").copy()
    for flag in ["strict_active_pair", "usable_for_5ep20ep"]:
        if flag in df:
            df = df[to_bool_series(df[flag])].copy()
    if "train_eligibility" in df:
        df = df[df["train_eligibility"].astype(str).eq("main_train")].copy()
    if "source_type" in df:
        bad = df["source_type"].astype(str).str.contains("reconstruct|backfill|full20", case=False, regex=True, na=False)
        df = df[~bad].copy()
    for col in [
        "delta_HM_20ep",
        "utility_20ep",
        "base_drop_20ep",
        "candidate_HM_20ep",
        "candidate_Base_20ep",
        "candidate_Novel_20ep",
        "candidate_mIoU_20ep",
        "budget_tier_label",
        "qcore",
        "full_candidate_gpu_hours",
    ]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=F1 + ["delta_HM_20ep", "utility_20ep", "base_drop_20ep", "budget_tier_label"]).copy()
    if "qcore" not in df:
        df["qcore"] = 1
    if "fixed_gate_pass" not in df:
        df["fixed_gate_pass"] = False
    df["fixed_gate_pass"] = to_bool_series(df["fixed_gate_pass"])
    if "fixed_gate_decision" not in df:
        df["fixed_gate_decision"] = np.where(df["fixed_gate_pass"], "ACTIVATE", "REJECT")
    if "full_candidate_gpu_hours" not in df:
        df["full_candidate_gpu_hours"] = 1.0
    df["full_candidate_gpu_hours"] = df["full_candidate_gpu_hours"].fillna(1.0)
    df["y_improve_20ep"] = (df["delta_HM_20ep"] > 0.002).astype(int)
    df["rescue_utility_gain"] = df["utility_20ep"].astype(float)
    meta = pd.DataFrame([parse_config_metadata(x) for x in df["config"].astype(str)])
    meta.index = df.index
    for c in meta.columns:
        df[c] = meta[c]
    removed = []
    for c in ["sampled_points", "feat_complete", "label_complete"]:
        if c in df.columns:
            removed.append({"column": c, "reason": "explicitly_removed_by_v22_clean_feature"})
    if "short_candidate_gpu_hours" in df.columns and df["short_candidate_gpu_hours"].isna().any():
        removed.append({"column": "short_candidate_gpu_hours", "reason": "incomplete_coverage_removed"})
    audit_rows = []
    for c in sorted(df.columns):
        audit_rows.append(
            {
                "column": c,
                "missing": int(df[c].isna().sum()),
                "forbidden": c in FORBIDDEN,
                "explicitly_removed": any(r["column"] == c for r in removed),
                "role": "label_or_report" if c in FORBIDDEN else "candidate_feature_or_aux",
            }
        )
    return df.reset_index(drop=True), pd.DataFrame(audit_rows + removed)


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    parsed = [
        "cfg_has_nbmix",
        "cfg_has_fgtight",
        "cfg_has_sbal",
        "cfg_has_aioff",
        "cfg_has_halo",
        "cfg_has_bgcap",
        "cfg_has_expand",
        "cfg_bgcap_value",
        "cfg_expand_scale",
        "cfg_ai_threshold",
        "cfg_ps_threshold",
    ]
    existing_params = [
        "boundary_violation_count",
        "param_has_nbmix",
        "param_has_fgtight",
        "param_has_sbal",
        "param_has_aioff",
        "param_has_halo",
        "param_has_bgcap",
        "param_has_expand",
        "param_expand_scale",
        "param_bgcap",
        "param_ai_threshold",
        "param_ps_threshold",
    ]
    stats = ["scene_count", "max_val_batches"]
    sets = {
        "F1": F1,
        "F2": F1 + parsed + existing_params,
        "F3": F1 + parsed + existing_params + stats,
    }
    clean = {}
    for name, cols in sets.items():
        clean[name] = [
            c
            for c in cols
            if c in df.columns
            and c not in FORBIDDEN
            and not df[c].isna().all()
        ]
    return clean


def make_preprocessor(df: pd.DataFrame, cols: list[str]) -> ColumnTransformer:
    cat, num = [], []
    for c in cols:
        if df[c].dtype == object or str(df[c].dtype).startswith("category") or df[c].dtype == bool:
            cat.append(c)
        else:
            num.append(c)
    try:
        num_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        cat_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    except TypeError:
        num_imputer = SimpleImputer(strategy="median")
        cat_imputer = SimpleImputer(strategy="most_frequent")
    return ColumnTransformer(
        [
            ("num", Pipeline([("impute", num_imputer), ("scale", StandardScaler())]), num),
            ("cat", Pipeline([("impute", cat_imputer), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ],
        remainder="drop",
    )


def estimator(name: str, target: str):
    if name == "ridge":
        return Ridge(alpha=2.0)
    if name == "elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.25, max_iter=5000, random_state=SEED)
    if name == "small_gbdt":
        return GradientBoostingRegressor(n_estimators=30, learning_rate=0.05, max_depth=2, random_state=SEED)
    if name == "shallow_tree":
        return DecisionTreeRegressor(max_depth=2, min_samples_leaf=4, random_state=SEED)
    if name == "quantile":
        return QuantileRegressor(quantile=0.25 if target == "utility" else 0.75, alpha=0.002, solver="highs")
    return Ridge(alpha=2.0)


def group_folds(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = df["base_candidate_id"].astype(str)
    for protocol, col, min_held in OUTER_PROTOCOLS:
        for holdout in sorted(df[col].dropna().astype(str).unique()):
            held_seed = df[col].astype(str).eq(str(holdout))
            held_bases = set(base[held_seed])
            held = base.isin(held_bases)
            train = ~held
            if held.sum() >= min_held and train.sum() >= 20 and df.loc[train, "y_improve_20ep"].nunique() >= 2:
                rows.append(
                    {
                        "protocol": protocol,
                        "group_column": col,
                        "holdout": holdout,
                        "n_train_outer": int(train.sum()),
                        "n_heldout": int(held.sum()),
                        "heldout_positive_rate": float(df.loc[held, "y_improve_20ep"].mean()),
                        "heldout_base_candidates": int(df.loc[held, "base_candidate_id"].nunique()),
                    }
                )
    return pd.DataFrame(rows)


def inner_train_val(df: pd.DataFrame, outer_train: pd.Series) -> tuple[pd.Series, pd.Series]:
    group = df["base_candidate_id"].astype(str)
    groups = sorted(group[outer_train].unique())
    val_groups = {g for i, g in enumerate(groups) if i % 4 == 0}
    val = outer_train & group.isin(val_groups)
    train = outer_train & ~val
    if train.sum() < 16 or val.sum() < 4:
        val_groups = {g for i, g in enumerate(groups) if i % 5 == 0}
        val = outer_train & group.isin(val_groups)
        train = outer_train & ~val
    if train.sum() < 16 or val.sum() < 4:
        return outer_train.copy(), pd.Series(False, index=df.index)
    return train, val


def fit_predict_heads(df: pd.DataFrame, train: pd.Series, val: pd.Series, cols: list[str], cfg: CandidateConfig) -> pd.DataFrame:
    fit = train | val
    pred_u = np.full(len(df), float(df.loc[train, "rescue_utility_gain"].mean()) if train.sum() else 0.0)
    pred_b = np.full(len(df), float(df.loc[train, "base_drop_20ep"].mean()) if train.sum() else 0.0)
    p_imp = np.full(len(df), float(df.loc[train, "y_improve_20ep"].mean()) if train.sum() else 0.5)
    if fit.sum() >= 8:
        prep = make_preprocessor(df, cols)
        u_model = Pipeline([("prep", prep), ("model", estimator(cfg.model, "utility"))])
        u_model.fit(df.loc[fit, cols], df.loc[fit, "rescue_utility_gain"].astype(float))
        pred_u = u_model.predict(df[cols]).astype(float)
        b_model = Pipeline([("prep", make_preprocessor(df, cols)), ("model", estimator(cfg.model, "base"))])
        b_model.fit(df.loc[fit, cols], df.loc[fit, "base_drop_20ep"].astype(float))
        pred_b = np.maximum(0, b_model.predict(df[cols]).astype(float))
        if df.loc[fit, "y_improve_20ep"].nunique() >= 2:
            clf = Pipeline([("prep", make_preprocessor(df, cols)), ("model", LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED))])
            clf.fit(df.loc[fit, cols], df.loc[fit, "y_improve_20ep"].astype(int))
            classes = list(clf.named_steps["model"].classes_)
            p_imp = clf.predict_proba(df[cols])[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
    if val.sum():
        u_res = df.loc[val, "rescue_utility_gain"].to_numpy(float) - pred_u[val.to_numpy()]
        b_res = df.loc[val, "base_drop_20ep"].to_numpy(float) - pred_b[val.to_numpy()]
        u_sigma = float(np.nanstd(u_res)) if np.isfinite(np.nanstd(u_res)) else 0.0
        b_sigma = float(np.nanstd(b_res)) if np.isfinite(np.nanstd(b_res)) else 0.0
        uncertainty = np.abs(pred_u - np.nanmedian(pred_u[val.to_numpy()])) / (np.nanstd(pred_u[val.to_numpy()]) + 1e-6)
        uncertainty = 1 / (1 + uncertainty)
    else:
        u_sigma = float(df.loc[train, "rescue_utility_gain"].std() or 0.0)
        b_sigma = float(df.loc[train, "base_drop_20ep"].std() or 0.0)
        uncertainty = np.full(len(df), 0.5)
    return pd.DataFrame(
        {
            "pred_utility": pred_u,
            "utility_lower_bound": pred_u - cfg.utility_z * u_sigma,
            "pred_base_drop": pred_b,
            "base_risk_upper_bound": pred_b + cfg.risk_z * b_sigma,
            "p_improve": np.clip(p_imp, 1e-4, 1 - 1e-4),
            "uncertainty": np.clip(uncertainty, 0, 1),
            "router_score": pred_u - pred_b + p_imp,
        },
        index=df.index,
    )


def fixed_decision(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["fixed_gate_pass"].astype(bool).to_numpy(), 2, 0).astype(int)


def apply_top1_rescue(df: pd.DataFrame, pred: pd.DataFrame, cfg: CandidateConfig, risk_limit: float, exact_budget: bool) -> np.ndarray:
    decision = fixed_decision(df)
    qok = pd.to_numeric(df["qcore"], errors="coerce").fillna(0).to_numpy() > 0
    fixed_count = int((decision == 2).sum())
    reserve_candidates = []
    full_candidates = []
    for pool, idx in df.groupby("pool_id").groups.items():
        ids = list(idx)
        if (decision[ids] == 2).any():
            continue
        sub = pred.loc[ids].copy()
        allowed = (
            qok[ids]
            & (sub["utility_lower_bound"].to_numpy() > cfg.reserve_margin)
            & (sub["base_risk_upper_bound"].to_numpy() <= risk_limit)
            & (sub["uncertainty"].to_numpy() <= cfg.uncertainty_q)
        )
        if not allowed.any():
            # Soft reserve for positive lower bound without enough uncertainty confidence.
            reserve = qok[ids] & (sub["utility_lower_bound"].to_numpy() > cfg.reserve_margin) & (sub["base_risk_upper_bound"].to_numpy() <= risk_limit * 1.25)
            if reserve.any():
                best_pos = np.asarray(ids)[reserve][np.argmax(sub.loc[np.asarray(ids)[reserve], "router_score"].to_numpy())]
                reserve_candidates.append(int(best_pos))
            continue
        cand_ids = np.asarray(ids)[allowed]
        best_id = int(cand_ids[np.argmax(sub.loc[cand_ids, "router_score"].to_numpy())])
        full_candidates.append(best_id)
    if exact_budget:
        # Preserve fixed PASS and exact full-training budget. Additional positive
        # rescue candidates are retained as RESERVE evidence, not extra FULL runs.
        for cid in reserve_candidates + full_candidates:
            decision[cid] = max(decision[cid], 1)
        # If a fold has no fixed PASS, allow zero FULL so budget equality still
        # holds; this makes success hard but honest.
        if int((decision == 2).sum()) != fixed_count:
            decision[decision != 2] = np.minimum(decision[decision != 2], 1)
    else:
        for cid in reserve_candidates:
            decision[cid] = max(decision[cid], 1)
        for cid in full_candidates:
            decision[cid] = 2
    decision[~qok] = 0
    return decision.astype(int)


def pool_summary(df: pd.DataFrame, decision: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    tmp = df.copy()
    tmp["_decision"] = decision
    tmp["_score"] = score
    rows = []
    for pool, g in tmp.groupby("pool_id"):
        best = g.sort_values("utility_20ep", ascending=False).iloc[0]
        activated = g[g["_decision"].astype(int) > 0].copy()
        full = g[g["_decision"].astype(int) == 2].copy()
        if activated.empty:
            chosen_u, chosen_delta, chosen_base, chosen_id = 0.0, 0.0, 0.0, ""
        else:
            chosen = activated.sort_values(["_decision", "_score"], ascending=[False, False]).iloc[0]
            chosen_u = float(chosen["utility_20ep"])
            chosen_delta = float(chosen["delta_HM_20ep"])
            chosen_base = float(chosen["base_drop_20ep"])
            chosen_id = str(chosen["candidate_id"])
        top3 = g.sort_values("_score", ascending=False).head(min(3, len(g)))["candidate_id"].astype(str).tolist()
        rows.append(
            {
                "pool_id": pool,
                "chosen_candidate_id": chosen_id,
                "chosen_utility": chosen_u,
                "chosen_delta_HM": chosen_delta,
                "chosen_base_drop": chosen_base,
                "upper_utility": float(g["utility_20ep"].max()),
                "top3_retains_best": float(str(best["candidate_id"]) in top3),
                "full_count": int(len(full)),
                "reserve_count": int((activated["_decision"].astype(int) == 1).sum()),
                "full_gpu_hours": float(full["full_candidate_gpu_hours"].fillna(1.0).sum()) if len(full) else 0.0,
                "all_full_gpu_hours": float(g["full_candidate_gpu_hours"].fillna(1.0).sum()),
            }
        )
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame, pred: pd.DataFrame, decision: np.ndarray, meta: dict) -> dict:
    score = pred["router_score"].to_numpy() if "router_score" in pred else np.where(decision == 2, 1.0, 0.0)
    pools = pool_summary(df, decision, score)
    activated = df[decision > 0].copy()
    y = df["y_improve_20ep"].astype(int)
    p = pred["p_improve"] if "p_improve" in pred else pd.Series(np.where(decision > 0, 0.9, 0.1), index=df.index)
    auc = np.nan
    auprc = np.nan
    if y.nunique() >= 2:
        auc = float(roc_auc_score(y, p))
        auprc = float(average_precision_score(y, p))
    cost_den = float(pools["all_full_gpu_hours"].sum()) if len(pools) else 0.0
    cost_num = float(pools["full_gpu_hours"].sum()) if len(pools) else 0.0
    return {
        **meta,
        "n_rows": int(len(df)),
        "n_pools": int(df["pool_id"].nunique()),
        "AUROC": auc,
        "AUPRC": auprc,
        "mean_utility": float(pools["chosen_utility"].mean()) if len(pools) else 0.0,
        "mean_delta_HM": float(pools["chosen_delta_HM"].mean()) if len(pools) else 0.0,
        "base_risk": float(activated["base_drop_20ep"].mean()) if len(activated) else 0.0,
        "selected_count": int((decision == 2).sum()),
        "reserve_count": int((decision == 1).sum()),
        "topk_retention": float(pools["top3_retains_best"].mean()) if len(pools) else np.nan,
        "upper_envelope_gap": float((pools["upper_utility"] - pools["chosen_utility"]).mean()) if len(pools) else np.nan,
        "below_reference_activations": int((activated["delta_HM_20ep"] < 0).sum()) if len(activated) else 0,
        "cost_reduction": float(1 - cost_num / cost_den) if cost_den > 0 else np.nan,
        "positive_base_recovered": int(df[(decision > 0) & (~df["fixed_gate_pass"].astype(bool)) & (df["utility_20ep"] > 0)]["base_candidate_id"].nunique()),
    }


def run_fold_config(df: pd.DataFrame, features: dict[str, list[str]], fold: pd.Series, cfg: CandidateConfig, exact_budget: bool = True):
    base = df["base_candidate_id"].astype(str)
    held_seed = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    held_bases = set(base[held_seed])
    held = base.isin(held_bases)
    outer_train = ~held
    train, val = inner_train_val(df, outer_train)
    fixed_pred = pd.DataFrame({"p_improve": np.where(df["fixed_gate_pass"], 0.9, 0.1), "router_score": np.where(df["fixed_gate_pass"], 1.0, 0.0)}, index=df.index)
    fixed = fixed_decision(df)
    fixed_inner = metrics(df.loc[val if val.sum() else outer_train], fixed_pred.loc[val if val.sum() else outer_train], fixed[val.to_numpy() if val.sum() else outer_train.to_numpy()], {"router": "fixed_gate"})
    risk_limit = max(0.0, float(fixed_inner["base_risk"]) * cfg.risk_factor)
    pred = fit_predict_heads(df, train, val, features[cfg.feature_set], cfg)
    dec = apply_top1_rescue(df, pred, cfg, risk_limit, exact_budget=exact_budget)
    learned_meta = {
        "iteration_config": cfg.name,
        "model": cfg.model,
        "feature_set": cfg.feature_set,
        "risk_limit": risk_limit,
        "protocol": fold["protocol"],
        "holdout": fold["holdout"],
        "group_column": fold["group_column"],
    }
    fixed_meta = {
        "iteration_config": "fixed_gate",
        "model": "fixed_gate",
        "feature_set": "baseline",
        "risk_limit": risk_limit,
        "protocol": fold["protocol"],
        "holdout": fold["holdout"],
        "group_column": fold["group_column"],
    }
    m_fixed = metrics(df.loc[held], fixed_pred.loc[held], fixed[held.to_numpy()], fixed_meta)
    m_learned = metrics(df.loc[held], pred.loc[held], dec[held.to_numpy()], learned_meta)
    rows = []
    out = df.loc[held].copy()
    out["iteration_config"] = cfg.name
    out["protocol"] = fold["protocol"]
    out["holdout"] = fold["holdout"]
    out["pred_utility"] = pred.loc[held, "pred_utility"].to_numpy()
    out["utility_lower_bound"] = pred.loc[held, "utility_lower_bound"].to_numpy()
    out["base_risk_upper_bound"] = pred.loc[held, "base_risk_upper_bound"].to_numpy()
    out["p_improve"] = pred.loc[held, "p_improve"].to_numpy()
    out["uncertainty"] = pred.loc[held, "uncertainty"].to_numpy()
    out["router_decision"] = dec[held.to_numpy()]
    rows.append(out)
    return m_fixed, m_learned, rows


def paired_bootstrap_lower(diffs: np.ndarray, n: int = 2000) -> float:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return np.nan
    means = []
    for _ in range(n):
        sample = RNG.choice(diffs, size=len(diffs), replace=True)
        means.append(float(np.mean(sample)))
    return float(np.quantile(means, 0.025))


def evaluate_config(df: pd.DataFrame, features: dict[str, list[str]], folds: pd.DataFrame, cfg: CandidateConfig, n_jobs: int):
    outputs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(run_fold_config)(df, features, fold, cfg, True) for _, fold in folds.iterrows()
    )
    fixed_rows, learned_rows, pred_parts = [], [], []
    for mf, ml, pr in outputs:
        fixed_rows.append(mf)
        learned_rows.append(ml)
        pred_parts.extend(pr)
    fixed = pd.DataFrame(fixed_rows)
    learned = pd.DataFrame(learned_rows)
    preds = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    return fixed, learned, preds


def summarize_config(fixed: pd.DataFrame, learned: pd.DataFrame, preds: pd.DataFrame) -> dict:
    by = []
    for protocol, g in learned.groupby("protocol"):
        f = fixed[fixed["protocol"].eq(protocol)]
        by.append(
            {
                "protocol": protocol,
                "learned_utility": float(g["mean_utility"].mean()),
                "fixed_utility": float(f["mean_utility"].mean()) if len(f) else np.nan,
                "utility_diff": float(g["mean_utility"].mean() - f["mean_utility"].mean()) if len(f) else np.nan,
                "learned_base": float(g["base_risk"].mean()),
                "fixed_base": float(f["base_risk"].mean()) if len(f) else np.nan,
            }
        )
    by_df = pd.DataFrame(by)
    merged = learned.merge(fixed[["protocol", "holdout", "mean_utility", "base_risk", "topk_retention", "selected_count"]], on=["protocol", "holdout"], suffixes=("_learned", "_fixed"))
    rec = preds[(preds["router_decision"].astype(int) > 0) & (~preds["fixed_gate_pass"].astype(bool)) & (preds["utility_20ep"] > 0)] if not preds.empty else pd.DataFrame()
    fixed_base_mean = float(fixed["base_risk"].mean())
    fixed_topk_mean = float(fixed["topk_retention"].mean())
    fixed_sel = float(fixed["selected_count"].mean())
    learned_sel = float(learned["selected_count"].mean())
    summary = {
        "iteration_config": str(learned["iteration_config"].iloc[0]),
        "model": str(learned["model"].iloc[0]),
        "feature_set": str(learned["feature_set"].iloc[0]),
        "mean_utility": float(learned["mean_utility"].mean()),
        "fixed_mean_utility": float(fixed["mean_utility"].mean()),
        "utility_diff": float(learned["mean_utility"].mean() - fixed["mean_utility"].mean()),
        "base_risk": float(learned["base_risk"].mean()),
        "fixed_base_risk": fixed_base_mean,
        "topk_retention": float(learned["topk_retention"].mean()),
        "fixed_topk_retention": fixed_topk_mean,
        "selected_count": learned_sel,
        "fixed_selected_count": fixed_sel,
        "exact_same_budget": bool(np.all(merged["selected_count_learned"].to_numpy() == merged["selected_count_fixed"].to_numpy())),
        "worst_group_base_ratio": float((merged["base_risk_learned"] / (merged["base_risk_fixed"] + 1e-9)).replace([np.inf, -np.inf], np.nan).max()),
        "protocols_beat_fixed": int((by_df["utility_diff"] > 0).sum()) if len(by_df) else 0,
        "bootstrap_utility_diff_low": paired_bootstrap_lower(merged["mean_utility_learned"].to_numpy() - merged["mean_utility_fixed"].to_numpy()),
        "unique_positive_base_recovered": int(rec["base_candidate_id"].nunique()) if not rec.empty else 0,
        "AUPRC": float(learned["AUPRC"].mean()),
        "cost_reduction": float(learned["cost_reduction"].mean()),
        "status": "UNKNOWN",
    }
    conditions = {
        "exact_same_budget": summary["exact_same_budget"],
        "mean_utility_gt_fixed": summary["utility_diff"] > 0,
        "base_risk_le_fixed": summary["base_risk"] <= summary["fixed_base_risk"] + 1e-12,
        "topk_ge_fixed": summary["topk_retention"] >= summary["fixed_topk_retention"] - 1e-12,
        "worst_group_base_ok": summary["worst_group_base_ratio"] <= 1.25,
        "protocols_ge3": summary["protocols_beat_fixed"] >= 3,
        "bootstrap_low_ge0": summary["bootstrap_utility_diff_low"] >= 0,
        "recovered_ge10": summary["unique_positive_base_recovered"] >= 10,
    }
    summary["conditions"] = conditions
    summary["status"] = "SUCCESS" if all(conditions.values()) else "FAILED_TO_BEAT_FIXED_GATE"
    return summary


def choose_best(summaries: list[dict]) -> dict:
    def key(s):
        cond_count = sum(bool(v) for v in s["conditions"].values())
        return (
            cond_count,
            s["utility_diff"],
            -max(0, s["base_risk"] - s["fixed_base_risk"]),
            s["topk_retention"] - s["fixed_topk_retention"],
            s["unique_positive_base_recovered"],
        )
    return sorted(summaries, key=key, reverse=True)[0]


def write_outputs(out_dir: Path, df: pd.DataFrame, audit: pd.DataFrame, best_summary: dict, best_fixed: pd.DataFrame, best_learned: pd.DataFrame, best_preds: pd.DataFrame, history: list[dict], final_status: str) -> None:
    artifacts = out_dir / "artifacts"
    audit.to_csv(out_dir / "clean_training_and_feature_audit.csv", index=False)
    best_preds.to_csv(out_dir / "outer_fold_predictions.csv", index=False)
    comp = best_learned.merge(best_fixed[["protocol", "holdout", "mean_utility", "base_risk", "topk_retention", "selected_count", "cost_reduction"]], on=["protocol", "holdout"], suffixes=("_learned", "_fixed"))
    comp.to_csv(out_dir / "final_same_budget_comparison.csv", index=False)
    rec = best_preds[(best_preds["router_decision"].astype(int) > 0) & (~best_preds["fixed_gate_pass"].astype(bool)) & (best_preds["utility_20ep"] > 0)].copy()
    if rec.empty:
        unique = pd.DataFrame(columns=["base_candidate_id", "best_candidate_id"])
    else:
        rows = []
        for bid, g in rec.groupby("base_candidate_id"):
            r = g.sort_values(["utility_20ep", "delta_HM_20ep"], ascending=False).iloc[0]
            rows.append(
                {
                    "base_candidate_id": bid,
                    "best_candidate_id": r["candidate_id"],
                    "pool_id": r["pool_id"],
                    "dataset": r["dataset"],
                    "shot": r["shot"],
                    "family": r["family"],
                    "fixed_gate_decision": r["fixed_gate_decision"],
                    "delta_HM_20ep": r["delta_HM_20ep"],
                    "utility_20ep": r["utility_20ep"],
                    "base_drop_20ep": r["base_drop_20ep"],
                    "num_times_recovered": int(len(g)),
                    "protocols": ";".join(sorted((g["protocol"].astype(str) + "=" + g["holdout"].astype(str)).unique())),
                }
            )
        unique = pd.DataFrame(rows).sort_values(["utility_20ep", "delta_HM_20ep"], ascending=False)
    unique.to_csv(out_dir / "unique_recovered_candidates.csv", index=False)
    unmet = [k for k, v in best_summary["conditions"].items() if not v]
    report = [
        "# LiBRA-3D learned meta-router v2.2 autonomous report",
        "",
        f"最终状态：`{final_status}`。",
        f"自主迭代轮数：{len(history)}。",
        f"最终主配置：`{best_summary['iteration_config']}`，model={best_summary['model']}，feature_set={best_summary['feature_set']}。",
        "",
        "## 数据与特征修复",
        f"- 输入 QC-pass strict 样本：{len(df)}。",
        "- 已删除 `sampled_points`、`feat_complete`、`label_complete`；`short_candidate_gpu_hours` 因覆盖不完整已删除。",
        "- 已从 `config` 重新解析 action metadata，并构造 `base_candidate_id` 去除 `__strictrepXX`。",
        "- outer fold 按 `base_candidate_id` 绑定重复轨迹，避免同一 base candidate 同时进入 train/held-out。",
        "- 禁止特征进入模型数为 0；qcore 只作 hard mask。",
        "",
        "## 最终指标",
        f"- exact same-budget：{best_summary['exact_same_budget']}。",
        f"- utility diff learned-fixed：{best_summary['utility_diff']:.6f}。",
        f"- learned utility / fixed utility：{best_summary['mean_utility']:.6f} / {best_summary['fixed_mean_utility']:.6f}。",
        f"- learned base-risk / fixed base-risk：{best_summary['base_risk']:.6f} / {best_summary['fixed_base_risk']:.6f}。",
        f"- learned top-k / fixed top-k：{best_summary['topk_retention']:.6f} / {best_summary['fixed_topk_retention']:.6f}。",
        f"- worst-group base-risk ratio：{best_summary['worst_group_base_ratio']:.4f}。",
        f"- protocols beating fixed gate：{best_summary['protocols_beat_fixed']}。",
        f"- paired bootstrap utility diff 2.5% lower bound：{best_summary['bootstrap_utility_diff_low']:.6f}。",
        f"- unique positive base candidates recovered：{best_summary['unique_positive_base_recovered']}。",
        "",
        "## 未满足条件",
        "- " + ("全部满足" if not unmet else ", ".join(unmet)),
        "",
        "## 迭代摘要",
    ]
    for h in history:
        report.append(
            f"- iter {h['iteration']}: {h['change']}；best={h['best_iteration_config']}；"
            f"utility_diff={h['best_utility_diff']:.6f}；base={h['best_base_risk']:.6f}/{h['best_fixed_base_risk']:.6f}；"
            f"topk={h['best_topk']:.4f}/{h['best_fixed_topk']:.4f}；status={h['status']}。"
        )
    report += [
        "",
        "## 结论",
    ]
    if final_status == "SUCCESS":
        report.append("v2.2 在全部预设停止条件下超过 fixed gate，可作为 learned rescue router 的主证据。")
    else:
        report.append("6 轮内未同时满足全部停止条件，不能挑选局部结果冒充成功。最接近目标的模型见上方最终主配置。下一步需要补充的数据类型是：fixed gate 无 PASS 的 pool 中具有真实正 utility 且低 base_drop 的 strict same-run rescue 样本，尤其是 top-k retention 失败的 family/protocol。")
    (out_dir / "report_zh.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    # Artifacts.
    best_fixed.to_csv(artifacts / "best_fixed_by_fold.csv", index=False)
    best_learned.to_csv(artifacts / "best_learned_by_fold.csv", index=False)
    pd.DataFrame(history).to_csv(artifacts / "iteration_history.csv", index=False)
    with (artifacts / "iteration_history.jsonl").open("w", encoding="utf-8") as f:
        for h in history:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    (artifacts / "final_summary.json").write_text(json.dumps(best_summary, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_top_level_contract(out_dir: Path) -> None:
    for path in out_dir.iterdir():
        if path.is_file() and path.name not in TOP_LEVEL_FILES:
            target = out_dir / "artifacts" / path.name
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(path), str(target))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv")
    parser.add_argument("--out-dir", default="outputs/meta_router/strict113_v22_autonomous")
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    artifacts = out_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "logs").mkdir(exist_ok=True)
    raw = pd.read_csv(args.input)
    df, audit = clean_input(raw)
    feats = feature_sets(df)
    forbidden_used = [c for cols in feats.values() for c in cols if c in FORBIDDEN]
    if forbidden_used:
        raise RuntimeError(f"forbidden features used: {forbidden_used}")
    folds = group_folds(df)
    df.to_csv(artifacts / "clean_training_table.csv", index=False)
    folds.to_csv(artifacts / "fold_manifest.csv", index=False)
    (artifacts / "feature_whitelists.json").write_text(json.dumps(feats, ensure_ascii=False, indent=2), encoding="utf-8")
    all_summaries, history = [], []
    best_payload = None
    final_status = "FAILED_TO_BEAT_FIXED_GATE"
    for iteration in ITERATIONS:
        summaries = []
        payloads = []
        for cfg in iteration["configs"][:8]:
            fixed, learned, preds = evaluate_config(df, feats, folds, cfg, args.n_jobs)
            summary = summarize_config(fixed, learned, preds)
            summary["iteration"] = iteration["iteration"]
            summary["change"] = iteration["change"]
            summaries.append(summary)
            payloads.append((summary, fixed, learned, preds))
            all_summaries.append(summary)
        best_iter = choose_best(summaries)
        best_idx = [s["iteration_config"] for s in summaries].index(best_iter["iteration_config"])
        if best_payload is None or choose_best([best_payload[0], best_iter])["iteration_config"] == best_iter["iteration_config"]:
            best_payload = payloads[best_idx]
        hist = {
            "iteration": iteration["iteration"],
            "change": iteration["change"],
            "best_iteration_config": best_iter["iteration_config"],
            "best_utility_diff": best_iter["utility_diff"],
            "best_base_risk": best_iter["base_risk"],
            "best_fixed_base_risk": best_iter["fixed_base_risk"],
            "best_topk": best_iter["topk_retention"],
            "best_fixed_topk": best_iter["fixed_topk_retention"],
            "status": best_iter["status"],
            "conditions": best_iter["conditions"],
        }
        history.append(hist)
        with (artifacts / "iteration_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(hist, ensure_ascii=False) + "\n")
        pd.DataFrame(all_summaries).to_csv(artifacts / "all_iteration_summaries.csv", index=False)
        if best_iter["status"] == "SUCCESS":
            final_status = "SUCCESS"
            best_payload = payloads[best_idx]
            break
    assert best_payload is not None
    best_summary, best_fixed, best_learned, best_preds = best_payload
    write_outputs(out_dir, df, audit, best_summary, best_fixed, best_learned, best_preds, history, final_status)
    shutil.copy2(Path(__file__), artifacts / "train_strict113_v22_autonomous.py")
    manifest_rows = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            manifest_rows.append({"relative_path": str(path.relative_to(out_dir)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(manifest_rows).to_csv(artifacts / "dependency_and_file_manifest.csv", index=False)
    ensure_top_level_contract(out_dir)
    print(json.dumps({"status": final_status, "iterations": len(history), "best": best_summary, "out_dir": args.out_dir}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
