#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[2]
SEED = 59024

F1 = [
    "delta_novel_mass_5ep",
    "delta_entropy_5ep",
    "delta_abs_margin_5ep",
    "base_to_novel_ratio_5ep",
    "high_conf_base_flip_ratio_5ep",
    "disagreement_ratio_5ep",
]

RESCUE_ALLOWLIST = {"background_cap_only", "expansion_cap", "reference_form"}
RESERVE_ONLY = {"classwise_calibration"}
PROTOCOLS = [
    ("leave-one-registration-out", "split", 4),
    ("leave-one-dataset-out", "dataset", 4),
    ("leave-one-family-out", "family", 4),
    ("leave-one-shot-out", "shot", 4),
    ("leave-one-pool-out", "pool_id", 2),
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
    "y_improve_20ep",
    "fixed_gate_pass",
    "fixed_gate_decision",
    "qcore",
    "sampled_points",
    "feat_complete",
    "label_complete",
    "short_candidate_gpu_hours",
    "full_candidate_gpu_hours",
    "learned_score",
    "learned_p_improve",
    "learned_uncertainty",
    "queue_role",
    "queue_rank",
    "queue_reason",
    "notes",
    "run_status",
    "train_eligibility",
    "strict_active_pair",
    "usable_for_5ep20ep",
    "target_utility",
    "target_base_drop",
    "risk_label",
}


@dataclass(frozen=True)
class Config:
    name: str
    feature_set: str
    utility_model: str
    risk_model: str
    rank_model: str
    risk_delta: float
    risk_lambda: float
    utility_min: float
    p_risk_max: float
    base_upper_max: float
    uncertainty_max: float
    min_family_support: int
    max_pool_novelty: float
    allow_reserve_only: bool


CONFIGS = [
    Config("swap_ridge_f1_safe", "F1", "ridge", "logistic", "ridge", 0.003, 1.0, 0.0000, 0.45, 0.004, 0.80, 8, 1.25, False),
    Config("swap_ridge_f2_safe", "F2", "ridge", "logistic", "ridge", 0.003, 1.0, 0.0000, 0.45, 0.004, 0.80, 8, 1.25, False),
    Config("swap_elastic_f2_tight", "F2", "elasticnet", "logistic", "ridge", 0.003, 1.5, 0.0005, 0.35, 0.003, 0.70, 8, 1.10, False),
    Config("swap_tree_f2_allow_reserve", "F2", "shallow_tree", "logistic", "ridge", 0.003, 1.25, 0.0000, 0.40, 0.004, 0.75, 6, 1.35, True),
    Config("swap_gbdt_f2_open", "F2", "small_gbdt", "logistic", "ridge", 0.005, 0.8, 0.0000, 0.55, 0.006, 0.85, 6, 1.50, True),
]


def to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def strip_rep(cid: str) -> str:
    return re.sub(r"__strictrep\d+$", "", str(cid))


def parse_config(config: str) -> dict[str, float]:
    text = str(config).lower()
    out = {
        "cfg_has_nbmix": float("nbmix" in text),
        "cfg_has_fgtight": float("fgtight" in text),
        "cfg_has_sbal": float("sbal" in text),
        "cfg_has_aioff": float("aioff" in text),
        "cfg_has_halo": float("halo" in text),
        "cfg_has_bgcap": float("bgcap" in text),
        "cfg_has_expand": float("expand" in text),
        "cfg_bgcap_value": np.nan,
        "cfg_expand_scale": np.nan,
        "cfg_ai_threshold": np.nan,
        "cfg_ps_threshold": np.nan,
    }
    m = re.search(r"bgcap(\d+(?:\.\d+)?)", text)
    if m:
        out["cfg_bgcap_value"] = float(m.group(1))
    m = re.search(r"expand(\d+(?:\.\d+)?)", text)
    if m:
        value = float(m.group(1))
        out["cfg_expand_scale"] = value / 100 if value > 10 else value
    m = re.search(r"ai(\d{2,3})", text)
    if m:
        out["cfg_ai_threshold"] = float(m.group(1)) / 100
    m = re.search(r"ps(\d{2,3})", text)
    if m:
        out["cfg_ps_threshold"] = float(m.group(1)) / 100
    return out


def clean_input(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.copy()
    df["base_candidate_id"] = df["candidate_id"].astype(str).map(strip_rep)
    df = df.drop_duplicates("candidate_id", keep="last").copy()
    for flag in ["strict_active_pair", "usable_for_5ep20ep"]:
        df = df[to_bool(df[flag])].copy()
    df = df[df["train_eligibility"].astype(str).eq("main_train")].copy()
    df = df[~df["source_type"].astype(str).str.contains("reconstruct|backfill|full20", case=False, regex=True, na=False)].copy()
    for col in [
        "delta_HM_20ep",
        "utility_20ep",
        "base_drop_20ep",
        "qcore",
        "full_candidate_gpu_hours",
        "boundary_violation_count",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=F1 + ["utility_20ep", "base_drop_20ep", "delta_HM_20ep"]).copy()
    if "fixed_gate_pass" in df.columns:
        df["fixed_gate_pass"] = to_bool(df["fixed_gate_pass"])
    else:
        df["fixed_gate_pass"] = df["fixed_gate_decision"].astype(str).str.upper().isin(["ACTIVATE", "PASS", "FULL"])
    df["qcore"] = pd.to_numeric(df.get("qcore", 0), errors="coerce").fillna(0).astype(int)
    df["target_utility"] = df["utility_20ep"].astype(float)
    df["target_base_drop"] = df["base_drop_20ep"].astype(float)
    df["risk_label"] = (df["base_drop_20ep"].astype(float) > 0.003).astype(int)
    parsed = pd.DataFrame([parse_config(x) for x in df["config"].astype(str)], index=df.index)
    for col in parsed.columns:
        df[col] = parsed[col]
    audit = []
    for c in sorted(df.columns):
        audit.append(
            {
                "column": c,
                "missing": int(df[c].isna().sum()),
                "forbidden": c in FORBIDDEN,
                "used_as_feature": False,
                "reason": "",
            }
        )
    return df.reset_index(drop=True), pd.DataFrame(audit)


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
    existing = [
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
    out = {"F1": F1, "F2": F1 + parsed + existing}
    return {
        name: [c for c in cols if c in df.columns and c not in FORBIDDEN and not df[c].isna().all()]
        for name, cols in out.items()
    }


def preprocessor(df: pd.DataFrame, cols: list[str]) -> ColumnTransformer:
    cat, num = [], []
    for col in cols:
        if df[col].dtype == object or str(df[col].dtype).startswith("category") or df[col].dtype == bool:
            cat.append(col)
        else:
            num.append(col)
    try:
        nimp = SimpleImputer(strategy="median", keep_empty_features=True)
        cimp = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    except TypeError:
        nimp = SimpleImputer(strategy="median")
        cimp = SimpleImputer(strategy="most_frequent")
    return ColumnTransformer(
        [
            ("num", Pipeline([("impute", nimp), ("scale", StandardScaler())]), num),
            ("cat", Pipeline([("impute", cimp), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ],
        remainder="drop",
    )


def regressor(name: str):
    if name == "ridge":
        return Ridge(alpha=2.0)
    if name == "elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.25, max_iter=5000, random_state=SEED)
    if name == "small_gbdt":
        return GradientBoostingRegressor(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    if name == "shallow_tree":
        return DecisionTreeRegressor(max_depth=2, min_samples_leaf=4, random_state=SEED)
    return Ridge(alpha=2.0)


def folds(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = df["base_candidate_id"].astype(str)
    for protocol, col, min_held in PROTOCOLS:
        for holdout in sorted(df[col].dropna().astype(str).unique()):
            held_seed = df[col].astype(str).eq(str(holdout))
            held_bases = set(base[held_seed])
            held = base.isin(held_bases)
            train = ~held
            if held.sum() >= min_held and train.sum() >= 20:
                rows.append(
                    {
                        "protocol": protocol,
                        "group_column": col,
                        "holdout": holdout,
                        "n_train": int(train.sum()),
                        "n_heldout": int(held.sum()),
                    }
                )
    return pd.DataFrame(rows)


def inner_split(df: pd.DataFrame, outer_train: pd.Series) -> tuple[pd.Series, pd.Series]:
    base = df["base_candidate_id"].astype(str)
    groups = sorted(base[outer_train].unique())
    val_groups = {g for i, g in enumerate(groups) if i % 4 == 0}
    val = outer_train & base.isin(val_groups)
    train = outer_train & ~val
    if train.sum() < 16 or val.sum() < 4:
        return outer_train.copy(), pd.Series(False, index=df.index)
    return train, val


def fit_dual_heads(df: pd.DataFrame, fit_mask: pd.Series, val_mask: pd.Series, cols: list[str], cfg: Config) -> pd.DataFrame:
    fit = fit_mask | val_mask
    pred_u = np.full(len(df), float(df.loc[fit_mask, "target_utility"].mean()) if fit_mask.sum() else 0.0)
    pred_b = np.full(len(df), float(df.loc[fit_mask, "target_base_drop"].mean()) if fit_mask.sum() else 0.0)
    pred_rank = pred_u.copy()
    p_risk = np.full(len(df), float(df.loc[fit_mask, "risk_label"].mean()) if fit_mask.sum() else 0.5)
    if fit.sum() >= 8:
        utility_pipe = Pipeline([("prep", preprocessor(df, cols)), ("model", regressor(cfg.utility_model))])
        utility_pipe.fit(df.loc[fit, cols], df.loc[fit, "target_utility"].astype(float))
        pred_u = utility_pipe.predict(df[cols]).astype(float)

        base_pipe = Pipeline([("prep", preprocessor(df, cols)), ("model", regressor("small_gbdt" if cfg.utility_model == "small_gbdt" else "ridge"))])
        base_pipe.fit(df.loc[fit, cols], df.loc[fit, "target_base_drop"].astype(float))
        pred_b = np.maximum(0, base_pipe.predict(df[cols]).astype(float))

        rank_pipe = Pipeline([("prep", preprocessor(df, cols)), ("model", regressor(cfg.rank_model))])
        rank_pipe.fit(df.loc[fit, cols], df.loc[fit, "target_utility"].astype(float))
        pred_rank = rank_pipe.predict(df[cols]).astype(float)

        y_risk = (df.loc[fit, "target_base_drop"] > cfg.risk_delta).astype(int)
        if y_risk.nunique() >= 2:
            risk_pipe = Pipeline(
                [
                    ("prep", preprocessor(df, cols)),
                    ("model", LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED)),
                ]
            )
            risk_pipe.fit(df.loc[fit, cols], y_risk)
            classes = list(risk_pipe.named_steps["model"].classes_)
            p_risk = risk_pipe.predict_proba(df[cols])[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
    if val_mask.sum():
        resid = df.loc[val_mask, "target_utility"].to_numpy(float) - pred_u[val_mask.to_numpy()]
        sigma = float(np.nanstd(resid))
        center = float(np.nanmedian(pred_u[val_mask.to_numpy()]))
        spread = float(np.nanstd(pred_u[val_mask.to_numpy()]) + 1e-6)
        uncertainty = 1 / (1 + np.abs(pred_u - center) / spread)
    else:
        sigma = float(df.loc[fit_mask, "target_utility"].std() or 0.0)
        uncertainty = np.full(len(df), 0.5)
    score = pred_u - cfg.risk_lambda * pred_b - cfg.risk_lambda * cfg.risk_delta * p_risk
    return pd.DataFrame(
        {
            "pred_utility": pred_u,
            "utility_lcb": pred_u - 0.5 * sigma,
            "pred_base_drop": pred_b,
            "p_base_risk": np.clip(p_risk, 1e-4, 1 - 1e-4),
            "rank_score": pred_rank,
            "uncertainty": np.clip(uncertainty, 0, 1),
            "swap_score": score,
        },
        index=df.index,
    )


def add_support_guards(df: pd.DataFrame, pred: pd.DataFrame, fit_mask: pd.Series, cols: list[str]) -> pd.DataFrame:
    out = pred.copy()
    train = df[fit_mask].copy()
    if train.empty:
        out["family_support_count"] = 0
        out["pool_support_count"] = 0
        out["pool_novelty"] = 999.0
        out["support_guard_ok"] = False
        return out

    family_counts = train["family"].astype(str).value_counts()
    pool_counts = train["pool_id"].astype(str).value_counts()
    out["family_support_count"] = df["family"].astype(str).map(family_counts).fillna(0).astype(int)
    out["pool_support_count"] = df["pool_id"].astype(str).map(pool_counts).fillna(0).astype(int)

    num_cols = [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        out["pool_novelty"] = 0.0
        out["support_guard_ok"] = out["family_support_count"] > 0
        return out
    train_x = train[num_cols].apply(pd.to_numeric, errors="coerce")
    med = train_x.median()
    scale = (train_x.quantile(0.75) - train_x.quantile(0.25)).replace(0, np.nan).fillna(train_x.std().replace(0, np.nan)).fillna(1.0)
    x = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(med)
    z = ((x - med) / scale).abs()
    out["pool_novelty"] = z.mean(axis=1).fillna(0.0).to_numpy(float)
    out["support_guard_ok"] = out["family_support_count"] > 0
    return out


def fixed_decision(df: pd.DataFrame) -> np.ndarray:
    dec = np.zeros(len(df), dtype=int)
    for idx in df[df["fixed_gate_pass"].astype(bool)].index:
        dec[df.index.get_loc(idx)] = 2
    dec[df["qcore"].to_numpy(int) <= 0] = 0
    return dec


def fixed_route_score(df: pd.DataFrame) -> np.ndarray:
    score = df["fixed_gate_pass"].astype(float).to_numpy()
    for col, sign, weight in [
        ("delta_abs_margin_5ep", 1.0, 0.35),
        ("delta_novel_mass_5ep", -1.0, 0.15),
        ("delta_entropy_5ep", -1.0, 0.15),
        ("base_to_novel_ratio_5ep", -1.0, 0.20),
        ("high_conf_base_flip_ratio_5ep", -1.0, 0.20),
    ]:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(float)
            if sign < 0:
                values = -np.abs(values)
            score += weight * values
    return score


def route_swap(df: pd.DataFrame, pred: pd.DataFrame, cfg: Config) -> np.ndarray:
    dec = fixed_decision(df)
    qok = df["qcore"].to_numpy(int) > 0
    fixed_full = [i for i, d in enumerate(dec) if d == 2]
    no_pass_pools = []
    for pool, ids0 in df.groupby("pool_id").groups.items():
        locs = [df.index.get_loc(i) for i in ids0]
        if not any(dec[locs] == 2):
            no_pass_pools.append((pool, list(ids0)))

    rescue_rows = []
    for pool, ids in no_pass_pools:
        for idx in ids:
            loc = df.index.get_loc(idx)
            family = str(df.loc[idx, "family"])
            if not qok[loc]:
                continue
            if family in RESERVE_ONLY and not cfg.allow_reserve_only:
                continue
            if family not in RESCUE_ALLOWLIST and family not in RESERVE_ONLY:
                continue
            row = pred.loc[idx]
            if row.get("family_support_count", 0) < cfg.min_family_support:
                continue
            if row.get("pool_novelty", 0.0) > cfg.max_pool_novelty:
                continue
            if row["utility_lcb"] < cfg.utility_min:
                continue
            if row["p_base_risk"] > cfg.p_risk_max:
                continue
            if row["pred_base_drop"] > cfg.base_upper_max:
                continue
            if row["uncertainty"] > cfg.uncertainty_max:
                continue
            rescue_rows.append((float(row["swap_score"]), idx, pool))
    rescue_rows.sort(reverse=True, key=lambda x: x[0])

    demote_rows = []
    for loc in fixed_full:
        idx = df.index[loc]
        row = pred.loc[idx]
        # Low predicted utility, high risk, or weak score are first to swap out.
        demote_score = float(row["swap_score"])
        demote_rows.append((demote_score, idx))
    demote_rows.sort(key=lambda x: x[0])

    used_pools: set[str] = set()
    used_demote: set[int] = set()
    swaps = min(len(rescue_rows), len(demote_rows))
    for score, rescue_idx, pool in rescue_rows:
        if len(used_demote) >= swaps:
            break
        if pool in used_pools:
            continue
        demote_idx = None
        for _, cand in demote_rows:
            if cand not in used_demote:
                demote_idx = cand
                break
        if demote_idx is None:
            break
        rescue_loc = df.index.get_loc(rescue_idx)
        demote_loc = df.index.get_loc(demote_idx)
        dec[demote_loc] = 0
        dec[rescue_loc] = 2
        used_demote.add(demote_idx)
        used_pools.add(pool)
    dec[~qok] = 0
    return dec


def pool_metrics(df: pd.DataFrame, dec: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    tmp = df.copy()
    tmp["_dec"] = dec
    tmp["_score"] = score
    rows = []
    for pool, g in tmp.groupby("pool_id"):
        best = g.sort_values("utility_20ep", ascending=False).iloc[0]
        act = g[g["_dec"] > 0].copy()
        full = g[g["_dec"] == 2].copy()
        if len(act):
            chosen = act.sort_values(["_dec", "_score"], ascending=[False, False]).iloc[0]
            u = float(chosen["utility_20ep"])
            d = float(chosen["delta_HM_20ep"])
            b = float(chosen["base_drop_20ep"])
            cid = str(chosen["candidate_id"])
        else:
            u = d = b = 0.0
            cid = ""
        top3 = g.sort_values("_score", ascending=False).head(min(3, len(g)))["candidate_id"].astype(str).tolist()
        rows.append(
            {
                "pool_id": pool,
                "chosen_candidate_id": cid,
                "chosen_utility": u,
                "chosen_delta": d,
                "chosen_base_drop": b,
                "top3_retains_best": float(str(best["candidate_id"]) in top3),
                "full_count": int(len(full)),
                "reserve_count": int((act["_dec"] == 1).sum()),
                "all_full_cost": float(g["full_candidate_gpu_hours"].fillna(1.0).sum()),
                "full_cost": float(full["full_candidate_gpu_hours"].fillna(1.0).sum()) if len(full) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, dec: np.ndarray, score: np.ndarray, meta: dict) -> dict:
    pools = pool_metrics(df, dec, score)
    active = df[dec > 0]
    full = df[dec == 2]
    rescue_full = full[~full["fixed_gate_pass"].astype(bool)]
    y = (df["utility_20ep"] > 0).astype(int)
    auroc = np.nan
    auprc = np.nan
    if y.nunique() >= 2:
        auroc = float(roc_auc_score(y, score))
        auprc = float(average_precision_score(y, score))
    return {
        **meta,
        "n_rows": int(len(df)),
        "n_pools": int(df["pool_id"].nunique()),
        "AUROC": auroc,
        "AUPRC": auprc,
        "mean_utility": float(pools["chosen_utility"].mean()) if len(pools) else 0.0,
        "mean_delta_HM": float(pools["chosen_delta"].mean()) if len(pools) else 0.0,
        "base_risk": float(active["base_drop_20ep"].mean()) if len(active) else 0.0,
        "mean_base_drop": float(active["base_drop_20ep"].mean()) if len(active) else 0.0,
        "selected_count": int((dec == 2).sum()),
        "reserve_count": int((dec == 1).sum()),
        "topk_retention": float(pools["top3_retains_best"].mean()) if len(pools) else np.nan,
        "below_reference_activations": int((active["delta_HM_20ep"] < 0).sum()) if len(active) else 0,
        "rescue_full_count": int(len(rescue_full)),
        "rescue_positive_full_count": int((rescue_full["utility_20ep"] > 0).sum()) if len(rescue_full) else 0,
        "rescue_positive_rate": float((rescue_full["utility_20ep"] > 0).mean()) if len(rescue_full) else 0.0,
        "unique_recovered_base": int(rescue_full[rescue_full["utility_20ep"] > 0]["base_candidate_id"].nunique()) if len(rescue_full) else 0,
        "same_full_count_as_fixed": np.nan,
        "full_cost": float(pools["full_cost"].sum()) if len(pools) else 0.0,
        "all_full_cost": float(pools["all_full_cost"].sum()) if len(pools) else 0.0,
        "cost_reduction_vs_train_all": float(1 - pools["full_cost"].sum() / pools["all_full_cost"].sum()) if len(pools) and pools["all_full_cost"].sum() > 0 else np.nan,
    }


def run_fold(df: pd.DataFrame, features: dict[str, list[str]], fold: pd.Series, cfg: Config) -> tuple[dict, pd.DataFrame]:
    base = df["base_candidate_id"].astype(str)
    held_seed = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    held_bases = set(base[held_seed])
    held = base.isin(held_bases)
    outer_train = ~held
    train, val = inner_split(df, outer_train)
    cols = features[cfg.feature_set]
    pred = fit_dual_heads(df, train, val, cols, cfg)
    pred = add_support_guards(df, pred, train | val, cols)
    held_df = df[held].copy().reset_index(drop=True)
    held_pred = pred.loc[held].copy().reset_index(drop=True)
    dec = route_swap(held_df, held_pred, cfg)
    fixed = fixed_decision(held_df)
    learned_sum = summarize(
        held_df,
        dec,
        held_pred["swap_score"].to_numpy(float),
        {
            "router": "dual_head_swap_rescue",
            "config": cfg.name,
            "feature_set": cfg.feature_set,
            "utility_model": cfg.utility_model,
            "risk_model": cfg.risk_model,
            "rank_model": cfg.rank_model,
            "protocol": fold["protocol"],
            "holdout": fold["holdout"],
            "group_column": fold["group_column"],
        },
    )
    fixed_sum = summarize(
        held_df,
        fixed,
        fixed_route_score(held_df),
        {
            "router": "fixed_gate_replay",
            "config": "fixed",
            "feature_set": "baseline",
            "utility_model": "fixed",
            "risk_model": "fixed",
            "rank_model": "fixed",
            "protocol": fold["protocol"],
            "holdout": fold["holdout"],
            "group_column": fold["group_column"],
        },
    )
    learned_sum["same_full_count_as_fixed"] = bool(learned_sum["selected_count"] == fixed_sum["selected_count"])
    learned_sum["full_cost_diff_vs_fixed"] = float(learned_sum["full_cost"] - fixed_sum["full_cost"])
    learned_sum["same_gpu_hour_as_fixed"] = bool(abs(learned_sum["full_cost_diff_vs_fixed"]) <= 1e-9)
    fixed_sum["same_full_count_as_fixed"] = True
    fixed_sum["full_cost_diff_vs_fixed"] = 0.0
    fixed_sum["same_gpu_hour_as_fixed"] = True
    pred_out = held_df.copy()
    pred_out["protocol"] = fold["protocol"]
    pred_out["holdout"] = fold["holdout"]
    pred_out["config"] = cfg.name
    pred_out["feature_set"] = cfg.feature_set
    pred_out["pred_utility"] = held_pred["pred_utility"].to_numpy(float)
    pred_out["pred_base_drop"] = held_pred["pred_base_drop"].to_numpy(float)
    pred_out["p_base_risk"] = held_pred["p_base_risk"].to_numpy(float)
    pred_out["family_support_count"] = held_pred["family_support_count"].to_numpy(int)
    pred_out["pool_support_count"] = held_pred["pool_support_count"].to_numpy(int)
    pred_out["pool_novelty"] = held_pred["pool_novelty"].to_numpy(float)
    pred_out["support_guard_ok"] = held_pred["support_guard_ok"].to_numpy(bool)
    pred_out["swap_score"] = held_pred["swap_score"].to_numpy(float)
    pred_out["fixed_decision"] = fixed
    pred_out["learned_decision"] = dec
    pred_out["is_rescue_full"] = (pred_out["learned_decision"] == 2) & (~pred_out["fixed_gate_pass"].astype(bool))
    return {"learned": learned_sum, "fixed": fixed_sum}, pred_out


def aggregate(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    group_cols = ["router", "config", "feature_set", "utility_model", "risk_model", "rank_model"]
    num_cols = [
        "AUROC",
        "AUPRC",
        "mean_utility",
        "mean_delta_HM",
        "base_risk",
        "mean_base_drop",
        "selected_count",
        "topk_retention",
        "below_reference_activations",
        "rescue_full_count",
        "rescue_positive_full_count",
        "rescue_positive_rate",
        "unique_recovered_base",
        "cost_reduction_vs_train_all",
        "full_cost",
        "full_cost_diff_vs_fixed",
    ]
    agg = df.groupby(group_cols, dropna=False)[num_cols].mean().reset_index()
    bool_cols = ["same_full_count_as_fixed", "same_gpu_hour_as_fixed"]
    for col in bool_cols:
        if col in df.columns:
            rates = df.groupby(group_cols, dropna=False)[col].mean().reset_index().rename(columns={col: f"{col}_rate"})
            agg = agg.merge(rates, on=group_cols, how="left")
    fixed = agg[agg["router"].eq("fixed_gate_replay")].head(1)
    if not fixed.empty:
        f = fixed.iloc[0]
        for col in ["mean_utility", "base_risk", "topk_retention", "selected_count", "full_cost"]:
            agg[f"{col}_diff_vs_fixed"] = agg[col] - float(f[col])
    return agg.sort_values(["mean_utility_diff_vs_fixed", "unique_recovered_base", "base_risk_diff_vs_fixed"], ascending=[False, False, True])


def report_text(df: pd.DataFrame, folds_df: pd.DataFrame, agg: pd.DataFrame, recovered: pd.DataFrame, out: Path) -> str:
    fixed = agg[agg["router"].eq("fixed_gate_replay")].head(1)
    best = agg[agg["router"].eq("dual_head_swap_rescue")].head(1)
    lines = [
        "# strict113 v2.4 dual-head global-swap router report",
        "",
        "本实验只在既有 QC-pass strict113 表上做 CPU-only learned-router 评估；未启动 segmentation 训练，未使用 GPU，未调用 wait_remote_experiment.py。",
        "",
        "## 设计变化",
        "- fixed gate 仍作为主协议证据。",
        "- learned router 改为 soft-boundary reserve escalation：utility/improve 头 + base-drop risk 头。",
        "- 决策分数为 expected utility - lambda * expected base risk，并加入 family guard 与 uncertainty guard。",
        "- pool/family uncertainty guard 使用训练折内 family support count 和 5ep-flow novelty，避免对训练中缺少邻域支撑的候选过度 rescue。",
        "- 预算不再要求局部 no-pass rescue 自己满足 exact same-budget，而是采用 global swap：救一个 no-pass FULL，同时撤掉一个低 predicted-utility fixed-pass FULL。",
        "- 报告同时保留 same full-count 与 GPU-hour proxy cost reduction。",
        "",
        "## 数据边界",
        f"- rows: {len(df)}；pools: {df['pool_id'].nunique()}；folds: {len(folds_df)}。",
        "- route-time features 不包含 dataset/split/regis/pool/candidate identity、source_type、20ep metrics、delta_HM、base_drop、utility、budget label、qcore。",
        "- qcore 只作为 deployment hard mask。",
        "",
        "## 总体结果",
    ]
    if not fixed.empty:
        f = fixed.iloc[0]
        lines.append(
            f"- fixed gate: mean utility={f['mean_utility']:.6f}, base-risk={f['base_risk']:.6f}, top-k={f['topk_retention']:.4f}, selected={f['selected_count']:.2f}。"
        )
    if not best.empty:
        b = best.iloc[0]
        lines.append(
            f"- best v2.4: {b['config']} {b['feature_set']}；mean utility={b['mean_utility']:.6f} "
            f"(diff={b.get('mean_utility_diff_vs_fixed', np.nan):+.6f}), base-risk={b['base_risk']:.6f} "
            f"(diff={b.get('base_risk_diff_vs_fixed', np.nan):+.6f}), top-k={b['topk_retention']:.4f}, "
            f"same-full-count rate={b.get('same_full_count_as_fixed_rate', np.nan):.4f}, "
            f"GPU-hour diff={b.get('full_cost_diff_vs_fixed', np.nan):+.6f}, unique recovered={b['unique_recovered_base']:.1f}。"
        )
    lines.extend(
        [
            "",
            "## recovered candidates",
            f"- unique recovered positive candidates: {recovered['base_candidate_id'].nunique() if not recovered.empty else 0}。",
        ]
    )
    if not recovered.empty:
        lines.append(recovered.head(12).to_markdown(index=False))
    lines.extend(
        [
            "",
            "## 结论口径",
            "- 如果 v2.4 仍未超过 fixed gate，应诚实写为：learned boundary 能发现 fixed rectangular gate 错过的正收益候选，但当前 strict113 监督仍不足以稳定替代 fixed gate。",
            "- 后续最小有效优化是定向补充 no-pass/低 base-drop 正例周边，同时补同 pool hard negatives。",
            "",
            f"输出目录：`{out}`。",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--input", type=Path, default=Path("outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/meta_router/strict113_v24_swap_router"))
    args = ap.parse_args()

    root = args.root.resolve()
    out = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(root / args.input)
    df, audit = clean_input(raw)
    feats = feature_sets(df)
    for name, cols in feats.items():
        audit.loc[audit["column"].isin(cols), "used_as_feature"] = True
    forbidden_used = audit[audit["forbidden"] & audit["used_as_feature"]]
    if len(forbidden_used):
        raise SystemExit("forbidden feature used: " + ", ".join(forbidden_used["column"].tolist()))
    folds_df = folds(df)
    rows: list[dict] = []
    pred_rows: list[pd.DataFrame] = []
    fixed_seen: set[tuple[str, str]] = set()
    for _, fold in folds_df.iterrows():
        fixed_key = (str(fold["protocol"]), str(fold["holdout"]))
        for cfg in CONFIGS:
            pair, pred = run_fold(df, feats, fold, cfg)
            rows.append(pair["learned"])
            if fixed_key not in fixed_seen:
                rows.append(pair["fixed"])
                fixed_seen.add(fixed_key)
            pred_rows.append(pred)
    by_fold = pd.DataFrame(rows)
    agg = aggregate(rows)
    preds = pd.concat(pred_rows, ignore_index=True, sort=False) if pred_rows else pd.DataFrame()
    recovered = preds[(preds.get("is_rescue_full", False)) & (preds["utility_20ep"] > 0)].copy() if not preds.empty else pd.DataFrame()
    if not recovered.empty:
        recovered = (
            recovered.sort_values(["utility_20ep", "swap_score"], ascending=[False, False])
            .groupby("base_candidate_id", as_index=False)
            .agg(
                candidate_id=("candidate_id", "first"),
                pool_id=("pool_id", "first"),
                dataset=("dataset", "first"),
                shot=("shot", "first"),
                regis=("regis", "first"),
                family=("family", "first"),
                fixed_gate_decision=("fixed_gate_decision", "first"),
                delta_HM_20ep=("delta_HM_20ep", "max"),
                utility_20ep=("utility_20ep", "max"),
                base_drop_20ep=("base_drop_20ep", "min"),
                best_config=("config", "first"),
                num_times_recovered=("is_rescue_full", "sum"),
            )
            .sort_values("utility_20ep", ascending=False)
        )

    df.to_csv(out / "clean_training_and_feature_audit.csv", index=False)
    audit.to_csv(out / "feature_audit.csv", index=False)
    (out / "feature_whitelists.json").write_text(json.dumps(feats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    folds_df.to_csv(out / "fold_manifest.csv", index=False)
    by_fold.to_csv(out / "router_results_by_fold.csv", index=False)
    agg.to_csv(out / "router_results_summary.csv", index=False)
    preds.to_csv(out / "outer_fold_predictions.csv", index=False)
    recovered.to_csv(out / "unique_recovered_candidates.csv", index=False)
    report = report_text(df, folds_df, agg, recovered, out)
    (out / "report_zh.md").write_text(report + "\n", encoding="utf-8")
    manifest = {
        "input": str(root / args.input),
        "out_dir": str(out),
        "rows": int(len(df)),
        "folds": int(len(folds_df)),
        "cpu_only": True,
        "no_gpu_used": True,
        "forbidden_feature_used": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
