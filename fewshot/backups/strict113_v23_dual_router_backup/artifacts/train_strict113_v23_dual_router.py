#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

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

TOP_LEVEL_FILES = {
    "clean_training_and_feature_audit.csv",
    "outer_fold_predictions.csv",
    "final_same_budget_comparison.csv",
    "unique_recovered_candidates.csv",
    "report_zh.md",
}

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
    "ranking_gain",
    "rescue_gain",
    "qcore",
    "fixed_gate_pass",
    "fixed_gate_decision",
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
}

PROTOCOLS = [
    ("leave-one-registration-out", "split", 4),
    ("leave-one-dataset-out", "dataset", 4),
    ("leave-one-family-out", "family", 4),
    ("leave-one-shot-out", "shot", 4),
    ("leave-one-pool-out", "pool_id", 2),
]


@dataclass(frozen=True)
class Config:
    name: str
    rescue_model: str
    rank_model: str
    feature_set: str
    utility_q: float
    base_q: float
    delta: float
    alpha: float
    utility_min: float
    uncertainty_max: float
    budget_factor: float
    change: str


ITERATIONS = [
    {
        "iteration": 1,
        "change": "enable true no-pass rescue with policy-level risk budget",
        "configs": [
            Config("i1_ridge_open", "ridge", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "enable_rescue"),
            Config("i1_elastic_open", "elasticnet", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "enable_rescue"),
            Config("i1_gbdt_open", "small_gbdt", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "enable_rescue"),
            Config("i1_quantile_open", "quantile", "ridge", "F2", 0.05, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "enable_rescue"),
        ],
    },
    {
        "iteration": 2,
        "change": "tighten rescue precision by utility lower-bound threshold",
        "configs": [
            Config("i2_ridge_u001", "ridge", "ridge", "F2", 0.50, 0.75, 0.003, 0.50, 0.001, 0.75, 1.00, "utility_threshold"),
            Config("i2_elastic_u001", "elasticnet", "ridge", "F2", 0.50, 0.75, 0.003, 0.50, 0.001, 0.75, 1.00, "utility_threshold"),
            Config("i2_gbdt_u001", "small_gbdt", "ridge", "F2", 0.50, 0.75, 0.003, 0.50, 0.001, 0.75, 1.00, "utility_threshold"),
            Config("i2_quantile_u0005", "quantile", "ridge", "F2", 0.05, 0.75, 0.003, 0.50, 0.0005, 0.75, 1.00, "utility_threshold"),
        ],
    },
    {
        "iteration": 3,
        "change": "risk probability alpha and base-drop delta calibration",
        "configs": [
            Config("i3_ridge_risk003", "ridge", "ridge", "F2", 0.25, 0.75, 0.003, 0.35, 0.000, 0.75, 1.00, "risk_probability"),
            Config("i3_ridge_risk005", "ridge", "ridge", "F2", 0.25, 0.75, 0.005, 0.35, 0.000, 0.75, 1.00, "risk_probability"),
            Config("i3_gbdt_risk003", "small_gbdt", "ridge", "F2", 0.25, 0.75, 0.003, 0.35, 0.000, 0.75, 1.00, "risk_probability"),
            Config("i3_quantile_risk005", "quantile", "ridge", "F2", 0.05, 0.75, 0.005, 0.35, 0.000, 0.75, 1.00, "risk_probability"),
        ],
    },
    {
        "iteration": 4,
        "change": "strategy budget; cap predicted rescued risk mass",
        "configs": [
            Config("i4_ridge_budget05", "ridge", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 0.50, "policy_budget"),
            Config("i4_elastic_budget05", "elasticnet", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 0.50, "policy_budget"),
            Config("i4_gbdt_budget05", "small_gbdt", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 0.50, "policy_budget"),
            Config("i4_quantile_budget05", "quantile", "ridge", "F2", 0.05, 0.75, 0.003, 0.50, 0.000, 0.75, 0.50, "policy_budget"),
        ],
    },
    {
        "iteration": 5,
        "change": "fixed-pass ranking branch; allow safe re-ranking inside pass pools",
        "configs": [
            Config("i5_rank_ridge", "ridge", "ridge", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "fixed_pass_ranker"),
            Config("i5_rank_elastic", "ridge", "elasticnet", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "fixed_pass_ranker"),
            Config("i5_rank_tree", "ridge", "shallow_tree", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "fixed_pass_ranker"),
            Config("i5_rank_gbdt", "ridge", "small_gbdt", "F2", 0.25, 0.75, 0.003, 0.50, 0.000, 0.75, 1.00, "fixed_pass_ranker"),
        ],
    },
    {
        "iteration": 6,
        "change": "final conservative dual branch; combine rescue precision and policy budget",
        "configs": [
            Config("i6_dual_ridge", "ridge", "ridge", "F2", 0.50, 0.75, 0.003, 0.35, 0.0005, 0.60, 0.75, "final_dual"),
            Config("i6_dual_elastic", "elasticnet", "ridge", "F2", 0.50, 0.75, 0.003, 0.35, 0.0005, 0.60, 0.75, "final_dual"),
            Config("i6_dual_gbdt", "small_gbdt", "ridge", "F2", 0.50, 0.75, 0.003, 0.35, 0.0005, 0.60, 0.75, "final_dual"),
            Config("i6_dual_quantile", "quantile", "ridge", "F2", 0.05, 0.75, 0.003, 0.35, 0.0005, 0.60, 0.75, "final_dual"),
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def strip_rep(cid: str) -> str:
    return re.sub(r"__strictrep\d+$", "", str(cid))


def parse_config(config: str) -> dict:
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
        v = float(m.group(1))
        out["cfg_expand_scale"] = v / 100 if v > 10 else v
    m = re.search(r"ai(\d{2,3})", text)
    if m:
        out["cfg_ai_threshold"] = float(m.group(1)) / 100
    m = re.search(r"ps(\d{2,3})", text)
    if m:
        out["cfg_ps_threshold"] = float(m.group(1)) / 100
    return out


def clean_input(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.copy()
    df["base_candidate_id"] = df["candidate_id"].map(strip_rep)
    df = df.drop_duplicates("candidate_id", keep="last").copy()
    for flag in ["strict_active_pair", "usable_for_5ep20ep"]:
        df = df[to_bool(df[flag])].copy()
    df = df[df["train_eligibility"].astype(str).eq("main_train")].copy()
    df = df[~df["source_type"].astype(str).str.contains("reconstruct|backfill|full20", case=False, regex=True, na=False)].copy()
    for col in [
        "delta_HM_20ep",
        "utility_20ep",
        "base_drop_20ep",
        "budget_tier_label",
        "qcore",
        "full_candidate_gpu_hours",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=F1 + ["utility_20ep", "base_drop_20ep", "delta_HM_20ep"]).copy()
    df["fixed_gate_pass"] = to_bool(df["fixed_gate_pass"])
    df["qcore"] = pd.to_numeric(df["qcore"], errors="coerce").fillna(0).astype(int)
    df["rescue_gain"] = df["utility_20ep"].astype(float)
    # Gain relative to the fixed-gate chosen PASS inside a pool.
    fixed_ref = {}
    for pool, g in df.groupby("pool_id"):
        fp = g[g["fixed_gate_pass"]].copy()
        fixed_ref[pool] = float(fp.sort_values("utility_20ep", ascending=False)["utility_20ep"].iloc[0]) if len(fp) else 0.0
    df["ranking_gain"] = df.apply(lambda r: float(r["utility_20ep"]) - fixed_ref.get(r["pool_id"], 0.0), axis=1)
    meta = pd.DataFrame([parse_config(x) for x in df["config"].astype(str)])
    meta.index = df.index
    for c in meta.columns:
        df[c] = meta[c]
    removed = []
    for c in ["sampled_points", "feat_complete", "label_complete"]:
        if c in df.columns:
            removed.append({"column": c, "reason": "explicitly_removed"})
    if "short_candidate_gpu_hours" in df.columns and df["short_candidate_gpu_hours"].isna().any():
        removed.append({"column": "short_candidate_gpu_hours", "reason": "incomplete_coverage_removed"})
    audit = []
    for c in sorted(df.columns):
        audit.append(
            {
                "column": c,
                "missing": int(df[c].isna().sum()),
                "forbidden": c in FORBIDDEN,
                "used_as_feature": False,
                "explicitly_removed": any(r["column"] == c for r in removed),
                "reason": "",
            }
        )
    audit.extend({**r, "missing": np.nan, "forbidden": True, "used_as_feature": False, "explicitly_removed": True} for r in removed)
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
    sets = {"F1": F1, "F2": F1 + parsed + existing}
    return {
        k: [c for c in cols if c in df.columns and c not in FORBIDDEN and not df[c].isna().all()]
        for k, cols in sets.items()
    }


def preprocessor(df: pd.DataFrame, cols: list[str]) -> ColumnTransformer:
    cat, num = [], []
    for c in cols:
        if df[c].dtype == object or str(df[c].dtype).startswith("category") or df[c].dtype == bool:
            cat.append(c)
        else:
            num.append(c)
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


def regressor(name: str, quantile: float | None = None):
    if name == "ridge":
        return Ridge(alpha=2.0)
    if name == "elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.25, max_iter=5000, random_state=SEED)
    if name == "small_gbdt":
        return GradientBoostingRegressor(n_estimators=30, learning_rate=0.05, max_depth=2, random_state=SEED)
    if name == "shallow_tree":
        return DecisionTreeRegressor(max_depth=2, min_samples_leaf=4, random_state=SEED)
    if name == "quantile":
        return QuantileRegressor(quantile=quantile if quantile is not None else 0.5, alpha=0.002, solver="highs")
    return Ridge(alpha=2.0)


def folds(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = df["base_candidate_id"].astype(str)
    for protocol, col, min_held in PROTOCOLS:
        for holdout in sorted(df[col].dropna().astype(str).unique()):
            seed = df[col].astype(str).eq(str(holdout))
            held_bases = set(base[seed])
            held = base.isin(held_bases)
            train = ~held
            if held.sum() >= min_held and train.sum() >= 20:
                rows.append(
                    {
                        "protocol": protocol,
                        "group_column": col,
                        "holdout": holdout,
                        "n_train_outer": int(train.sum()),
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


def fit_heads(df: pd.DataFrame, train: pd.Series, val: pd.Series, cols: list[str], cfg: Config, branch: str) -> pd.DataFrame:
    fit = train | val
    target = "ranking_gain" if branch == "rank" else "rescue_gain"
    pred_gain = np.full(len(df), float(df.loc[train, target].mean()) if train.sum() else 0.0)
    pred_base = np.full(len(df), float(df.loc[train, "base_drop_20ep"].mean()) if train.sum() else 0.0)
    p_risk = np.full(len(df), float((df.loc[train, "base_drop_20ep"] > cfg.delta).mean()) if train.sum() else 0.5)
    if fit.sum() >= 8:
        if cfg.rescue_model == "logistic" and branch == "rescue":
            y = (df.loc[fit, target] > 0).astype(int)
            if y.nunique() >= 2:
                pipe = Pipeline([("prep", preprocessor(df, cols)), ("model", LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED))])
                pipe.fit(df.loc[fit, cols], y)
                classes = list(pipe.named_steps["model"].classes_)
                prob = pipe.predict_proba(df[cols])[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
                pred_gain = prob - 0.5
        else:
            model_name = cfg.rank_model if branch == "rank" else cfg.rescue_model
            q = cfg.utility_q if model_name == "quantile" else None
            pipe = Pipeline([("prep", preprocessor(df, cols)), ("model", regressor(model_name, q))])
            pipe.fit(df.loc[fit, cols], df.loc[fit, target].astype(float))
            pred_gain = pipe.predict(df[cols]).astype(float)
        b_pipe = Pipeline([("prep", preprocessor(df, cols)), ("model", regressor("quantile", cfg.base_q))])
        b_pipe.fit(df.loc[fit, cols], df.loc[fit, "base_drop_20ep"].astype(float))
        pred_base = np.maximum(0, b_pipe.predict(df[cols]).astype(float))
        y_risk = (df.loc[fit, "base_drop_20ep"] > cfg.delta).astype(int)
        if y_risk.nunique() >= 2:
            r_clf = Pipeline([("prep", preprocessor(df, cols)), ("model", LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED))])
            r_clf.fit(df.loc[fit, cols], y_risk)
            classes = list(r_clf.named_steps["model"].classes_)
            p_risk = r_clf.predict_proba(df[cols])[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
    if val.sum():
        sigma = float(np.nanstd(df.loc[val, target].to_numpy(float) - pred_gain[val.to_numpy()]))
        uncertainty = np.abs(pred_gain - np.nanmedian(pred_gain[val.to_numpy()])) / (np.nanstd(pred_gain[val.to_numpy()]) + 1e-6)
        uncertainty = 1 / (1 + uncertainty)
    else:
        sigma = float(df.loc[train, target].std() or 0.0)
        uncertainty = np.full(len(df), 0.5)
    return pd.DataFrame(
        {
            f"{branch}_pred_gain": pred_gain,
            f"{branch}_gain_lcb": pred_gain - cfg.utility_q * sigma,
            f"{branch}_base_upper": pred_base,
            f"{branch}_p_risk": np.clip(p_risk, 1e-4, 1 - 1e-4),
            f"{branch}_uncertainty": np.clip(uncertainty, 0, 1),
            f"{branch}_score": pred_gain - pred_base - p_risk,
        },
        index=df.index,
    )


def fixed_choice(df: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(df), dtype=int)
    for pool, ids in df.groupby("pool_id").groups.items():
        ids = list(ids)
        fp = df.loc[ids][df.loc[ids, "fixed_gate_pass"].astype(bool)]
        if len(fp):
            best = fp.sort_values("utility_20ep", ascending=False).index[0]
            out[df.index.get_loc(best)] = 2
    return out


def route_dual(df: pd.DataFrame, rank: pd.DataFrame, rescue: pd.DataFrame, cfg: Config, risk_budget: float) -> np.ndarray:
    dec = fixed_choice(df)
    qok = df["qcore"].astype(float).to_numpy() > 0
    risk_used = 0.0
    for pool, ids0 in df.groupby("pool_id").groups.items():
        ids = list(ids0)
        locs = [df.index.get_loc(i) for i in ids]
        has_pass = bool((dec[locs] == 2).any())
        if has_pass:
            fp = [i for i in ids if bool(df.loc[i, "fixed_gate_pass"])]
            if len(fp) > 1:
                cand = rank.loc[fp].copy()
                allowed = (
                    (cand["rank_gain_lcb"] > 0)
                    & (cand["rank_base_upper"] <= cfg.delta)
                    & (cand["rank_p_risk"] <= cfg.alpha)
                    & (cand["rank_uncertainty"] <= cfg.uncertainty_max)
                )
                if allowed.any():
                    best = cand[allowed].sort_values("rank_score", ascending=False).index[0]
                    dec[locs] = 0
                    dec[df.index.get_loc(best)] = 2
        else:
            cand = rescue.loc[ids].copy()
            allowed = (
                qok[locs]
                & (cand["rescue_gain_lcb"].to_numpy() > cfg.utility_min)
                & (cand["rescue_base_upper"].to_numpy() <= cfg.delta)
                & (cand["rescue_p_risk"].to_numpy() <= cfg.alpha)
                & (cand["rescue_uncertainty"].to_numpy() <= cfg.uncertainty_max)
            )
            if allowed.any():
                choices = cand.iloc[np.where(allowed)[0]].sort_values("rescue_score", ascending=False)
                for idx, row in choices.iterrows():
                    risk_cost = float(row["rescue_p_risk"] * max(row["rescue_base_upper"], 0.0))
                    if risk_used + risk_cost <= risk_budget + 1e-12:
                        dec[df.index.get_loc(idx)] = 2
                        risk_used += risk_cost
                        break
                if not (dec[locs] == 2).any():
                    idx = choices.index[0]
                    dec[df.index.get_loc(idx)] = 1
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
                "chosen_base": b,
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
    act = df[dec > 0]
    full = df[dec == 2]
    y = (df["utility_20ep"] > 0).astype(int)
    auprc = np.nan
    if y.nunique() >= 2:
        auprc = float(average_precision_score(y, score))
    rescue_full = full[~full["fixed_gate_pass"].astype(bool)]
    rescue_act = act[~act["fixed_gate_pass"].astype(bool)]
    return {
        **meta,
        "n_rows": int(len(df)),
        "n_pools": int(df["pool_id"].nunique()),
        "mean_utility": float(pools["chosen_utility"].mean()) if len(pools) else 0.0,
        "base_risk": float(act["base_drop_20ep"].mean()) if len(act) else 0.0,
        "topk_retention": float(pools["top3_retains_best"].mean()) if len(pools) else np.nan,
        "selected_count": int((dec == 2).sum()),
        "reserve_count": int((dec == 1).sum()),
        "rescue_full_count": int(len(rescue_full)),
        "rescue_activated_count": int(len(rescue_act)),
        "rescue_positive_rate": float((rescue_act["utility_20ep"] > 0).mean()) if len(rescue_act) else 0.0,
        "unique_recovered_base": int(rescue_act[rescue_act["utility_20ep"] > 0]["base_candidate_id"].nunique()) if len(rescue_act) else 0,
        "all_full_from_fixed_pass": bool(len(full) > 0 and len(rescue_full) == 0),
        "below_reference_activations": int((act["delta_HM_20ep"] < 0).sum()) if len(act) else 0,
        "AUPRC": auprc,
        "cost_reduction": float(1 - pools["full_cost"].sum() / pools["all_full_cost"].sum()) if pools["all_full_cost"].sum() > 0 else np.nan,
    }


def run_fold(df: pd.DataFrame, feats: dict[str, list[str]], fold: pd.Series, cfg: Config):
    base = df["base_candidate_id"].astype(str)
    held_seed = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    held_bases = set(base[held_seed])
    held = base.isin(held_bases)
    outer_train = ~held
    train, val = inner_split(df, outer_train)
    cols = feats[cfg.feature_set]
    rank = fit_heads(df, train, val, cols, cfg, "rank")
    rescue = fit_heads(df, train, val, cols, cfg, "rescue")
    # Strategy budget determined only from inner validation fixed base risk.
    fixed_dec_all = fixed_choice(df)
    fixed_score = np.where(fixed_dec_all == 2, 1.0, 0.0)
    val_mask = val if val.sum() else outer_train
    fixed_inner = summarize(df.loc[val_mask], fixed_dec_all[val_mask.to_numpy()], fixed_score[val_mask.to_numpy()], {"router": "fixed_inner"})
    risk_budget = max(0.0, float(fixed_inner["base_risk"]) * max(1, int(df.loc[val_mask, "pool_id"].nunique())) * cfg.budget_factor)
    dec = route_dual(df, rank, rescue, cfg, risk_budget)
    score = (rank["rank_score"].fillna(0).to_numpy() + rescue["rescue_score"].fillna(0).to_numpy()) / 2
    fixed_held = fixed_dec_all[held.to_numpy()]
    learned_held = dec[held.to_numpy()]
    meta = {
        "iteration_config": cfg.name,
        "model": cfg.rescue_model,
        "rank_model": cfg.rank_model,
        "feature_set": cfg.feature_set,
        "protocol": fold["protocol"],
        "holdout": fold["holdout"],
        "group_column": fold["group_column"],
        "delta": cfg.delta,
        "alpha": cfg.alpha,
        "risk_budget": risk_budget,
    }
    fixed_meta = {**meta, "iteration_config": "fixed_gate", "model": "fixed_gate", "rank_model": "fixed_gate", "feature_set": "baseline"}
    mf = summarize(df.loc[held], fixed_held, fixed_score[held.to_numpy()], fixed_meta)
    ml = summarize(df.loc[held], learned_held, score[held.to_numpy()], meta)
    pred = df.loc[held].copy()
    pred["iteration_config"] = cfg.name
    pred["protocol"] = fold["protocol"]
    pred["holdout"] = fold["holdout"]
    pred["router_decision"] = learned_held
    for c in rank.columns:
        pred[c] = rank.loc[held, c].to_numpy()
    for c in rescue.columns:
        pred[c] = rescue.loc[held, c].to_numpy()
    pred["router_score"] = score[held.to_numpy()]
    return mf, ml, pred


def evaluate(df: pd.DataFrame, feats: dict[str, list[str]], fold_df: pd.DataFrame, cfg: Config, n_jobs: int):
    outs = Parallel(n_jobs=n_jobs, backend="loky")(delayed(run_fold)(df, feats, fold, cfg) for _, fold in fold_df.iterrows())
    fixed, learned, preds = [], [], []
    for mf, ml, pr in outs:
        fixed.append(mf)
        learned.append(ml)
        preds.append(pr)
    return pd.DataFrame(fixed), pd.DataFrame(learned), pd.concat(preds, ignore_index=True)


def bootstrap_low(diffs: np.ndarray, n: int = 2000) -> float:
    diffs = np.asarray(diffs, float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return np.nan
    vals = [float(np.mean(RNG.choice(diffs, len(diffs), replace=True))) for _ in range(n)]
    return float(np.quantile(vals, 0.025))


def summarize_config(fixed: pd.DataFrame, learned: pd.DataFrame, preds: pd.DataFrame) -> dict:
    merged = learned.merge(
        fixed[["protocol", "holdout", "mean_utility", "base_risk", "topk_retention", "selected_count"]],
        on=["protocol", "holdout"],
        suffixes=("_learned", "_fixed"),
    )
    byp = merged.groupby("protocol").agg({"mean_utility_learned": "mean", "mean_utility_fixed": "mean"}).reset_index()
    byp["beat"] = byp["mean_utility_learned"] > byp["mean_utility_fixed"]
    rec = preds[(preds["router_decision"].astype(int) > 0) & (~preds["fixed_gate_pass"].astype(bool))]
    rec_pos = rec[rec["utility_20ep"] > 0]
    fixed_base = float(fixed["base_risk"].mean())
    learned_base = float(learned["base_risk"].mean())
    summary = {
        "iteration_config": str(learned["iteration_config"].iloc[0]),
        "model": str(learned["model"].iloc[0]),
        "rank_model": str(learned["rank_model"].iloc[0]),
        "feature_set": str(learned["feature_set"].iloc[0]),
        "mean_utility": float(learned["mean_utility"].mean()),
        "fixed_mean_utility": float(fixed["mean_utility"].mean()),
        "utility_diff": float(learned["mean_utility"].mean() - fixed["mean_utility"].mean()),
        "base_risk": learned_base,
        "fixed_base_risk": fixed_base,
        "topk_retention": float(learned["topk_retention"].mean()),
        "fixed_topk_retention": float(fixed["topk_retention"].mean()),
        "selected_count": float(learned["selected_count"].mean()),
        "fixed_selected_count": float(fixed["selected_count"].mean()),
        "exact_same_budget": bool(np.all(merged["selected_count_learned"].to_numpy() == merged["selected_count_fixed"].to_numpy())),
        "worst_group_base_ratio": float((merged["base_risk_learned"] / (merged["base_risk_fixed"] + 1e-9)).replace([np.inf, -np.inf], np.nan).max()),
        "protocols_beat_fixed": int(byp["beat"].sum()),
        "bootstrap_utility_diff_low": bootstrap_low(merged["mean_utility_learned"].to_numpy() - merged["mean_utility_fixed"].to_numpy()),
        "unique_recovered_base": int(rec_pos["base_candidate_id"].nunique()),
        "rescued_positive_rate": float((rec["utility_20ep"] > 0).mean()) if len(rec) else 0.0,
        "all_full_from_fixed_pass": bool(learned["all_full_from_fixed_pass"].all()),
        "AUPRC": float(learned["AUPRC"].mean()),
        "cost_reduction": float(learned["cost_reduction"].mean()),
    }
    rescue_conditions = {
        "recovered_ge5": summary["unique_recovered_base"] >= 5,
        "rescued_positive_rate_ge60": summary["rescued_positive_rate"] >= 0.60,
        "not_all_full_fixed_pass": not summary["all_full_from_fixed_pass"],
    }
    final_conditions = {
        "exact_same_budget": summary["exact_same_budget"],
        "utility_gt_fixed": summary["utility_diff"] > 0,
        "base_risk_le_fixed": summary["base_risk"] <= summary["fixed_base_risk"] + 1e-12,
        "topk_ge_fixed": summary["topk_retention"] >= summary["fixed_topk_retention"] - 1e-12,
        "bootstrap_low_ge0": summary["bootstrap_utility_diff_low"] >= 0,
        "worst_group_base_ok": summary["worst_group_base_ratio"] <= 1.25,
    }
    summary["rescue_conditions"] = rescue_conditions
    summary["final_conditions"] = final_conditions
    summary["status"] = "SUCCESS" if all(rescue_conditions.values()) and all(final_conditions.values()) else "FAILED_TO_BEAT_FIXED_GATE"
    return summary


def choose_best(summaries: list[dict]) -> dict:
    def key(s):
        rc = sum(bool(v) for v in s["rescue_conditions"].values())
        fc = sum(bool(v) for v in s["final_conditions"].values())
        return (rc, fc, s["utility_diff"], s["unique_recovered_base"], s["rescued_positive_rate"], -max(0, s["base_risk"] - s["fixed_base_risk"]))
    return sorted(summaries, key=key, reverse=True)[0]


def write_outputs(out_dir: Path, df: pd.DataFrame, audit: pd.DataFrame, best: dict, fixed: pd.DataFrame, learned: pd.DataFrame, preds: pd.DataFrame, history: list[dict], final_status: str):
    art = out_dir / "artifacts"
    audit.to_csv(out_dir / "clean_training_and_feature_audit.csv", index=False)
    preds.to_csv(out_dir / "outer_fold_predictions.csv", index=False)
    comp = learned.merge(fixed[["protocol", "holdout", "mean_utility", "base_risk", "topk_retention", "selected_count"]], on=["protocol", "holdout"], suffixes=("_learned", "_fixed"))
    comp.to_csv(out_dir / "final_same_budget_comparison.csv", index=False)
    rec = preds[(preds["router_decision"].astype(int) > 0) & (~preds["fixed_gate_pass"].astype(bool)) & (preds["utility_20ep"] > 0)].copy()
    rows = []
    for bid, g in rec.groupby("base_candidate_id"):
        r = g.sort_values(["utility_20ep", "delta_HM_20ep"], ascending=False).iloc[0]
        rows.append(
            {
                "base_candidate_id": bid,
                "best_candidate_id": r["candidate_id"],
                "pool_id": r["pool_id"],
                "dataset": r["dataset"],
                "family": r["family"],
                "fixed_gate_decision": r["fixed_gate_decision"],
                "delta_HM_20ep": r["delta_HM_20ep"],
                "utility_20ep": r["utility_20ep"],
                "base_drop_20ep": r["base_drop_20ep"],
                "num_times_recovered": int(len(g)),
                "protocols": ";".join(sorted((g["protocol"].astype(str) + "=" + g["holdout"].astype(str)).unique())),
            }
        )
    unique = pd.DataFrame(rows)
    if unique.empty:
        unique = pd.DataFrame(columns=["base_candidate_id", "best_candidate_id"])
    else:
        unique = unique.sort_values(["utility_20ep", "delta_HM_20ep"], ascending=False)
    unique.to_csv(out_dir / "unique_recovered_candidates.csv", index=False)
    fixed_pass_contrib = int(((preds["router_decision"].astype(int) == 2) & (preds["fixed_gate_pass"].astype(bool))).sum())
    rescue_contrib = int(((preds["router_decision"].astype(int) > 0) & (~preds["fixed_gate_pass"].astype(bool))).sum())
    unmet = [f"rescue:{k}" for k, v in best["rescue_conditions"].items() if not v] + [f"final:{k}" for k, v in best["final_conditions"].items() if not v]
    lines = [
        "# LiBRA-3D learned meta-router v2.3 dual-branch report",
        "",
        f"Final status: `{final_status}`.",
        f"Autonomous iterations: {len(history)}.",
        f"Final main config: `{best['iteration_config']}`, rescue_model={best['model']}, rank_model={best['rank_model']}, feature_set={best['feature_set']}.",
        "",
        "## Fixed-pass ranking and no-pass rescue contributions",
        f"- Fixed-pass FULL records: {fixed_pass_contrib}.",
        f"- No-pass rescue activated records: {rescue_contrib}.",
        f"- Unique positive rescued base candidates: {best['unique_recovered_base']}.",
        f"- True utility>0 rate among rescued candidates: {best['rescued_positive_rate']:.4f}.",
        f"- All FULL candidates still from fixed PASS: {best['all_full_from_fixed_pass']}.",
        "",
        "## Final metrics",
        f"- exact same-budget: {best['exact_same_budget']}.",
        f"- utility diff learned-fixed: {best['utility_diff']:.6f}.",
        f"- learned/fixed utility: {best['mean_utility']:.6f} / {best['fixed_mean_utility']:.6f}.",
        f"- learned/fixed base-risk: {best['base_risk']:.6f} / {best['fixed_base_risk']:.6f}.",
        f"- learned/fixed top-k: {best['topk_retention']:.6f} / {best['fixed_topk_retention']:.6f}.",
        f"- bootstrap utility lower bound: {best['bootstrap_utility_diff_low']:.6f}.",
        f"- worst-group base-risk ratio: {best['worst_group_base_ratio']:.4f}.",
        "",
        "## Unmet conditions",
        "- " + ("none" if not unmet else ", ".join(unmet)),
        "",
        "## Iteration history",
    ]
    for h in history:
        lines.append(
            f"- iter {h['iteration']}: {h['change']}; best={h['best_iteration_config']}; "
            f"recovered={h['unique_recovered_base']}; positive_rate={h['rescued_positive_rate']:.3f}; "
            f"utility_diff={h['utility_diff']:.6f}; base={h['base_risk']:.6f}/{h['fixed_base_risk']:.6f}; status={h['status']}."
        )
    lines += ["", "## Conclusion"]
    if final_status == "SUCCESS":
        lines.append("v2.3 satisfies both the true rescue conditions and the final held-out success conditions.")
    else:
        lines.append("After six iterations, v2.3 did not satisfy all conditions. No local metric is promoted as success. Further progress requires more strict same-run supervision for low-base-drop positive-utility no-pass rescue cases, or stronger no-pass rescue coverage.")
    (out_dir / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fixed.to_csv(art / "best_fixed_by_fold.csv", index=False)
    learned.to_csv(art / "best_learned_by_fold.csv", index=False)
    pd.DataFrame(history).to_csv(art / "iteration_history.csv", index=False)
    with (art / "iteration_history.jsonl").open("w", encoding="utf-8") as f:
        for h in history:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    (art / "final_summary.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")

def enforce_top(out_dir: Path):
    art = out_dir / "artifacts"
    for p in list(out_dir.iterdir()):
        if p.is_file() and p.name not in TOP_LEVEL_FILES:
            shutil.move(str(p), str(art / p.name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv")
    ap.add_argument("--out-dir", default="outputs/meta_router/strict113_v23_dual_router")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    art = out / "artifacts"
    (art / "logs").mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input)
    df, audit = clean_input(raw)
    feats = feature_sets(df)
    used_forbidden = sorted(set(c for cols in feats.values() for c in cols) & FORBIDDEN)
    if used_forbidden:
        raise RuntimeError(f"forbidden features used: {used_forbidden}")
    fold_df = folds(df)
    df.to_csv(art / "clean_training_table.csv", index=False)
    fold_df.to_csv(art / "fold_manifest.csv", index=False)
    (art / "feature_whitelists.json").write_text(json.dumps(feats, ensure_ascii=False, indent=2), encoding="utf-8")
    all_summaries = []
    history = []
    best_payload = None
    final_status = "FAILED_TO_BEAT_FIXED_GATE"
    for it in ITERATIONS:
        summaries = []
        payloads = []
        for cfg in it["configs"][:8]:
            fixed, learned, preds = evaluate(df, feats, fold_df, cfg, args.n_jobs)
            summ = summarize_config(fixed, learned, preds)
            summ["iteration"] = it["iteration"]
            summ["change"] = it["change"]
            summaries.append(summ)
            payloads.append((summ, fixed, learned, preds))
            all_summaries.append(summ)
        best_it = choose_best(summaries)
        best_idx = [s["iteration_config"] for s in summaries].index(best_it["iteration_config"])
        if best_payload is None or choose_best([best_payload[0], best_it])["iteration_config"] == best_it["iteration_config"]:
            best_payload = payloads[best_idx]
        hist = {
            "iteration": it["iteration"],
            "change": it["change"],
            "best_iteration_config": best_it["iteration_config"],
            "unique_recovered_base": best_it["unique_recovered_base"],
            "rescued_positive_rate": best_it["rescued_positive_rate"],
            "utility_diff": best_it["utility_diff"],
            "base_risk": best_it["base_risk"],
            "fixed_base_risk": best_it["fixed_base_risk"],
            "status": best_it["status"],
            "rescue_conditions": best_it["rescue_conditions"],
            "final_conditions": best_it["final_conditions"],
        }
        history.append(hist)
        with (art / "iteration_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(hist, ensure_ascii=False) + "\n")
        pd.DataFrame(all_summaries).to_csv(art / "all_iteration_summaries.csv", index=False)
        if best_it["status"] == "SUCCESS":
            final_status = "SUCCESS"
            best_payload = payloads[best_idx]
            break
    assert best_payload is not None
    best, fixed, learned, preds = best_payload
    write_outputs(out, df, audit, best, fixed, learned, preds, history, final_status)
    shutil.copy2(Path(__file__), art / "train_strict113_v23_dual_router.py")
    rows = []
    for p in sorted(out.rglob("*")):
        if p.is_file():
            rows.append({"relative_path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    pd.DataFrame(rows).to_csv(art / "dependency_and_file_manifest.csv", index=False)
    enforce_top(out)
    print(json.dumps({"status": final_status, "iterations": len(history), "best": best, "out_dir": args.out_dir}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
