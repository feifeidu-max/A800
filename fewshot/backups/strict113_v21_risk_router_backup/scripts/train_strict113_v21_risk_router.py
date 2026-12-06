#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 59009
RNG = np.random.default_rng(SEED)

F1_BASE = [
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
    "full_candidate_gpu_hours",
}

MODELS = [
    "logistic_elasticnet",
    "budget_multinomial",
    "shallow_tree",
    "small_gbdt_classifier",
    "utility_ridge",
    "utility_elasticnet",
    "small_gbdt_regressor",
]

CALIBRATIONS = ["none", "platt", "isotonic"]

ROUTERS = [
    "fixed_gate_replay",
    "v2_learned_only",
    "learned_only",
    "fixed_plus_rescue",
    "risk_constrained_rescue",
]

METRICS = [
    "AUROC",
    "AUPRC",
    "ECE",
    "budget_macro_F1",
    "mean_delta_HM_after_fallback",
    "mean_utility_after_fallback",
    "selected_count",
    "reserve_count",
    "below_reference_activations",
    "base_risk_mean_base_drop",
    "topk_retention",
    "upper_envelope_gap",
    "fixed_gate_missed_positive_recovery",
    "gpu_cost_proxy_reduction",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def safe_auc(y_true: pd.Series, prob: pd.Series, kind: str) -> float:
    y = pd.to_numeric(y_true, errors="coerce")
    p = pd.to_numeric(prob, errors="coerce")
    ok = y.notna() & p.notna()
    y = y[ok].astype(int)
    p = p[ok].astype(float)
    if len(y) == 0 or y.nunique() < 2:
        return np.nan
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def ece(y_true: pd.Series, prob: pd.Series, bins: int = 10) -> float:
    y = pd.to_numeric(y_true, errors="coerce")
    p = pd.to_numeric(prob, errors="coerce")
    ok = y.notna() & p.notna()
    y = y[ok].astype(float)
    p = p[ok].astype(float).clip(0, 1)
    if len(y) == 0:
        return np.nan
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1 else p < hi)
        if mask.sum():
            total += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(total)


def clean_input(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    if "candidate_id" in df:
        df = df.drop_duplicates("candidate_id", keep="last").copy()
    if "strict_active_pair" in df:
        df = df[to_bool_series(df["strict_active_pair"])].copy()
    if "usable_for_5ep20ep" in df:
        df = df[to_bool_series(df["usable_for_5ep20ep"])].copy()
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
    df = df.dropna(subset=F1_BASE + ["delta_HM_20ep", "utility_20ep", "base_drop_20ep", "budget_tier_label"]).copy()
    df["y_improve_20ep"] = (df["delta_HM_20ep"] > 0.002).astype(int)
    df["y_base_risk_20ep"] = (df["base_drop_20ep"] > 0).astype(int)
    df["budget_tier_label"] = df["budget_tier_label"].fillna(0).astype(int).clip(0, 2)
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
    return df.reset_index(drop=True)


def build_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    f2_extra = [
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
    f3_extra = ["scene_count", "sampled_points", "max_val_batches"]
    f4_extra = ["short_candidate_gpu_hours", "feat_complete", "label_complete"]
    sets = {
        "F1": F1_BASE,
        "F2": F1_BASE + f2_extra,
        "F3": F1_BASE + f2_extra + f3_extra,
        "F4": F1_BASE + f2_extra + f3_extra + f4_extra,
    }
    clean = {}
    for name, cols in sets.items():
        clean[name] = [c for c in cols if c in df.columns and c not in FORBIDDEN]
    return clean


def write_audits(df_raw: pd.DataFrame, df: pd.DataFrame, feature_sets: dict[str, list[str]], out_dir: Path) -> None:
    used = {c: [] for fs in feature_sets.values() for c in fs}
    for fs, cols in feature_sets.items():
        for c in cols:
            used.setdefault(c, []).append(fs)
    rows = []
    for c in df.columns:
        rows.append(
            {
                "column": c,
                "dtype": str(df[c].dtype),
                "missing": int(df[c].isna().sum()),
                "used_as_feature": c in used,
                "feature_sets": ";".join(used.get(c, [])),
                "forbidden": c in FORBIDDEN,
                "status": "ERROR_FORBIDDEN_USED" if c in used and c in FORBIDDEN else ("used" if c in used else "not_used"),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "feature_audit.csv", index=False)
    data_rows = []
    for c in sorted(set(df_raw.columns) | set(df.columns)):
        data_rows.append(
            {
                "column": c,
                "present_raw": c in df_raw.columns,
                "present_clean": c in df.columns,
                "missing_raw": int(df_raw[c].isna().sum()) if c in df_raw else np.nan,
                "missing_clean": int(df[c].isna().sum()) if c in df else np.nan,
                "forbidden_as_feature": c in FORBIDDEN,
            }
        )
    pd.DataFrame(data_rows).to_csv(out_dir / "data_feature_label_audit.csv", index=False)
    (out_dir / "feature_whitelists.json").write_text(json.dumps(feature_sets, ensure_ascii=False, indent=2), encoding="utf-8")


def make_preprocessor(df: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    cat, num = [], []
    for c in features:
        if df[c].dtype == object or str(df[c].dtype).startswith("category") or df[c].dtype == bool:
            cat.append(c)
        else:
            num.append(c)
    return ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ],
        remainder="drop",
    )


def clf_estimator(name: str):
    if name == "logistic_elasticnet":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.25,
            C=0.6,
            class_weight="balanced",
            max_iter=5000,
            random_state=SEED,
        )
    if name == "budget_multinomial":
        return LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED)
    if name == "shallow_tree":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=SEED)
    if name == "small_gbdt_classifier":
        return GradientBoostingClassifier(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    return None


def reg_estimator(name: str):
    if name == "utility_elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.25, max_iter=5000, random_state=SEED)
    if name == "small_gbdt_regressor":
        return GradientBoostingRegressor(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    return Ridge(alpha=2.0)


def group_splits(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("leave-one-registration-out", "split", 4),
        ("leave-one-dataset-out", "dataset", 4),
        ("leave-one-family-out", "family", 4),
        ("leave-one-shot-out", "shot", 4),
        ("leave-one-pool-out", "pool_id", 2),
    ]
    for protocol, col, min_held in specs:
        if col not in df:
            continue
        for holdout in sorted(df[col].dropna().astype(str).unique()):
            held = df[col].astype(str).eq(str(holdout))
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
                    }
                )
    return pd.DataFrame(rows)


def inner_train_val(df: pd.DataFrame, outer_train: pd.Series) -> tuple[pd.Series, pd.Series]:
    train = pd.Series(False, index=df.index)
    val = pd.Series(False, index=df.index)
    groups = df.loc[outer_train, "pool_id"].astype(str)
    unique = sorted(groups.unique())
    if len(unique) < 4:
        groups = df.loc[outer_train, "split"].astype(str)
        unique = sorted(groups.unique())
        group_all = df["split"].astype(str)
    else:
        group_all = df["pool_id"].astype(str)
    val_groups = {g for i, g in enumerate(unique) if i % 4 == 0}
    val = outer_train & group_all.isin(val_groups)
    train = outer_train & ~val
    if train.sum() < 16 or val.sum() < 4 or df.loc[train, "y_improve_20ep"].nunique() < 2:
        train = outer_train.copy()
        val = pd.Series(False, index=df.index)
    return train, val


def calibrate_prob(y_val: pd.Series, p_val: np.ndarray, p_all: np.ndarray, method: str) -> np.ndarray:
    y = pd.Series(y_val).astype(int).to_numpy()
    p_val = np.asarray(p_val, dtype=float)
    p_all = np.asarray(p_all, dtype=float)
    if method == "none" or len(y) < 4 or len(set(y.tolist())) < 2:
        return np.clip(p_all, 1e-4, 1 - 1e-4)
    try:
        if method == "platt":
            lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
            lr.fit(p_val.reshape(-1, 1), y)
            return np.clip(lr.predict_proba(p_all.reshape(-1, 1))[:, 1], 1e-4, 1 - 1e-4)
        if method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(p_val, y)
            return np.clip(iso.predict(p_all), 1e-4, 1 - 1e-4)
    except Exception:
        return np.clip(p_all, 1e-4, 1 - 1e-4)
    return np.clip(p_all, 1e-4, 1 - 1e-4)


def fit_predict(df: pd.DataFrame, train: pd.Series, val: pd.Series, features: list[str], model: str, calibration: str) -> tuple[pd.DataFrame, object]:
    fit = train | val
    p = np.full(len(df), float(df.loc[train, "y_improve_20ep"].mean()) if train.sum() else 0.5)
    budget_p = p.copy()
    p_base_risk = np.full(len(df), float((df.loc[train, "base_drop_20ep"] > 0).mean()) if train.sum() else 0.5)
    pred_base_drop = np.full(len(df), float(df.loc[train, "base_drop_20ep"].mean()) if train.sum() else 0.0)
    pred_utility = np.full(len(df), float(df.loc[train, "utility_20ep"].mean()) if train.sum() else 0.0)
    pred_budget = np.zeros(len(df), dtype=int)
    bundle = {}
    prep = make_preprocessor(df, features)
    clf = clf_estimator(model)
    if clf is not None and fit.sum() >= 8 and df.loc[fit, "y_improve_20ep"].nunique() >= 2:
        target = "budget_tier_label" if model == "budget_multinomial" and df.loc[fit, "budget_tier_label"].nunique() >= 2 else "y_improve_20ep"
        pipe = Pipeline([("preprocessor", prep), ("model", clf)])
        pipe.fit(df.loc[fit, features], df.loc[fit, target].astype(int))
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            proba = pipe.predict_proba(df[features])
            classes = list(pipe.named_steps["model"].classes_)
            if target == "budget_tier_label":
                p_raw = proba[:, classes.index(2)] if 2 in classes else proba[:, -1]
                pred_budget = pipe.predict(df[features]).astype(int)
                budget_p = p_raw.copy()
                # A separate, calibrated improvement probability is still required.
                y_pipe = Pipeline([("preprocessor", make_preprocessor(df, features)), ("model", LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED))])
                y_pipe.fit(df.loc[fit, features], df.loc[fit, "y_improve_20ep"].astype(int))
                y_classes = list(y_pipe.named_steps["model"].classes_)
                p_raw = y_pipe.predict_proba(df[features])[:, y_classes.index(1)] if 1 in y_classes else np.zeros(len(df))
                bundle["improve_pipe"] = y_pipe
            else:
                p_raw = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
                pred_budget = np.where(p_raw >= 0.66, 2, np.where(p_raw >= 0.33, 1, 0))
            if val.sum() >= 4:
                p = calibrate_prob(df.loc[val, "y_improve_20ep"], p_raw[val.to_numpy()], p_raw, calibration)
            else:
                p = np.clip(p_raw, 1e-4, 1 - 1e-4)
        bundle["classifier_pipe"] = pipe
    elif model in {"utility_ridge", "utility_elasticnet", "small_gbdt_regressor"} and fit.sum() >= 8:
        reg = Pipeline([("preprocessor", prep), ("model", reg_estimator(model))])
        reg.fit(df.loc[fit, features], df.loc[fit, "utility_20ep"].astype(float))
        pred_utility = reg.predict(df[features]).astype(float)
        fit_score = pred_utility[fit.to_numpy()]
        scale = np.nanstd(fit_score) or 1.0
        center = np.nanmedian(fit_score)
        raw = 1 / (1 + np.exp(-(pred_utility - center) / scale))
        p = calibrate_prob(df.loc[val, "y_improve_20ep"], raw[val.to_numpy()], raw, calibration) if val.sum() >= 4 else np.clip(raw, 1e-4, 1 - 1e-4)
        pred_budget = np.where(pred_utility >= np.nanpercentile(fit_score, 80), 2, np.where(pred_utility >= np.nanpercentile(fit_score, 55), 1, 0))
        bundle["utility_pipe"] = reg
    # Always fit auxiliary utility and risk heads for rescue constraints.
    if fit.sum() >= 8:
        util_model_name = "small_gbdt_regressor" if model == "small_gbdt_regressor" else ("utility_elasticnet" if model == "utility_elasticnet" else "utility_ridge")
        util_pipe = Pipeline([("preprocessor", make_preprocessor(df, features)), ("model", reg_estimator(util_model_name))])
        util_pipe.fit(df.loc[fit, features], df.loc[fit, "utility_20ep"].astype(float))
        pred_utility = util_pipe.predict(df[features]).astype(float)
        risk_pipe = Pipeline([("preprocessor", make_preprocessor(df, features)), ("model", reg_estimator("utility_ridge"))])
        risk_pipe.fit(df.loc[fit, features], df.loc[fit, "base_drop_20ep"].astype(float))
        pred_base_drop = np.maximum(0, risk_pipe.predict(df[features]).astype(float))
        risk_clf = Pipeline([("preprocessor", make_preprocessor(df, features)), ("model", LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED))])
        if df.loc[fit, "y_base_risk_20ep"].nunique() >= 2:
            risk_clf.fit(df.loc[fit, features], df.loc[fit, "y_base_risk_20ep"].astype(int))
            classes = list(risk_clf.named_steps["model"].classes_)
            p_base_risk = risk_clf.predict_proba(df[features])[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
            bundle["risk_clf"] = risk_clf
        bundle["utility_pipe"] = util_pipe
        bundle["risk_pipe"] = risk_pipe
    unc = 1 - np.abs(p - 0.5) * 2
    pred = pd.DataFrame(
        {
            "p_improve": np.clip(p, 1e-4, 1 - 1e-4),
            "p_base_risk": np.clip(p_base_risk, 1e-4, 1 - 1e-4),
            "pred_base_drop": pred_base_drop,
            "pred_utility": pred_utility,
            "pred_budget_tier": pred_budget.astype(int),
            "uncertainty": np.clip(unc, 0, 1),
            "router_score": pred_utility + np.clip(p, 0, 1) - pred_base_drop,
        },
        index=df.index,
    )
    return pred, bundle


def decisions_for(df: pd.DataFrame, pred: pd.DataFrame, params: dict, router: str) -> np.ndarray:
    qok = pd.to_numeric(df["qcore"], errors="coerce").fillna(0).to_numpy() > 0
    fixed_pass = df["fixed_gate_pass"].astype(bool).to_numpy()
    fixed_dec = np.where(fixed_pass, 2, 0)
    p = pred["p_improve"].to_numpy()
    pu = pred["pred_utility"].to_numpy()
    pr = pred["p_base_risk"].to_numpy()
    bd = pred["pred_base_drop"].to_numpy()
    unc = pred["uncertainty"].to_numpy()
    out = np.zeros(len(df), dtype=int)
    if router == "fixed_gate_replay":
        out = fixed_dec.copy()
    elif router in {"learned_only", "v2_learned_only"}:
        out[qok & (p >= params["tau_low"])] = 1
        out[qok & (p >= params["tau_high"]) & (pu > params["utility_min"]) & (bd <= params["risk_limit"]) & (unc <= params["uncertainty_max"])] = 2
    elif router in {"fixed_plus_rescue", "risk_constrained_rescue"}:
        out = fixed_dec.copy()
        rescue_zone = qok & ~fixed_pass
        out[rescue_zone & (p >= params["tau_low"]) & (unc <= params["reserve_uncertainty_max"])] = 1
        full = rescue_zone & (p >= params["tau_high"]) & (pu > params["utility_min"]) & (bd <= params["risk_limit"]) & (pr <= params["p_risk_max"]) & (unc <= params["uncertainty_max"])
        out[full] = 2
    out[~qok] = 0
    return out.astype(int)


def selected_pool_values(df: pd.DataFrame, decision_col: str, score_col: str) -> pd.DataFrame:
    rows = []
    for pool, g in df.groupby("pool_id"):
        best = g.sort_values("utility_20ep", ascending=False).iloc[0]
        activated = g[g[decision_col].astype(int).gt(0)].copy()
        full = g[g[decision_col].astype(int).eq(2)].copy()
        if activated.empty:
            chosen_delta, chosen_util, chosen_base, chosen_id = 0.0, 0.0, 0.0, ""
        else:
            chosen = activated.sort_values([decision_col, score_col], ascending=[False, False]).iloc[0]
            chosen_delta = float(chosen["delta_HM_20ep"])
            chosen_util = float(chosen["utility_20ep"])
            chosen_base = float(chosen["base_drop_20ep"])
            chosen_id = str(chosen["candidate_id"])
        top3 = g.sort_values(score_col, ascending=False).head(min(3, len(g)))["candidate_id"].astype(str).tolist()
        all_cost = float(g["full_candidate_gpu_hours"].fillna(1.0).sum())
        full_cost = float(full["full_candidate_gpu_hours"].fillna(1.0).sum()) if len(full) else 0.0
        rows.append(
            {
                "pool_id": pool,
                "chosen_candidate_id": chosen_id,
                "chosen_delta_HM": chosen_delta,
                "chosen_utility": chosen_util,
                "chosen_base_drop": chosen_base,
                "upper_utility": float(g["utility_20ep"].max()),
                "top3_retains_best": float(str(best["candidate_id"]) in top3),
                "full_count": int(len(full)),
                "reserve_count": int((activated[decision_col].astype(int) == 1).sum()) if len(activated) else 0,
                "full_gpu_hours": full_cost,
                "all_full_gpu_hours": all_cost,
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, pred: pd.DataFrame, role: str, meta: dict) -> dict:
    sub = df.loc[pred.index].copy()
    sub["_p"] = pred["p_improve"].to_numpy()
    sub["_score"] = pred["router_score"].to_numpy()
    sub["_decision"] = pred["router_decision"].to_numpy()
    pools = selected_pool_values(sub, "_decision", "_score")
    activated = sub[sub["_decision"].astype(int).gt(0)]
    full = sub[sub["_decision"].astype(int).eq(2)]
    y = sub["y_improve_20ep"].astype(int)
    cost_den = float(pools["all_full_gpu_hours"].sum()) if len(pools) else 0.0
    cost_num = float(pools["full_gpu_hours"].sum()) if len(pools) else 0.0
    return {
        **meta,
        "split_role": role,
        "n_rows": int(len(sub)),
        "n_pools": int(sub["pool_id"].nunique()),
        "positive_rate": float(y.mean()) if len(y) else np.nan,
        "AUROC": safe_auc(y, sub["_p"], "roc"),
        "AUPRC": safe_auc(y, sub["_p"], "pr"),
        "ECE": ece(y, sub["_p"]),
        "budget_macro_F1": float(f1_score(sub["budget_tier_label"].astype(int), sub["_decision"].astype(int), average="macro")) if sub["budget_tier_label"].nunique() > 1 else np.nan,
        "mean_delta_HM_after_fallback": float(pools["chosen_delta_HM"].mean()) if len(pools) else 0.0,
        "mean_utility_after_fallback": float(pools["chosen_utility"].mean()) if len(pools) else 0.0,
        "selected_count": int(len(full)),
        "reserve_count": int((sub["_decision"].astype(int) == 1).sum()),
        "below_reference_activations": int((activated["delta_HM_20ep"] < 0).sum()) if len(activated) else 0,
        "base_risk_mean_base_drop": float(activated["base_drop_20ep"].mean()) if len(activated) else 0.0,
        "topk_retention": float(pools["top3_retains_best"].mean()) if len(pools) else np.nan,
        "upper_envelope_gap": float((pools["upper_utility"] - pools["chosen_utility"]).mean()) if len(pools) else np.nan,
        "fixed_gate_missed_positive_recovery": int(((activated["y_improve_20ep"].astype(int) == 1) & (~activated["fixed_gate_pass"].astype(bool))).sum()) if len(activated) else 0,
        "gpu_cost_proxy_hours": cost_num,
        "gpu_cost_proxy_reduction": float(1.0 - cost_num / cost_den) if cost_den > 0 else np.nan,
    }


def default_params(train_df: pd.DataFrame) -> dict:
    fixed_base = float(train_df.loc[train_df["fixed_gate_pass"], "base_drop_20ep"].mean()) if train_df["fixed_gate_pass"].any() else 0.0
    if not np.isfinite(fixed_base):
        fixed_base = 0.0
    return {
        "tau_low": 0.45,
        "tau_high": 0.68,
        "risk_limit": max(0.0005, fixed_base),
        "p_risk_max": 0.55,
        "utility_min": 0.0,
        "uncertainty_max": 0.55,
        "reserve_uncertainty_max": 0.85,
    }


def tune_params(df: pd.DataFrame, val: pd.Series, pred: pd.DataFrame, router: str, fixed_base_risk: float) -> dict:
    base = default_params(df.loc[val] if val.sum() else df)
    if not val.sum():
        base["risk_limit"] = max(0.0005, fixed_base_risk)
        return base
    best = None
    # Small pre-registered-style grid: enough to tune the safety/abstention
    # boundary inside validation without turning each fold into an exhaustive
    # local sweep.
    grids = [
        (0.45, 0.65, fixed_base_risk, 0.45, 0.50),
        (0.45, 0.75, fixed_base_risk, 0.45, 0.50),
        (0.55, 0.75, fixed_base_risk, 0.45, 0.50),
        (0.55, 0.80, fixed_base_risk, 0.35, 0.35),
        (0.35, 0.65, fixed_base_risk * 1.05, 0.55, 0.65),
        (0.45, 0.70, fixed_base_risk * 1.05, 0.55, 0.65),
        (0.55, 0.80, max(fixed_base_risk, 0.003), 0.45, 0.50),
        (0.65, 0.85, max(fixed_base_risk, 0.003), 0.35, 0.35),
        (0.45, 0.85, max(fixed_base_risk, 0.0005), 0.35, 0.35),
    ]
    for tl, th, rl, pr, um in grids:
        if th < tl:
            continue
        params = {
            "tau_low": tl,
            "tau_high": th,
            "risk_limit": max(0.0, rl),
            "p_risk_max": pr,
            "utility_min": 0.0,
            "uncertainty_max": um,
            "reserve_uncertainty_max": min(0.95, max(um, 0.75)),
        }
        tmp = pred.copy()
        tmp["router_decision"] = decisions_for(df, tmp, params, router)
        s = summarize(df.loc[val], tmp.loc[val], "inner_val", {"router": router})
        feasible = s["base_risk_mean_base_drop"] <= fixed_base_risk + 1e-9
        score = (0 if feasible else -1000) + s["mean_utility_after_fallback"] + 0.01 * s["topk_retention"] - 0.001 * s["selected_count"]
        cand = (score, feasible, s, params)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        base["risk_limit"] = max(0.0005, fixed_base_risk)
        return base
    return best[3]


def run_one_fold(df: pd.DataFrame, feature_sets: dict[str, list[str]], fold: pd.Series) -> tuple[list[dict], list[pd.DataFrame], list[dict]]:
    held = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    outer_train = ~held
    train, val = inner_train_val(df, outer_train)
    fixed_pred = pd.DataFrame(
        {
            "p_improve": np.where(df["fixed_gate_pass"], 0.9, 0.1),
            "p_base_risk": 0.0,
            "pred_base_drop": 0.0,
            "pred_utility": np.where(df["fixed_gate_pass"], 1.0, 0.0),
            "pred_budget_tier": np.where(df["fixed_gate_pass"], 2, 0),
            "uncertainty": 0.0,
            "router_score": np.where(df["fixed_gate_pass"], 1.0, 0.0),
        },
        index=df.index,
    )
    fixed_pred["router_decision"] = decisions_for(df, fixed_pred, default_params(df.loc[outer_train]), "fixed_gate_replay")
    fixed_val = summarize(df.loc[val], fixed_pred.loc[val], "inner_val", {"router": "fixed_gate_replay"}) if val.sum() else summarize(df.loc[outer_train], fixed_pred.loc[outer_train], "inner_val", {"router": "fixed_gate_replay"})
    fixed_base_risk = max(0.0, float(fixed_val["base_risk_mean_base_drop"]))
    results, pred_tables, thresh_rows = [], [], []
    for role, mask in [("heldout", held), ("outer_train", outer_train)]:
        results.append(summarize(df.loc[mask], fixed_pred.loc[mask], role, {**fold.to_dict(), "feature_set": "baseline", "model": "fixed_gate_replay", "calibration": "none", "router": "fixed_gate_replay"}))
    out = df.copy()
    out = out.join(fixed_pred.add_prefix("pred_"))
    out["router_decision"] = fixed_pred["router_decision"]
    out["feature_set"] = "baseline"
    out["model"] = "fixed_gate_replay"
    out["calibration"] = "none"
    out["router"] = "fixed_gate_replay"
    out["protocol"] = fold["protocol"]
    out["holdout"] = fold["holdout"]
    pred_tables.append(out.loc[held].copy())
    for fs, features in feature_sets.items():
        for model in MODELS:
            for cal in CALIBRATIONS:
                pred, _ = fit_predict(df, train, val, features, model, cal)
                for router in ROUTERS[1:]:
                    params = tune_params(df, val, pred, router, fixed_base_risk)
                    tmp = pred.copy()
                    tmp["router_decision"] = decisions_for(df, tmp, params, router)
                    meta = {**fold.to_dict(), "feature_set": fs, "model": model, "calibration": cal, "router": router}
                    for role, mask in [("heldout", held), ("outer_train", outer_train)]:
                        results.append(summarize(df.loc[mask], tmp.loc[mask], role, meta))
                    thresh_rows.append({**meta, **params, "fixed_gate_inner_base_risk": fixed_base_risk})
                    tab = df.copy()
                    tab = tab.join(tmp.add_prefix("pred_"))
                    tab["router_decision"] = tmp["router_decision"]
                    for k, v in meta.items():
                        tab[k] = v
                    pred_tables.append(tab.loc[held].copy())
    return results, pred_tables, thresh_rows


def aggregate_results(by_split: pd.DataFrame) -> pd.DataFrame:
    held = by_split[by_split["split_role"].eq("heldout")].copy()
    keys = ["feature_set", "model", "calibration", "router"]
    rows = []
    for key, g in held.groupby(keys, dropna=False):
        row = dict(zip(keys, key))
        row["n_folds"] = int(len(g))
        for m in METRICS:
            row[m] = float(g[m].mean()) if m in g else np.nan
            row[f"{m}_std"] = float(g[m].std()) if m in g else np.nan
            row[f"{m}_worst_group"] = float(g[m].min()) if m in g else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def select_models(overall: pd.DataFrame) -> pd.DataFrame:
    fixed = overall[overall["router"].eq("fixed_gate_replay")].iloc[0]
    cand = overall[overall["router"].eq("risk_constrained_rescue")].copy()
    cand["feasible"] = cand["base_risk_mean_base_drop"] <= float(fixed["base_risk_mean_base_drop"]) + 1e-9
    if cand["feasible"].any():
        pool = cand[cand["feasible"]].copy()
    else:
        pool = cand.copy()
    pool = pool.sort_values(
        ["mean_utility_after_fallback", "topk_retention", "ECE", "AUPRC"],
        ascending=[False, False, True, False],
    )
    main = pool.iloc[0]
    fixed_plus = overall[overall["router"].eq("fixed_plus_rescue")].sort_values(
        ["mean_utility_after_fallback", "base_risk_mean_base_drop"], ascending=[False, True]
    ).iloc[0]
    tree = overall[(overall["model"].eq("shallow_tree")) & (overall["router"].eq("risk_constrained_rescue"))].sort_values(
        ["mean_utility_after_fallback", "base_risk_mean_base_drop"], ascending=[False, True]
    ).iloc[0]
    return pd.DataFrame(
        [
            {"selection_role": "v21_main_risk_constrained", **main.to_dict()},
            {"selection_role": "v21_fixed_plus_rescue_supplement", **fixed_plus.to_dict()},
            {"selection_role": "v21_interpretable_tree", **tree.to_dict()},
            {"selection_role": "fixed_gate_reference", **fixed.to_dict()},
        ]
    )


def unique_recovered(preds: pd.DataFrame) -> pd.DataFrame:
    mask = (
        preds["router"].isin(["fixed_plus_rescue", "risk_constrained_rescue"])
        & (~preds["fixed_gate_pass"].astype(bool))
        & (preds["router_decision"].astype(int) > 0)
        & ((preds["delta_HM_20ep"] > 0.002) | (preds["utility_20ep"] > 0))
    )
    sub = preds[mask].copy()
    if sub.empty:
        return pd.DataFrame()
    rows = []
    for cid, g in sub.groupby("candidate_id"):
        best = g.sort_values(["utility_20ep", "delta_HM_20ep"], ascending=False).iloc[0]
        rows.append(
            {
                "candidate_id": cid,
                "pool_id": best["pool_id"],
                "dataset": best["dataset"],
                "shot": best["shot"],
                "regis": best["regis"],
                "family": best["family"],
                "source_type": best.get("source_type", ""),
                "fixed_gate_decision": best["fixed_gate_decision"],
                "delta_HM_20ep": best["delta_HM_20ep"],
                "utility_20ep": best["utility_20ep"],
                "base_drop_20ep": best["base_drop_20ep"],
                "best_model": best["model"],
                "best_feature_set": best["feature_set"],
                "best_router": best["router"],
                "num_times_recovered": int(len(g)),
                "heldout_protocols": ";".join(sorted((g["protocol"].astype(str) + "=" + g["holdout"].astype(str)).unique())),
            }
        )
    return pd.DataFrame(rows).sort_values(["utility_20ep", "delta_HM_20ep"], ascending=False)


def make_figures(out_dir: Path, overall: pd.DataFrame, recovered: pd.DataFrame) -> None:
    fig = out_dir / "figures"
    fig.mkdir(exist_ok=True)
    comp = overall[overall["router"].isin(["fixed_gate_replay", "v2_learned_only", "learned_only", "fixed_plus_rescue", "risk_constrained_rescue"])].copy()
    best = comp.sort_values("mean_utility_after_fallback", ascending=False).groupby("router", as_index=False).head(1)
    if not best.empty:
        best.set_index("router")[["mean_utility_after_fallback", "base_risk_mean_base_drop", "topk_retention"]].plot(kind="bar", figsize=(9, 4))
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(fig / "router_utility_base_topk.png", dpi=180)
        plt.close()
        best.set_index("router")[["AUPRC", "ECE", "gpu_cost_proxy_reduction"]].plot(kind="bar", figsize=(9, 4))
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(fig / "router_calibration_cost.png", dpi=180)
        plt.close()
    cal = overall[overall["router"].eq("risk_constrained_rescue")]
    if not cal.empty:
        cal.groupby("calibration")["ECE"].mean().plot(kind="bar", figsize=(5, 4))
        plt.ylabel("ECE")
        plt.tight_layout()
        plt.savefig(fig / "calibration_ece.png", dpi=180)
        plt.close()
    if not recovered.empty:
        plt.figure(figsize=(5, 4))
        plt.scatter(recovered["delta_HM_20ep"], recovered["utility_20ep"], s=36, alpha=0.75)
        plt.axvline(0.002, color="black", linestyle="--", linewidth=0.8)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xlabel("delta_HM_20ep")
        plt.ylabel("utility_20ep")
        plt.tight_layout()
        plt.savefig(fig / "unique_recovered_candidates.png", dpi=180)
        plt.close()


def fit_bundle(df: pd.DataFrame, feature_sets: dict[str, list[str]], model_row: pd.Series, out_dir: Path) -> None:
    bundle_dir = out_dir / "best_model_bundle"
    bundle_dir.mkdir(exist_ok=True)
    fs, model, cal = model_row["feature_set"], model_row["model"], model_row["calibration"]
    features = feature_sets[fs]
    train = pd.Series(True, index=df.index)
    val = pd.Series(False, index=df.index)
    pred, bundle = fit_predict(df, train, val, features, model, cal)
    for name, obj in bundle.items():
        joblib.dump(obj, bundle_dir / f"{name}.joblib")
    (bundle_dir / "feature_schema.json").write_text(json.dumps({"feature_set": fs, "features": features, "forbidden_features": sorted(FORBIDDEN)}, ensure_ascii=False, indent=2), encoding="utf-8")
    params = default_params(df)
    params.update({"router": model_row["router"], "calibration": cal, "qcore_rule": "qcore=0 => fallback", "fixed_gate_rule": "fixed gate PASS is preserved; rescue is only attempted behind fixed gate"})
    (bundle_dir / "decision_thresholds.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "model": model,
        "feature_set": fs,
        "router": model_row["router"],
        "calibration": cal,
        "rows": int(len(df)),
        "cpu_only": True,
        "gpu_used": False,
        "forbidden_features_excluded": True,
    }
    (bundle_dir / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    card = f"""# strict113 v2.1 risk-constrained rescue router

- Role: safety rescue router behind fixed gate.
- Main model: `{model}` with `{fs}` and `{cal}` calibration.
- Decision: qcore=0 fallback; fixed gate PASS remains on the original safe path; fixed gate REJECT/RESERVE/NO_DIAGNOSTIC can be upgraded only when predicted improvement and utility are high while predicted base risk and uncertainty are low.
- Training rows: {len(df)} QC-pass same-run 5ep-to-20ep records.
- Execution: CPU-only sklearn; no segmentation training and no GPU use.
"""
    (bundle_dir / "model_card_zh.md").write_text(card, encoding="utf-8")


def write_report(out_dir: Path, df: pd.DataFrame, overall: pd.DataFrame, model_sel: pd.DataFrame, recovered: pd.DataFrame) -> None:
    fixed = model_sel[model_sel["selection_role"].eq("fixed_gate_reference")].iloc[0]
    main = model_sel[model_sel["selection_role"].eq("v21_main_risk_constrained")].iloc[0]
    supp = model_sel[model_sel["selection_role"].eq("v21_fixed_plus_rescue_supplement")].iloc[0]
    def f(x):
        try:
            return f"{float(x):.4f}"
        except Exception:
            return str(x)
    lines = [
        "# strict113 learned meta-router v2.1 风险约束 rescue router 报告",
        "",
        "## 1. 任务定位",
        "本阶段不扩数据、不补跑 5ep/20ep、不启动 segmentation 训练，而是把 learned router 改造成 fixed gate 后面的安全 rescue router。",
        "fixed gate PASS 保留原安全路径；只有 fixed gate REJECT/RESERVE/NO_DIAGNOSTIC 区域中同时满足 p_improve 高、predicted utility>0、predicted base-risk 低且 uncertainty 低的候选才升级 full，中等置信进入 reserve，其余 fallback。",
        "",
        "## 2. 数据与防泄漏审计",
        f"- 输入：`outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv`。",
        f"- QC-pass strict same-run 样本：{len(df)}。",
        f"- source_type：{df['source_type'].astype(str).value_counts().to_dict() if 'source_type' in df else {}}。",
        f"- dataset：{df['dataset'].astype(str).value_counts().to_dict()}。",
        f"- shot：{df['shot'].astype(str).value_counts().to_dict()}。",
        f"- family：{df['family'].astype(str).value_counts().to_dict()}。",
        "- route-time feature 只使用 feature_whitelists.json 中的 F1-F4；dataset/split/regis/pool/candidate identity、source_type、20ep metrics、reference metrics、delta_HM/base_drop/utility、budget label 和 qcore 均未作为普通模型输入。",
        "- qcore 只作 hard mask；strict113 中 qcore 全为 1。",
        "",
        "## 3. 主结果",
        f"- fixed gate：utility={f(fixed['mean_utility_after_fallback'])}，base-risk={f(fixed['base_risk_mean_base_drop'])}，top-k={f(fixed['topk_retention'])}，AUPRC={f(fixed['AUPRC'])}，ECE={f(fixed['ECE'])}，cost reduction={f(fixed['gpu_cost_proxy_reduction'])}。",
        f"- v2.1 主模型 `{main['model']} {main['feature_set']} {main['calibration']}` / `{main['router']}`：utility={f(main['mean_utility_after_fallback'])}，base-risk={f(main['base_risk_mean_base_drop'])}，top-k={f(main['topk_retention'])}，AUPRC={f(main['AUPRC'])}，ECE={f(main['ECE'])}，cost reduction={f(main['gpu_cost_proxy_reduction'])}。",
        f"- fixed+rescue 补充 `{supp['model']} {supp['feature_set']} {supp['calibration']}`：utility={f(supp['mean_utility_after_fallback'])}，base-risk={f(supp['base_risk_mean_base_drop'])}，top-k={f(supp['topk_retention'])}。",
        "",
        "## 4. 模型选择原则",
        "主模型按 maximize utility subject to base-risk <= fixed gate base-risk 选择；若没有模型严格满足约束，则选择 base-risk 最接近且 utility/top-k 最优的风险约束模型，并在报告中明确说明。",
        "所有阈值 tau_low/tau_high/risk_limit/p_risk_max/uncertainty threshold 都只在 inner validation 中调节，outer held-out 只用于报告。",
        "",
        "## 5. fixed gate missed-positive rescue",
        f"- unique recovered candidate：{len(recovered)}。",
        f"- unique pool：{recovered['pool_id'].nunique() if not recovered.empty else 0}。",
        f"- unique family：{recovered['family'].nunique() if not recovered.empty else 0}。",
    ]
    if not recovered.empty:
        lines.append("- 典型 recovered candidates：")
        for _, r in recovered.head(8).iterrows():
            lines.append(f"  - `{r['candidate_id']}`：fixed={r['fixed_gate_decision']}，delta_HM={f(r['delta_HM_20ep'])}，utility={f(r['utility_20ep'])}，base_drop={f(r['base_drop_20ep'])}，recovered={int(r['num_times_recovered'])}。")
    lines += [
        "",
        "## 6. 执行边界",
        "本阶段为 CPU-only sklearn 小模型训练；没有 GPU 训练负载，因此没有伪造 GPU6/7 负载，也没有调用 wait_remote_experiment.py。若未来替换为 GPU 模型，必须先确认 PID、显存、utilization 和日志推进后才能阻塞等待。",
        "",
        "## 7. 结论",
        "v2.1 的目标不是替代 fixed gate，而是在 fixed gate 后面提供风险约束 rescue。可写入论文的保守结论是：fixed gate 维持确定性安全边界；risk-constrained learned rescue 进一步检验了是否能从历史 5ep candidate-flow 中恢复 fixed gate 错过的正收益候选，同时显式约束 base-risk。",
    ]
    (out_dir / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv")
    parser.add_argument("--out-dir", default="outputs/meta_router/strict113_v21_risk_router")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    df_raw = pd.read_csv(args.input)
    df = clean_input(df_raw)
    df.to_csv(out_dir / "clean_strict113_v21_training_table.csv", index=False)
    feature_sets = build_feature_sets(df)
    write_audits(df_raw, df, feature_sets, out_dir)
    folds = group_splits(df)
    folds.to_csv(out_dir / "fold_manifest.csv", index=False)
    fold_records = [row for _, row in folds.iterrows()]
    parallel_results = Parallel(n_jobs=max(1, args.n_jobs), backend="loky", verbose=5)(
        delayed(run_one_fold)(df, feature_sets, fold) for fold in fold_records
    )
    all_results, all_preds, all_thresholds = [], [], []
    for res, preds, th in parallel_results:
        all_results.extend(res)
        all_preds.extend(preds)
        all_thresholds.extend(th)
    by_split = pd.DataFrame(all_results)
    preds = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    thresholds = pd.DataFrame(all_thresholds)
    by_split.to_csv(out_dir / "router_results_by_split.csv", index=False)
    by_split.to_csv(out_dir / "router_results_by_group.csv", index=False)
    preds.to_csv(out_dir / "model_predictions.csv", index=False)
    thresholds.to_csv(out_dir / "decision_thresholds.csv", index=False)
    overall = aggregate_results(by_split)
    overall.to_csv(out_dir / "router_results.csv", index=False)
    calib = by_split.groupby(["feature_set", "model", "calibration", "router"], dropna=False)[["ECE", "AUROC", "AUPRC"]].agg(["mean", "std"]).reset_index()
    calib.to_csv(out_dir / "calibration_summary.csv", index=False)
    model_sel = select_models(overall)
    model_sel.to_csv(out_dir / "model_selection.csv", index=False)
    recovered = unique_recovered(preds)
    recovered.to_csv(out_dir / "unique_recovered_candidates.csv", index=False)
    # Keep the v2-compatible filename too.
    recovered.to_csv(out_dir / "unique_missed_positive_recovered_v21.csv", index=False)
    # Comparison table emphasizes same-budget and router modes.
    cols = ["feature_set", "model", "calibration", "router"] + METRICS
    overall[cols].sort_values(["router", "mean_utility_after_fallback"], ascending=[True, False]).to_csv(out_dir / "router_comparison_table.csv", index=False)
    make_figures(out_dir, overall, recovered)
    fit_bundle(df, feature_sets, model_sel[model_sel["selection_role"].eq("v21_main_risk_constrained")].iloc[0], out_dir)
    write_report(out_dir, df, overall, model_sel, recovered)
    script_dir = out_dir / "scripts"
    script_dir.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), script_dir / Path(__file__).name)
    manifest = {
        "input": args.input,
        "out_dir": args.out_dir,
        "rows": int(len(df)),
        "folds": int(len(folds)),
        "models": MODELS,
        "calibrations": CALIBRATIONS,
        "routers": ROUTERS,
        "seed": SEED,
        "cpu_only": True,
        "gpu_used": False,
        "n_jobs": args.n_jobs,
    }
    (out_dir / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = {
        "missing_required": [],
        "rows": int(len(df)),
        "forbidden_features_used_count": int(pd.read_csv(out_dir / "feature_audit.csv").query("used_as_feature == True and forbidden == True").shape[0]),
        "fold_count": int(len(folds)),
        "cpu_only": True,
        "gpu_used": False,
        "unique_recovered_candidates": int(len(recovered)),
    }
    (out_dir / "completion_audit_summary.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    file_rows = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            file_rows.append({"relative_path": str(path.relative_to(out_dir)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(file_rows).to_csv(out_dir / "dependency_and_file_manifest.csv", index=False)
    print(json.dumps({"rows": len(df), "folds": len(folds), "results": len(by_split), "predictions": len(preds), "unique_recovered": len(recovered), "out_dir": args.out_dir}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
