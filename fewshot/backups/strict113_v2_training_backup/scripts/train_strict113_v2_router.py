#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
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
}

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

MODELS = [
    "logistic_elasticnet",
    "utility_ridge",
    "utility_elasticnet",
    "budget_multinomial",
    "shallow_tree",
    "small_gbdt_classifier",
    "small_gbdt_regressor",
]

BASELINES = [
    "fixed_gate_replay",
    "random_same_budget",
    "single_delta_mass",
    "single_delta_entropy",
    "single_delta_margin",
    "triad",
    "triad_qcore",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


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


def safe_auc(y_true: pd.Series, prob: pd.Series, kind: str) -> float:
    y = pd.to_numeric(y_true, errors="coerce")
    p = pd.to_numeric(prob, errors="coerce")
    ok = y.notna() & p.notna()
    y = y[ok].astype(int)
    p = p[ok].astype(float)
    if len(y) == 0 or y.nunique() < 2:
        return np.nan
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def clean_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates("candidate_id", keep="last").reset_index(drop=True)
    if "strict_active_pair" in df:
        df = df[to_bool_series(df["strict_active_pair"])].copy()
    if "usable_for_5ep20ep" in df:
        df = df[to_bool_series(df["usable_for_5ep20ep"])].copy()
    if "train_eligibility" in df:
        df = df[df["train_eligibility"].astype(str).eq("main_train")].copy()
    if "qcore" not in df:
        df["qcore"] = 1
    df["y_improve_20ep"] = (pd.to_numeric(df["delta_HM_20ep"], errors="coerce") > 0.002).astype(int)
    for col in [
        "delta_HM_20ep",
        "utility_20ep",
        "base_drop_20ep",
        "candidate_HM_20ep",
        "candidate_Base_20ep",
        "candidate_Novel_20ep",
        "candidate_mIoU_20ep",
        "budget_tier_label",
    ]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["budget_tier_label"] = df["budget_tier_label"].fillna(0).astype(int).clip(0, 2)
    if "full_candidate_gpu_hours" not in df:
        df["full_candidate_gpu_hours"] = 1.0
    df["full_candidate_gpu_hours"] = pd.to_numeric(df["full_candidate_gpu_hours"], errors="coerce").fillna(1.0)
    if "fixed_gate_pass" not in df:
        df["fixed_gate_pass"] = False
    df["fixed_gate_pass"] = to_bool_series(df["fixed_gate_pass"])
    return df.reset_index(drop=True)


def audit_data(df_raw: pd.DataFrame, df: pd.DataFrame, out_dir: Path) -> None:
    required = F1_BASE + [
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
    rows = []
    for col in sorted(set(required) | set(df_raw.columns)):
        rows.append(
            {
                "column": col,
                "present": col in df_raw.columns,
                "missing_raw": int(df_raw[col].isna().sum()) if col in df_raw.columns else None,
                "missing_clean": int(df[col].isna().sum()) if col in df.columns else None,
                "forbidden_as_feature": col in FORBIDDEN,
                "role": "label_or_forbidden" if col in FORBIDDEN else ("required_input" if col in F1_BASE else "candidate_feature_or_report"),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "data_feature_label_audit.csv", index=False)
    label_rows = []
    for col in ["y_improve_20ep", "budget_tier_label", "delta_HM_20ep", "utility_20ep", "base_drop_20ep"]:
        if col in df:
            s = pd.to_numeric(df[col], errors="coerce")
            label_rows.append(
                {
                    "label": col,
                    "missing": int(s.isna().sum()),
                    "unique": int(s.nunique(dropna=True)),
                    "mean": float(s.mean()) if s.notna().any() else np.nan,
                    "std": float(s.std()) if s.notna().sum() > 1 else np.nan,
                    "min": float(s.min()) if s.notna().any() else np.nan,
                    "max": float(s.max()) if s.notna().any() else np.nan,
                }
            )
    pd.DataFrame(label_rows).to_csv(out_dir / "label_audit.csv", index=False)


def build_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    f1 = [c for c in F1_BASE if c in df.columns]
    meta_candidates = [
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
    f2 = f1 + [c for c in meta_candidates if c in df.columns]
    stats = ["scene_count", "sampled_points", "max_val_batches"]
    f3 = f2 + [c for c in stats if c in df.columns]
    short = ["short_candidate_gpu_hours", "feat_complete", "label_complete"]
    f4 = f3 + [c for c in short if c in df.columns]
    feature_sets = {"F1": f1, "F2": f2, "F3": f3, "F4": f4}
    feature_sets = {
        name: [c for c in cols if c in df.columns and not df[c].isna().all()]
        for name, cols in feature_sets.items()
    }
    for name, cols in feature_sets.items():
        bad = sorted(set(cols) & FORBIDDEN)
        if bad:
            raise RuntimeError(f"Forbidden features in {name}: {bad}")
    return feature_sets


def write_feature_audit(df: pd.DataFrame, feature_sets: dict[str, list[str]], out_dir: Path) -> None:
    used = {c for cols in feature_sets.values() for c in cols}
    rows = []
    for col in df.columns:
        in_sets = [name for name, cols in feature_sets.items() if col in cols]
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing": int(df[col].isna().sum()),
                "used_as_feature": col in used,
                "feature_sets": ",".join(in_sets),
                "forbidden": col in FORBIDDEN,
                "status": "forbidden_feature" if col in used and col in FORBIDDEN else ("allowed_feature" if col in used else "not_used"),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "feature_audit.csv", index=False)
    (out_dir / "feature_whitelists.json").write_text(json.dumps(feature_sets, ensure_ascii=False, indent=2), encoding="utf-8")


def make_preprocessor(df: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    cat = []
    num = []
    for col in features:
        if df[col].dtype == object or str(df[col].dtype).startswith("category") or df[col].dtype == bool:
            cat.append(col)
        else:
            num.append(col)
    return ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat,
            ),
        ],
        remainder="drop",
    )


def estimator(model: str):
    if model == "logistic_elasticnet":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.25,
            C=0.6,
            class_weight="balanced",
            max_iter=5000,
            random_state=SEED,
        )
    if model == "budget_multinomial":
        return LogisticRegression(C=0.6, class_weight="balanced", max_iter=5000, random_state=SEED)
    if model == "utility_ridge":
        return Ridge(alpha=2.0)
    if model == "utility_elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.25, max_iter=5000, random_state=SEED)
    if model == "shallow_tree":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=SEED)
    if model == "small_gbdt_classifier":
        return GradientBoostingClassifier(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    if model == "small_gbdt_regressor":
        return GradientBoostingRegressor(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    raise ValueError(model)


def fit_predict_model(df: pd.DataFrame, train: pd.Series, val: pd.Series, features: list[str], model: str):
    fit = train | val
    p = np.full(len(df), float(df.loc[train, "y_improve_20ep"].mean()) if train.sum() else 0.5)
    score = p.copy()
    budget = np.zeros(len(df), dtype=int)
    pipe = None
    if fit.sum() < 8:
        return np.clip(p, 1e-4, 1 - 1e-4), score, budget, pipe
    prep = make_preprocessor(df, features)
    if model in {"logistic_elasticnet", "shallow_tree", "small_gbdt_classifier"}:
        y = df.loc[fit, "y_improve_20ep"].astype(int)
        if y.nunique() < 2:
            return np.clip(p, 1e-4, 1 - 1e-4), score, budget, pipe
        pipe = Pipeline([("preprocessor", prep), ("model", estimator(model))])
        pipe.fit(df.loc[fit, features], y)
        classes = list(pipe.named_steps["model"].classes_)
        p = pipe.predict_proba(df[features])[:, classes.index(1)] if 1 in classes else np.zeros(len(df))
        score = p.copy()
        budget = np.where(p >= 0.66, 2, np.where(p >= 0.33, 1, 0))
    elif model == "budget_multinomial":
        y = df.loc[fit, "budget_tier_label"].astype(int)
        if y.nunique() < 2:
            return np.clip(p, 1e-4, 1 - 1e-4), score, budget, pipe
        pipe = Pipeline([("preprocessor", prep), ("model", estimator(model))])
        pipe.fit(df.loc[fit, features], y)
        proba = pipe.predict_proba(df[features])
        classes = list(pipe.named_steps["model"].classes_)
        p = proba[:, classes.index(2)] if 2 in classes else proba[:, -1]
        score = p.copy()
        budget = pipe.predict(df[features]).astype(int)
    else:
        target = "delta_HM_20ep" if model == "small_gbdt_regressor" else "utility_20ep"
        y = df.loc[fit, target].astype(float)
        pipe = Pipeline([("preprocessor", prep), ("model", estimator(model))])
        pipe.fit(df.loc[fit, features], y)
        score = pipe.predict(df[features]).astype(float)
        fit_score = score[fit.to_numpy()]
        scale = np.nanstd(fit_score) or 1.0
        center = np.nanmedian(fit_score)
        p = 1.0 / (1.0 + np.exp(-(score - center) / scale))
        budget = np.where(score >= np.nanpercentile(fit_score, 80), 2, np.where(score >= np.nanpercentile(fit_score, 55), 1, 0))
    return np.clip(p, 1e-4, 1 - 1e-4), np.asarray(score, dtype=float), budget.astype(int), pipe


def decision_from_prob(p: np.ndarray, qcore: np.ndarray, tau_low: float, tau_high: float, unc_max: float) -> np.ndarray:
    uncertainty = 1.0 - np.abs(p - 0.5) * 2.0
    valid = pd.Series(qcore).fillna(0).astype(float).to_numpy() > 0
    out = np.zeros(len(p), dtype=int)
    out[valid & (p >= tau_low)] = 1
    out[valid & (p >= tau_high) & (uncertainty <= unc_max)] = 2
    return out


def selected_pool_values(df: pd.DataFrame, decision_col: str, score_col: str) -> pd.DataFrame:
    rows = []
    for pool, g in df.groupby("pool_id"):
        best = g.sort_values("utility_20ep", ascending=False).iloc[0]
        activated = g[g[decision_col].astype(int).gt(0)].copy()
        full = g[g[decision_col].astype(int).eq(2)].copy()
        if activated.empty:
            chosen_delta = 0.0
            chosen_util = 0.0
            chosen_base = 0.0
            chosen_id = ""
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
                "upper_delta_HM": float(g["delta_HM_20ep"].max()),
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


def inner_train_val(df: pd.DataFrame, outer_train: pd.Series) -> tuple[pd.Series, pd.Series]:
    train_idx = df.index[outer_train].tolist()
    train = pd.Series(False, index=df.index)
    val = pd.Series(False, index=df.index)
    if len(train_idx) < 18:
        train.loc[train_idx] = True
        return train, val
    groups = df.loc[outer_train, "pool_id"].astype(str)
    unique = sorted(groups.unique())
    if len(unique) < 4:
        unique = sorted(df.loc[outer_train, "split"].astype(str).unique())
        group_values = df["split"].astype(str)
    else:
        group_values = df["pool_id"].astype(str)
    val_groups = {g for i, g in enumerate(unique) if i % 4 == 0}
    val = outer_train & group_values.isin(val_groups)
    train = outer_train & ~val
    if train.sum() < 12 or val.sum() < 4 or df.loc[train, "y_improve_20ep"].nunique() < 2:
        train = outer_train.copy()
        val = pd.Series(False, index=df.index)
    return train, val


def group_splits(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    protocols = [
        ("leave-one-registration-out", "split", 4),
        ("leave-one-dataset-out", "dataset", 4),
        ("leave-one-family-out", "family", 4),
        ("leave-one-shot-out", "shot", 4),
        ("leave-one-pool-out", "pool_id", 2),
    ]
    for protocol, col, min_held in protocols:
        if col not in df:
            continue
        for holdout in sorted(df[col].dropna().astype(str).unique()):
            held = df[col].astype(str).eq(holdout)
            train = ~held
            if held.sum() >= min_held and train.sum() >= 20 and df.loc[train, "y_improve_20ep"].nunique() >= 2:
                rows.append(
                    {
                        "protocol": protocol,
                        "group_column": col,
                        "holdout": holdout,
                        "n_train_outer": int(train.sum()),
                        "n_heldout": int(held.sum()),
                        "heldout_positive_rate": float(df.loc[held, "y_improve_20ep"].mean()) if held.sum() else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def tune_thresholds(df: pd.DataFrame, val: pd.Series, p: np.ndarray) -> tuple[float, float, float]:
    if val.sum() < 4:
        return 0.35, 0.65, 0.55
    best = (-1e18, 0.35, 0.65, 0.55)
    lows = [0.25, 0.35, 0.45, 0.55]
    highs = [0.50, 0.65, 0.80, 0.90]
    uncs = [0.45, 0.60, 0.80, 1.00]
    val_df = df.loc[val].copy()
    val_p = p[val.to_numpy()]
    val_q = val_df["qcore"].to_numpy()
    for low in lows:
        for high in highs:
            if high <= low:
                continue
            for unc in uncs:
                dec = decision_from_prob(val_p, val_q, low, high, unc)
                pred = pd.DataFrame({"p_improve": val_p, "router_score": val_p, "router_decision": dec}, index=val_df.index)
                score = summarize(val_df, pred, "validation", {})["mean_utility_after_fallback"]
                if pd.notna(score) and score > best[0]:
                    best = (float(score), float(low), float(high), float(unc))
    return best[1], best[2], best[3]


def baseline_predictions(df: pd.DataFrame, name: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if name == "fixed_gate_replay":
        decision = df["fixed_gate_pass"].astype(bool).astype(int) * 2
        score = decision.astype(float)
    else:
        if name == "random_same_budget":
            score = pd.Series(RNG.random(len(df)), index=df.index)
        elif name == "single_delta_mass":
            score = -pd.to_numeric(df["delta_novel_mass_5ep"], errors="coerce")
        elif name == "single_delta_entropy":
            score = -pd.to_numeric(df["delta_entropy_5ep"], errors="coerce")
        elif name == "single_delta_margin":
            score = pd.to_numeric(df["delta_abs_margin_5ep"], errors="coerce")
        elif name == "triad":
            score = -df["delta_novel_mass_5ep"] - df["delta_entropy_5ep"] + df["delta_abs_margin_5ep"]
        elif name == "triad_qcore":
            score = (-df["delta_novel_mass_5ep"] - df["delta_entropy_5ep"] + df["delta_abs_margin_5ep"]) * df["qcore"].fillna(0)
        else:
            raise ValueError(name)
        decision = pd.Series(0, index=df.index, dtype=int)
        for pool, g in df.assign(_score=score).groupby("pool_id"):
            k = int(g["fixed_gate_pass"].astype(bool).sum())
            if name == "random_same_budget" and k == 0 and len(g) > 0:
                k = 1
            if k > 0:
                decision.loc[g.sort_values("_score", ascending=False).head(k).index] = 2
    out["p_improve"] = pd.to_numeric(score, errors="coerce").rank(pct=True).fillna(0.0).clip(1e-4, 1 - 1e-4)
    out["router_score"] = pd.to_numeric(score, errors="coerce").fillna(0.0)
    out["router_decision"] = decision.astype(int)
    out["budget_pred"] = decision.astype(int)
    return out


def run_one_fold(df: pd.DataFrame, feature_sets: dict[str, list[str]], fold: pd.Series, fold_i: int, total_folds: int):
    print(
        json.dumps(
            {
                "cv_fold": int(fold_i) + 1,
                "total_folds": int(total_folds),
                "protocol": fold["protocol"],
                "holdout": fold["holdout"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    local_results = []
    local_preds = []
    local_thresholds = []
    held = df[fold["group_column"]].astype(str).eq(str(fold["holdout"]))
    outer_train = ~held
    train, val = inner_train_val(df, outer_train)
    fold_meta = {"protocol": fold["protocol"], "holdout": fold["holdout"], "group_column": fold["group_column"]}
    for baseline in BASELINES:
        pred = baseline_predictions(df, baseline)
        meta = {**fold_meta, "feature_set": "baseline", "model": baseline, "tau_low": np.nan, "tau_high": np.nan, "uncertainty_max": np.nan}
        local_results.append(summarize(df, pred.loc[held], "held-out", meta))
        if val.sum():
            local_results.append(summarize(df, pred.loc[val], "validation", meta))
        psub = df.loc[held].copy()
        for col in pred.columns:
            psub[col] = pred.loc[held, col].to_numpy()
        psub = psub.assign(split_role="held-out", **meta)
        local_preds.append(psub)
    for fs_name, features in feature_sets.items():
        for model in MODELS:
            p, score, budget, _pipe = fit_predict_model(df, train, val, features, model)
            tau_low, tau_high, unc = tune_thresholds(df, val, p)
            decision = decision_from_prob(p, df["qcore"].to_numpy(), tau_low, tau_high, unc)
            pred = pd.DataFrame({"p_improve": p, "router_score": score, "router_decision": decision, "budget_pred": budget}, index=df.index)
            meta = {**fold_meta, "feature_set": fs_name, "model": model, "tau_low": tau_low, "tau_high": tau_high, "uncertainty_max": unc}
            local_thresholds.append(meta)
            local_results.append(summarize(df, pred.loc[held], "held-out", meta))
            if val.sum():
                local_results.append(summarize(df, pred.loc[val], "validation", meta))
            psub = df.loc[held].copy()
            for col in pred.columns:
                psub[col] = pred.loc[held, col].to_numpy()
            psub = psub.assign(split_role="held-out", **meta)
            local_preds.append(psub)
    return local_results, local_preds, local_thresholds


def run_cv(df: pd.DataFrame, feature_sets: dict[str, list[str]], folds: pd.DataFrame, n_jobs: int):
    chunks = joblib.Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        joblib.delayed(run_one_fold)(df, feature_sets, fold, i, len(folds))
        for i, (_, fold) in enumerate(folds.iterrows())
    )
    all_results = []
    all_preds = []
    thresholds = []
    for local_results, local_preds, local_thresholds in chunks:
        all_results.extend(local_results)
        all_preds.extend(local_preds)
        thresholds.extend(local_thresholds)
    return pd.DataFrame(all_results), pd.concat(all_preds, ignore_index=True), pd.DataFrame(thresholds)


def bootstrap_ci(values: pd.Series, n: int = 2000) -> tuple[float, float]:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if len(x) == 0:
        return np.nan, np.nan
    means = []
    rng = np.random.default_rng(SEED)
    for _ in range(n):
        means.append(float(rng.choice(x, size=len(x), replace=True).mean()))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate_results(by_split: pd.DataFrame) -> pd.DataFrame:
    held = by_split[by_split["split_role"].eq("held-out")].copy()
    rows = []
    keys = ["feature_set", "model"]
    for key, g in held.groupby(keys, dropna=False):
        row = {"feature_set": key[0], "model": key[1], "n_folds": int(len(g))}
        for metric in METRICS:
            if metric in g:
                row[metric] = float(pd.to_numeric(g[metric], errors="coerce").mean())
                row[f"{metric}_std"] = float(pd.to_numeric(g[metric], errors="coerce").std())
                row[f"{metric}_worst_group"] = float(pd.to_numeric(g[metric], errors="coerce").min())
        for metric in ["mean_utility_after_fallback", "topk_retention", "base_risk_mean_base_drop"]:
            lo, hi = bootstrap_ci(g[metric])
            row[f"{metric}_boot95_low"] = lo
            row[f"{metric}_boot95_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["mean_utility_after_fallback", "topk_retention"], ascending=[False, False])


def select_models(overall: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    fixed = overall[overall["model"].eq("fixed_gate_replay")]
    fixed_risk = float(fixed["base_risk_mean_base_drop"].mean()) if not fixed.empty else 0.0
    learned = overall[~overall["feature_set"].eq("baseline")].copy()
    eligible = learned[learned["base_risk_mean_base_drop"].fillna(0) <= fixed_risk + 0.01].copy()
    if eligible.empty:
        eligible = learned.copy()
    main = eligible.sort_values(
        ["mean_utility_after_fallback", "topk_retention", "ECE", "base_risk_mean_base_drop"],
        ascending=[False, False, True, True],
    ).iloc[0]
    supp_pool = learned[~((learned["model"] == main["model"]) & (learned["feature_set"] == main["feature_set"]))].copy()
    supp = supp_pool.sort_values(["AUPRC", "AUROC", "mean_utility_after_fallback"], ascending=[False, False, False]).iloc[0]
    tree_pool = learned[learned["model"].eq("shallow_tree")].copy()
    tree = tree_pool.sort_values(["mean_utility_after_fallback", "topk_retention"], ascending=False).iloc[0]
    return main, supp, tree


def unique_missed_positive(preds: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    learned = preds[~preds["feature_set"].eq("baseline")].copy()
    fixed_missed = (~learned["fixed_gate_pass"].astype(bool)) | learned["fixed_gate_decision"].astype(str).str.upper().isin(["REJECT", "RESERVE", "NO_DIAGNOSTIC"])
    kept = learned["router_decision"].astype(int).gt(0)
    pos = (learned["delta_HM_20ep"] > 0.002) | (learned["utility_20ep"] > 0)
    hits = learned[fixed_missed & kept & pos].copy()
    rows = []
    for cid, g in hits.groupby("candidate_id"):
        best = g.sort_values(["delta_HM_20ep", "utility_20ep", "p_improve"], ascending=False).iloc[0]
        model_scores = g.groupby(["model", "feature_set"])["p_improve"].max().sort_values(ascending=False)
        bm, bfs = model_scores.index[0]
        rows.append(
            {
                "candidate_id": cid,
                "pool_id": best["pool_id"],
                "dataset": best["dataset"],
                "shot": best["shot"],
                "regis": best["regis"],
                "family": best["family"],
                "source_type": best["source_type"],
                "fixed_gate_decision": best["fixed_gate_decision"],
                "delta_HM_20ep": best["delta_HM_20ep"],
                "utility_20ep": best["utility_20ep"],
                "base_drop_20ep": best["base_drop_20ep"],
                "best_predicting_model": bm,
                "best_feature_set": bfs,
                "num_times_recovered": int(len(g)),
                "heldout_protocols": ";".join(sorted((g["protocol"].astype(str) + "=" + g["holdout"].astype(str)).unique())),
                "notes": "fixed gate missed positive recovered by v2 learned router",
            }
        )
    return pd.DataFrame(rows).sort_values(["delta_HM_20ep", "utility_20ep"], ascending=False) if rows else pd.DataFrame(), len(hits)


def fit_full_bundle(df: pd.DataFrame, feature_sets: dict[str, list[str]], main: pd.Series, thresholds: pd.DataFrame, out_dir: Path) -> None:
    bundle = out_dir / "best_model_bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    fs = str(main["feature_set"])
    model = str(main["model"])
    features = feature_sets[fs]
    train = pd.Series(True, index=df.index)
    val = pd.Series(False, index=df.index)
    _p, _score, _budget, pipe = fit_predict_model(df, train, val, features, model)
    if pipe is None:
        raise RuntimeError("Could not fit final bundle model")
    joblib.dump(pipe, bundle / "best_model.joblib")
    joblib.dump(pipe.named_steps["preprocessor"], bundle / "preprocessor.joblib")
    sub = thresholds[(thresholds["feature_set"].eq(fs)) & (thresholds["model"].eq(model))]
    decision = {
        "tau_low": float(sub["tau_low"].median()) if not sub.empty else 0.35,
        "tau_high": float(sub["tau_high"].median()) if not sub.empty else 0.65,
        "uncertainty_max": float(sub["uncertainty_max"].median()) if not sub.empty else 0.55,
        "qcore_rule": "qcore=0 => fallback; qcore is hard mask and not a learned feature",
    }
    (bundle / "decision_thresholds.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    (bundle / "feature_schema.json").write_text(
        json.dumps({"feature_set": fs, "features": features, "forbidden_features": sorted(FORBIDDEN)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "input": "outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv",
        "rows": int(len(df)),
        "model": model,
        "feature_set": fs,
        "seed": SEED,
        "no_gpu": True,
        "forbidden_features_excluded": True,
    }
    (bundle / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    card = f"""# learned meta-router v2 model card

- Role: strict113 v2 main model.
- Model: `{model}`.
- Feature set: `{fs}`.
- Training rows: {len(df)} QC-pass strict same-run 5ep-to-20ep records.
- Route-time inputs: only whitelisted 5ep flow diagnostics and allowed non-identity metadata/statistics.
- Forbidden inputs excluded: dataset/split/regis/pool/candidate identity, source_type, 20ep metrics, reference final metrics, delta_HM, base_drop, utility, budget tier, query/test labels.
- qcore: hard deployment mask only, not a learned feature.
- Execution: CPU-only sklearn training; no segmentation training and no GPU use.
"""
    (bundle / "model_card_zh.md").write_text(card, encoding="utf-8")


def make_figures(out_dir: Path, overall: pd.DataFrame, by_split: pd.DataFrame, missed: pd.DataFrame, main: pd.Series, supp: pd.Series) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = [("fixed_gate_replay", "baseline"), (main["model"], main["feature_set"]), (supp["model"], supp["feature_set"])]
    rows = []
    for model, fs in labels:
        sub = overall[(overall["model"].eq(model)) & (overall["feature_set"].eq(fs))]
        if not sub.empty:
            r = sub.iloc[0]
            rows.append(
                {
                    "router": f"{model} {fs}",
                    "utility": r["mean_utility_after_fallback"],
                    "base_risk": r["base_risk_mean_base_drop"],
                    "topk": r["topk_retention"],
                }
            )
    if rows:
        pd.DataFrame(rows).set_index("router").plot(kind="bar", figsize=(9, 4))
        plt.xticks(rotation=18, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "fixed_vs_v2_utility_base_topk.png", dpi=180)
        plt.close()
    auc = overall[~overall["feature_set"].eq("baseline")].sort_values("AUPRC", ascending=False).head(12)
    if not auc.empty:
        auc.assign(router=auc["model"] + " " + auc["feature_set"]).set_index("router")[["AUROC", "AUPRC"]].plot(kind="bar", figsize=(10, 4))
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "v2_auc_auprc.png", dpi=180)
        plt.close()
    fa = overall[~overall["feature_set"].eq("baseline")].groupby("feature_set")["mean_utility_after_fallback"].mean()
    if not fa.empty:
        fa.plot(kind="bar", figsize=(6, 4))
        plt.ylabel("mean utility")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(fig_dir / "feature_ablation_f1_f4.png", dpi=180)
        plt.close()
    if not missed.empty:
        plt.figure(figsize=(5, 4))
        plt.scatter(missed["delta_HM_20ep"], missed["utility_20ep"], s=35, alpha=0.75)
        plt.axvline(0.002, color="black", linestyle="--", linewidth=0.8)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xlabel("delta_HM_20ep")
        plt.ylabel("utility_20ep")
        plt.tight_layout()
        plt.savefig(fig_dir / "unique_missed_positive_v2_scatter.png", dpi=180)
        plt.close()
    prot = by_split[by_split["model"].eq(str(main["model"])) & by_split["feature_set"].eq(str(main["feature_set"]))]
    if not prot.empty:
        prot.groupby("protocol")["mean_utility_after_fallback"].mean().plot(kind="bar", figsize=(8, 4))
        plt.ylabel("mean utility")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "by_protocol_utility.png", dpi=180)
        plt.close()


def v1_v2_comparison(out_dir: Path, v2_overall: pd.DataFrame, main: pd.Series) -> pd.DataFrame:
    rows = []
    fixed = v2_overall[(v2_overall["model"].eq("fixed_gate_replay")) & (v2_overall["feature_set"].eq("baseline"))]
    if not fixed.empty:
        r = fixed.iloc[0]
        rows.append({"source": "fixed_gate_on_strict113", "model": "fixed_gate_replay", "feature_set": "baseline", **{m: r.get(m, np.nan) for m in METRICS}})
    rows.append({"source": "v2_strict113_qc_pass", "model": main["model"], "feature_set": main["feature_set"], **{m: main.get(m, np.nan) for m in METRICS}})
    for path, source in [
        (Path("outputs/meta_router/active96_audit/model_selection_summary.csv"), "v1_active96_selected"),
        (Path("outputs/meta_router/active96_audit/final_router_comparison_table.csv"), "historical_active96_table"),
    ]:
        if path.exists():
            df = pd.read_csv(path)
            if "selection_role" in df.columns:
                for _, r in df.iterrows():
                    rows.append({"source": f"{source}:{r.get('selection_role')}", "model": r.get("model"), "feature_set": r.get("feature_set"), **{m: r.get(m, np.nan) for m in METRICS}})
            elif {"router_label", "model", "feature_set"}.issubset(df.columns):
                for label in ["strict-only best learned router", "all-usable best learned router", "fixed gate replay"]:
                    sub = df[df["router_label"].eq(label)]
                    if not sub.empty:
                        r = sub.iloc[0]
                        rows.append({"source": f"{source}:{label}", "model": r.get("model"), "feature_set": r.get("feature_set"), **{m: r.get(m, np.nan) for m in METRICS}})
    comp = pd.DataFrame(rows)
    comp.to_csv(out_dir / "v1_v2_comparison.csv", index=False)
    return comp


def write_report(out_dir: Path, df: pd.DataFrame, overall: pd.DataFrame, by_split: pd.DataFrame, main: pd.Series, supp: pd.Series, tree: pd.Series, missed: pd.DataFrame, missed_records: int, comp: pd.DataFrame) -> None:
    fixed = overall[(overall["model"].eq("fixed_gate_replay")) & (overall["feature_set"].eq("baseline"))]
    fixed_row = fixed.iloc[0] if not fixed.empty else pd.Series(dtype=float)
    lines = [
        "# strict113 learned meta-router v2 训练与验证报告",
        "",
        "## 1. 数据与防泄漏审计",
        f"- 输入：`outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv`。",
        f"- QC-pass strict same-run 5ep->20ep 样本数：{len(df)}。",
        f"- dataset 覆盖：{df['dataset'].astype(str).value_counts().to_dict()}。",
        f"- shot 覆盖：{df['shot'].astype(str).value_counts().to_dict()}。",
        f"- split 覆盖：{df['split'].astype(str).value_counts().to_dict()}。",
        f"- family 覆盖：{df['family'].astype(str).value_counts().to_dict()}。",
        "- feature whitelist 只包含 5ep flow diagnostics、非身份 action 参数、support/query 无标签统计和 short-run flags/cost；dataset/split/regis/pool/candidate identity、source_type、20ep metrics、reference metrics、delta_HM/base_drop/utility、budget tier label 均未进入模型输入。",
        "- qcore 只作为 deployment hard mask；本 strict113 数据中 qcore 全为 1，因此不会提供普通连续特征信号。",
        "",
        "## 2. v2 主模型与补充模型",
        f"- v2 主模型：`{main['model']} {main['feature_set']}`。",
        f"  - mean utility={main['mean_utility_after_fallback']:.4f}，fixed gate={fixed_row.get('mean_utility_after_fallback', np.nan):.4f}。",
        f"  - top-k retention={main['topk_retention']:.4f}，base-risk={main['base_risk_mean_base_drop']:.4f}，AUROC={main['AUROC']:.3f}，AUPRC={main['AUPRC']:.3f}，ECE={main['ECE']:.3f}。",
        f"- v2 补充模型：`{supp['model']} {supp['feature_set']}`，AUPRC={supp['AUPRC']:.3f}，utility={supp['mean_utility_after_fallback']:.4f}。",
        f"- 可解释 shallow-tree：`{tree['model']} {tree['feature_set']}`，utility={tree['mean_utility_after_fallback']:.4f}，top-k={tree['topk_retention']:.4f}。",
        "",
        "## 3. v1/v2/fixed gate 对比",
        f"- `v1_v2_comparison.csv` 汇总了 fixed gate、v1 active96 主/补充模型和 v2 strict113 主模型。",
        "- v2 strict113 使用更严格的 same-run QC-pass 数据，因此证据边界比 all-usable/reconstructed 更干净；但样本数仍为 113，不能夸大为完全替代 fixed gate。",
        "",
        "## 4. group-held-out 验证",
        f"- fold 总数：{by_split[['protocol','holdout']].drop_duplicates().shape[0]}。",
        f"- 协议分布：{by_split[['protocol','holdout']].drop_duplicates()['protocol'].value_counts().to_dict()}。",
        "- 所有外层 held-out 均按 registration/dataset/family/shot/pool 分组隔离，没有 random row split。",
        "- 内层阈值选择只在 outer-train 的 group validation 中完成；held-out final results 不参与阈值选择。",
        "",
        "## 5. fixed gate missed-positive recovery",
        f"- prediction records 数：{missed_records}。",
        f"- unique candidate 数：{len(missed)}。",
        f"- unique pool 数：{missed['pool_id'].nunique() if not missed.empty else 0}。",
    ]
    if not missed.empty:
        lines.append("- 典型候选：")
        for _, r in missed.head(8).iterrows():
            lines.append(
                f"  - `{r['candidate_id']}`：dataset={r['dataset']}，family={r['family']}，delta_HM={r['delta_HM_20ep']:.4f}，utility={r['utility_20ep']:.4f}，recovered={int(r['num_times_recovered'])}。"
            )
    lines.extend(
        [
            "",
            "## 6. 结论",
            "- fixed gate 仍是 evaluation-free routing 可行性的核心基线。",
            "- strict113 v2 的 learned router 进一步检验了一个更强命题：routing boundary 可以从历史 5ep candidate-flow 中学习，而不必固定为手工矩形。",
            "- 若 v2 主模型在 utility/top-k/base-risk/cost 或 missed-positive recovery 上优于 fixed gate，可作为论文补充证据；若部分 fold 失败，应诚实报告 worst-group 和 bootstrap CI，而不是宣称全面替代 fixed gate。",
            "- 当前输出已经包含 best_model_bundle，可用于后续离线 replay；不包含任何 segmentation 新训练。",
        ]
    )
    (out_dir / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv")
    parser.add_argument("--out-dir", default="outputs/meta_router/strict113_v2_training")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    df_raw = pd.read_csv(args.input)
    df = clean_input(df_raw)
    df.to_csv(out_dir / "clean_strict113_training_table.csv", index=False)
    audit_data(df_raw, df, out_dir)
    feature_sets = build_feature_sets(df)
    write_feature_audit(df, feature_sets, out_dir)
    folds = group_splits(df)
    folds.to_csv(out_dir / "fold_manifest.csv", index=False)
    by_split, preds, thresholds = run_cv(df, feature_sets, folds, args.n_jobs)
    by_split.to_csv(out_dir / "router_results_by_split.csv", index=False)
    preds.to_csv(out_dir / "model_predictions.csv", index=False)
    thresholds.to_csv(out_dir / "decision_thresholds.csv", index=False)
    overall = aggregate_results(by_split)
    overall.to_csv(out_dir / "router_results.csv", index=False)
    by_split.to_csv(out_dir / "router_results_by_group.csv", index=False)
    calib = by_split.groupby(["feature_set", "model"], dropna=False)[["ECE", "AUROC", "AUPRC"]].agg(["mean", "std"]).reset_index()
    calib.to_csv(out_dir / "calibration_summary.csv", index=False)
    main_model, supp_model, tree_model = select_models(overall)
    model_sel = pd.DataFrame(
        [
            {"selection_role": "v2_main", **main_model.to_dict()},
            {"selection_role": "v2_supplement", **supp_model.to_dict()},
            {"selection_role": "v2_interpretable_tree", **tree_model.to_dict()},
        ]
    )
    model_sel.to_csv(out_dir / "model_selection.csv", index=False)
    missed, missed_records = unique_missed_positive(preds)
    missed.to_csv(out_dir / "unique_missed_positive_v2.csv", index=False)
    comp = v1_v2_comparison(out_dir, overall, main_model)
    fit_full_bundle(df, feature_sets, main_model, thresholds, out_dir)
    make_figures(out_dir, overall, by_split, missed, main_model, supp_model)
    write_report(out_dir, df, overall, by_split, main_model, supp_model, tree_model, missed, missed_records, comp)
    manifest = {
        "input": args.input,
        "out_dir": args.out_dir,
        "rows": int(len(df)),
        "folds": int(len(folds)),
        "models": MODELS,
        "baselines": BASELINES,
        "seed": SEED,
        "cpu_only": True,
        "gpu_used": False,
        "n_jobs": args.n_jobs,
    }
    (out_dir / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    file_rows = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            file_rows.append({"path": str(path.relative_to(out_dir)), "size": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(file_rows).to_csv(out_dir / "dependency_and_file_manifest.csv", index=False)
    print(
        json.dumps(
            {
                "rows": len(df),
                "folds": len(folds),
                "split_results": len(by_split),
                "predictions": len(preds),
                "main_model": {"model": main_model["model"], "feature_set": main_model["feature_set"]},
                "unique_missed_positive": len(missed),
                "out_dir": args.out_dir,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
