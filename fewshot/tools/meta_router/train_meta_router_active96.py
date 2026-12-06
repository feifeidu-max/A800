#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 59009


def ece(y_true: pd.Series, prob: pd.Series, bins: int = 10) -> float:
    y = pd.to_numeric(y_true, errors="coerce")
    p = pd.to_numeric(prob, errors="coerce")
    ok = y.notna() & p.notna()
    y = y[ok].astype(float)
    p = p[ok].clip(0, 1)
    if len(y) == 0:
        return np.nan
    edges = np.linspace(0, 1, bins + 1)
    acc = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1 else p < hi)
        if int(mask.sum()):
            acc += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return acc


def safe_auc(y: pd.Series, p: pd.Series, kind: str) -> float:
    y = pd.to_numeric(y, errors="coerce")
    p = pd.to_numeric(p, errors="coerce")
    ok = y.notna() & p.notna()
    y = y[ok].astype(int)
    p = p[ok].astype(float)
    if len(y) == 0 or y.nunique() < 2:
        return np.nan
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def make_prep(df: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    cat = [c for c in features if df[c].dtype == object or str(df[c].dtype).startswith("category")]
    num = [c for c in features if c not in cat]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ],
        remainder="drop",
    )


def data_mask(df: pd.DataFrame, setting: str) -> pd.Series:
    if setting == "strict-only":
        return df["strict_active_pair"].fillna(0).astype(int).eq(1)
    if setting == "extended-only":
        return df["strict_active_pair"].fillna(0).astype(int).eq(0)
    if setting in {"all-usable", "strict+extended"}:
        return df["usable_for_5ep20ep"].fillna(0).astype(int).eq(1)
    raise ValueError(setting)


def group_splits(df: pd.DataFrame, setting: str) -> list[tuple[str, str, pd.Series]]:
    splits = []
    for protocol, col in [
        ("leave-one-registration-out", "regis"),
        ("leave-one-dataset-out", "dataset"),
        ("leave-one-family-out", "family"),
    ]:
        for holdout in sorted(df[col].dropna().astype(str).unique()):
            splits.append((protocol, holdout, df[col].astype(str).eq(holdout)))
    if setting in {"all-usable", "strict+extended"}:
        recon = df["strict_active_pair"].fillna(0).astype(int).eq(0)
        if recon.any() and (~recon).any():
            splits.append(("source-held-out", "train-strict-test-reconstructed", recon))
        for source in sorted(df["source_type"].dropna().astype(str).unique()):
            held = df["source_type"].astype(str).eq(source)
            if held.any() and (~held).any():
                splits.append(("source-held-out", source, held))
    return splits


def train_val_masks(df: pd.DataFrame, train_pool: pd.Series) -> tuple[pd.Series, pd.Series]:
    pools = sorted(df.loc[train_pool, "pool_id"].astype(str).unique())
    if len(pools) <= 2:
        return train_pool, pd.Series(False, index=df.index)
    val_pools = set(pools[::4])
    val = train_pool & df["pool_id"].astype(str).isin(val_pools)
    train = train_pool & ~val
    if train.sum() < 6 or val.sum() < 2:
        return train_pool, pd.Series(False, index=df.index)
    return train, val


def classifier(model: str):
    if model == "logistic_router":
        return LogisticRegression(max_iter=2000, C=0.4, class_weight="balanced", random_state=SEED)
    if model == "shallow_tree_router":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=SEED)
    if model == "small_gbdt_router":
        return GradientBoostingClassifier(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    if model == "budget_multinomial_router":
        return LogisticRegression(max_iter=2000, C=0.4, class_weight="balanced", multi_class="auto", random_state=SEED)
    raise ValueError(model)


def regressor(model: str):
    if model == "utility_ridge_router":
        return Ridge(alpha=2.0)
    if model == "delta_elasticnet_router":
        return ElasticNet(alpha=0.01, l1_ratio=0.25, random_state=SEED, max_iter=5000)
    if model == "gbdt_utility_router":
        return GradientBoostingRegressor(n_estimators=35, learning_rate=0.05, max_depth=2, random_state=SEED)
    raise ValueError(model)


def fit_predict(df: pd.DataFrame, train: pd.Series, val: pd.Series, held: pd.Series, features: list[str], model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fit_mask = train | val
    n = len(df)
    p = np.full(n, float(df.loc[train, "y_improve_20ep"].mean() if train.sum() else 0.0))
    score = p.copy()
    tier = np.zeros(n, dtype=int)
    if fit_mask.sum() < 4:
        return np.clip(p, 1e-4, 1 - 1e-4), score, tier
    if model in {"logistic_router", "shallow_tree_router", "small_gbdt_router"}:
        y = df.loc[fit_mask, "y_improve_20ep"].astype(int)
        if y.nunique() >= 2:
            pipe = Pipeline([("prep", make_prep(df, features)), ("clf", classifier(model))])
            pipe.fit(df.loc[fit_mask, features], y)
            classes = list(pipe.named_steps["clf"].classes_)
            if 1 in classes:
                p = pipe.predict_proba(df[features])[:, classes.index(1)]
            score = p.copy()
            tier = np.where(p >= 0.66, 2, np.where(p >= 0.33, 1, 0))
    elif model == "budget_multinomial_router":
        y = df.loc[fit_mask, "budget_tier_label"].astype(int)
        if y.nunique() >= 2:
            pipe = Pipeline([("prep", make_prep(df, features)), ("clf", classifier(model))])
            pipe.fit(df.loc[fit_mask, features], y)
            proba = pipe.predict_proba(df[features])
            classes = list(pipe.named_steps["clf"].classes_)
            p = proba[:, classes.index(2)] if 2 in classes else proba[:, -1]
            score = p.copy()
            tier = pipe.predict(df[features]).astype(int)
    else:
        target = "utility_20ep" if "utility" in model else "delta_HM_20ep"
        y = df.loc[fit_mask, target].astype(float)
        pipe = Pipeline([("prep", make_prep(df, features)), ("reg", regressor(model))])
        pipe.fit(df.loc[fit_mask, features], y)
        score = pipe.predict(df[features]).astype(float)
        scale = np.nanstd(score[fit_mask]) or 1.0
        center = np.nanmedian(score[fit_mask])
        p = 1.0 / (1.0 + np.exp(-(score - center) / scale))
        tier = np.where(score >= np.nanpercentile(score[fit_mask], 80), 2, np.where(score >= np.nanpercentile(score[fit_mask], 55), 1, 0))
    return np.clip(p, 1e-4, 1 - 1e-4), score, tier


def tune_thresholds(df: pd.DataFrame, val: pd.Series, p: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    if val.sum() < 2:
        return 0.35, 0.65
    best = (-1e9, 0.35, 0.65)
    sub = df.loc[val].copy()
    sub["_p"] = p[val.to_numpy()]
    sub["_score"] = score[val.to_numpy()]
    for low in np.linspace(0.15, 0.70, 12):
        for high in np.linspace(0.35, 0.90, 12):
            if high <= low:
                continue
            decisions = decision_from_p(sub["_p"].to_numpy(), sub["_score"].to_numpy(), sub["qcore"].to_numpy(), low, high)
            util = selected_pool_values(sub.assign(_decision=decisions, _score=sub["_score"]), "_decision", "_score")["chosen_utility"].mean()
            if pd.notna(util) and util > best[0]:
                best = (float(util), float(low), float(high))
    return best[1], best[2]


def decision_from_p(p: np.ndarray, score: np.ndarray, qcore: np.ndarray, tau_low: float, tau_high: float) -> np.ndarray:
    uncertainty = 1.0 - np.abs(p - 0.5) * 2.0
    out = np.zeros(len(p), dtype=int)
    valid = pd.Series(qcore).fillna(0).astype(float).to_numpy() > 0
    out[valid & (p >= tau_low)] = 1
    out[valid & (p >= tau_high) & (uncertainty <= 0.45)] = 2
    return out


def selected_pool_values(df: pd.DataFrame, decision_col: str, score_col: str) -> pd.DataFrame:
    rows = []
    for pool, g in df.groupby("pool_id"):
        upper = float(g["utility_20ep"].max())
        best_id = str(g.sort_values("utility_20ep", ascending=False).iloc[0]["candidate_id"])
        sel = g[g[decision_col].astype(int).gt(0)].copy()
        full = g[g[decision_col].astype(int).eq(2)].copy()
        if sel.empty:
            chosen_utility = chosen_delta = chosen_base = 0.0
            chosen_id = ""
        else:
            chosen = sel.sort_values([decision_col, score_col], ascending=[False, False]).iloc[0]
            chosen_utility = float(chosen["utility_20ep"])
            chosen_delta = float(chosen["delta_HM_20ep"])
            chosen_base = float(chosen["base_drop_20ep"])
            chosen_id = str(chosen["candidate_id"])
        top3 = g.sort_values(score_col, ascending=False).head(min(3, len(g)))["candidate_id"].astype(str).tolist()
        rows.append(
            {
                "pool_id": pool,
                "chosen_candidate_id": chosen_id,
                "chosen_utility": chosen_utility,
                "chosen_delta_HM": chosen_delta,
                "chosen_base_drop": chosen_base,
                "upper_utility": upper,
                "top3_retains_best": float(best_id in top3),
                "full_count": int(len(full)),
                "reserve_count": int((sel[decision_col].astype(int) == 1).sum()) if not sel.empty else 0,
                "full_gpu_hours": float(full["full_candidate_gpu_hours"].sum()) if not full.empty else 0.0,
                "all_full_gpu_hours": float(g["full_candidate_gpu_hours"].sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, pred: pd.DataFrame, role: str, meta: dict[str, object]) -> dict[str, object]:
    sub = df.loc[pred.index].copy()
    sub = sub.assign(_decision=pred["router_decision"], _score=pred["router_score"], _p=pred["p_improve"])
    pools = selected_pool_values(sub, "_decision", "_score")
    selected = sub[sub["_decision"].astype(int).gt(0)]
    full = sub[sub["_decision"].astype(int).eq(2)]
    y = sub["y_improve_20ep"].astype(int)
    out = {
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
        "below_reference_activations": int((selected["delta_HM_20ep"] < 0).sum()) if len(selected) else 0,
        "base_risk_mean_base_drop": float(selected["base_drop_20ep"].mean()) if len(selected) else 0.0,
        "topk_retention": float(pools["top3_retains_best"].mean()) if len(pools) else np.nan,
        "upper_envelope_gap": float((pools["upper_utility"] - pools["chosen_utility"]).mean()) if len(pools) else np.nan,
        "fixed_gate_missed_positive_recovery": int(((selected["y_improve_20ep"].astype(int) == 1) & (~selected["fixed_gate_pass"].fillna(False).astype(bool))).sum()) if len(selected) else 0,
        "gpu_cost_proxy_hours": float(pools["full_gpu_hours"].sum()) if len(pools) else 0.0,
        "gpu_cost_proxy_reduction": float(1.0 - pools["full_gpu_hours"].sum() / pools["all_full_gpu_hours"].sum()) if len(pools) and pools["all_full_gpu_hours"].sum() else np.nan,
    }
    return out


def baseline_predictions(df: pd.DataFrame, name: str, fixed_budget_per_pool: dict[str, int]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if name == "fixed_gate_replay":
        decision = df["fixed_gate_pass"].fillna(False).astype(bool).astype(int) * 2
        score = decision.astype(float)
    else:
        rng = np.random.default_rng(SEED)
        if name == "random_same-budget":
            score = pd.Series(rng.random(len(df)), index=df.index)
        elif name == "single_delta_mass":
            score = -pd.to_numeric(df["delta_novel_mass_5ep"], errors="coerce")
        elif name == "single_delta_entropy":
            score = -pd.to_numeric(df["delta_entropy_5ep"], errors="coerce")
        elif name == "single_delta_margin":
            score = pd.to_numeric(df["delta_abs_margin_5ep"], errors="coerce")
        elif name == "triad":
            score = -df["delta_novel_mass_5ep"] - df["delta_entropy_5ep"] + df["delta_abs_margin_5ep"]
        elif name == "triad+qcore":
            score = (-df["delta_novel_mass_5ep"] - df["delta_entropy_5ep"] + df["delta_abs_margin_5ep"]) * df["qcore"].fillna(0)
        else:
            raise ValueError(name)
        decision = pd.Series(0, index=df.index, dtype=int)
        for pool, g in df.assign(_score=score).groupby("pool_id"):
            k = int(fixed_budget_per_pool.get(pool, 1))
            if k > 0:
                decision.loc[g.sort_values("_score", ascending=False).head(k).index] = 2
    out["p_improve"] = pd.to_numeric(score, errors="coerce").rank(pct=True).fillna(0.0).clip(1e-4, 1 - 1e-4)
    out["router_score"] = pd.to_numeric(score, errors="coerce").fillna(0.0)
    out["router_decision"] = decision
    out["budget_pred"] = decision
    return out


def run_one_split(
    df: pd.DataFrame,
    whitelists: dict[str, list[str]],
    setting: str,
    protocol: str,
    holdout: str,
    held_values: list[bool],
    models: list[str],
    baselines: list[str],
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    work = df[data_mask(df, setting)].copy().reset_index(drop=True)
    held = pd.Series(held_values, index=work.index)
    local_results: list[dict[str, object]] = []
    local_preds: list[pd.DataFrame] = []
    train_pool = ~held
    if held.sum() < 2 or train_pool.sum() < 6:
        return local_results, local_preds
    train, val = train_val_masks(work, train_pool)
    fixed_budget = (
        work.loc[train | val]
        .groupby("pool_id")["fixed_gate_pass"]
        .apply(lambda s: max(1, int(s.fillna(False).astype(bool).sum())))
        .to_dict()
    )
    for baseline in baselines:
        bp = baseline_predictions(work, baseline, fixed_budget)
        meta = {
            "data_setting": setting,
            "protocol": protocol,
            "holdout": holdout,
            "feature_set": "baseline",
            "model": baseline,
            "tau_low": np.nan,
            "tau_high": np.nan,
        }
        for role, mask in [("held-out", held), ("validation", val)]:
            if mask.sum():
                local_results.append(summarize(work, bp.loc[mask], role, meta))
        psub = work.loc[held].copy()
        for c in ["p_improve", "router_score", "router_decision", "budget_pred"]:
            psub[c] = bp.loc[held, c].to_numpy()
        psub["data_setting"] = setting
        psub["protocol"] = protocol
        psub["holdout"] = holdout
        psub["split_role"] = "held-out"
        psub["feature_set"] = "baseline"
        psub["model"] = baseline
        local_preds.append(psub)
    for fs_name, features in whitelists.items():
        features = [f for f in features if f in work.columns]
        if not features:
            continue
        for model in models:
            p, score, tier = fit_predict(work, train, val, held, features, model)
            tau_low, tau_high = tune_thresholds(work, val, p, score)
            decision = decision_from_p(p, score, work["qcore"].to_numpy(), tau_low, tau_high)
            pred = pd.DataFrame(
                {"p_improve": p, "router_score": score, "router_decision": decision, "budget_pred": tier},
                index=work.index,
            )
            meta = {
                "data_setting": setting,
                "protocol": protocol,
                "holdout": holdout,
                "feature_set": fs_name,
                "model": model,
                "tau_low": tau_low,
                "tau_high": tau_high,
            }
            for role, mask in [("held-out", held), ("validation", val)]:
                if mask.sum():
                    local_results.append(summarize(work, pred.loc[mask], role, meta))
            psub = work.loc[held].copy()
            for c in pred.columns:
                psub[c] = pred.loc[held, c].to_numpy()
            psub["data_setting"] = setting
            psub["protocol"] = protocol
            psub["holdout"] = holdout
            psub["split_role"] = "held-out"
            psub["feature_set"] = fs_name
            psub["model"] = model
            local_preds.append(psub)
    return local_results, local_preds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="outputs/meta_router/active96_training")
    parser.add_argument("--n-jobs", type=int, default=-1, help="joblib worker count; -1 uses all available cores")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    df = pd.read_csv(out_dir / "clean_active96_training_table.csv")
    whitelists = json.loads((out_dir / "feature_whitelists.json").read_text(encoding="utf-8"))
    models = [
        "logistic_router",
        "budget_multinomial_router",
        "utility_ridge_router",
        "delta_elasticnet_router",
        "shallow_tree_router",
        "small_gbdt_router",
        "gbdt_utility_router",
    ]
    baselines = ["fixed_gate_replay", "random_same-budget", "single_delta_mass", "single_delta_entropy", "single_delta_margin", "triad", "triad+qcore"]
    tasks = []
    for setting in ["strict-only", "all-usable", "extended-only", "strict+extended"]:
        base_mask = data_mask(df, setting)
        work = df[base_mask].copy().reset_index(drop=True)
        if len(work) < 8:
            continue
        for protocol, holdout, held in group_splits(work, setting):
            tasks.append((setting, protocol, holdout, held.astype(bool).tolist()))
    print(json.dumps({"parallel_tasks": len(tasks), "n_jobs": args.n_jobs}, indent=2), flush=True)
    chunks = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=10)(
        delayed(run_one_split)(df, whitelists, setting, protocol, holdout, held_values, models, baselines)
        for setting, protocol, holdout, held_values in tasks
    )
    results: list[dict[str, object]] = []
    preds: list[pd.DataFrame] = []
    for local_results, local_preds in chunks:
        results.extend(local_results)
        preds.extend(local_preds)
    pred_df = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    res_df = pd.DataFrame(results)
    pred_df.to_csv(out_dir / "model_predictions.csv", index=False)
    res_df.to_csv(out_dir / "router_results_by_split.csv", index=False)
    summary_cols = ["data_setting", "feature_set", "model", "split_role"]
    metric_cols = [c for c in res_df.columns if c not in summary_cols + ["protocol", "holdout"]]
    router_results = res_df.groupby(summary_cols, dropna=False)[metric_cols].mean(numeric_only=True).reset_index() if not res_df.empty else res_df
    router_results.to_csv(out_dir / "router_results.csv", index=False)
    print(json.dumps({"predictions": len(pred_df), "split_results": len(res_df), "summary_results": len(router_results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
