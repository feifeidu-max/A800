"""Replay the SC200 k5r1 E4 support-only DP-FedAvg experiment on CPU.

Run `python -I -B dp_fedavg.py --self-test`, then without flags to write
only dp_fedavg_real.json. `--verify` repeats the real run without writing.
This is not a deployment DP implementation or a recipe for publishing the JSON.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
from types import ModuleType

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Run with python -I -B")

os.environ["CUDA_VISIBLE_DEVICES"] = ""
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for name in THREAD_VARS:
    os.environ[name] = "2"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


HERE = Path(__file__).resolve().parent
HISTORY = HERE.parents[2] / "\u5de5\u4f5c\u4e8c_TTA" / "\u5b9e\u9a8c\u8bb0\u5f55"
OUT = HERE / "dp_fedavg_real.json"
E4_SCRIPT_SHA = "8b76354124ddf3fb431d7790fdcf9b6507df1740b687607091e73db5d4b1d46a"
E4_RESULT_SHA = "aa11ed9cc29577157f6b1742a7c15bc59e3cd2e77d12d01d7c0ea55599661968"
CLIP_X = 4.0
CLASSES, DIM = 57, 256
EPS = (0.5, 1, 2, 5, 10, "inf")
DELTA = 1e-5
ROUNDS, DRAWS = 24, 16
DEV_EPS, DEV_DRAWS = 2, 3
DEV_SPLIT_SEED, DEV_NOISE_SEED, FORMAL_NOISE_SEED = 2026113001, 2026113002, 2026113003


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def slot_hash(a):
    return sha(np.asarray(a, dtype="<i8").tobytes())


def json_hash(record):
    return sha(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii"))


def load_e4_loader():
    path = HERE / "dp_readout.py"
    require(path.resolve(strict=True) == path, "unexpected E4 script location")
    source = path.read_bytes()
    require(sha(source) == E4_SCRIPT_SHA, "E4 loader changed")
    # Execute only the exact bytes of the already-audited sibling, even under -I.
    e4 = ModuleType("e4_support_loader")
    e4.__file__ = str(path)
    exec(compile(source, str(path), "exec"), e4.__dict__)
    require((e4.CLIP, e4.EPS, e4.DELTA, e4.REPS) == (CLIP_X, EPS[:-1], DELTA, DRAWS), "E4 protocol mismatch")
    return e4


@dataclass(frozen=True)
class Config:
    eta: float
    local_steps: int
    clip_update: float


GRID = tuple(Config(*values) for values in product((0.10, 0.24), (1, 2), (0.25, 0.75)))


def softmax_residual(z, y):
    z -= z.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=-1, keepdims=True)
    np.put_along_axis(z, y[..., None], np.take_along_axis(z, y[..., None], axis=-1) - 1, axis=-1)
    return z


class Clients:
    def __init__(self, x, y, rooms, k):
        _, site = np.unique(rooms, return_inverse=True)
        order = np.argsort(site, kind="stable")
        self.x, self.y, self.k = x[order], y[order], k
        self.counts = np.bincount(site)
        starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.groups = []
        for n in np.unique(self.counts):
            idx = starts[self.counts == n, None] + np.arange(n)
            features = self.x[idx]
            self.groups.append((int(n), idx, features, features.swapaxes(-1, -2), self.y[idx]))

    def round_delta(self, w, cfg):
        # First logits share W; the optional second local step uses a separate W per room.
        residual = softmax_residual(self.x @ w, self.y)
        update = np.zeros_like(w)
        for n, idx, x, xt, y in self.groups:
            du = (-cfg.eta / n) * (xt @ residual[idx])
            if cfg.local_steps == 2:
                du -= (cfg.eta / n) * (xt @ softmax_residual(x @ (w + du), y))
            norms = np.sqrt(np.einsum("ijk,ijk->i", du, du))
            factors = cfg.clip_update / np.maximum(norms, cfg.clip_update)
            update += np.einsum("i,ijk->jk", (n / len(self.y)) * factors, du)
        return update


def sensitivity(counts, cfg):
    lipschitz = CLIP_X**2 / 2
    require(cfg.local_steps in (1, 2) and 0 < cfg.eta <= 2 / lipschitz and cfg.clip_update > 0,
            "configuration not certified for the sensitivity bound")
    n = int(counts.sum())
    max_weight = int(counts.max()) / n
    clip_bound = 2 * cfg.clip_update * max_weight
    gradient_bound = 2 * math.sqrt(2) * CLIP_X * cfg.local_steps * cfg.eta / n
    return {"slot_count": n, "fixed_roster_size": len(counts), "min_max_slots_per_room": [int(counts.min()),
            int(counts.max())], "public_counts_sha256_sorted_by_room": slot_hash(counts),
            "max_public_client_weight": max_weight, "local_gradient_smoothness_cap": lipschitz,
            "clip_only_l2_bound": clip_bound, "single_slot_nonexpansive_l2_bound": gradient_bound,
            "l2_used": min(clip_bound, gradient_bound)}


def calibrate(eps, l2):
    if eps == "inf":
        return {"epsilon": eps, "delta": None, "rounds": ROUNDS, "sigma_per_coordinate_per_round": 0.0,
                "l2_used": l2, "no_noise_not_DP": True}
    log_inv_delta = math.log(1 / DELTA)
    rho = (eps / (math.sqrt(log_inv_delta + eps) + math.sqrt(log_inv_delta)))**2
    rho_round = rho / ROUNDS
    sigma = l2 / math.sqrt(2 * rho_round) * (1 + 1e-12)
    actual_rho = ROUNDS * (l2 / sigma)**2 / 2
    actual_eps = actual_rho + 2 * math.sqrt(actual_rho * log_inv_delta)
    require(0 < actual_rho <= rho and math.isclose(actual_eps, eps, rel_tol=1e-10) and actual_eps <= eps,
            "zCDP accounting check failed")
    return {"epsilon": eps, "delta": DELTA, "rounds": ROUNDS, "l2_used": l2,
            "rho_total_target": rho, "rho_per_round_target": rho_round,
            "sigma_per_coordinate_per_round": sigma, "sigma_rounding_margin_relative": 1e-12,
            "rho_total_from_sigma": actual_rho, "epsilon_from_sigma_at_target_delta": actual_eps}


def train(clients, cfg, cal, seed=None):
    w = np.zeros((clients.x.shape[1], clients.k), dtype=np.float64)
    sigma = cal["sigma_per_coordinate_per_round"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))) if sigma else None
    for _ in range(ROUNDS):
        update = clients.round_delta(w, cfg)
        if rng is not None:
            update += sigma * rng.standard_normal(w.shape)
        w += update
    require(np.isfinite(w).all(), "nonfinite final readout")
    return w


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    sd = float(a.std(ddof=1)) if len(a) > 1 else None
    return {"mean": float(a.mean()), "std": sd, "mc_se": sd / math.sqrt(len(a)) if sd is not None else None,
            "min": float(a.min()), "max": float(a.max())}


def metric_summary(scores):
    return {key: stats([s[key] for s in scores]) for key in scores[0]}


def clip_x(x, norms):
    clipped = x * (CLIP_X / np.maximum(norms, CLIP_X))[:, None]
    require(np.linalg.norm(clipped, axis=1).max() <= CLIP_X * (1 + 1e-12), "feature clipping failed")
    return clipped


def development(e4, x, norms, y, rooms, ids):
    site, counts, room_counts = e4.incidence(y, rooms, CLASSES)
    fit_rooms = np.ones(len(counts), dtype=bool)
    removed = 0
    for site_id in np.random.default_rng(DEV_SPLIT_SEED).permutation(len(counts)):
        remaining = room_counts - (counts[site_id] > 0)
        if remaining.min() >= 2:
            fit_rooms[site_id] = False
            room_counts = remaining
            removed += int(counts[site_id].sum())
            if removed >= math.ceil(len(y) / 5):
                break
    fit = fit_rooms[site]
    require(0 < removed < len(y) and removed == int((~fit).sum()), "invalid inner split")
    require(not np.intersect1d(rooms[fit], rooms[~fit]).size, "development room overlap")
    fit_clients = Clients(clip_x(x[fit], norms[fit]), y[fit], rooms[fit], CLASSES)
    x_dev, y_dev = x[~fit], y[~fit]
    trials = []
    for i, cfg in enumerate(GRID):
        l2 = sensitivity(fit_clients.counts, cfg)["l2_used"]
        cal, no_noise = calibrate(DEV_EPS, l2), calibrate("inf", l2)
        clean = e4.accuracy(x_dev, y_dev, train(fit_clients, cfg, no_noise))
        scores = [e4.accuracy(x_dev, y_dev, train(fit_clients, cfg, cal, (DEV_NOISE_SEED, r)))
                  for r in range(DEV_DRAWS)]
        noisy = metric_summary(scores)
        macro, top = (0.5 * (clean[key] + noisy[key]["mean"])
                      for key in ("macro_top1_observed_classes", "top1"))
        trials.append({"trial": i, "config": asdict(cfg), "dev_clean": clean, "dev_noisy": noisy,
                       "dev_noisy_scores": scores, "dev_sigma": cal["sigma_per_coordinate_per_round"],
                       "selection_macro": macro, "tiebreak_top1": top})
    best = max(trials, key=lambda r: (r["selection_macro"], r["tiebreak_top1"], -r["trial"]))
    return GRID[best["trial"]], {"split_seed": DEV_SPLIT_SEED,
            "split_rule": "Only the 5678 outer training slots; seeded whole rooms up to >=20%, preserving >=2 fit rooms/class.",
            "fit_slots": int(fit.sum()), "validation_slots": removed, "fit_rooms": int(fit_rooms.sum()),
            "validation_rooms": int((~fit_rooms).sum()), "validation_classes": len(np.unique(y_dev)),
            "validation_outer_slot_ids_sha256": slot_hash(ids[~fit]), "disjoint_from_final_holdout": True,
            "selection_rule": "Maximize 50/50 mean of no-noise and finite-epsilon dev macro; tie-break with same top1 mixture, then grid order.",
            "finite_epsilon": DEV_EPS, "finite_draw_count": DEV_DRAWS, "trial_noise_seed": DEV_NOISE_SEED,
            "seed_coordinates": ["seed", "draw index, shared across grid for variance reduction"],
            "selected_trial": best["trial"], "trials": trials, "private_tuning_accounted_in_formal_budget": False}


E4_W_ERRORS = ("relative_W_error_by_draw", "relative_W_rmse", "relative_error_of_finite_draw_mean_W_vs_clean",
               "relative_rms_MC_SE_of_mean_W")


def compare_e4(e4, source, split):
    # Called after all FedAvg fits, never by development or the optimizer.
    legacy = e4.read_json(HERE / "dp_real.json", E4_RESULT_SHA)
    require(legacy["schema"] == "HCIS_FedFold3D_E4_CPU_real_v1" and legacy["status"] == "completed"
            and legacy["input"] == source and legacy["holdout_split"] == split
            and legacy["software"]["script_sha256"] == E4_SCRIPT_SHA
            and legacy["clip_internal_diagnostics"]["norm_limit"] == CLIP_X,
            "E4 evidence does not match the exact support/split/clip")
    finite = legacy["finite_epsilon_sweep"]
    require(tuple(r["epsilon"] for r in finite) == EPS[:-1], "E4 epsilon grid mismatch")
    comparison = {}
    for row in finite:
        holdout = row["holdout"]
        require(holdout["draw_count"] == len(holdout["draws"]) == DRAWS
                and [r["draw_index"] for r in holdout["draws"]] == list(range(DRAWS))
                and row["holdout_training_calibration"]["delta_target"] == DELTA, "E4 draws or delta unavailable")
        methods = {}
        for method in ("naive", "second_order"):
            arm = holdout[method]
            metrics = metric_summary([d[f"{method}_held_out_support"] for d in holdout["draws"]])
            require(all(math.isclose(v[field], arm["held_out_support"][key][field], rel_tol=1e-12, abs_tol=1e-14)
                        for key, v in metrics.items() for field in ("mean", "std", "min", "max")),
                    "reconstructed E4 draw summary differed from stored summary")
            methods[f"e4_{method}"] = {"draw_count": DRAWS, "held_out_support": metrics,
                                        "W_error_vs_own_clean": {k: arm[k] for k in E4_W_ERRORS}}
        comparison[row["epsilon"]] = methods
    ctrl = legacy["infinity_controls"]["holdout_training"]
    gap = ctrl["both_methods_W_relative_difference"]
    require(ctrl["no_noise_not_DP"] and gap < 1e-10, "E4 infinity control not shared")
    metrics = metric_summary([ctrl["unclipped_controls"]["held_out_clipped_support"]])
    comparison["inf"] = {f"e4_{m}": {"draw_count": 1, "held_out_support": metrics,
                                     "reported_shared_clipped_ridge_control": True,
                                     "W_error_vs_own_clean": {"single_W_relative_error": err}}
                         for m, err in (("naive", 0.0), ("second_order", gap))}
    return comparison


def selftest():
    rng = np.random.default_rng(73215)
    x = rng.normal(size=(9, 4))
    x = clip_x(x, np.linalg.norm(x, axis=1))
    y = np.arange(9) % 3
    sites = np.array([1, 0, 2, 2, 0, 2, 1, 2, 2])
    w = rng.normal(scale=0.1, size=(4, 3))
    clients = Clients(x, y, sites, 3)
    largest_eq_error, largest_neighbor_ratio, min_clip_applied = 0.0, 0.0, True
    for s, cap in product((1, 2), (0.09, 4.0)):
        cfg = Config(0.24, s, cap)
        packed = clients.round_delta(w, cfg)
        exact = np.zeros_like(w)
        hits = 0
        for site in np.unique(sites):
            indices = np.flatnonzero(sites == site)
            v = w.copy()
            for _ in range(s):
                g = np.zeros_like(w)
                for j in indices:
                    z = x[j] @ v
                    p = np.exp(z - max(z))
                    p = p / p.sum() - np.eye(3)[y[j]]
                    g += np.outer(x[j], p)
                v -= cfg.eta * g / len(indices)
            u = v - w
            nrm = float(np.linalg.norm(u))
            hits += nrm > cap
            exact += (len(indices) / len(y)) * u * min(1, cap / max(nrm, cap))
        if cap == 0.09:
            min_clip_applied &= bool(hits > 0)
        if (s, cap) == (1, 4.0):
            global_step = -cfg.eta * (x.T @ softmax_residual(x @ w, y)) / len(y)
            require(np.allclose(packed, global_step, atol=1e-13, rtol=0), "FedAvg one-step equivalence failed")
        err = float(np.max(np.abs(exact - packed)))
        largest_eq_error = max(largest_eq_error, err)
        bound = sensitivity(clients.counts, cfg)["l2_used"]
        for j in range(len(y)):
            x_prime = x.copy()
            x_prime[j] = -CLIP_X * x[j] / np.linalg.norm(x[j])
            neighbor = Clients(x_prime, y, sites, 3).round_delta(w, cfg)
            ratio = float(np.linalg.norm(neighbor - packed) / bound)
            largest_neighbor_ratio = max(largest_neighbor_ratio, ratio)
    require(largest_eq_error < 1e-13 and largest_neighbor_ratio <= 1 + 1e-13 and min_clip_applied,
            "reference clipping/aggregation/neighbor test failed")
    sigmas = [calibrate(e, 0.003)["sigma_per_coordinate_per_round"] for e in EPS]
    require(all(a > b for a, b in zip(sigmas, sigmas[1:])) and sigmas[-1] == 0, "non-monotone noise schedule")
    return {"reference_scalar_max_abs_error": largest_eq_error, "neighbor_max_ratio_to_bound": largest_neighbor_ratio,
            "small_clip_test_exercised": min_clip_applied, "one_step_equals_unclipped_global_gradient": True,
            "accountant_inversion_and_sigma_monotonicity_checked": True}


def formal(e4, source, x, norms, y, rooms, ids, keep):
    cfg, tune = development(e4, x[keep], norms[keep], y[keep], rooms[keep], ids[keep])
    print(f"Development frozen: {asdict(cfg)}, T={ROUNDS}, trial={tune['selected_trial']}", flush=True)
    clients = Clients(clip_x(x[keep], norms[keep]), y[keep], rooms[keep], CLASSES)
    bounds = sensitivity(clients.counts, cfg)
    calibrations = {e: calibrate(e, bounds["l2_used"]) for e in EPS}
    clean = train(clients, cfg, calibrations["inf"])
    trained = {}
    for i, e in enumerate(EPS[:-1]):
        trained[e] = [train(clients, cfg, calibrations[e], (FORMAL_NOISE_SEED, i, draw)) for draw in range(DRAWS)]
        print(f"Fit complete: epsilon={e}, draws={DRAWS}", flush=True)
    trained["inf"] = [clean]

    # No final-holdout features or performance are passed to development or formal fits.
    fit_norm = float(np.linalg.norm(clean))
    require(fit_norm > 0, "zero clean model; undefined relative W error")
    x_test, y_test = x[~keep], y[~keep]
    score_clip = clip_x(x_test, norms[~keep])
    split = {"training_points": int(keep.sum()), "held_out_points": len(y_test),
             "held_out_classes": len(np.unique(y_test)), "held_out_rooms": len(np.unique(rooms[~keep])),
             "train_test_room_overlap": len(np.intersect1d(rooms[keep], rooms[~keep])),
             "held_out_position_sha256": slot_hash(np.flatnonzero(~keep)), "seed": e4.HOLDOUT_SEED,
             "rule": "target ceil(20% rows), remove seeded whole rooms while keeping >=2 training rooms per class",
             "used_for_selection": False, "query_labels_used": False}
    require(split["train_test_room_overlap"] == 0, "room-disjoint evaluation failed")
    baseline = compare_e4(e4, source, split)
    summary, draw_rows = [], []
    for e in EPS:
        weights = np.stack(trained[e])
        n = len(weights)
        scores = [e4.accuracy(x_test, y_test, w) for w in weights]
        for w, acc in zip(weights, scores):
            require(e4.accuracy(score_clip, y_test, w) == acc, "inference clip changed final metrics")
        errors = np.linalg.norm(weights - clean, axis=(1, 2)) / fit_norm
        err = {"relative_W_error_by_draw": stats(errors), "relative_W_rmse": float(np.sqrt(np.mean(errors**2))),
               "relative_error_of_finite_draw_mean_W_vs_clean": float(np.linalg.norm(weights.mean(axis=0) - clean)) / fit_norm,
               "relative_rms_MC_SE_of_mean_W": float(np.linalg.norm(weights.std(axis=0, ddof=1))) / (fit_norm * math.sqrt(n))
               if n > 1 else None}
        summary.append({"epsilon": e, "delta": calibrations[e]["delta"], **baseline[e],
                        "dp_fedavg": {"draw_count": n, "held_out_support": metric_summary(scores), "W_error_vs_own_clean": err}})
        draw_rows.append({"epsilon": e, "accountant": calibrations[e], "draws": [
            {"draw_index": i, "held_out_support": scores[i], "relative_W_error": float(errors[i]),
             "W_sha256_float64_le_c_order": sha(np.asarray(w, dtype="<f8", order="C").tobytes())}
            for i, w in enumerate(weights)]})
    return {"holdout_split": split, "training_position_sha256": slot_hash(np.flatnonzero(keep)),
            "feature_clip_radius": CLIP_X, "same_class_columns": "Original support-local IDs 0..56; never remapped.",
            "development": tune, "frozen_formal_config": {**asdict(cfg), "rounds": ROUNDS},
            "fixed_public_roster_and_sensitivity": bounds, "comparison": summary, "fedavg_by_epsilon": draw_rows}


def protocol():
    return {
        "adjacency": "Conditional central replacement of a single feature at one fixed support slot. Room membership, "
                     "slot order and counts (including class-by-room), labels, class order, frozen feature extractor and "
                     "room splits are public and identical across neighbors. All 5678 formal fitting slots are included "
                     "for fixed config. No addition/removal, roster/label changes, upstream multi-slot changes, room/user DP.",
        "mechanism": "One client per training room; all participate every round. W starts at zero, no intercept, "
                     "momentum or regularizer. At shared W, each client takes S full-batch mean softmax-CE steps at eta "
                     "on features L2-clipped to Cx=4. Clip the entire local difference U=W_local-W in Frobenius norm "
                     "to the public Cu. The server weights rooms by their public n_j/N and adds independent isotropic "
                     "Gaussian noise to that mean update before adding it to W. No subsampling/amplification.",
        "trust": "Only the ideal externally noised round aggregates and states derived from them are protected, not "
                 "individual unclipped/clipped updates, features or other unnoised data visible to the trusted coordinator. "
                 "Public counts are a conditioning assumption, not a promise of their private release. No secure aggregation.",
        "round_sensitivity_proof": [
            "Condition on the same previous transcript (so same W). Changing one slot affects only its room j. "
            "Two clipped updates differ by at most 2*Cu, hence weighted difference <=2*Cu*max_j(n_j/N).",
            "For one slot (x,y), grad loss = x (p-e_y)^T. Its Frobenius norm is <= Cx*sqrt(2), "
            "since p is a probability vector and e_y is one-hot. Replacing the slot in the mean gradient at fixed W "
            "changes it by at most 2*Cx*sqrt(2)/n_j.",
            "The softmax covariance Hessian in logits is PSD with spectral norm <=1/2 by Gershgorin: "
            "each row upper endpoint is 2*p_a*(1-p_a) <=1/2. Linear logits and ||x||<=Cx give "
            "mean loss Hessian between 0 and (Cx^2/2) I. The batch gradient map at eta <= 2/(Cx^2/2) is "
            "nonexpansive by integrating its Jacobian along the segment (eigenvalues between -1 and 1).",
            "Starting from the same W, triangle inequality across S local steps gives <=2*S*eta*Cx*sqrt(2)/n_j. "
            "Subtract the shared W and apply the 1-Lipschitz Euclidean ball projection; weight by n_j/N to cancel "
            "n_j. Thus min(2*Cu*max_j(n_j/N), 2*S*eta*Cx*sqrt(2)/N) is an upper bound, not claimed exact.",
        ],
        "accountant": "For L=log(1/delta), rho_total=(sqrt(L+epsilon)-sqrt(L))^2 (rationalized in code). All T=24 "
                      "formal rounds use rho_total/T, sigma=Delta2/sqrt(2*rho_total/T) with a tiny upward numeric margin. "
                      "Adaptive zCDP adds all T conditional Gaussian costs, then epsilon=rho_total+2*sqrt(rho_total*L). "
                      "One finite-epsilon training trajectory only, with fixed data-independent public config and fresh "
                      "hidden randomness in the ideal real-valued model. Infinity is a nonprivate control.",
        "tuning_and_artifacts": "The measured config was chosen by nonprivate development on training slots. Merely "
                                "freezing it does not make selection private. The formal accountant describes the ideal "
                                "fixed-config mechanism, not this end-to-end data-dependent tuning procedure. Deployment "
                                "needs independent public config or separately accounted private selection. Public fixed "
                                "seeds, finite precision, diagnostics, E4 reports, clean controls and this JSON are not DP "
                                "releases. Multiple fresh trajectories/epsilons on overlapping inputs would compose.",
        "privacy_applies_to_this_artifact": False, "query_GT_read": False, "gpu_used": False,
        "readout_bundle_written": False, "per_room_updates_or_per_slot_outputs_written": False,
        "evaluation": "Raw support x@W argmax without intercept or fusion, same as E4; clipped-inference metric "
                      "agreement checked. Top1 over rows and macro over the 38 observed held-out classes, not query/HM. "
                      "Same support/split/clip, but E4 uses class-room balanced ridge, FedAvg slot-weighted CE. "
                      "Within-trajectory-hyperparameter clean W is the reference for W errors in each method.",
        "error_semantics": "Finite-epsilon mean, sample SD, Monte Carlo SE, min/max over measured draws; no data "
                           "resampling, no paired-draw comparison between methods, no population confidence interval. "
                           "A single no-noise control has no draw SD/SE (null).",
        "noise_seeds": {"generator": "NumPy PCG64 over SeedSequence", "formal_seed": FORMAL_NOISE_SEED,
                        "formal_coordinates": ["seed", "epsilon index", "draw index"],
                        "formal_draws_per_finite_epsilon": DRAWS, "fixed_seed_experimental_only": True},
    }


def blas_audit():
    pools = [{key: p[key] for key in ("internal_api", "prefix", "version", "num_threads")}
             for p in threadpool_info() if p["user_api"] == "blas"]
    require(pools and all(1 <= p["num_threads"] <= 2 for p in pools), "cannot verify the CPU BLAS thread cap")
    return pools


def real_run(e4, tested, pools):
    data = e4.load_archive(HISTORY.resolve(strict=True))
    x, y, rooms, ids, provenance, _, _ = data
    x, y, norms = e4.validate(x, y, rooms, ids, CLASSES, DIM)
    keep = e4.train_mask(y, rooms, CLASSES)
    require((int(keep.sum()), int((~keep).sum())) == (5678, 1457)
            and slot_hash(np.flatnonzero(~keep)) == e4.SPLIT_SHA, "wrong room holdout")
    source = {**provenance, "support_rows": len(y), "feature_dim": DIM, "local_classes": CLASSES}
    return {"schema": "HCIS_FedFold3D_E4_DP_FedAvg_real_v1", "status": "completed", "input": source,
            "E4": {"script_sha256": E4_SCRIPT_SHA, "result_sha256": E4_RESULT_SHA}, "protocol": protocol(),
            "selftest": tested, "software": {"script_sha256": sha(Path(__file__).read_bytes()),
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": e4.scipy.__version__,
            "isolated": bool(sys.flags.isolated), "no_bytecode": sys.dont_write_bytecode,
            "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"], "blas_pools": pools},
            **formal(e4, source, x, norms, y, rooms, ids, keep)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--verify", action="store_true", help="replay and compare the deterministic payload, no writes")
    args = parser.parse_args()
    if not args.self_test:
        require(OUT.is_file() and not OUT.is_symlink() if args.verify else not (OUT.exists() or OUT.is_symlink()),
                "use --verify for an existing output; refusing overwrite")
    e4 = None if args.self_test else load_e4_loader()
    wall, cpu = perf_counter(), process_time()
    with threadpool_limits(limits=2):
        pools = blas_audit()
        tested = selftest()
        if args.self_test:
            print(json.dumps({"selftest": tested, "blas_pools": pools}, indent=2))
            return
        result = real_run(e4, tested, pools)
    fingerprint = json_hash(result)
    runtime = {"wall_seconds_before_write": perf_counter() - wall, "cpu_seconds_before_write": process_time() - cpu}
    if args.verify:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        require(saved.pop("deterministic_payload_sha256") == fingerprint and saved.pop("timing")
                and saved == result, "deterministic real-evidence replay differed")
        print(f"Real replay matched: {fingerprint}; {runtime['wall_seconds_before_write']:.2f}s", flush=True)
        return
    result.update({"deterministic_payload_sha256": fingerprint, "timing": runtime})
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with OUT.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"Real baseline saved: {OUT.name}; payload SHA-256 {fingerprint}; "
          f"{runtime['wall_seconds_before_write']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
