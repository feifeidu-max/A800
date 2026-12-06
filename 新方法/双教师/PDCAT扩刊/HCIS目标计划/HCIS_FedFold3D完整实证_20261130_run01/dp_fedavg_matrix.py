"""Matched E4 support-only DP-FedAvg matrix. Use python -I -B.

V2 is one full-batch local CE step with the E4 public slot objective,
server L2 and fixed Nesterov acceleration. It is not the original r1 CE run.
Only aggregate JSON evidence is written; no bank, scores, model or query data.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import types

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
USER = Path("/chencen005/users/duqifei")
HOP = USER / "work2_hop3d_readout_20261123_v3"
HOP_PREFIX = "HCIS_fedfold3d_dp_fedavg_matrix_"
DUAL_HISTORY = HERE.parents[2] / "\u5de5\u4f5c\u4e8c_TTA" / "\u5b9e\u9a8c\u8bb0\u5f55"
CORE_SHA = "8b76354124ddf3fb431d7790fdcf9b6507df1740b687607091e73db5d4b1d46a"
LOADER_SHA = "32311d7306c7e979f17eb64b84e397eddbd394f930385c30e9da9809b1fc4dc4"
SPECTRAL_ROOTS = {
    "hop3d": (USER / "HCIS_fedfold3d_e4_spectral_hop3d_20261130_run01",
              "8a2ec5f95c2a8c8beda714a14feb61d4efe5e44fb045e82cecd119dcf386bf44"),
    "dual": (HERE / "e4_spectral_damping_dual_20261130_run01",
             "cc88e1116977610edbeae3456ba6fc9b0810c0b5adb8d8b79d16d7448fc6d0bb"),
}
R1_FROZEN = {"dp_fedavg.py": "f1f0a89d9492620dc66da6d67c1802284e572e9708fb1af5e2f373ba2c503873",
             "dp_fedavg_real.json": "783a8d9221d2e471e603c297cdbc2ae26e7d56e800699a61f20211e7af4b576f"}
HOP_KEYS = tuple(f"{ds}_k5_r{i}" for ds in ("sc200", "scpp") for i in range(1, 6))
DUAL_KEYS = tuple(f"sc200_k5_r{i}" for i in range(2, 6))
EPS, DELTA, REPS = (0.5, 1, 2, 5, 10, "inf"), 1e-5, 16
CLIP = 4.0
RIDGE = 0.05
L = CLIP**2 / 2 + RIDGE
ETA, BETA = 1 / L, (math.sqrt(L) - math.sqrt(RIDGE)) / (math.sqrt(L) + math.sqrt(RIDGE))
UPDATE_CLIP = ETA * CLIP * math.sqrt(2) * (1 + 1e-12)
VERSION = "fedavg_one_local_ce_e4_weights_public_nag_l2_v2"
SENS_VERSION = "fixed_slot_e4_weighted_single_step_gaussian_v2"
ROUND_GRID = (24, 40, 56, 72, 96)
CERT_TOL = 1e-4
DEV_SPLIT_SEED, NOISE_SEED, PACK = 2026113011, 2026113012, 4
E4_METHODS = ("naive", "second_order", "spectral_damping")
METRICS = ("top1", "macro_top1_observed_classes", "nll_nats_per_row", "macro_nll_nats_observed_classes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ints_sha(a):
    return sha(np.asarray(a, dtype="<i8").tobytes())


def binding(path, expected):
    require(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size < 4 * 1024**2,
            f"unexpected bound artifact: {path.name}")
    data = path.read_bytes()
    require(sha(data) == expected, f"SHA-256 mismatch: {path.name}")
    return data


def module(name, expected):
    path = HERE / (name + ".py")
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(binding(path, expected), str(path), "exec"), m.__dict__)
    return m


def json_write(path, row):
    data = (json.dumps(row, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
    with path.open("xb") as out:
        out.write(data)
    require(sha(path.read_bytes()) == sha(data), "summary disk readback failed")
    return sha(data)


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    sd = float(a.std(ddof=1)) if len(a) > 1 else None
    require(np.isfinite(a).all(), "nonfinite metric")
    return {"mean": float(a.mean()), "std": sd, "mc_se": sd / math.sqrt(len(a)) if sd is not None else None,
            "min": float(a.min()), "max": float(a.max())}


def inventory(y, rooms, k):
    _, site = np.unique(rooms, return_inverse=True)
    counts = np.zeros((int(site.max()) + 1, k), dtype=np.int64)
    np.add.at(counts, (site, y), 1)
    return site, counts, np.count_nonzero(counts, axis=0)


def clip_features(x, norms):
    clipped = np.ascontiguousarray(x * (CLIP / np.maximum(CLIP, norms))[:, None])
    require(np.linalg.norm(clipped, axis=1).max() <= CLIP * (1 + 1e-12), "feature clip failed")
    return clipped


class Clients:
    def __init__(self, x, y, rooms, k):
        self.x, self.y, self.d, self.k = x, y, x.shape[1], k
        self.site, counts, site_count = inventory(y, rooms, k)
        require(np.all(site_count >= 1), "a class has no fitting site")
        self.counts = counts.sum(axis=1)
        self.q = 1.0 / (k * site_count[y] * counts[self.site, y])
        self.a = np.bincount(self.site, weights=self.q)
        self.target = np.zeros((k, self.d))
        np.add.at(self.target, y, x * self.q[:, None])
        require(abs(self.a.sum() - 1) < 1e-12 and np.allclose(np.bincount(y, weights=self.q), 1 / k),
                "E4 public slot weight invariants failed")

    def logits(self, w):
        return (self.x @ w.reshape(self.d, -1)).reshape(len(self.y), w.shape[1], self.k)

    def gradient(self, w):
        z = self.logits(w)
        z -= z.max(axis=-1, keepdims=True)
        np.exp(z, out=z)
        z *= self.q[:, None, None] / z.sum(axis=-1, keepdims=True)
        grad = (self.x.T @ z.reshape(len(self.y), -1)).reshape(w.shape)
        return grad - self.target.T[:, None, :] + RIDGE * w

    def certificate(self, w):
        z = self.x @ w
        z -= z.max(axis=1, keepdims=True)
        ce = float(self.q @ (np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(z)), self.y]))
        objective = ce + RIDGE * float(np.sum(w**2)) / 2
        g = float(np.linalg.norm(self.gradient(w[:, None, :])))
        gap = g * g / (2 * RIDGE)
        return {"weighted_train_ce": ce, "regularized_objective": objective, "gradient_frobenius": g,
                "objective_gap_upper_bound": gap, "passes_predeclared_tol": gap <= CERT_TOL}

    def audit_aggregate(self, w):
        # Explicit client means, radial projection and fixed weighted sum, independent of the fused gradient.
        explicit = np.zeros_like(w)
        largest = 0.0
        for j, a in enumerate(self.a):
            ix = self.site == j
            feats, target = self.x[ix], self.y[ix]
            z = feats @ w
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            r = p - np.eye(self.k)[target]
            du = -ETA * (feats.T @ (r * (self.q[ix] / a)[:, None]))
            norm = float(np.linalg.norm(du))
            largest = max(largest, norm / UPDATE_CLIP)
            explicit += a * du * (UPDATE_CLIP / max(norm, UPDATE_CLIP))
        fused = -ETA * (self.gradient(w[:, None, :])[:, 0, :] - RIDGE * w)
        err = float(np.max(np.abs(explicit - fused)))
        require(largest <= 1 + 1e-12 and err < 1e-12, "clipped-client fusion did not match explicit reference")
        return {"max_cap_ratio": largest, "max_abs_update_difference": err, "explicit": explicit}

    def bounds(self):
        coarse = 2 * UPDATE_CLIP * float(self.a.max())
        tight = 2 * ETA * CLIP * math.sqrt(2) * float(self.q.max())
        require(0 < tight <= coarse, "invalid sensitivity bounds")
        return {"version": SENS_VERSION, "fixed_sites": len(self.a), "rows": len(self.y),
                "min_max_room_slots": [int(self.counts.min()), int(self.counts.max())],
                "room_counts_sha256": ints_sha(self.counts), "max_public_site_weight": float(self.a.max()),
                "max_public_slot_weight": float(self.q.max()), "clip_only_l2_bound": coarse, "l2_used": tight}


def accountant(eps, delta2, t):
    if eps == "inf":
        return {"sigma": 0.0, "delta": None, "no_noise_not_DP": True}
    l = math.log(1 / DELTA)
    rho = (eps / (math.sqrt(l + eps) + math.sqrt(l)))**2
    sigma = delta2 * math.sqrt(t / (2 * rho)) * (1 + 1e-12)
    actual_rho = t * (delta2 / sigma)**2 / 2
    realized = actual_rho + 2 * math.sqrt(actual_rho * l)
    require(0 < realized <= eps and math.isclose(realized, eps, rel_tol=1e-10), "accountant inversion failed")
    return {"sigma": sigma, "delta": DELTA, "rho_total": rho, "rho_per_round": rho / t,
            "epsilon_from_sigma_at_delta": realized}


def trajectory(clients, total, draws=None, sigma=0.0):
    batch = len(draws) if draws is not None else 1
    require((draws is not None) == (sigma > 0), "invalid noise plan")
    w = np.zeros((clients.d, batch, clients.k))
    prev = w
    for _ in range(total):
        y = w + BETA * (w - prev)
        nxt = y - ETA * clients.gradient(y)
        if draws is not None:
            for j, rng in enumerate(draws):
                nxt[:, j, :] += sigma * rng.standard_normal((clients.d, clients.k))
        prev, w = w, nxt
        yield w


def score(x, y, w, k):
    z = x @ w
    z -= z.max(axis=1, keepdims=True)
    match = z.argmax(axis=1) == y
    nll = np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]
    class_n = np.bincount(y, minlength=k)
    present = class_n > 0
    by_class = lambda p: np.bincount(y, weights=p, minlength=k)[present] / class_n[present]
    return dict(zip(METRICS, (float(match.mean()), float(by_class(match).mean()),
                              float(nll.mean()), float(by_class(nll).mean()))))


def inner_keep(y, rooms, k):
    site, counts, initial = inventory(y, rooms, k)
    order = np.random.default_rng(DEV_SPLIT_SEED).permutation(len(counts))
    for min_sites in (2, 1):
        rc = initial.copy()
        fit = np.ones(len(counts), dtype=bool)
        removed = 0
        for j in order:
            updated = rc - (counts[j] > 0)
            if updated.min() >= min_sites:
                rc = updated
                fit[j] = False
                removed += int(counts[j].sum())
                if removed >= math.ceil(len(y) / 5):
                    break
        if removed:
            return fit[site], min_sites
    return None, None


def pick_rounds(x, raw, y, r, k, ids):
    fit, min_sites = inner_keep(y, r, k)
    if fit is None:
        return ROUND_GRID[-1], {"used_fixed_public_cap_no_eligible_dev_sites": True, "rounds": ROUND_GRID[-1]}
    clients = Clients(x[fit], y[fit], r[fit], k)
    require(not np.intersect1d(r[fit], r[~fit]).size, "inner room leakage")
    trials = []
    for t, w in enumerate(trajectory(clients, ROUND_GRID[-1]), 1):
        if t not in ROUND_GRID:
            continue
        cert = clients.certificate(w[:, 0, :])
        trials.append({"rounds": t, "fit": cert})
        if cert["objective_gap_upper_bound"] <= CERT_TOL / 4 or t == ROUND_GRID[-1]:
            return t, {"rounds": t, "fit_rows": int(fit.sum()), "development_rows": int((~fit).sum()),
                       "development_rooms": len(np.unique(r[~fit])), "fit_min_rooms_per_class": min_sites,
                       "development_position_sha256": ints_sha(ids[~fit]), "fit_checkpoints": trials,
                       "development_score_at_selection_not_used_by_rule": score(raw[~fit], y[~fit], w[:, 0, :], k)}
    raise AssertionError("empty round grid")


def recheck_sensitivity(clients, w):
    b = clients.bounds()
    chosen = int(clients.q.argmax())
    q = clients.q[chosen]
    v = clients.x[chosen]
    z = np.stack((v, -v)) @ w
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[:, clients.y[chosen]] -= 1
    diff = float(np.linalg.norm(ETA * q * np.outer(v, p[0] + p[1])))
    require(diff <= b["l2_used"] * (1 + 1e-12), "one-slot witness exceeds certified sensitivity")
    return diff / b["l2_used"]


def selftest():
    rng = np.random.default_rng(17311)
    raw = rng.normal(size=(12, 5)) * 4
    x = clip_features(raw, np.linalg.norm(raw, axis=1))
    label = np.array([0, 0, 1, 1, 0, 2, 1, 1, 2, 2, 0, 1])
    rooms = np.repeat([0, 1, 2], [4, 3, 5])
    model = Clients(x, label, rooms, 3)
    w = rng.normal(size=(5, 3)) * .1
    check = model.audit_aggregate(w)
    b = model.bounds()
    changed = x.copy()
    chosen = int(model.q.argmax())
    changed[chosen] = -changed[chosen]
    neighbor = Clients(changed, label, rooms, 3).audit_aggregate(w)["explicit"]
    ratio = float(np.linalg.norm(neighbor - check["explicit"])) / b["l2_used"]
    require(abs(recheck_sensitivity(model, w) - ratio) < 1e-12 and ratio <= 1, "neighbor replay failed")
    g = model.gradient(w[:, None, :])[:, 0, :]
    direction = g / np.linalg.norm(g)
    h = 1e-5
    slope = (model.certificate(w + h * direction)["regularized_objective"]
             - model.certificate(w - h * direction)["regularized_objective"]) / (2 * h)
    fd_err = abs(slope - float(np.linalg.norm(g)))
    require(fd_err < 1e-8, "real-valued objective gradient sign/axis test failed")
    seeds = [31, 32]
    num = accountant(2, b["l2_used"], 5)["sigma"]
    packed = list(trajectory(model, 5, [np.random.default_rng(s) for s in seeds], num))[-1]
    for j, seed in enumerate(seeds):
        single = list(trajectory(model, 5, [np.random.default_rng(seed)], num))[-1]
        require(np.allclose(packed[:, j, :], single[:, 0, :], rtol=0, atol=1e-13), "packed noise crossed draw axis")
    return {"explicit_vs_fused_max_abs": check["max_abs_update_difference"], "neighbor_l2_over_bound": ratio,
            "gradient_finite_difference_abs": fd_err, "packed_vs_serial_noise_check": True}


def import_e4(family, key, report, record, core, x, y, rooms, k, keep, identity):
    require(report["status"] == "complete" and report["family"] == family and report["key"] == key
            and not report["query_accessed"] and not report["gpu_used"] and report["input"] == identity
            and report["original_e4_core_sha256"] == CORE_SHA and report["clip_norm"] == CLIP
            and report["classes"] == k and report["features"] == x.shape[1] and report["support_rows"] == len(y),
            "spectral and whitelist support identities differ")
    split = report["holdout_split"]
    require(split["held_out_position_sha256"] == ints_sha(np.flatnonzero(~keep))
            and split["training_points"] == int(keep.sum()) and split["held_out_points"] == int((~keep).sum())
            and split["held_out_classes"] == len(np.unique(y[~keep]))
            and not np.intersect1d(rooms[keep], rooms[~keep]).size and not split["used_for_selection"],
            "E4 holdout differs")
    e4_rows = {}
    parity = report["legacy_comparator_parity"]
    require(len(parity) == len(report["finite_epsilon"]) == len(core.EPS), "missing E4 budgets")
    for eps, row, check in zip(core.EPS, report["finite_epsilon"], parity):
        require(row["epsilon"] == check["epsilon"] == eps and check["heldout_baseline_metric_matches"] == 4 * REPS
                and row["holdout_training_calibration"]["delta_target"] == DELTA
                and [d["draw_index"] for d in row["draws"]] == list(range(REPS)), "E4 draws or old parity differ")
        e4_rows[eps] = {name: {"draw_count": REPS, "metrics": {
            m: describe([d["heldout"][name][m] for d in row["draws"]]) for m in METRICS}} for name in E4_METHODS}
        for name in E4_METHODS:
            for m in METRICS:
                require(all(math.isclose(v, row["summary"][name][m][field], rel_tol=1e-12, abs_tol=1e-15)
                            for field, v in e4_rows[eps][name]["metrics"][m].items() if field != "mc_se"),
                        "stored E4 aggregate differs from its draws")
    require(report["infinity"]["not_DP"] is True, "missing E4 no-noise control")
    e4_rows["inf"] = {name: {"draw_count": 1, "metrics": {m: describe([v]) for m, v in vals.items()}}
                      for name, vals in report["infinity"]["heldout"].items()}
    return split, e4_rows, {"spectral_summary_sha256": record["summary_sha256"],
                            "earlier_naive_second_order_summary_sha256": report["legacy_support_evidence_sha256"]}


def run_scope(family, key, loader, core, hop_report, root, spec_root, index):
    start = perf_counter()
    registration = int(key.rsplit("_r", 1)[1])
    if family == "hop3d":
        bank, identity, ref = loader.hop3d_snapshot(root, key, hop_report[key])
    else:
        bank, identity, ref = loader.dual_teacher_snapshot(root, registration)
    x, y, rooms, _, k = loader.validate(bank)
    norms = np.linalg.norm(x, axis=1)
    require(ref is None and identity["role"] == "train_support" and identity["row_alignment_and_whitelist_verified"]
            and identity["shot"] == 5 and identity["registration"] == registration and k == (30 if key.startswith("scpp") else 57)
            and x.shape[1] == 256, "not the matched train support scope")
    keep = core.train_mask(y, rooms, k)
    xf = clip_features(x[keep], norms[keep])
    t, dev = pick_rounds(xf, x[keep], y[keep], rooms[keep], k, np.flatnonzero(keep))
    clients = Clients(xf, y[keep], rooms[keep], k)
    b = clients.bounds()
    zero_w = np.zeros((x.shape[1], k))
    begin = clients.certificate(zero_w)
    for w in trajectory(clients, t):
        clean = w[:, 0, :].copy()
    end = clients.certificate(clean)
    require(end["regularized_objective"] <= begin["regularized_objective"], "clean objective failed to descend")
    checks = []
    for w in (zero_w, clean):
        check = clients.audit_aggregate(w)
        del check["explicit"]
        check["replacement_observed_over_bound"] = recheck_sensitivity(clients, w)
        checks.append(check)
    print(f"{family}/{key}: frozen T={t}, clean regularized gap <= {end['objective_gap_upper_bound']:.3g}", flush=True)

    # Old evidence and final held-out features/labels do not participate in choosing the method or T.
    rec = index[key]
    spec = json.loads(binding(spec_root / key / "summary.json", rec["summary_sha256"]))
    split, old, anchors = import_e4(family, key, spec, rec, core, x, y, rooms, k, keep, identity)
    old_wmax = spec["sensitivity"]["holdout_training"]["normalized_joint_L2_exact"] / math.sqrt(4.5)
    require(math.isclose(old_wmax, b["max_public_slot_weight"], rel_tol=1e-12), "public E4 mass differs")
    xt, yt = x[~keep], y[~keep]
    scale = float(np.linalg.norm(clean))
    require(scale > 0, "zero clean readout")
    scope = (100 if family == "dual" else 200) + (10 if key.startswith("scpp") else 0) + registration
    comparisons = []
    for ei, eps in enumerate(EPS):
        noise = accountant(eps, b["l2_used"], t)
        if eps == "inf":
            weights = [clean]
        else:
            weights = []
            for first in range(0, REPS, PACK):
                rng = [np.random.Generator(np.random.PCG64(np.random.SeedSequence((NOISE_SEED, scope, ei, draw))))
                       for draw in range(first, min(REPS, first + PACK))]
                for w in trajectory(clients, t, rng, noise["sigma"]):
                    pass
                weights.extend(w[:, i, :].copy() for i in range(w.shape[1]))
        scores = [score(xt, yt, w, k) for w in weights]
        errors = [float(np.linalg.norm(w - clean)) / scale for w in weights]
        comparisons.append({"epsilon": eps, "accountant": noise, **old[eps], "dp_fedavg_v2": {
            "metrics": {m: describe([s[m] for s in scores]) for m in METRICS}, "draw_count": len(scores),
            "relative_W_error_vs_own_clean": describe(errors), "relative_W_rmse": math.sqrt(float(np.mean(np.square(errors)))),
            "relative_W_error_of_draw_mean": float(np.linalg.norm(np.mean(weights, axis=0) - clean)) / scale,
            "relative_W_MC_SE_of_draw_mean": float(np.linalg.norm(np.std(weights, axis=0, ddof=1))) / (scale * math.sqrt(REPS))
            if eps != "inf" else None}})
    return {"schema": "HCIS_E4_DP_FedAvg_scope_v2", "status": "completed", "version": VERSION,
            "scope": {"family": family, "key": key, "dataset": identity["dataset"], "classes": k, "registration": registration,
                      "support_seal_sha256": identity["seal_sha256"], "encoder_sha256": identity["encoder_sha256"],
                      "native_class_order": identity["class_order"], "noise_scope_id": scope},
            "E4_binding": anchors, "holdout_split": split, "training_positions_sha256": ints_sha(np.flatnonzero(keep)),
            "sensitivity": b, "sensitivity_revalidation_at_zero_and_clean": checks,
            "development": dev, "formal_rounds": t,
            "clean_certificate": {"at_zero": begin, "at_final": end,
                                   "relative_gradient": end["gradient_frobenius"] / max(begin["gradient_frobenius"], 1e-30)},
            "comparison": comparisons, "elapsed_wall_s": perf_counter() - start}


def protocol():
    return {"version": VERSION, "sensitivity_version": SENS_VERSION, "feature_l2_clip": CLIP,
            "client_whole_update_l2_clip": UPDATE_CLIP, "public_ridge": RIDGE, "eta": ETA,
            "server_momentum": BETA, "local_full_batch_steps": 1, "round_grid": ROUND_GRID,
            "development": "Fixed inner room split of outer training only (retain >=2 fit rooms/class if possible, else >=1). "
                           "Choose first grid T whose inner-fit strong-convex objective gap certificate <= formal tol/4, "
                           "else the fixed final grid item. Inner validation scores recorded but not used; final holdout never used.",
            "dev_SPLIT_seed": DEV_SPLIT_SEED, "formal_gap_tolerance": CERT_TOL,
            "clean_certificate": "Regularized CE F(W)=sum_i q_i CE_i(W)+lambda||W||_F^2/2, lambda-strongly convex, "
                                 "with global smoothness <=8+lambda. F(W)-min F <= ||grad F(W)||^2/(2 lambda). "
                                 "A certificate for this objective, not for unregularized/multistep old r1 or E4 ridge.",
            "weights": "E4 public q_i=1/(K R_c n_cr): K classes, R_c training rooms for class c, n_cr slots for c in room r. "
                       "Client total a_r=sum_{i in r} q_i; local mean weight q_i/a_r. Not sample-count-weighted old r1.",
            "mechanism": "Every round uses the same public room roster. One local full-batch step from extrapolated Y, "
                         "clip entire client difference, then mean weighted by a_r. Equivalent to weighted FedSGD in this "
                         "single-step case. Server adds iid isotropic noise before applying public ridge and Nesterov; "
                         "return the last non-extrapolated model. No secure aggregation or participation amplification.",
            "sensitivity_proof": "Given a fixed previous released transcript, Y is fixed. A clip4 slot CE gradient x(p-e_c)^T "
                                 "has norm <=4 sqrt(2). Thus every client step norm is <=eta 4 sqrt(2), below public Cu; "
                                 "clipping is exactly inactive in real arithmetic, so the BLAS-fused mean is exact. "
                                 "Changing one fixed slot changes only one client and by <=2 eta 4 sqrt(2) q_i/a_r, "
                                 "then multiplying by a_r yields Delta2<=2 eta 4 sqrt(2) max_i q_i (upper bound, not exact). "
                                 "Independently, coarse bound 2 Cu max_r a_r follows from projection. Public ridge and "
                                 "momentum depend only on the fixed transcript for the per-round Gaussian argument.",
            "privacy_scope": "E4 fixed-slot feature replacement only. Ordered slots, labels, class/room membership and counts, "
                             "all weights, splits, extractor and roster are public/fixed; not membership, label, room, or user DP. "
                             "Trusted server sees true site updates. Only the outward noised aggregate transcript and post-processing "
                             "of one fixed-config ideal trajectory are covered, not trusted inputs/transport.",
            "accountant": "Equal total zCDP rho=(sqrt(log(1/delta)+eps)-sqrt(log(1/delta)))^2 split over selected T formal "
                          "rounds; sigma=Delta2 sqrt(T/(2 rho)) with 1e-12 upward margin; adaptive composition. "
                          "The nonprivate dev selection is not included; deployment would need independently fixed public T or "
                          "separately accounted selection. Fixed PRNG, FP64, all multiple trajectories/sweeps, and infinity "
                          "are internal experiments, not a combined DP release.",
            "budget_grid": EPS, "delta": DELTA, "finite_draws_per_budget": REPS, "noise_seed": NOISE_SEED,
            "noise_coordinates": ["root_seed", "scope_id", "epsilon_index", "draw_index"],
            "draw_pack": PACK, "evaluation": "Same raw x@W, no intercept/fusion; macro over observed support holdout classes. "
                                            "NLL uses E4 fixed temperature 1; support-only, not query or HM. "
                                            "Draw SD/SE describe Monte Carlo variation, not a population CI or between-method pairing.",
            "no_query": True, "no_gpu": True, "raw_or_model_arrays_written": False}


def cohorts(rows):
    result = {}
    for key in sorted({r["scope"]["dataset"] for r in rows}):
        pack = [r for r in rows if r["scope"]["dataset"] == key]
        result[key] = {"registrations": len(pack), "clean_certified_count": sum(
            r["clean_certificate"]["at_final"]["passes_predeclared_tol"] for r in pack),
            "weighting": "equal weight per registration; std across registration means",
            "comparison": [{"epsilon": eps, **{arm: {m: describe([r["comparison"][i][arm]["metrics"][m]["mean"]
                           for r in pack]) for m in METRICS} for arm in E4_METHODS + ("dp_fedavg_v2",)}}
                           for i, eps in enumerate(EPS)]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("hop3d", "dual"))
    p.add_argument("--out", type=Path, help="fresh evidence directory beside the script")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        require(a.family is None and a.out is None, "self-test is isolated")
        with threadpool_limits(2):
            print(json.dumps(selftest(), indent=2))
        return
    require(a.family and a.out, "choose a family and a fresh output directory")
    out = a.out.resolve()
    require(out.parent == HERE and not (a.out.exists() or a.out.is_symlink()), "refusing existing/out-of-lane output")
    if a.family == "hop3d":
        require(HERE.parent == USER and HERE.name.startswith(HOP_PREFIX) and HERE.stat().st_mode & 0o077 == 0,
                "run HOP3D only from the private new /chencen005 directory")
        root, keys = HOP, HOP_KEYS
    else:
        require(out.name.startswith("dp_fedavg_matrix_dual_"), "use a new dual evidence directory")
        root, keys = DUAL_HISTORY.resolve(strict=True), DUAL_KEYS
        for filename, digest in R1_FROZEN.items():
            binding(HERE / filename, digest)
    spec_root, spec_sha = SPECTRAL_ROOTS[a.family]
    seal = json.loads(binding(spec_root / "batch_seal.json", spec_sha))
    require(seal["status"] == "complete" and seal["family"] == a.family and seal["no_query"] is True
            and seal["core_sha256"] == CORE_SHA and seal["loader_sha256_if_used"] == LOADER_SHA, "wrong E4 batch seal")
    index = {r["key"]: r for r in seal["records"]}
    require(len(index) == len(seal["records"]) and set(keys) <= set(index), "E4 registration coverage missing")
    core = module("dp_readout", CORE_SHA)
    loader = module("fed_baselines", LOADER_SHA)
    require((core.CLIP, core.EPS, core.DELTA, core.REPS) == (CLIP, EPS[:-1], DELTA, REPS), "E4 budget protocol drift")
    os.umask(0o077)
    with threadpool_limits(2):
        pools = [{f: v[f] for f in ("internal_api", "version", "num_threads")} for v in threadpool_info()
                 if v["user_api"] == "blas"]
        require(pools and all(0 < v["num_threads"] <= 2 for v in pools), "CPU BLAS thread audit failed")
        tests = selftest()
        hop = loader.hop3d_report(root) if a.family == "hop3d" else None
        out.mkdir(mode=0o700)
        rows, records = [], []
        for key in keys:
            detail = run_scope(a.family, key, loader, core, hop, root, spec_root, index)
            filename = key + ".json"
            records.append({"key": key, "summary": filename, "sha256": json_write(out / filename, detail),
                            "rounds": detail["formal_rounds"],
                            "certified": detail["clean_certificate"]["at_final"]["passes_predeclared_tol"]})
            rows.append(detail)
            print(f"{a.family}/{key}: sealed 80 finite draws and clean ({detail['elapsed_wall_s']:.1f}s)", flush=True)
        if a.family == "dual":
            for filename, digest in R1_FROZEN.items():
                binding(HERE / filename, digest)
        result = {"schema": "HCIS_E4_DP_FedAvg_batch_v2", "status": "completed", "family": a.family,
                  "records": records, "protocol": protocol(), "selftest": tests,
                  "software": {"python": sys.version.split()[0], "numpy": np.__version__, "blas_pools": pools,
                               "isolated": bool(sys.flags.isolated), "no_bytecode": sys.dont_write_bytecode,
                               "script_sha256": sha(Path(__file__).read_bytes()), "loader_sha256": LOADER_SHA,
                               "core_sha256": CORE_SHA, "E4_batch_seal_sha256": spec_sha},
                  "cohorts": cohorts(rows), "excluded": ["dual sc200 r1: prior v1 frozen", "dual scpp: five banks pending"]}
        digest = json_write(out / "batch_seal.json", result)
        print(f"{a.family}: {len(rows)} scopes; SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
