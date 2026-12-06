"""E4 extension: compare blueprint spectral ridge damping on authorized support only."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import types

if __name__ == "__main__" and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use Python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
from scipy.special import logsumexp

KAPPA = 1.0
TEMPERATURE = 1.0
SITE_CONTRAST_EPS = 5
HERE = Path(__file__).resolve().parent
CORE_HASH = "8b76354124ddf3fb431d7790fdcf9b6507df1740b687607091e73db5d4b1d46a"
LOADER_HASH = "32311d7306c7e979f17eb64b84e397eddbd394f930385c30e9da9809b1fc4dc4"
R1_JSON_HASH = "aa11ed9cc29577157f6b1742a7c15bc59e3cd2e77d12d01d7c0ea55599661968"
R1_NPZ_HASH = "e8b9e2721e08de3d374408a167c4bc2a49898b1e78b3f63f125990cfec907a21"
DUAL_INDEX = ("e4_dual_sc200_r2_r5", "8aa40057b84a274deea9f2a806a3ecf9e8c3b4d595c7bb930e7e08f36cce0cab")
HOP_INDEX = ("e4_hop3d_evidence.ciDyyw", "677619836dd7f40857a594bdc7bcd37b00e8dc5322d08f6c9a87c103e36c1378")
HOP = Path("/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3")
METHODS = ("naive", "second_order", "spectral_damping")
R1 = "sc200_k5_r1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bound(name, expected):
    data = globals()["STREAM_INPUTS"][name] if "STREAM_INPUTS" in globals() else (HERE / name).read_bytes()
    require(sha(data) == expected, f"input hash mismatch: {name}")
    return data


def module(name, expected):
    filename = name + ".py"
    obj = types.ModuleType(name)
    obj.__file__ = str(HERE / filename)
    exec(compile(bound(filename, expected), filename, "exec"), obj.__dict__)
    return obj


def legacy(family, key):
    if family == "dual" and key == R1:
        return json.loads(bound("dp_real.json", R1_JSON_HASH)), R1_JSON_HASH, bound("dp_candidates.npz", R1_NPZ_HASH)
    stem, index_hash = DUAL_INDEX if family == "dual" else HOP_INDEX
    index = json.loads(bound(stem + "/batch_seal.json", index_hash))
    require(index["status"] == "complete" and index["mechanism_sha256"] == CORE_HASH, "wrong old scope index")
    rows = {r["key"]: r for r in index["records"]}
    row = rows[key]
    old_hash = row["summary_sha256"] if family == "dual" else row["sha256"]
    name = f"{stem}/{key}/"
    old = json.loads(bound(name + "summary.json", old_hash))
    require(old["status"] == "completed" and old["no_query_data"] is True, "old summary is not support-only")
    pack = bound(name + "readouts.npz", old["readout_npz_sha256"]) if family == "dual" else None
    return old, old_hash, pack


def support(dp, e2, root, family, key, hop_report):
    if family == "dual" and key == R1:
        x, y, rooms, ids, ident, _, _ = dp.load_archive(root)
        return x, y, rooms, ids, ident, 57
    if family == "dual":
        bank, ident, ref = e2.dual_teacher_snapshot(root, int(key.rsplit("_r", 1)[1]))
    else:
        bank, ident, ref = e2.hop3d_snapshot(root, key, hop_report[key])
    x, y, rooms, _, k = e2.validate(bank)
    require(ref is None and k in (30, 57) and ident["role"] == "train_support"
            and ident["row_alignment_and_whitelist_verified"] is True, "input is not sealed train support")
    return x, y, rooms, bank["row_ids"], ident, k


def publish(path, obj):
    payload = json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2).encode("ascii") + bytes([10])
    with path.open("xb") as f:
        f.write(payload)
    return sha(payload)


def fits(dp, g, h, ridge, sigma_g, sigma_h, seed, measure_bytes=False):
    d = g.shape[0]
    if sigma_g:
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        n, _ = dp.noise_draw(rng, d)
        hn = rng.standard_normal(h.shape)
        j, _ = dp.noise_draw(rng, d)
        ng, nh, helper = g + sigma_g * n, h + sigma_h * hn, sigma_g * j
    else:
        ng, nh, helper = g, h, np.zeros_like(g)
    # Both ridge variants share the exact same PSD projection and RHS.
    eig, u = np.linalg.eigh(ng)
    psd, rhs = np.maximum(eig, 0.0), u.T @ nh
    spectral_ridge = ridge + KAPPA * sigma_g * math.sqrt(d)
    w, diag = {}, {}
    for label, rho in (("naive", ridge), ("spectral_damping", spectral_ridge)):
        den = psd + rho
        w[label] = u @ (rhs / den[:, None])
        residual = dp.relative_error(den[:, None] * (u.T @ w[label]), rhs)
        require(residual <= 1e-8 and np.isfinite(w[label]).all(), "PSD-ridge solve failed")
        diag[label] = {"ridge": rho, "condition_number": float(den[-1] / den[0]), "residual": residual}
    require(diag["spectral_damping"]["condition_number"] <= diag["naive"]["condition_number"],
            "a positive scalar ridge shift cannot worsen the PSD system condition number")
    # Preserve the older Gaussian-fission polynomial, including its auxiliary random draw.
    a, v = np.linalg.eigh(ng + helper)
    a = np.maximum(a + ridge, ridge + 2 * math.sqrt(d) * sigma_g)
    w["second_order"], _ = dp.polynomial(ng - helper, nh, ridge, v, a, math.sqrt(2) * sigma_g)
    diag["second_order"] = {"anchor_condition_number_not_ridge_system": float(a[-1] / a[0])}
    wire = None
    if measure_bytes:
        tri = np.triu_indices(d)
        factors = np.where(tri[0] == tri[1], 1.0, math.sqrt(2.0))
        joint = np.ascontiguousarray(np.r_[ng[tri] * factors / dp.CLIP**2, nh.ravel() / dp.CLIP], dtype="<f8")
        wire = {"joint_FP64_payload_bytes_once": len(joint.tobytes()),
                "one_FP64_W_payload_bytes": {m: len(np.ascontiguousarray(w[m], dtype="<f8").tobytes()) for m in METHODS},
                "not_measured_network_traffic": True, "framing_or_fixed_metadata_included": False,
                "per_site_upload_or_quantization_performed": False}
        require(wire["joint_FP64_payload_bytes_once"] == 8 * (d * (d + 1) // 2 + h.size), "wrong joint payload length")
    return w, diag, wire


def scores(x, y, w):
    z = (x @ w) / TEMPERATURE
    z -= z.max(axis=1, keepdims=True)
    correct = z.argmax(axis=1) == y
    nll = logsumexp(z, axis=1) - z[np.arange(len(y)), y]
    require(np.isfinite(nll).all(), "nonfinite fixed-temperature NLL")
    classes = np.unique(y)
    return {"top1": float(correct.mean()), "macro_top1_observed_classes": float(np.mean([correct[y == c].mean() for c in classes])),
            "nll_nats_per_row": float(nll.mean()), "macro_nll_nats_observed_classes": float(np.mean([nll[y == c].mean() for c in classes]))}


def draw(dp, g, h, ridge, cal, scope, ei, rep, wire=False):
    sg, sh = cal["sigma_G_in_orthonormal_basis"], cal["sigma_H_per_entry"]
    return fits(dp, g, h, ridge, sg, sh, (dp.NOISE_SEED, scope, ei, rep), wire)


def site_profile(dp, y, rooms, k):
    _, counts, rc = dp.incidence(y, rooms, k)
    denom = np.where(counts > 0, k * counts * rc[None, :], np.iinfo(np.int64).max).min(axis=1)
    values, frequency = np.unique(denom, return_counts=True)
    s = math.sqrt(4.5) / denom
    inflation = float(np.sum((s / s.max())**2))
    return {"number_of_rooms": len(denom), "global_SD_multiplier": math.sqrt(inflation),
            "global_variance_multiplier": inflation, "site_groups": [
                {"fixed_min_weight_denominator": int(v), "sites": int(n), "delta2": math.sqrt(4.5) / int(v)}
                for v, n in zip(values, frequency)]}


def site_variances(profile, cal):
    r = cal["sigma_over_joint_sensitivity"]
    return [{**g, "site_sigma_normalized_squared": (g["delta2"] * r)**2,
             "site_sigma_G_orthonormal_squared": (g["delta2"] * r * 16)**2}
            for g in profile["site_groups"]]


def site_contrast(dp, profiles, gt, ht, ridge, xt, yt, sweep):
    cases = []
    for result in sweep:
        case = {"epsilon": result["epsilon"]}
        for split, profile in profiles.items():
            cal = result[split + "_calibration"]
            groups = site_variances(profile, cal)
            added = sum(g["sites"] * g["site_sigma_G_orthonormal_squared"] for g in groups)
            central_var = cal["sigma_G_in_orthonormal_basis"]**2
            require(math.isclose(added / central_var, profile["global_variance_multiplier"], rel_tol=1e-12),
                    "site-variance aggregation check failed")
            case[split] = {"grouped_site_variances": groups, "central_sigma_G": math.sqrt(central_var),
                           "aggregate_site_sigma_G": math.sqrt(added)}
        cases.append(case)
    ei = dp.EPS.index(SITE_CONTRAST_EPS)
    result = sweep[ei]
    cal = result["holdout_training_calibration"].copy()
    for key in ("sigma_G_in_orthonormal_basis", "sigma_H_per_entry"):
        cal[key] *= profiles["holdout_training"]["global_SD_multiplier"]
    site_metrics = [{m: scores(xt, yt, w) for m, w in draw(dp, gt, ht, ridge, cal, 1, ei, rep)[0].items()}
                    for rep in range(dp.REPS)]
    return {"status": "internal_r1_slot_replacement_contrast_no_site_upload", "profiles": profiles, "cases": cases,
            "scope": "Fixed class and room counts, one feature replacement changes one room only. Each trusted "
                     "site has sensitivity sqrt(9/2)*max(w_i within site). Independent ideal room messages use "
                     "parallel composition for this slot adjacency. Not whole-room or count/membership privacy.",
            "marginal_simulation": "We simulate only the aggregate, equal in law to the sum of independent site "
                                   "noises. Same aggregate standard directions used for contrast only; the two "
                                   "outputs cannot be jointly released with shared noise. Fixed seeds are not DP.",
            "utility_epsilon": SITE_CONTRAST_EPS, "utility_draws": dp.REPS,
            "central_holdout_means": {m: {k: v["mean"] for k, v in result["summary"][m].items()} for m in METHODS},
            "site_aggregate_holdout": {m: {k: dp.describe([r[m][k] for r in site_metrics])
                                            for k in site_metrics[0][m]} for m in METHODS}}


def run_scope(dp, data, old, pack, is_r1):
    x, y, rooms, ids, identity, k = data
    d = x.shape[1]
    x, y, norms = dp.validate(x, y, rooms, ids, k, d)
    keep = dp.train_mask(y, rooms, k)
    held_sha = sha(np.flatnonzero(~keep).astype("<i8").tobytes())
    split = old["holdout_split"]
    require(held_sha == split["held_out_position_sha256"] and int(keep.sum()) == split["training_points"]
            and int((~keep).sum()) == split["held_out_points"] and np.intersect1d(rooms[keep], rooms[~keep]).size == 0,
            "holdout does not match the previous fixed split")
    clip = x * (dp.CLIP / np.maximum(norms, dp.CLIP))[:, None]
    require(np.linalg.norm(clip, axis=1).max() <= dp.CLIP * (1 + 1e-12), "clip bound failed")
    rho = dp.RIDGE_REL_TO_PUBLIC_TRACE_CAP * dp.CLIP**2 / d
    gf, hf, _, cf = dp.statistics(clip, y, rooms, k)
    gt, ht, _, ct = dp.statistics(clip[keep], y[keep], rooms[keep], k)
    df, check_f = dp.sensitivity(cf, d, k)
    dt, check_t = dp.sensitivity(ct, d, k)
    xt, yt = x[~keep], y[~keep]
    old_weights = None
    if pack is not None:
        with np.load(io.BytesIO(pack), allow_pickle=False, max_header_size=4096) as archived:
            old_weights = {n: archived[n] for n in archived.files}
    parity, sweep, candidates = [], [], {}

    f0, _, _ = fits(dp, gf, hf, rho, 0.0, 0.0, ())
    t0, diag0, _ = fits(dp, gt, ht, rho, 0.0, 0.0, ())
    require(np.array_equal(f0["spectral_damping"], f0["naive"])
            and np.array_equal(t0["spectral_damping"], t0["naive"])
            and dp.relative_error(t0["second_order"], t0["naive"]) < 1e-10, "infinite-epsilon control disagrees")
    if old_weights is not None:
        require(dp.relative_error(f0["naive"], old_weights["W_epsinf_clip_only"]) < 1e-9,
                "noiseless full baseline does not match old W")
    candidates["W_epsinf_spectral_damping"] = f0["spectral_damping"]
    zero = {"epsilon": "inf", "not_DP": True, "rho_eff": rho, "condition": diag0,
            "heldout": {m: scores(xt, yt, t0[m]) for m in METHODS}}
    wire = None
    for ei, eps in enumerate(dp.EPS):
        prior = old["finite_epsilon_sweep"][ei]
        require(eps == prior["epsilon"] and prior["holdout"]["draw_count"] == dp.REPS, "old epsilon/draw plan differs")
        fc, tc = dp.calibration_for(eps, df), dp.calibration_for(eps, dt)
        for now, then in ((fc, prior["full_calibration"]), (tc, prior["holdout_training_calibration"])):
            require(all(math.isclose(now[k], then[k], rel_tol=1e-12) for k in
                        ("sigma_G_in_orthonormal_basis", "sigma_H_per_entry")), "old calibration differs")
        wf, dfull, payload = draw(dp, gf, hf, rho, fc, 0, ei, dp.CANDIDATE_DRAW, wire=(ei == 0))
        if payload is not None:
            wire = payload
        key = f"W_eps{dp.eps_key(eps)}"
        candidates[key + "_spectral_damping"] = wf["spectral_damping"]
        matches = {}
        for m in METHODS[:2]:
            if old_weights is not None:
                matches[m] = dp.relative_error(wf[m], old_weights[key + "_" + m])
                require(matches[m] < 1e-8, "paired full W does not match old archive")
        draws = []
        for rep in range(dp.REPS):
            ws, diag, _ = draw(dp, gt, ht, rho, tc, 1, ei, rep)
            ss = {m: scores(xt, yt, ws[m]) for m in METHODS}
            archived = prior["holdout"]["draws"][rep]
            for m in METHODS[:2]:
                expected = archived[m + "_held_out_support"]
                require(all(abs(ss[m][k] - expected[k]) < 1e-12 for k in expected),
                        f"pairing diverged from old E4: eps={eps}, draw={rep}, {m}")
            draws.append({"draw_index": rep, "heldout": ss, "condition": diag})
        parity.append({"epsilon": eps, "heldout_baseline_metric_matches": 4 * dp.REPS,
                       "full_baseline_relative_W_error": matches or None})
        summary = {m: {k: dp.describe([r["heldout"][m][k] for r in draws]) for k in draws[0]["heldout"][m]}
                   for m in METHODS}
        cond = {m: dp.describe([r["condition"][m]["anchor_condition_number_not_ridge_system"
                                 if m == "second_order" else "condition_number"] for r in draws]) for m in METHODS}
        paired = {base: {k: dp.describe([r["heldout"]["spectral_damping"][k] - r["heldout"][base][k] for r in draws])
                         for k in draws[0]["heldout"][base]} for base in METHODS[:2]}
        sweep.append({"epsilon": eps, "full_calibration": fc, "holdout_training_calibration": tc,
                      "full_candidate_condition": dfull, "heldout_condition_means_and_range": cond,
                      "heldout_rho_eff": draws[0]["condition"]["spectral_damping"]["ridge"], "draws": draws,
                      "summary": summary, "paired_spectral_minus_baseline": paired})
    privacy = dp.scope()
    privacy["methods"]["spectral_damping"] = (
        "PSD projection then ridge plus public kappa * sigma_G * sqrt(d), kappa=1, using the same noisy RHS. "
        "A conditioning regularizer, not an unbiased estimator; same fixed central noisy statistic as both comparators.")
    report = {"schema": "hcis_fedfold_e4_spectral_support_v1", "status": "complete", "input": identity,
              "support_rows": len(y), "features": d, "classes": k, "holdout_split": split,
              "clip_norm": dp.CLIP, "kappa": KAPPA, "fixed_ridge": rho, "rho_formula": "rho+kappa*sigma_G*sqrt(d)",
              "sigma_G_definition": "FP64 std of each orthonormal symmetric-basis coordinate; not off-diagonal std",
              "heldout_metrics_contract": {"scope": "authorized training support rooms held out; not query/HM",
                   "scores": "uncentered raw features times W, no intercept/fusion/fit",
                   "fixed_softmax_temperature": TEMPERATURE, "log_units": "nats", "uniform_nll_ln_k": math.log(k),
                   "nll_includes_score_scale_effect_not_calibrated": True, "lower_NLL_is_better": True},
              "condition_contract": "second_order is SPD expansion anchor only, not inverse-system condition",
              "paired_single_global_statistic_all_three_arms": True,
              "legacy_comparator_parity": parity, "bytes": wire, "privacy": privacy,
              "sensitivity": {"full": check_f, "holdout_training": check_t}, "infinity": zero, "finite_epsilon": sweep,
              "query_accessed": False, "d12_scores_accessed": False, "quantization_performed": False, "gpu_used": False}
    if is_r1:
        profiles = {"full": site_profile(dp, y, rooms, k), "holdout_training": site_profile(dp, y[keep], rooms[keep], k)}
        report["r1_site_outbound_contrast"] = site_contrast(dp, profiles, gt, ht, rho, xt, yt, sweep)
    return candidates, report


def seal_candidates(out, candidates, report):
    payload = io.BytesIO()
    normalized = {n: np.ascontiguousarray(w, dtype="<f8") for n, w in candidates.items()}
    np.savez(payload, **normalized)
    payload.seek(0)
    with np.load(payload, allow_pickle=False, max_header_size=4096) as read:
        require(tuple(read.files) == tuple(normalized)
                and all(read[n].dtype == np.dtype("<f8") and np.array_equal(read[n], w) for n, w in normalized.items()),
                "spectral candidates failed round-trip")
    data = payload.getvalue()
    path = out / "dp_spectral_candidates.npz"
    with path.open("xb") as f:
        f.write(data)
    require(sha(path.read_bytes()) == sha(data), "candidate disk readback mismatch")
    ident = report["input"]
    return {"file": path.name, "sha256": sha(data), "disk_bytes_not_wire": len(data),
            "weights_sha256_le_float64_C_order": {n: sha(w.tobytes()) for n, w in normalized.items()},
            "shape": [report["features"], report["classes"]], "dtype": "<f8", "full_support": True,
            "checkpoint_sha256": ident.get("encoder_sha256", ident.get("checkpoint_sha256_from_seal_not_loaded")),
            "model_state_sha256": ident.get("model_state_sha256", ident.get("model_state_sha256_from_seal")),
            "score_contract": "FP64 raw_feat @ W, checkpoint native local class IDs, no fusion",
            "full_draw_fixed_index": 0, "not_a_DP_release": True, "not_added_to_frozen_query_matrix": True}


def cohort(dp, reports):
    rows = []
    for ei, eps in enumerate(dp.EPS):
        row = {"epsilon": eps, "methods": {}, "spectral_minus_naive_paired": {}}
        for method in METHODS:
            row["methods"][method] = {key: dp.describe([r["finite_epsilon"][ei]["summary"][method][key]["mean"]
                                                        for r in reports]) for key in ("top1", "nll_nats_per_row")}
        for key in ("top1", "nll_nats_per_row"):
            diffs = [r["finite_epsilon"][ei]["paired_spectral_minus_baseline"]["naive"][key]["mean"] for r in reports]
            row["spectral_minus_naive_paired"][key] = {**dp.describe(diffs),
                "improved_registrations": sum(x > 0 if key == "top1" else x < 0 for x in diffs)}
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("dual", "hop3d"), required=True)
    p.add_argument("--history", type=Path, help="sealed dual-teacher support history (dual mode)")
    p.add_argument("--only-r1", action="store_true", help="dual ScanNet200 r1 only")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require((a.family == "dual") == bool(a.history) and (not a.only_r1 or a.family == "dual"), "bad input mode")
    dp = module("dp_readout", CORE_HASH)
    e2 = module("fed_baselines", LOADER_HASH) if not a.only_r1 else None
    require(dp.CLIP == 4 and dp.REPS == 16 and dp.EPS == (0.5, 1, 2, 5, 10) and dp.CANDIDATE_DRAW == 0,
            "the authorized E4 protocol must not change")
    if a.family == "dual":
        root = a.history.resolve(strict=True)
        keys = [R1] if a.only_r1 else [f"sc200_k5_r{i}" for i in range(1, 6)]
        out = a.out.resolve()
        require(out.parent == HERE and out.name.startswith("e4_spectral_damping_"), "use a fresh local E4 output")
    else:
        root = HOP.resolve(strict=True)
        out = a.out.resolve()
        require(root == HOP and out.parent == HOP.parent and out.name.startswith("HCIS_fedfold3d_e4_spectral_"),
                "use the fixed HOP3D support history and a fresh authorized output directory")
        keys = [f"{ds}_k5_r{i}" for ds in ("sc200", "scpp") for i in range(1, 6)]
    hop_report = e2.hop3d_report(root) if a.family == "hop3d" else None
    script_sha = globals().get("SCRIPT_SHA256") or sha(Path(__file__).read_bytes())
    out.mkdir(mode=0o700, exist_ok=False)
    records, reports = [], {}
    for key in keys:
        start = perf_counter()
        old, old_sha, pack = legacy(a.family, key)
        data = support(dp, e2, root, a.family, key, hop_report)
        cand, report = run_scope(dp, data, old, pack, a.family == "dual" and key == R1)
        sub = out / key
        sub.mkdir(mode=0o700)
        report.update(key=key, family=a.family, legacy_support_evidence_sha256=old_sha,
                      old_full_weights_verified=pack is not None, script_sha256=script_sha, original_e4_core_sha256=CORE_HASH,
                      software={"numpy": np.__version__, "python": sys.version.split()[0], "blas_threads": 2},
                      candidate_archive=seal_candidates(sub, cand, report), compute_wall_seconds=perf_counter() - start)
        digest = publish(sub / "summary.json", report)
        records.append({"key": key, "rows": report["support_rows"], "summary_sha256": digest,
                        "candidates_sha256": report["candidate_archive"]["sha256"]})
        reports.setdefault(report["input"]["dataset"], []).append(report)
        print(f"{a.family}/{key}: sealed {len(cand)} FP64 W, {report['compute_wall_seconds']:.2f} s", flush=True)
    seal = {"schema": "hcis_fedfold_e4_spectral_support_batch_v1", "status": "complete", "family": a.family,
            "records": records, "script_sha256": script_sha, "core_sha256": CORE_HASH,
            "loader_sha256_if_used": LOADER_HASH if e2 is not None else None,
            "no_query": True, "quantization": False, "cohorts": {k: {"registrations": len(v),
                "weighting": "equal registration means of within-registration same-noise paired draws",
                "comparison": cohort(dp, v)} for k, v in reports.items()}}
    print(f"{out}: {len(records)} scopes, batch SHA-256 {publish(out / 'batch_seal.json', seal)}", flush=True)


if __name__ == "__main__":
    main()
