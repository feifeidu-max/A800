"""E4 transport audit: binary16 vs binary64 encoding of one calibrated central draw."""

import argparse
import hashlib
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
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "2"

import numpy as np

HERE = Path(__file__).resolve().parent
SPECTRAL_SHA = "a3e76e1c05bda4afad5c804b71e3b547b02a55d00fe2ac83b55b36230d506985"
DUAL_REF = (HERE / "e4_spectral_damping_dual_20261130_run01",
            "cc88e1116977610edbeae3456ba6fc9b0810c0b5adb8d8b79d16d7448fc6d0bb")
HOP_PARENT = Path("/chencen005/users/duqifei")
HOP_REF = (HOP_PARENT / "HCIS_fedfold3d_e4_spectral_hop3d_20261130_run01",
           "8a2ec5f95c2a8c8beda714a14feb61d4efe5e44fb045e82cecd119dcf386bf44")
FP16_MAX = float(np.finfo(np.float16).max)
FP16_MIN_NORMAL = float(np.finfo(np.float16).tiny)
FP16_MIN_SUBNORMAL = 2.0**-24


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def spectral_module():
    p = HERE / "dp_spectral_damping.py"
    supplied = globals().get("STREAM_INPUTS")
    source = p.read_bytes() if supplied is None else supplied[p.name]
    require(sha(source) == SPECTRAL_SHA, "spectral implementation drift")
    m = types.ModuleType("bound_spectral_damping")
    m.__file__ = str(p)
    if supplied is not None:
        m.STREAM_INPUTS = supplied
    exec(compile(source, m.__file__, "exec"), m.__dict__)
    return m


def pinned_json(path, expected):
    require(path.is_file() and path.resolve(strict=True) == path, "unexpected reference path")
    data = path.read_bytes()
    require(sha(data) == expected, f"reference digest mismatch: {path.name}")
    return json.loads(data)


def encode(values, dtype):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        packet = values.astype(dtype).tobytes(order="C")
    decoded = np.frombuffer(packet, dtype=dtype).astype(np.float64)
    return packet, decoded


def fp16_range(original, decoded):
    require(np.isfinite(original).all(), "source joint vector must be finite before encoding")
    finite = np.isfinite(decoded)
    orig_abs, back_abs = np.abs(original), np.abs(decoded)
    nonzero = orig_abs > 0
    error = decoded - original if finite.all() else None
    return {"coordinates": len(original), "max_abs_before_cast": float(orig_abs.max()),
            "min_nonzero_abs_before_cast": float(orig_abs[nonzero].min()) if nonzero.any() else None,
            "max_abs_finite_after_cast": float(back_abs[finite].max()) if finite.any() else None,
            "outside_finite_range_before_cast": int((orig_abs > FP16_MAX).sum()),
            "cast_overflows_to_inf": int(np.isinf(decoded).sum()), "nan_after_cast": int(np.isnan(decoded).sum()),
            "nonzero_rounded_to_zero": int((nonzero & (decoded == 0)).sum()),
            "subnormal_after_cast": int(((back_abs > 0) & (back_abs < FP16_MIN_NORMAL)).sum()),
            "max_abs_error": float(np.abs(error).max()) if error is not None else None,
            "relative_l2_error": float(np.linalg.norm(error) / max(np.linalg.norm(original), 1e-300))
            if error is not None else None}


def rounding_selftest():
    x = np.array([1 + 2.0**-11, 1 + 3 * 2.0**-11, 65504, 65505, 65520, -65520,
                  2.0**-25, 2.0**-24, 2.0**-14], dtype=np.float64)
    raw, y = encode(x, "<f2")
    expected = [1., 1 + 2.0**-9, 65504., 65504., np.inf, -np.inf, 0., 2.0**-24, 2.0**-14]
    audit = fp16_range(x, y)
    require(np.array_equal(y, expected) and len(raw) == 18 and audit["cast_overflows_to_inf"] == 2
            and audit["outside_finite_range_before_cast"] == 3 and audit["nonzero_rounded_to_zero"] == 1
            and audit["subnormal_after_cast"] == 1, "binary16 rounding/range behavior check failed")
    return {"checks": ["ties_to_even", "finite_max_and_distinct_overflow", "subnormal", "rounded_to_zero"],
            "status": "passed", "synthetic_range_checks_not_counted_in_real_results": audit}


def joint_decode(q, tri, scale, d, k, clip):
    n = len(tri[0])
    g = np.empty((d, d), dtype=np.float64)
    g[tri] = (q[:n] * clip**2) / scale
    g[(tri[1], tri[0])] = g[tri]
    return g, q[n:].reshape(d, k) * clip


def paired_draw(spectral, dp, g, h, xt, yt, ridge, sg, sh, budget_index, rep, previous, old_condition):
    d, k = h.shape
    if sg:
        rng = np.random.default_rng(np.random.SeedSequence([dp.NOISE_SEED, 1, budget_index, rep]))
        n, _ = dp.noise_draw(rng, d)
        ng, nh = g + sg * n, h + sh * rng.standard_normal(h.shape)
    else:
        ng, nh = g, h
    tri = np.triu_indices(d)
    scale = np.where(tri[0] == tri[1], 1.0, math.sqrt(2))
    n_g = len(tri[0])
    q = np.ascontiguousarray(np.r_[ng[tri] * scale / dp.CLIP**2, nh.ravel() / dp.CLIP], dtype="<f8")
    raw64, q64 = encode(q, "<f8")
    raw16, q16 = encode(q, "<f2")
    require(np.array_equal(q64, q) and len(raw64) == 8 * len(q) and len(raw16) == 2 * len(q), "wire layout mismatch")
    audits = {"G": fp16_range(q[:n_g], q16[:n_g]), "H": fp16_range(q[n_g:], q16[n_g:])}
    rho_eff = ridge + spectral.KAPPA * sg * math.sqrt(d)
    g64, h64 = joint_decode(q64, tri, scale, d, k, dp.CLIP)
    w64, fit64 = dp.psd_ridge(g64, h64, rho_eff)
    m64 = spectral.scores(xt, yt, w64)
    require(all(math.isclose(m64[p], previous[p], rel_tol=5e-10, abs_tol=1e-12) for p in previous)
            and math.isclose(fit64["condition_number_psd_plus_ridge"], old_condition, rel_tol=5e-9),
            "FP64 decoding did not reproduce the archived spectral draw")
    row = {"draw_index": rep, "FP64": m64, "FP64_condition": fit64["condition_number_psd_plus_ridge"],
           "FP64_reference_max_abs_metric_error": max(abs(m64[p] - previous[p]) for p in previous),
           "rho_eff_shared": rho_eff, "wire_bytes": {"FP64": len(raw64), "FP16": len(raw16)}, "fp16_range": audits}
    if not np.isfinite(q16).all():
        return {**row, "FP16_status": "unscored_nonfinite_after_cast_no_retry", "FP16": None,
                "FP16_condition": None, "FP16_minus_FP64": None, "prediction_disagreements": None}
    g16, h16 = joint_decode(q16, tri, scale, d, k, dp.CLIP)
    w16, fit16 = dp.psd_ridge(g16, h16, rho_eff)
    m16 = spectral.scores(xt, yt, w16)
    flips = int(np.count_nonzero((xt @ w16).argmax(axis=1) != (xt @ w64).argmax(axis=1)))
    return {**row, "FP16_status": "scored", "FP16": m16, "FP16_condition": fit16["condition_number_psd_plus_ridge"],
            "FP16_minus_FP64": {p: m16[p] - m64[p] for p in m16}, "prediction_disagreements": flips,
            "relative_W_error": dp.relative_error(w16, w64)}


def summarize(dp, draws, points):
    accepted = [r for r in draws if r["FP16_status"] == "scored"]
    for r in draws:
        require(r["wire_bytes"] == draws[0]["wire_bytes"], "wire sizes differ within one fit scope")
    keys = draws[0]["FP64"]
    agg = {m: {p: dp.describe([r[m][p] for r in accepted]) for p in keys} if accepted else None
           for m in ("FP64", "FP16", "FP16_minus_FP64")}
    field_counts = ("outside_finite_range_before_cast", "cast_overflows_to_inf", "nan_after_cast",
                    "nonzero_rounded_to_zero", "subnormal_after_cast")
    ranges = {m: {**{j: sum(r["fp16_range"][m][j] for r in draws) for j in field_counts},
                  "max_abs_before_cast": max(r["fp16_range"][m]["max_abs_before_cast"] for r in draws),
                  "coordinates_total": sum(r["fp16_range"][m]["coordinates"] for r in draws)} for m in ("G", "H")}
    return {"draws_total": len(draws), "draws_scored_pairwise": len(accepted),
            "summary_for_scored_pairs_only": agg,
            "condition_summary_for_scored_pairs_only": {m: dp.describe([r[m + "_condition"] for r in accepted])
                                                        if accepted else None for m in ("FP64", "FP16")},
            "wire_bytes_each_draw": draws[0]["wire_bytes"], "range_audit": ranges,
            "scored_point_predictions": len(accepted) * points,
            "prediction_disagreements": sum(r["prediction_disagreements"] for r in accepted),
            "draws": draws}


def run_scope(spectral, dp, data, archived):
    x, y, rooms, ids, ident, k = data
    d = x.shape[1]
    x, y, norms = dp.validate(x, y, rooms, ids, k, d)
    train = dp.train_mask(y, rooms, k)
    held = archived["holdout_split"]
    require(sha(np.flatnonzero(~train).astype("<i8").tobytes()) == held["held_out_position_sha256"]
            and int((~train).sum()) == held["held_out_points"] and np.intersect1d(rooms[train], rooms[~train]).size == 0,
            "the support-only holdout differs from prior E4")
    clip = x * (dp.CLIP / np.maximum(norms, dp.CLIP))[:, None]
    rho = dp.RIDGE_REL_TO_PUBLIC_TRACE_CAP * dp.CLIP**2 / d
    g, h, _, slots = dp.statistics(clip[train], y[train], rooms[train], k)
    sens, _ = dp.sensitivity(slots, d, k)
    xt, yt = x[~train], y[~train]
    epsilons = []
    for ei, eps in enumerate(dp.EPS):
        old = archived["finite_epsilon"][ei]
        require(old["epsilon"] == eps and len(old["draws"]) == dp.REPS, "prior draw index differs")
        cal = dp.calibration_for(eps, sens)
        sg, sh = cal["sigma_G_in_orthonormal_basis"], cal["sigma_H_per_entry"]
        require(all(math.isclose(cal[p], old["holdout_training_calibration"][p], rel_tol=1e-12) for p in
                    ("sigma_G_in_orthonormal_basis", "sigma_H_per_entry")), "prior calibration differs")
        draws = []
        for rep, r in enumerate(old["draws"]):
            require(r["draw_index"] == rep, "draw order differs")
            diag = r["condition"]["spectral_damping"]
            draws.append(paired_draw(spectral, dp, g, h, xt, yt, rho, sg, sh, ei, rep,
                                     r["heldout"]["spectral_damping"], diag["condition_number"]))
            require(math.isclose(draws[-1]["rho_eff_shared"], diag["ridge"], rel_tol=1e-12), "ridge changed")
        epsilons.append({"epsilon": eps, "calibration": cal, **summarize(dp, draws, len(yt))})
    old0 = archived["infinity"]
    row = paired_draw(spectral, dp, g, h, xt, yt, rho, 0., 0., -1, 0, old0["heldout"]["spectral_damping"],
                      old0["condition"]["spectral_damping"]["condition_number"])
    epsilons.append({"epsilon": "inf", "no_noise_not_DP": True, **summarize(dp, [row], len(yt))})
    require(all(e["wire_bytes_each_draw"]["FP64"] == archived["bytes"]["joint_FP64_payload_bytes_once"] for e in epsilons),
            "did not encode the same published coordinate layout")
    return {"source": ident, "classes": k, "features": d, "support_rows": len(y), "holdout": held,
            "fixed_ridge": rho, "normalized_joint_sensitivity": sens, "results": epsilons,
            "previous_fp64_draws_verified": sum(len(e["draws"]) for e in epsilons)}


def aggregate(dp, rows):
    all_draws = [e for r in rows for e in r["results"]]
    counts = {}
    for matrix in ("G", "H"):
        stats = [e["range_audit"][matrix] for e in all_draws]
        counts[matrix] = {k: sum(a[k] for a in stats) for k in ("coordinates_total", "outside_finite_range_before_cast",
            "cast_overflows_to_inf", "nan_after_cast", "nonzero_rounded_to_zero", "subnormal_after_cast")}
        counts[matrix]["max_abs_before_cast"] = max(a["max_abs_before_cast"] for a in stats)
    bands = []
    for i, first in enumerate(rows[0]["results"]):
        arms = [r["results"][i] for r in rows]
        comparisons = [a["summary_for_scored_pairs_only"]["FP16_minus_FP64"] for a in arms]
        bands.append({"epsilon": first["epsilon"], "mean_delta_across_scopes": {
            k: dp.describe([c[k]["mean"] for c in comparisons if c is not None])
            if any(c is not None for c in comparisons) else None for k in ("top1", "nll_nats_per_row")},
            "prediction_disagreements": sum(a["prediction_disagreements"] for a in arms),
            "scored_point_predictions": sum(a["scored_point_predictions"] for a in arms)})
    return {"total_draws": sum(e["draws_total"] for e in all_draws),
            "scored_pairs": sum(e["draws_scored_pairwise"] for e in all_draws),
            "fp16_range": counts, "per_budget": bands}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("dual", "hop3d"), required=True)
    p.add_argument("--history", type=Path)
    p.add_argument("--only-r1", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require((a.family == "dual") == bool(a.history) and (not a.only_r1 or a.family == "dual"), "bad family or support root")
    spectral = spectral_module()
    dp = spectral.module("dp_readout", spectral.CORE_HASH)
    e2 = spectral.module("fed_baselines", spectral.LOADER_HASH) if not a.only_r1 else None
    require(spectral.KAPPA == spectral.TEMPERATURE == 1 and dp.CLIP == 4 and dp.REPS == 16
            and dp.EPS == (0.5, 1, 2, 5, 10) and dp.DELTA == 1e-5, "original E4 configuration changed")
    out = a.out.resolve()
    dual = a.family == "dual"
    if dual:
        require(out.parent == HERE and out.name.startswith("dp_fp16_e4_") and out.suffix == ".json", "unexpected local output")
        root = a.history.resolve(strict=True)
        old_root, old_sha = DUAL_REF
        keys = [spectral.R1] if a.only_r1 else [f"sc200_k5_r{i}" for i in range(1, 6)]
    else:
        require(out.parent == HOP_PARENT and out.name.startswith("HCIS_fedfold3d_e4_fp16_") and out.suffix == ".json",
                "unexpected remote output")
        root = spectral.HOP.resolve(strict=True)
        require(root == spectral.HOP, "HOP3D support root changed")
        old_root, old_sha = HOP_REF
        keys = [f"{ds}_k5_r{i}" for ds in ("sc200", "scpp") for i in range(1, 6)]
    require(not (out.exists() or out.is_symlink()), "refusing to overwrite a prior result")
    checked = rounding_selftest()
    old = pinned_json(old_root / "batch_seal.json", old_sha)
    require(old["status"] == "complete" and old["family"] == a.family and old["script_sha256"] == SPECTRAL_SHA
            and old["core_sha256"] == spectral.CORE_HASH and old["no_query"] is True, "old spectrum batch not bound")
    index = {r["key"]: r for r in old["records"]}
    hop_report = e2.hop3d_report(root) if not dual else None
    rows, wall = [], perf_counter()
    for key in keys:
        start = perf_counter()
        expected = index[key]["summary_sha256"]
        ref = pinned_json(old_root / key / "summary.json", expected)
        require(ref["status"] == "complete" and ref["key"] == key and ref["query_accessed"] is False
                and ref["d12_scores_accessed"] is False and ref["clip_norm"] == dp.CLIP
                and ref["kappa"] == spectral.KAPPA and ref["heldout_metrics_contract"]["fixed_softmax_temperature"] == spectral.TEMPERATURE
                and ref["privacy"]["noise_plan"]["seed"] == dp.NOISE_SEED, "prior summary changed protocol")
        pack = spectral.support(dp, e2, root, a.family, key, hop_report)
        require(pack[4] == ref["input"], "support input identity differs from sealed spectrum run")
        result = run_scope(spectral, dp, pack, ref)
        result.update(key=key, prior_spectral_summary_sha256=expected, seconds=perf_counter() - start)
        rows.append(result)
        print(f"{a.family}/{key}: matched {result['previous_fp64_draws_verified']} FP64 draws; "
              f"{result['seconds']:.2f}s", flush=True)
    script_sha = globals().get("SCRIPT_SHA256") or sha(Path(__file__).read_bytes())
    report = {"schema": "hcis_fedfold_e4_center_postprocess_fp16_v1", "status": "complete", "family": a.family,
        "scope_count": len(rows), "rows": rows, "aggregate": aggregate(dp, rows), "codec_selftest": checked,
        "code": {"this_script_sha256": script_sha, "prior_spectral_sha256": SPECTRAL_SHA,
                 "core_sha256": spectral.CORE_HASH, "prior_family_batch_sha256": old_sha},
        "precision_protocol": {"only_difference": "Same central post-noise normalized G/H coordinates encoded as little-endian "
            "IEEE binary64 or binary16, then decoded to FP64 before PSD, ridge, W and scores. No scaling added.",
            "layout": "upper-triangle row order svec(G_noisy)/C^2 (off diagonal sqrt(2)), then row-major H_noisy/C",
            "fp16_finite_max_abs": FP16_MAX, "fp16_min_normal": FP16_MIN_NORMAL, "fp16_min_subnormal": FP16_MIN_SUBNORMAL,
            "rounding": "nearest ties to even; no saturation or retry; nonfinite cast recorded and unscored; subnormals preserved",
            "bytes_scope": "actual serialized payload lengths in memory, no headers, no wire transmission", "INT8": False},
        "privacy": {"adjacency": "one feature replacement in a fixed public class/room slot, fixed counts; trusted center",
            "delta_finite": dp.DELTA, "release_rule": "one ideal freshly calibrated joint Gaussian draw, then deterministic encoding; "
            "same draw encoded twice adds no privacy cost. Does not protect site messages or changes in counts or rosters.",
            "limits": "infinity, fixed experiment seeds and internal held-out metrics are not DP publications. "
            "Distinct real releases compose. No site upload performed."},
        "heldout_scope": "authorized support only, originally frozen split; no query HM or query/D12 data accessed",
        "kappa": spectral.KAPPA, "clip": dp.CLIP, "temperature": spectral.TEMPERATURE,
        "payload_or_weights_saved": False, "gpu_used": False, "python_isolated": bool(sys.flags.isolated),
        "no_bytecode": sys.dont_write_bytecode, "numpy": np.__version__, "seconds": perf_counter() - wall}
    print(f"{out}: evidence SHA-256 {spectral.publish(out, report)}", flush=True)


if __name__ == "__main__":
    main()
