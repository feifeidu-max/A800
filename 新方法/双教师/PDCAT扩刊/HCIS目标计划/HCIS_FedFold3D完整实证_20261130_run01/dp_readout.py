"""CPU E4: exact calibration for a fixed-slot model, not a production DP release.

A run uses only a hash-bound support bank. Run with python -I -B. The JSON and
candidate heads are internal experiment artifacts, not outputs of a DP deployment.
"""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter, process_time
import zipfile

if __name__ == "__main__" and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use the trusted interpreter with -I -B")

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import log_ndtr


# Fixed before running any support-feature or accuracy diagnostics.
EPS = (0.5, 1, 2, 5, 10)
DELTA = 1e-5
CLIP = 4.0
RIDGE_REL_TO_PUBLIC_TRACE_CAP = 0.01
HOLDOUT_SEED = 20001130
NOISE_SEED = 43001130
REPS = 16
CANDIDATE_DRAW = 0
MAX_BYTES = 64 * 1024**2
MAX_ROWS = 10000

# These are the support-only artifacts and linear reference used in the previous CPU probe.
SOURCE = "20261107_native_semantics_n7/source_cache_attempt1/"
BANK = "20261106_selective_d1/bank_snapshot/"
SELECT = "20261108_score_calibration/select_attempt1/"
SOURCE_SHA = "3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920"
BANK_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
OOF_SHA = "74e1eb152e5ac821fb1fce42997f133977125b9a4ba7912140c49fc71c737f93"
MODEL_SHA = "8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077"
SOURCE_SEAL_SHA = "b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018"
SELECT_SEAL_SHA = "0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da"
CHECKPOINT_SHA = "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65"
STATE_SHA = "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b"
READOUT_SHA = "66baa475ed1ad7cb6599438306dbb97b0485f4f4b9fac5ab463ca1b37f7c2044"
SPLIT_SHA = "c2f83f2928652e050b04634bfb5569e99114de52082b7568c89a22f9b044d9cd"
ARMS = ("linear", "random_linear", "random_relu")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_w(w):
    return np.ascontiguousarray(w, dtype="<f8")


def artifact(path):
    absolute = Path(os.path.abspath(path))
    require(absolute.resolve(strict=True) == absolute and absolute.is_file()
            and 0 < absolute.stat().st_size <= MAX_BYTES, f"unsafe or oversized artifact: {absolute.name}")
    return absolute


def read_json(path, expected):
    data = artifact(path).read_bytes()
    require(digest(data) == expected, f"invalid seal SHA-256: {path.name}")
    return json.loads(data)


def read_npz(path, expected, keys, selected):
    path = artifact(path)
    require(path.suffix == ".npz" and re.fullmatch(r"[0-9a-f]{64}", expected), "expected a hash-bound NPZ")
    with path.open("rb") as stream:
        with zipfile.ZipFile(stream) as z:
            require(len(z.infolist()) == len(keys) and set(z.namelist()) == {k + ".npy" for k in keys}
                    and sum(m.file_size for m in z.infolist()) <= MAX_BYTES, "unexpected or oversized NPZ members")
            for key in selected:
                info = z.getinfo(key + ".npy")
                with z.open(info) as member:
                    version = np.lib.format.read_magic(member)
                    read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                                   (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                    require(read_header is not None, "unsupported NPY version")
                    shape, _, dtype = read_header(member, max_header_size=4096)
                    require(not dtype.hasobject and dtype.kind in "fiuUS" and dtype.itemsize > 0
                            and member.tell() + math.prod(shape) * dtype.itemsize == info.file_size,
                            f"unsafe NPY header: {key}")
        stream.seek(0)
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"NPZ hash mismatch: {path.name}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=4096) as loaded:
            result = {k: loaded[k] for k in selected}
        stream.seek(0)
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"NPZ changed in read: {path.name}")
    return result, {"path": str(path), "sha256": expected, "arrays_read": list(selected)}


def load_archive(root):
    seal = read_json(root / SELECT / "selection_seal.json", SELECT_SEAL_SHA)
    cache = read_json(root / SOURCE / "cache_seal.json", SOURCE_SEAL_SHA)
    require(seal["status"] == "sealed" and seal["stage"] == "select" and seal["query_labels_read"] is False
            and tuple(seal["inputs"][k] for k in ("source_support", "bank", "bank_manifest")) ==
            (SOURCE_SHA, BANK_SHA, MANIFEST_SHA)
            and (seal["files"]["support_oof.npz"], seal["files"]["models.npz"]) == (OOF_SHA, MODEL_SHA)
            and cache["status"] == "sealed" and cache["complete_source_support"] is True
            and cache["files"]["source_support.npz"] == SOURCE_SHA, "support seals do not bind the snapshot")
    state = read_json(root / SOURCE / "model_state.json", cache["files"]["model_state.json"])
    identity = read_json(root / SOURCE / "input_identity.json", cache["files"]["input_identity.json"])
    require(state["parameters_and_buffers_unchanged"] is True and state["before"] == state["after"] == STATE_SHA
            and [v for k, v in identity["input_sha256"].items()
                 if k.endswith("/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth")]
            == [CHECKPOINT_SHA], "frozen student does not match the sealed reference")
    rows = ("row_index", "scene", "point_id")
    oof_keys = rows + ("room", "label", "weight", "source_prob")
    source, src_rec = read_npz(root / SOURCE / "source_support.npz", SOURCE_SHA,
                               rows + ("coord", "prob", "feat"), rows + ("feat",))
    bank, bank_rec = read_npz(root / BANK / "control_memory.npz", BANK_SHA,
                              ("feat", "coord", "label", "patch", "scene", "point_id"),
                              ("feat", "label", "scene", "point_id"))
    oof, oof_rec = read_npz(root / SELECT / "support_oof.npz", OOF_SHA, oof_keys + tuple(
        f"{arm}_{key}" for arm in ARMS for key in ("score_l0p01", "score_l0p1", "score_l1", "prob")), oof_keys[:-1])
    model, model_rec = read_npz(root / SELECT / "models.npz", MODEL_SHA,
                                ("W", "zero_B", "zero_lambda_abs", "zero_residual") + tuple(
        f"{arm}_{key}" for arm in ARMS for key in ("B", "fitted", "lambda_abs", "residual")), ("linear_B",))
    manifest = read_json(root / BANK / "manifest.json", MANIFEST_SHA)
    scenes, ids = source["scene"].tolist(), source["point_id"].tolist()
    n = 7135
    require(np.array_equal(source["row_index"], np.arange(n)) and len(set(zip(scenes, ids))) == n
            and np.all(source["point_id"] >= 0) and len(set(scenes)) == 237
            and len(np.unique(oof["room"])) == 191 and np.array_equal(oof["room"], [s[:9] for s in scenes])
            and all(np.array_equal(source[k], bank[k]) for k in ("scene", "point_id", "feat"))
            and all(np.array_equal(source[k], oof[k]) for k in rows)
            and np.array_equal(bank["label"], oof["label"])
            and all(int(c) in manifest["allowed_labels_by_scene"][s] for c, s in zip(bank["label"], scenes)),
            "support row alignment or class whitelist does not match")
    ref = model["linear_B"]
    require(ref.shape == (256, 57) and ref.dtype == np.float64 and digest(canonical_w(ref)) == READOUT_SHA,
            "sealed readout does not match")
    provenance = {"binding": "sealed_previous_probe", "dataset": "ScanNet200", "shot": 5, "registration": 1,
                  "scans": 237, "room_groups": 191, "source_cache_seal_sha256": SOURCE_SEAL_SHA,
                  "selection_seal_sha256": SELECT_SEAL_SHA, "whitelist_manifest_sha256": MANIFEST_SHA,
                  "checkpoint_sha256_from_seal_not_loaded": CHECKPOINT_SHA, "model_state_sha256_from_seal": STATE_SHA,
                  "row_alignment_and_label_whitelist_verified": True,
                  "input_files": {"source": src_rec, "bank": bank_rec, "metadata": oof_rec, "reference": model_rec}}
    return source["feat"], bank["label"], oof["room"], source["row_index"], provenance, ref, oof["weight"]


def validate(x, y, rooms, ids, k, d):
    n = len(x)
    require(x.shape == (n, d) and 0 < n <= MAX_ROWS and x.dtype.kind == "f", "invalid feature shape/dtype")
    require(y.shape == (n,) and y.dtype.kind in "iu" and np.all((y >= 0) & (y < k)), "invalid local support labels")
    for arr in (rooms, ids):
        require(arr.shape == (n,) and arr.dtype.kind in "iuUS", "invalid room or row slot IDs")
        require(np.all(np.char.str_len(np.char.strip(arr)) > 0) if arr.dtype.kind in "US" else np.all(arr >= 0),
                "empty or negative room/slot IDs")
    require(len(np.unique(ids)) == n, "slot IDs must be unique")
    x = np.asarray(x, dtype=np.float64, order="C")
    norms = np.linalg.norm(x, axis=1)
    require(np.isfinite(x).all() and np.isfinite(norms).all(), "nonfinite feature or row norm")
    return x, y.astype(np.int64), norms


def incidence(y, rooms, k):
    _, sites = np.unique(rooms, return_inverse=True)
    counts = np.zeros((int(sites.max()) + 1, k), dtype=np.int64)
    np.add.at(counts, (sites, y), 1)
    room_counts = np.count_nonzero(counts, axis=0)
    require(np.all(room_counts >= 2), "all classes require at least two training rooms")
    return sites, counts, room_counts


def train_mask(y, rooms, k):
    sites, counts, room_counts = incidence(y, rooms, k)
    keep = np.ones(len(y), dtype=bool)
    for site in np.random.default_rng(HOLDOUT_SEED).permutation(len(counts)):
        updated = room_counts - (counts[site] > 0)
        if np.min(updated) >= 2:
            room_counts = updated
            keep[sites == site] = False
            if int((~keep).sum()) >= math.ceil(0.2 * len(y)):
                break
    require(not keep.all(), "no eligible room-disjoint holdout; no point-level fallback")
    return keep


def sym(a):
    return (a + a.T) * 0.5


def statistics(x, y, rooms, k):
    sites, counts, room_counts = incidence(y, rooms, k)
    denominator = k * room_counts[y] * counts[sites, y]
    w = 1.0 / denominator
    require(abs(w.sum() - 1.0) < 1e-12, "SGCA mass is not one")
    g = sym(x.T @ (x * w[:, None]))
    h = x.T @ (np.eye(k)[y] * w[:, None])
    min_denom = int(denominator.min())
    public = {"slots": len(y), "rooms": len(counts), "class_room_pairs": int(np.count_nonzero(counts)),
              "classes": k, "min_max_rooms_per_class": [int(room_counts.min()), int(room_counts.max())],
              "min_max_slots_per_present_class_room": [int(counts[counts > 0].min()), int(counts.max())],
              "min_public_weight_denominator": min_denom, "max_public_slot_weight": 1.0 / min_denom,
              "universal_weight_cap_if_at_least_two_rooms_per_class": 1.0 / (2 * k)}
    return g, h, w, public


def analytic_delta(eps, ratio):
    # ratio = sigma / Delta_2; use log-CDF differences for stable tail cancellation.
    mu = 1.0 / ratio
    a = float(log_ndtr(mu / 2 - eps / mu))
    b = float(eps + log_ndtr(-mu / 2 - eps / mu))
    return math.exp(a) * (-math.expm1(b - a))


def calibrate(eps):
    high = 1.0
    while analytic_delta(eps, high) > DELTA:
        high *= 2
    ratio_zero = brentq(lambda ratio: analytic_delta(eps, ratio) - DELTA, 2**-20, high,
                        xtol=1e-14, rtol=1e-14)
    return ratio_zero * (1.0 + 1e-7)


def sensitivity(public, d, k):
    w_max = public["max_public_slot_weight"]
    # a=||u||^2, b=||v||^2, t=u^T v. Joint squared difference / w^2 =
    # a^2+a+b^2+b+1/2-2(t+1/2)^2 <= 9/2, attained with a=b=1, t=-1/2.
    joint = math.sqrt(4.5) * w_max
    u, v = np.zeros(d), np.zeros(d)
    u[0], v[0], v[1] = 1.0, -0.5, math.sqrt(3.0) / 2
    tri = np.triu_indices(d)
    scaling = np.where(tri[0] == tri[1], 1.0, math.sqrt(2.0))
    gram_delta = w_max * (np.outer(u, u) - np.outer(v, v))
    rhs_delta = np.zeros((d, k))
    rhs_delta[:, 0] = w_max * (u - v)
    checked = float(np.linalg.norm(np.concatenate((gram_delta[tri] * scaling, rhs_delta.ravel()))))
    require(math.isclose(checked, joint, rel_tol=1e-14), "joint sensitivity witness failed")
    return joint, {"normalized_joint_L2_exact": joint, "normalized_witness_L2": checked,
                   "normalized_witness_exercise": "unit vectors at 120 degrees in one max-weight slot",
                   "raw_component_G_frobenius_cap": math.sqrt(2) * CLIP**2 * w_max,
                   "raw_component_H_frobenius_cap": 2 * CLIP * w_max,
                   "joint_coordinate_count": len(tri[0]) + d * k}


def calibration_for(eps, joint):
    ratio = calibrate(eps)
    sigma = joint * ratio
    actual_ratio = sigma / joint
    realized_delta = analytic_delta(eps, actual_ratio)
    mu = 1.0 / actual_ratio
    direct = 0.5 * (math.erfc(-(mu / 2 - eps / mu) / math.sqrt(2))
                    - math.exp(eps) * math.erfc(-(-mu / 2 - eps / mu) / math.sqrt(2)))
    below = analytic_delta(eps, actual_ratio * 0.999)
    sigma_g = sigma * CLIP**2
    sigma_h = sigma * CLIP
    require(0 < realized_delta <= DELTA and abs(direct - realized_delta) < 1e-12 and below > DELTA,
            "analytic Gaussian calibration check failed")
    return {"epsilon": eps, "delta_target": DELTA, "delta_logcdf": realized_delta, "delta_erfc_crosscheck": direct,
            "delta_if_sigma_times_0p999": below, "sigma_normalized": sigma,
            "sigma_over_joint_sensitivity": actual_ratio, "sigma_G_in_orthonormal_basis": sigma_g,
            "sigma_G_off_diagonal": sigma_g / math.sqrt(2), "sigma_H_per_entry": sigma_h}


def fro(a):
    return float(np.linalg.norm(a))


def relative_error(a, b):
    return fro(a - b) / max(fro(b), 1e-300)


def psd_ridge(a, h, ridge):
    eig, u = np.linalg.eigh(a)
    d = np.maximum(eig, 0.0) + ridge
    rhs = u.T @ h
    w = u @ (rhs / d[:, None])
    residual = relative_error(d[:, None] * (u.T @ w), rhs)
    require(np.isfinite(w).all() and residual <= 1e-8, "ridge solve failed")
    return w, {"raw_Gram_min_eigenvalue": float(eig[0]), "raw_Gram_negative_eigenvalues": int((eig < 0).sum()),
               "condition_number_psd_plus_ridge": float(d[-1] / d[0]), "system_min_eigenvalue": float(d[0]),
               "system_max_eigenvalue": float(d[-1]), "relative_residual": residual}


def polynomial(g, h, ridge, u, a, sigma_eval):
    # Work in the fixed anchor's eigenbasis. A=G+ridge I, B=A0^-1.
    # E[N B N] = sigma_eval^2/2 * (B+tr(B) I) in the symmetric Frobenius basis.
    inv_a = 1.0 / a
    roots = np.sqrt(inv_a)
    e = sym(u.T @ g @ u)
    e.flat[::len(a) + 1] += ridge - a
    r = roots[:, None] * e * roots[None, :]
    rhs = roots[:, None] * (u.T @ h)
    q = r @ rhs
    m = (sigma_eval**2 / 2) * inv_a * (inv_a + inv_a.sum())
    w = u @ (roots[:, None] * (rhs - q + r @ q - m[:, None] * rhs))
    require(np.isfinite(w).all(), "nonfinite quadratic solution")
    return w, sym(r)


def quadratic_selftest():
    # Exact symmetric sigma points test the implemented conditional mean, not the inverse.
    anchor = np.array([[0.8, 0.12, 0.1], [0.12, 1.4, 0.08], [0.1, 0.08, 0.6]])
    g = np.array([[0.7, 0.11, -0.03], [0.11, 0.65, 0.02], [-0.03, 0.02, 0.36]])
    h, ridge, sigma = np.array([[1., 0.], [-0.5, 0.2], [0.3, 1.2]]), 0.05, 0.09
    a, u = np.linalg.eigh(anchor)
    expected, _ = polynomial(g, h, ridge, u, a, 0.0)
    draws, uncorrected = [], []
    for i, j in zip(*np.triu_indices(3)):
        e = np.zeros_like(g)
        e[i, j] = e[j, i] = math.sqrt(6) * sigma / (1 if i == j else math.sqrt(2))
        for sign in (-1, 1):
            draws.append(polynomial(g + sign * e, h, ridge, u, a, sigma)[0])
            uncorrected.append(polynomial(g + sign * e, h, ridge, u, a, 0.0)[0])
    error = relative_error(np.mean(draws, axis=0), expected)
    shift = relative_error(np.mean(uncorrected, axis=0), expected)
    require(error < 1e-12 and shift > 1e-3, "fixed-anchor quadratic moment check failed")
    return {"conditional_quadratic_moment_relative_error": error, "uncorrected_quadratic_mean_relative_shift": shift,
            "test": "12 exact symmetric sigma points at a non-diagonal fixed SPD anchor"}


def noise_draw(rng, d):
    tri = np.triu_indices(d)
    coords = rng.standard_normal(len(tri[0]))
    g = np.zeros((d, d))
    g[tri] = coords / np.where(tri[0] == tri[1], 1.0, math.sqrt(2))
    g[(tri[1], tri[0])] = g[tri]
    return g, coords


def fit_pair(g, h, ridge, sigma_g, sigma_h, seed, clean):
    d = len(g)
    if sigma_g:
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        n, n_coords = noise_draw(rng, d)
        rhs_noise = rng.standard_normal(h.shape)
        j, _ = noise_draw(rng, d)
        noisy_g, noisy_h, auxiliary = g + sigma_g * n, h + sigma_h * rhs_noise, sigma_g * j
        draw_check = {"unit_G_coordinate_sd": float(n_coords.std(ddof=1)),
                      "unit_H_coordinate_sd": float(rhs_noise.std(ddof=1))}
    else:
        noisy_g, noisy_h, auxiliary = g, h, np.zeros_like(g)
        draw_check = None
    naive, naive_info = psd_ridge(noisy_g, noisy_h, ridge)
    # Gaussian fission of ONE observation: raw G+N+J and G+N-J are independent
    # conditional on the dataset (jointly Gaussian, equal variances, zero cross-covariance).
    a, u = np.linalg.eigh(noisy_g + auxiliary)
    floor = ridge + 2 * math.sqrt(d) * sigma_g
    a = np.maximum(a + ridge, floor)
    corrected, _ = polynomial(noisy_g - auxiliary, noisy_h, ridge, u, a, math.sqrt(2) * sigma_g)
    target, r_true = polynomial(g, h, ridge, u, a, 0.0)
    r_eig = np.linalg.eigvalsh(r_true)
    radius = max(abs(float(r_eig[0])), abs(float(r_eig[-1])))
    return naive, corrected, {"naive": naive_info, "second_order": {
        "anchor_condition_number": float(a[-1] / a[0]), "anchor_min_eigenvalue": float(a[0]),
        "public_anchor_spectral_floor": floor, "conditional_true_neumann_radius": radius,
        "neumann_convergence_condition_holds": radius < 1.0,
        "conditional_quadratic_target_relative_error_from_clean_W": relative_error(target, clean)},
        "realized_noise_coordinate_sanity": draw_check}


def accuracy(x, y, w):
    correct = (x @ w).argmax(axis=1) == y
    classes = np.unique(y)
    return {"top1": float(correct.mean()),
            "macro_top1_observed_classes": float(np.mean([correct[y == c].mean() for c in classes]))}


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), "max": float(x.max())}


def summarize(draws, scores, clean):
    stack = np.stack(draws)
    mean = np.mean(stack, axis=0)
    scale = max(fro(clean), 1e-300)
    err = [relative_error(w, clean) for w in draws]
    result = {"relative_W_error_by_draw": describe(err),
              "relative_W_rmse": float(np.sqrt(np.mean(np.square(err)))),
              "relative_error_of_finite_draw_mean_W_vs_clean": relative_error(mean, clean),
              "relative_rms_MC_SE_of_mean_W": fro(np.std(stack, axis=0, ddof=1)) / (scale * math.sqrt(len(draws)))}
    result["held_out_support"] = {metric: describe([s[metric] for s in scores]) for metric in scores[0]}
    return result


def eps_key(eps):
    return str(eps).replace(".", "p")


def evaluate(x, y, rooms, ids, provenance, archive_ref, archive_weights, k, d):
    x, y, norms = validate(x, y, rooms, ids, k, d)
    keep = train_mask(y, rooms, k)
    test_hash = digest(np.flatnonzero(~keep).astype("<i8").tobytes())
    if archive_ref is not None:
        require((int(keep.sum()), int((~keep).sum())) == (5678, 1457) and test_hash == SPLIT_SHA,
                "holdout does not match previous probe")
    clip = x * (CLIP / np.maximum(norms, CLIP))[:, None]
    max_clipped = float(np.linalg.norm(clip, axis=1).max())
    require(max_clipped <= CLIP * (1 + 1e-12), "norm clipping failed")
    ridge = RIDGE_REL_TO_PUBLIC_TRACE_CAP * CLIP**2 / d
    xt, yt = x[~keep], y[~keep]
    split = {"training_points": int(keep.sum()), "held_out_points": len(yt),
             "held_out_classes": len(np.unique(yt)), "held_out_rooms": len(np.unique(rooms[~keep])),
             "train_test_room_overlap": len(np.intersect1d(rooms[keep], rooms[~keep])),
             "held_out_position_sha256": test_hash, "seed": HOLDOUT_SEED,
             "rule": "target ceil(20% rows), remove seeded whole rooms while keeping >=2 training rooms per class",
             "used_for_selection": False, "query_labels_used": False}
    require(split["train_test_room_overlap"] == 0, "room split is not disjoint")
    bounds = {}
    references = {}
    for name, use in (("full", np.ones(len(x), dtype=bool)), ("holdout_training", keep)):
        g, h, w, slots = statistics(clip[use], y[use], rooms[use], k)
        clean, clean_info = psd_ridge(g, h, ridge)
        _, same, same_info = fit_pair(g, h, ridge, 0.0, 0.0, (), clean)
        no_noise_agreement = relative_error(same, clean)
        require(no_noise_agreement < 1e-10, "infinite-epsilon methods do not agree")
        raw_g, raw_h, _, _ = statistics(x[use], y[use], rooms[use], k)
        original_ridge = float(np.trace(raw_g)) * RIDGE_REL_TO_PUBLIC_TRACE_CAP / d
        raw_w, raw_info = psd_ridge(raw_g, raw_h, original_ridge)
        raw_fixed_w, raw_fixed_info = psd_ridge(raw_g, raw_h, ridge)
        raw = {"original_trace_scaled_ridge": original_ridge, **raw_info,
               "reference_clipped_W_relative_shift": relative_error(clean, raw_w),
               "no_clip_fixed_ridge_condition_number": raw_fixed_info["condition_number_psd_plus_ridge"]}
        if name == "full" and archive_ref is not None:
            gap = relative_error(raw_w, archive_ref)
            require(gap < 1e-10 and math.isclose(original_ridge, 0.04595928281573329, rel_tol=1e-12)
                    and np.allclose(w, archive_weights, rtol=1e-12, atol=0), "does not reproduce prior sealed SGCA")
            raw["archived_W_relative_error"] = gap
            raw["archived_W_sha256"] = READOUT_SHA
            raw_w = archive_ref
        if name == "holdout_training":
            raw["held_out_support"] = accuracy(xt, yt, raw_w)
            raw["no_clip_fixed_ridge_held_out_support"] = accuracy(xt, yt, raw_fixed_w)
            raw["held_out_clipped_support"] = accuracy(xt, yt, clean)
            raw["held_out_test_inference_clip_argmax_agrees"] = bool(np.array_equal(
                (xt @ clean).argmax(axis=1), (clip[~keep] @ clean).argmax(axis=1)))
        joint, witness = sensitivity(slots, d, k)
        bounds[name] = {"fixed_public_slot_summary": slots, "sensitivity": witness}
        references[name] = (g, h, clean, raw_w, joint, {"epsilon": "inf", "no_noise_not_DP": True,
            "sigma_G": 0.0, "sigma_H": 0.0, "clipped_ridge_system": clean_info, "second_order": same_info["second_order"],
            "both_methods_W_relative_difference": no_noise_agreement, "unclipped_controls": raw})

    full_g, full_h, full_clean, full_raw, full_delta, full_control = references["full"]
    tg, th, tclean, _, test_delta, test_control = references["holdout_training"]
    export = {"W_epsinf_clip_only": full_clean, "W_unclipped_probe_reference": full_raw}
    sweep = []
    for ei, eps in enumerate(EPS):
        full_cal = calibration_for(eps, full_delta)
        held_cal = calibration_for(eps, test_delta)
        fg, fh = full_cal["sigma_G_in_orthonormal_basis"], full_cal["sigma_H_per_entry"]
        sg, sh = held_cal["sigma_G_in_orthonormal_basis"], held_cal["sigma_H_per_entry"]
        wn, wc, full_info = fit_pair(full_g, full_h, ridge, fg, fh, (NOISE_SEED, 0, ei, CANDIDATE_DRAW), full_clean)
        export[f"W_eps{eps_key(eps)}_naive"] = wn
        export[f"W_eps{eps_key(eps)}_second_order"] = wc
        full_info["naive"]["relative_W_error_from_clip_only"] = relative_error(wn, full_clean)
        full_info["second_order"]["relative_W_error_from_clip_only"] = relative_error(wc, full_clean)
        ns, cs, na, ca, details = [], [], [], [], []
        for rep in range(REPS):
            n, c, info = fit_pair(tg, th, ridge, sg, sh, (NOISE_SEED, 1, ei, rep), tclean)
            ns.append(n)
            cs.append(c)
            na.append(accuracy(xt, yt, n))
            ca.append(accuracy(xt, yt, c))
            details.append({"draw_index": rep, **info, "naive_held_out_support": na[-1],
                            "second_order_held_out_support": ca[-1]})
        paired = {metric: describe([c[metric] - n[metric] for n, c in zip(na, ca)]) for metric in na[0]}
        summary = {"naive": summarize(ns, na, tclean), "second_order": summarize(cs, ca, tclean),
                   "paired_second_order_minus_naive": paired,
                   "naive_system_condition_number": describe([
                       a["naive"]["condition_number_psd_plus_ridge"] for a in details]),
                   "second_order_anchor_condition_number": describe([
                       a["second_order"]["anchor_condition_number"] for a in details]),
                   "conditional_true_neumann_radius": describe([
                       a["second_order"]["conditional_true_neumann_radius"] for a in details]),
                   "conditional_neumann_radius_lt_one_draws": sum(
                       a["second_order"]["neumann_convergence_condition_holds"] for a in details),
                   "conditional_quadratic_target_relative_error_from_clean_W": describe([
                       a["second_order"]["conditional_quadratic_target_relative_error_from_clean_W"] for a in details]),
                   "draw_count": REPS, "draws": details}
        sweep.append({"epsilon": eps, "full_calibration": full_cal, "holdout_training_calibration": held_cal,
                      "full_candidate_draw": full_info, "holdout": summary})
    return export, {"input": {**provenance, "support_rows": len(y), "feature_dim": d, "local_classes": k},
                    "holdout_split": split, "clip_internal_diagnostics": {"norm_limit": CLIP,
                        "num_rows_clipped": int((norms > CLIP).sum()), "raw_max_norm": float(norms.max()),
                        "clipped_max_norm": max_clipped, "ridge_fixed_public": ridge},
                    "slot_bounds": bounds, "infinity_controls": {"full": full_control, "holdout_training": test_control},
                    "finite_epsilon_sweep": sweep}


def scope():
    return {
        "privacy_model": "Conditional central feature DP for one replacement in one public fixed slot only. "
                         "Keep slot order, local label, room, class, counts, extractor and split fixed. Raw features "
                         "are clipped to radius C=4; arbitrary add/remove, label or room changes, replacing a room "
                         "or a whole person, and upstream changes affecting multiple features are not covered.",
        "counts": "n_cr and R_c are treated as fixed public conditioning information (not inferred release safety). "
                  "w_i=1/(K * R_c * n_cr). At least two rooms per training class and nonempty cells; use max fixed "
                  "slot weight for each fit. The held-out split uses only fixed room-and-class metadata.",
        "trust_and_outbound": "The trusted aggregator can see exact inputs and statistics. Only one globally noised "
                              "joint aggregate and its post-processing are in the ideal guarantee. Exact upstream "
                              "or per-room statistics and class/room counts, presence, metadata and transport are "
                              "not protected. Not local/room-level DP or secure aggregation; room sites are simulated.",
        "release": "Once per epsilon, publish only svec(G)/C^2, vec(H)/C plus joint iid Gaussian noise in theory. "
                   "svec uses sqrt(2) times the off-diagonals in the upper triangle. G=sum(w x x^T); H=sum(w x e_c^T). "
                   "G/H noises are independent in whitened coordinates. Joint sensitivity is sqrt(9/2)*max(w_i); "
                   "not two each-epsilon calibrations. delta(eps)=Phi(mu/2-eps/mu)-exp(eps)*Phi(-mu/2-eps/mu), "
                   "mu=joint sensitivity/sigma. The root multiplier has a fixed 1e-7 relative numerical margin.",
        "releases_and_composition": "Both solvers post-process the SAME noisy joint statistic per draw. Their paired "
                                    "release would not add budget. New draws require composition, including across eps, "
                                    "registrations or overlapping splits. Examples are only for ideal fresh Gaussian "
                                    "draws; neither fixed-seed artifacts, infinity nor raw diagnostics are DP releases.",
        "example_basic_composition_finite_ideal_full_sweep": {"epsilon": sum(EPS), "delta": len(EPS) * DELTA},
        "example_basic_composition_finite_ideal_holdout_training_sweep_all_draws": {
            "epsilon": REPS * sum(EPS), "delta": REPS * len(EPS) * DELTA},
        "example_basic_composition_finite_ideal_combined_if_same_slots_overlap": {
            "epsilon": (1 + REPS) * sum(EPS), "delta": (1 + REPS) * len(EPS) * DELTA},
        "fixed_rng_not_deployment_DP": True, "privacy_applies_to_artifacts_as_written": False,
        "numeric_and_release_caveat": "Continuous-noise central model only. Fixed public RNG seeds, finite precision, "
                                     "unperturbed controls and held-out/internal diagnostics are not safe DP outputs; "
                                     "neither the complete JSON nor the candidate bundle is a DP release.",
        "noise_plan": {"seed": NOISE_SEED, "generator": "NumPy default_rng PCG64 via SeedSequence",
                       "spawn_coordinates": ["seed", "purpose: full=0, holdout_training=1", "epsilon_index", "draw_index"],
                       "held_out_draws_per_epsilon": REPS, "full_candidate_draw_index_predeclared": CANDIDATE_DRAW},
        "methods": {"naive": "Eigen-project noisy G onto PSD and solve with the same public ridge lambda=0.01*C^2/d.",
                    "second_order": "From raw G_tilde=G+N, add independent Gaussian J of the same variance. "
                     "Fix SPD anchor A0 from G_tilde+J+lambda I by eigenvalue floor lambda+2*sqrt(d)*sigma_G "
                     "(public noise-scale stabilizer, not a target ridge). Evaluate with raw G_tilde-J and H_tilde. "
                     "Given the dataset the two Gram views are Gaussian and independent: Cov(N+J,N-J)=0, "
                     "so conditioning on A0 leaves evaluation variance 2*sigma_G^2. H_tilde noise is independent. "
                     "B=A0^-1, E=(G_tilde-J)+lambda I-A0; estimate (B-B E B+B(E B E-M)B) H_tilde with "
                     "M=(2*sigma_G^2)/2*(B+tr(B) I), the exact covariance contraction for symmetric noise. "
                     "Only the conditional mean of a quadratic Taylor polynomial at the fixed SPD anchor is exact, "
                     "not of the clean ridge inverse. Valid Neumann expansion requires true whitened radius <1 and "
                     "the truncation can still be poor near 1. Anchor projection does not transform evaluation "
                     "noise. No approximation/improvement claimed at any radius a priori. No private clean anchor "
                     "or convergence gate is used to produce W. Extra randomness is post-processing only."},
        "bias_scope": "Monte Carlo mean W error with finite-draw SE versus the clean clipped ridge W is not true bias. "
                      "The conditional quadratic target gap is a separate trusted diagnosis of truncation error. "
                      "Anchor condition number is for the expansion system, not the noisy PSD solve.",
        "evaluation": "Held-out support raw x@W, argmax (no intercept or fusion), row top1 and macro over classes "
                      "observed in held-out rooms, not HM, not query. Full-support candidates are fit independently "
                      "with no holdout-driven selection or refit. Infinity denotes no added noise, not finite DP.",
        "DP_FedAvg": {"status": "not_run", "reason": "No matched implementation of training support, clip and accountant."},
        "INT8": False, "query_accessed": False, "checkpoint_loaded": False,
        "raw_stats_or_per_row_outputs_written": False, "gpu_used": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", type=Path, help="root of the sealed k5/reg1 support history")
    source.add_argument("--support-npz", type=Path, help="support-only NPZ: features, labels, rooms, row_ids")
    p.add_argument("--expected-sha256")
    p.add_argument("--provenance", help="explicit attestation of a support-only bank and class-column order")
    p.add_argument("--dataset")
    p.add_argument("--shot", type=int)
    p.add_argument("--registration", type=int)
    p.add_argument("--classes", type=int, default=57, help="fixed public class count")
    p.add_argument("--feature-dim", type=int, default=256, help="fixed public feature width")
    p.add_argument("--out-dir", type=Path, required=True, help="existing directory with neither output file present")
    args = p.parse_args()
    out = args.out_dir.resolve(strict=True)
    candidates, evidence = out / "dp_candidates.npz", out / "dp_real.json"
    require(out.is_dir() and not candidates.exists() and not evidence.exists(), "refusing to overwrite E4 artifacts")
    moment_check = quadratic_selftest()
    wall, cpu = perf_counter(), process_time()
    if args.history:
        require((args.classes, args.feature_dim) == (57, 256), "sealed registration has 57 labels and 256 features")
        data = load_archive(args.history.resolve(strict=True))
    else:
        if not (args.expected_sha256 and args.provenance and args.dataset and args.shot and args.registration
                and args.shot > 0 and args.registration > 0 and 2 <= args.classes <= 512 and 2 <= args.feature_dim <= 512):
            p.error("generic mode needs SHA-256, support-only provenance, dataset, shot, registration and valid dimensions")
        keys = ("features", "labels", "rooms", "row_ids")
        bank, record = read_npz(args.support_npz, args.expected_sha256, keys, keys)
        data = (*[bank[k] for k in keys], {"binding": "explicit_support_only_bank", "attestation": args.provenance,
                "dataset": args.dataset, "shot": args.shot, "registration": args.registration, "bank": record}, None, None)
    weights, result = evaluate(*data, args.classes, args.feature_dim)
    weights = {key: canonical_w(w) for key, w in weights.items()}
    archive = io.BytesIO()
    np.savez(archive, **weights)
    archive.seek(0)
    with np.load(archive, allow_pickle=False, max_header_size=4096) as check:
        require(set(check.files) == set(weights) and all(check[k].dtype == np.dtype("<f8")
                and np.array_equal(check[k], w) for k, w in weights.items()), "candidate round-trip failed")
    payload = archive.getvalue()
    result.update({"schema": "HCIS_FedFold3D_E4_CPU_real_v1", "status": "completed", "protocol": scope(),
        "conditional_correction_selftest": moment_check,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                     "script_sha256": digest(Path(__file__).read_bytes()), "isolated": bool(sys.flags.isolated),
                     "no_bytecode": sys.dont_write_bytecode, "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
                     "blas_threads_requested": 2},
        "candidate_archive": {"filename": candidates.name, "sha256": digest(payload), "bytes": len(payload),
            "weights_are_full_support": True, "finite_epsilon_candidate_draw_index": CANDIDATE_DRAW,
            "scores": "raw float features @ W, output columns are original local class IDs by index",
            "shape": [args.feature_dim, args.classes], "dtype": "<f8",
            "weight_sha256_le_float64_C_order": {key: digest(w) for key, w in weights.items()},
            "contains_only_W_arrays": True, "not_a_DP_release": True},
        "wall_seconds_before_write": perf_counter() - wall, "process_cpu_seconds_before_write": process_time() - cpu})
    text = json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    with candidates.open("xb") as f:
        f.write(payload)
    with evidence.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"E4 complete: {result['input']['support_rows']} support slots, {len(weights)} full-support FP64 heads; "
          f"{result['wall_seconds_before_write']:.2f}s; candidates sha256={digest(payload)}")


if __name__ == "__main__":
    main()
