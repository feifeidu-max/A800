"""CPU-only, single-registration SGCA probe. No Torch, checkpoints, or query data."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from time import perf_counter
import zipfile

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in THREADS:
    os.environ[variable] = "2"

import numpy as np

K, D, REL = 57, 256, 0.01
SEEDS = {"synthetic": 20261130, "holdout": 20001130, "gaussian": 40001130,
         "mislabels": 50001130}
TRI = np.triu_indices(D)
P = len(TRI[0])
MASK_BYTES = (K + 7) // 8
CLIP_NORM = 4.0
MAX_ROWS = 10000
MAX_BANK_BYTES = 64 * 1024**2


def validate_metadata(labels, rooms, row_ids, n):
    if labels.shape != (n,) or labels.dtype.kind not in "iu" or np.any(labels < 0) or np.any(labels >= K):
        raise ValueError("support labels must be aligned local class indices 0..56")
    for name, arr in (("physical room", rooms), ("support row ID", row_ids)):
        if arr.shape != (n,) or arr.dtype.kind not in "USiu":
            raise ValueError(f"{name}: expected aligned string or integer IDs")
        if arr.dtype.kind in "US" and np.any(np.char.strip(arr) == (b"" if arr.dtype.kind == "S" else "")):
            raise ValueError(f"{name}: empty ID")
        if arr.dtype.kind in "iu" and np.any(arr < 0):
            raise ValueError(f"{name}: negative ID")
    if len(np.unique(row_ids)) != n:
        raise ValueError("support row IDs are not unique")


def validate(features, labels, rooms, row_ids):
    n = len(features) if features.ndim == 2 else 0
    if not 0 < n <= MAX_ROWS or features.shape != (n, D) or features.dtype.kind != "f":
        raise ValueError(f"support features must be floating [N,{D}], with 1 <= N <= {MAX_ROWS}")
    validate_metadata(labels, rooms, row_ids, n)
    x = np.ascontiguousarray(features, dtype=np.float64)
    row_norm = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or not np.isfinite(row_norm).all() or np.any(row_norm <= 0):
        raise ValueError("support features must be finite nonzero raw vectors")
    return x, labels.astype(np.int64, copy=True), rooms.copy(), row_ids.copy()


def read_header(bundle, info):
    with bundle.open(info) as stream:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if reader is None:
            raise ValueError("unsupported npy version")
        shape, _, dtype = reader(stream, max_header_size=4096)
        if dtype.hasobject or dtype.kind not in "fiuUS" or dtype.itemsize <= 0:
            raise ValueError("unsupported dtype; object arrays are forbidden")
        if stream.tell() + math.prod(shape) * dtype.itemsize != info.file_size:
            raise ValueError("npy size does not match header")
        return shape, dtype


def load_bank(path, expected_sha256):
    """Accept only an explicitly attested, support-only, row-aligned NPZ."""
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_sha256)):
        raise ValueError("authorization must include an expected SHA-256")
    if path.suffix.lower() != ".npz" or not path.is_file() or path.stat().st_size > MAX_BANK_BYTES:
        raise ValueError("expected a bounded standalone support NPZ")
    keys = ("features", "labels", "rooms", "row_ids")
    with path.open("rb") as stream:
        with zipfile.ZipFile(stream) as bundle:
            members = bundle.infolist()
            if len(members) != len(keys) or set(bundle.namelist()) != {k + ".npy" for k in keys}:
                raise ValueError("bank is not the exact support-only schema; no arrays loaded")
            if sum(m.file_size for m in members) > MAX_BANK_BYTES:
                raise ValueError("unpacked bank exceeds limit")
            schema = {k: read_header(bundle, bundle.getinfo(k + ".npy")) for k in keys}
        shape, dtype = schema["features"]
        if len(shape) != 2 or not 0 < shape[0] <= MAX_ROWS or shape[1] != D or dtype.kind != "f":
            raise ValueError("invalid support feature header")
        for key, kinds in (("labels", "iu"), ("rooms", "iuUS"), ("row_ids", "iuUS")):
            if schema[key][0] != (shape[0],) or schema[key][1].kind not in kinds:
                raise ValueError(f"invalid or misaligned {key} header")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("support bank SHA-256 does not match authorization")
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=4096) as bank:
            labels, rooms, row_ids = (bank[k] for k in keys[1:])
            validate_metadata(labels, rooms, row_ids, shape[0])
            features = bank["features"]
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("support bank changed while reading")
    return validate(features, labels, rooms, row_ids)


def work2_member(root, relative):
    path = root / relative
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > MAX_BANK_BYTES:
        raise ValueError(f"unsafe or oversized sealed artifact: {relative}")
    return path


def selected_npz(root, relative, expected_sha, names, selected):
    path = work2_member(root, relative)
    with path.open("rb") as stream:
        with zipfile.ZipFile(stream) as bundle:
            infos = bundle.infolist()
            if len(infos) != len(names) or set(bundle.namelist()) != {name + ".npy" for name in names}:
                raise ValueError(f"unexpected sealed NPZ members: {relative}")
            if sum(m.file_size for m in infos) > MAX_BANK_BYTES:
                raise ValueError(f"oversized sealed NPZ: {relative}")
            for key in selected:
                read_header(bundle, bundle.getinfo(key + ".npy"))
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError(f"sealed artifact SHA-256 mismatch: {relative}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=4096) as archive:
            arrays = {key: archive[key] for key in selected}
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError(f"sealed artifact changed while reading: {relative}")
    return arrays, {"path": str(path), "sha256": expected_sha, "arrays_read": list(selected)}


def synthetic():
    rng = np.random.default_rng(SEEDS["synthetic"])
    n_rooms = 18
    prototypes = rng.standard_normal((K, D)) * (2.75 / math.sqrt(D))
    room_shifts = rng.standard_normal((n_rooms, D)) * (0.8 / math.sqrt(D))
    features, labels, rooms = [], [], []
    for c in range(K):
        for r in rng.choice(n_rooms, size=4 + c % 2, replace=False):
            for _ in range(int(rng.integers(1, 4))):
                v = prototypes[c] + room_shifts[r] + rng.standard_normal(D) * (1.4 / math.sqrt(D))
                features.append(v * (3.0 if len(features) % 9 == 0 else 1.0))
                labels.append(c)
                rooms.append(r)
    order = rng.permutation(len(labels))
    return validate(np.asarray(features, dtype=np.float32)[order], np.asarray(labels)[order],
                    np.asarray(rooms)[order], order)


def group(labels, rooms):
    sites, site_ids = np.unique(rooms, return_inverse=True)
    counts = np.zeros((len(sites), K), dtype=np.int64)
    np.add.at(counts, (site_ids, labels), 1)
    return site_ids, counts, np.count_nonzero(counts, axis=0)


def check_coverage(room_counts, minimum):
    if np.any(room_counts < minimum):
        raise ValueError(f"all {K} classes require at least {minimum} room(s) each; no class drops")


def gram_rhs(x, y, weights):
    g = x.T @ (x * weights[:, None])
    h = x.T @ (np.eye(K, dtype=np.float64)[y] * weights[:, None])
    return g, h


def central(x, y, rooms):
    site_ids, counts, room_counts = group(y, rooms)
    check_coverage(room_counts, 1)
    weights = 1.0 / (K * room_counts[y] * counts[site_ids, y])
    if abs(float(weights.sum()) - 1.0) > 1e-12:
        raise ArithmeticError("SGCA weights do not sum to one")
    return gram_rhs(x, y, weights), weights


def solve(stats):
    g, h = stats
    trace = float(np.trace(g))
    ridge = REL * trace / D
    if not np.isfinite(g).all() or not np.isfinite(h).all() or not math.isfinite(ridge) or ridge <= 0:
        raise ArithmeticError("ridge input must be finite with positive trace")
    system = g.copy()
    system.flat[::D + 1] += ridge
    w = np.linalg.solve(system, h)
    residual = float(np.linalg.norm(system @ w - h) / max(float(np.linalg.norm(h)), 1e-30))
    if not np.isfinite(w).all() or not math.isfinite(residual) or residual > 1e-8:
        raise ArithmeticError("ridge residual exceeds 1e-8")
    return w, {"trace_g": trace, "lambda_actual": ridge, "solve_relative_residual": residual}


def array_delta(reference, candidate):
    delta = candidate - reference
    return {"max_abs": float(np.max(np.abs(delta))),
            "fro_relative": float(np.linalg.norm(delta) / max(float(np.linalg.norm(reference)), 1e-30))}


def compare(ref_stats, ref_w, stats, w):
    differences = {"G": array_delta(ref_stats[0], stats[0]), "H": array_delta(ref_stats[1], stats[1]),
                   "W": array_delta(ref_w, w)}
    if any(delta["fro_relative"] > 1e-10 for delta in differences.values()):
        raise ArithmeticError("central / room-block equivalence exceeds relative tolerance 1e-10")
    return differences


class Wire:
    def __init__(self):
        self.digest = hashlib.sha256()
        self.sizes = []

    def record(self, payload):
        self.sizes.append(len(payload))
        self.digest.update(struct.pack("<Q", len(payload)))
        self.digest.update(payload)
        return payload

    def summary(self):
        return {"messages": len(self.sizes), "bytes": sum(self.sizes), "min_message_bytes": min(self.sizes),
                "max_message_bytes": max(self.sizes), "sha256_of_le64_length_framed_messages": self.digest.hexdigest()}


def le_f64(arr):
    return np.asarray(arr, dtype="<f8", order="C").tobytes()


def decode_f64(payload, magic, size):
    if payload[:4] != magic or len(payload) != 4 + size * 8:
        raise ValueError("invalid floating-point wire message")
    return np.frombuffer(payload, dtype="<f8", offset=4)


def sym_from_upper(upper):
    g = np.empty((D, D), dtype=np.float64)
    g[TRI] = upper
    g[(TRI[1], TRI[0])] = upper
    return g


def room_blocks(x, y, rooms, measure_by_class=False):
    site_ids, counts, _ = group(y, rooms)
    mask_wire, broadcast_wire, compact_wire = Wire(), Wire(), Wire()
    rc = np.zeros(K, dtype=np.int64)
    for row in counts:
        mask = mask_wire.record(b"MSK1" + np.packbits(row > 0, bitorder="little").tobytes())
        if len(mask) != 4 + MASK_BYTES or mask[:4] != b"MSK1":
            raise ValueError("invalid count preflight mask")
        rc += np.unpackbits(np.frombuffer(mask[4:], dtype=np.uint8), bitorder="little")[:K]
    check_coverage(rc, 1)
    broadcast = broadcast_wire.record(b"NRC1" + rc.astype("<u4").tobytes())
    if len(broadcast) != 4 + 4 * K or broadcast[:4] != b"NRC1":
        raise ValueError("invalid public count broadcast")
    public_rc = np.frombuffer(broadcast, dtype="<u4", offset=4).astype(np.int64)
    upper = np.zeros(P, dtype=np.float64)
    rhs = np.zeros((D, K), dtype=np.float64)
    if measure_by_class:
        class_wire = Wire()
        class_g = np.zeros((K, P), dtype=np.float64)
        class_h = np.zeros((K, D), dtype=np.float64)
        received_rc = np.zeros(K, dtype=np.int64)
    for idx, counts_r in enumerate(counts):
        take = site_ids == idx
        xr, yr = x[take], y[take]
        w = 1.0 / (K * public_rc[yr] * counts_r[yr])
        g, h = gram_rhs(xr, yr, w)
        msg = compact_wire.record(b"CMP1" + le_f64(g[TRI]) + le_f64(h))
        decoded = decode_f64(msg, b"CMP1", P + D * K)
        upper += decoded[:P]
        rhs += decoded[P:].reshape(D, K)
        if not measure_by_class:
            continue
        # A class block has a local mean Gram and only its nonzero RHS column.
        present = np.flatnonzero(counts_r)
        parts = [struct.pack("<4sH", b"CLS1", len(present))]
        for c in present:
            v = xr[yr == c]
            parts.extend((struct.pack("<H", c), le_f64((v.T @ v)[TRI] / len(v)), le_f64(v.mean(axis=0))))
        cs = class_wire.record(b"".join(parts))
        magic, n_blocks = struct.unpack_from("<4sH", cs)
        stride = 2 + (P + D) * 8
        if magic != b"CLS1" or len(cs) != 6 + n_blocks * stride:
            raise ValueError("invalid per-class wire message")
        prev = -1
        for j in range(n_blocks):
            offset = 6 + j * stride
            c, = struct.unpack_from("<H", cs, offset)
            if not prev < c < K:
                raise ValueError("invalid or duplicate class ID in wire message")
            prev = c
            block = np.frombuffer(cs, dtype="<f8", count=P + D, offset=offset + 2)
            class_g[c] += block[:P]
            class_h[c] += block[P:]
            received_rc[c] += 1
    result = (sym_from_upper(upper), rhs)
    if not measure_by_class:
        return result
    check_coverage(received_rc, 1)
    if not np.array_equal(received_rc, rc):
        raise ArithmeticError("class presence disagrees between wire formats")
    coeff = 1.0 / (K * received_rc)
    by_class = (sym_from_upper(coeff @ class_g), (coeff[:, None] * class_h).T)
    preflight, pub, packed, perclass = (wire.summary() for wire in (mask_wire, broadcast_wire, compact_wire, class_wire))
    compact_uplink = preflight["bytes"] + packed["bytes"]
    broadcast_replicated = pub["bytes"] * len(counts)
    wire = {
        "scope": {"room_identity_and_transport_framing_out_of_band": True, "broadcast_W_excluded": True,
                  "floats": "IEEE754 little-endian FP64", "upper_triangle_floats": P,
                  "room_order_is_numpy_unique_sort": True, "hash_framing_is_not_wire_overhead": True,
                  "payload_files_persisted": False, "floating_point_hash_not_cross_BLAS_guaranteed": True,
                  "secure_aggregation_implemented": False, "singleton_class_RHS_can_reveal_raw_feature": True,
                  "site_count_and_sparsity_affect_which_wire_format_is_smaller": True},
        "single_round_per_class": {"uplink": perclass, "reveals_room_class_presence": True,
                                    "explicit_n_cr_sent": False, "site_class_pairs": int(np.sum(received_rc)),
                                    "global_R_c_can_be_derived": True},
        "compact_two_round": {"round1_mask_uplink": preflight, "round1_global_R_c_broadcast": pub,
                              "round2_statistics_uplink": packed, "uplink_bytes": compact_uplink,
                              "total_bytes_logical_shared_broadcast": compact_uplink + pub["bytes"],
                              "total_bytes_if_broadcast_unicast_to_each_site": compact_uplink + broadcast_replicated,
                              "stats_only_uplink_bytes_if_R_c_already_public": packed["bytes"],
                              "site_counts_n_cr_kept_local": True, "site_class_presence_exposed_in_preflight": True,
                              "R_c_must_be_refreshed_when_membership_changes": True},
    }
    if (packed["bytes"] != (4 + 8 * (P + D * K)) * len(counts)
            or perclass["bytes"] != 6 * len(counts) + (2 + 8 * (P + D)) * int(np.sum(received_rc))):
        raise ArithmeticError("wire length formula does not match serialized bytes")
    return result, by_class, wire


def holdout(x, y, rooms):
    site_ids, counts, room_counts = group(y, rooms)
    rng = np.random.default_rng(SEEDS["holdout"])
    train, target = np.ones(len(y), dtype=bool), math.ceil(0.2 * len(y))
    for idx in rng.permutation(len(counts)):
        candidate = room_counts - (counts[idx] > 0)
        if np.all(candidate >= 2):
            train[site_ids == idx] = False
            room_counts = candidate
            if int((~train).sum()) >= target:
                break
    design = "fixed_seed_disjoint_physical_rooms_at_least_two_training_rooms_per_class"
    if train.all():
        design = "fixed_seed_one_row_per_eligible_class_rooms_may_overlap"
        for c in range(K):
            for i in rng.permutation(np.flatnonzero(y == c)):
                if counts[site_ids[i], c] > 1 or room_counts[c] > 2:
                    train[i] = False
                    break
    if train.all():
        return {"status": "not_run", "reason": "no_eligible_holdout_preserving_two_rooms_per_class"}
    c_st, _ = central(x[train], y[train], rooms[train])
    f_st = room_blocks(x[train], y[train], rooms[train])
    cw, _ = solve(c_st)
    fw, _ = solve(f_st)
    c_scores, f_scores = x[~train] @ cw, x[~train] @ fw
    pred, observed = c_scores.argmax(axis=1), y[~train]
    cls = np.unique(observed)
    return {"status": "completed", "design": design, "seed": SEEDS["holdout"],
            "training_rows": int(train.sum()), "held_out_rows": len(observed), "held_out_classes": len(cls),
            "held_out_rooms": len(np.unique(rooms[~train])),
            "train_test_room_overlap": len(np.intersect1d(rooms[train], rooms[~train])),
            "support_top1": float(np.mean(pred == observed)),
            "support_class_macro_top1": float(np.mean([np.mean(pred[observed == c] == c) for c in cls])),
            "central_room_aggregate_prediction_disagreements": int((pred != f_scores.argmax(axis=1)).sum()),
            "central_vs_room_aggregate": compare(c_st, cw, f_st, fw),
            "max_abs_score_delta": float(np.max(np.abs(c_scores - f_scores))),
            "held_out_row_positions_sha256": hashlib.sha256(np.flatnonzero(~train).astype("<i8").tobytes()).hexdigest(),
            "used_for_parameter_selection": False, "query_labels_used": False}


def evaluate_e2(x, y, rooms, stats, w, descent):
    _, counts, rc = group(y, rooms)
    compact, by_class, wire = room_blocks(x, y, rooms, measure_by_class=True)
    solutions = {}
    for name, variant in (("compact_two_round", compact), ("single_round_per_class", by_class)):
        candidate, info = solve(variant)
        solutions[name] = {"central_delta": compare(stats, w, variant, candidate), **info}
    return {"status": "completed", "sites_one_room_each": len(counts), "classes_covered": int((rc > 0).sum()),
            "min_rooms_per_class": int(rc.min()), "max_rooms_per_class": int(rc.max()),
            "min_rows_per_site": int(counts.sum(axis=1).min()), "max_rows_per_site": int(counts.sum(axis=1).max()),
            "central": descent, "aggregated": solutions, "wire": wire, "fixed_support_holdout": holdout(x, y, rooms),
            "interpretation": "identical_weighted_objective_equivalence_not_comparison_with_FedAvg_or_DP"}


def evaluate_e4(x, y, rooms, orig_w):
    norms = np.linalg.norm(x, axis=1)
    clipped = x * np.minimum(1.0, CLIP_NORM / norms)[:, None]
    (g, h), _ = central(clipped, y, rooms)
    clip_w, clip_fit = solve((g, h))
    if np.max(np.linalg.norm(clipped, axis=1)) > CLIP_NORM * (1 + 1e-12):
        raise ArithmeticError("row norm clipping failed")
    rng = np.random.default_rng(SEEDS["gaussian"])
    basis = rng.standard_normal(P)
    basis[TRI[0] != TRI[1]] /= math.sqrt(2.0)
    g_unit = sym_from_upper(basis)
    h_unit = rng.standard_normal((D, K))
    simulations = []
    for scale in (0.05, 0.5):
        # Upper bound on each SGCA row weight, valid without exposing n_cr.
        sigma_g = scale * (2.0 / K) * CLIP_NORM**2
        sigma_h = scale * (2.0 / K) * CLIP_NORM
        raw_g = (g + g.T) * 0.5 + sigma_g * g_unit
        perturbed_h = h + sigma_h * h_unit
        eig, vec = np.linalg.eigh(raw_g)
        psd_eig = np.maximum(eig, 0.0)
        floor = CLIP_NORM**2 * 1e-12
        isotropic = max(0.0, (floor - psd_eig.sum()) / D)
        psd_eig += isotropic
        repaired = (vec * psd_eig) @ vec.T
        repaired = (repaired + repaired.T) * 0.5
        fit_w, fit = solve((repaired, perturbed_h))
        min_shifted = float(np.linalg.eigvalsh(repaired)[0] + fit["lambda_actual"])
        if min_shifted <= 0 or not np.array_equal(raw_g, raw_g.T):
            raise ArithmeticError("symmetric Gaussian / SPD repair test failed")
        simulations.append({"stress_scale_not_privacy_calibration": scale, "sigma_G_orthonormal_symmetric_basis": sigma_g,
                            "sigma_H_entrywise": sigma_h, "raw_perturbed_G_trace": float(np.trace(raw_g)),
                            "raw_perturbed_G_min_eigenvalue": float(eig[0]),
                            "raw_perturbed_G_negative_eigenvalues": int((eig < 0).sum()),
                            "raw_perturbed_G_exactly_symmetric": True, "trace_floor_per_eigenvalue_shift": isotropic,
                            "repaired_ridge_system_min_eigenvalue": min_shifted, "repaired_fit": fit,
                            "W_delta_from_clipped_only": array_delta(clip_w, fit_w)})
    return {"status": "completed", "clip_norm": CLIP_NORM, "clipped_rows": int((norms > CLIP_NORM).sum()),
            "original_max_row_norm": float(np.max(norms)), "post_clip_max_row_norm": float(np.max(np.linalg.norm(clipped, axis=1))),
            "clipped_only_fit": clip_fit, "clipped_W_delta_from_original": array_delta(orig_w, clip_w),
            "seed": SEEDS["gaussian"], "simulations_use_shared_standard_draw_for_stress_comparison": True,
            "perturbation_location": "trusted_aggregator_simulation_after_aggregation_before_PSD_and_ridge",
            "bounds_scope": "replace_one_feature_row_with_fixed_room_and_class_assignments_and_counts",
            "fixed_weight_upper_bound": 1.0 / K,
            "bounds_G_Frobenius_H_Frobenius": [2.0 * CLIP_NORM**2 / K, 2.0 * CLIP_NORM / K],
            "mechanism_boundaries": {"is_formal_DP": False, "fixed_debug_seed_not_private_randomness": True,
                                     "adding_removing_rows_or_labels_changes_weights_not_covered": True,
                                     "presence_and_count_channel_not_protected": True,
                                     "per_site_messages_not_noised_by_this_prototype": True,
                                     "repeated_releases_no_composition_analyzed": True,
                                     "no_debiasing_or_utility_claim": True, "INT8_performed": False},
            "tests": simulations}


def binary_auc(scores, positives):
    pos_n, neg_n = int(positives.sum()), int((~positives).sum())
    if not pos_n or not neg_n:
        return None
    # Mann-Whitney statistic with half credit for ties, without pairwise storage.
    order = np.argsort(scores, kind="stable")
    _, starts, sizes = np.unique(scores[order], return_index=True, return_counts=True)
    avg_ranks = np.repeat(starts + 0.5 * (sizes + 1), sizes)
    return float((avg_ranks[positives[order]].sum() - pos_n * (pos_n + 1) / 2) / (pos_n * neg_n))


def inject(y, rooms):
    rng = np.random.default_rng(SEEDS["mislabels"])
    site_ids, counts, rc = group(y, rooms)
    n_candidates = max(1, math.ceil(len(counts) / 3))
    candidates = rng.choice(len(counts), size=n_candidates, replace=False)
    order = rng.permutation(np.flatnonzero(np.isin(site_ids, candidates)))
    observed = y.copy()
    target = max(1, int(0.15 * len(y)))
    n_flipped = 0
    for i in order:
        c, r = int(y[i]), int(site_ids[i])
        if counts[r, c] == 1 and rc[c] <= 2:
            continue
        other = (c + int(rng.integers(1, K))) % K
        rc[c] -= counts[r, c] == 1
        rc[other] += counts[r, other] == 0
        counts[r, c] -= 1
        counts[r, other] += 1
        observed[i] = other
        n_flipped += 1
        if n_flipped >= target:
            break
    check_coverage(rc, 2)
    return observed, n_candidates, target


def evaluate_e5(x, labels, rooms):
    observed, n_candidates, target = inject(labels, rooms)
    changed = observed != labels
    ids, counts, _ = group(observed, rooms)
    if not changed.any():
        return {"status": "not_run", "reason": "no_feasible_fixed_injection_preserving_two_rooms_per_class",
                "candidate_sites": n_candidates, "target_flipped_rows": target, "actual_flipped_rows": 0}
    row_score = np.empty(len(labels), dtype=np.float64)
    predicted = np.empty(len(labels), dtype=np.int64)
    site_score = np.empty(len(counts), dtype=np.float64)
    site_is_positive = np.empty(len(counts), dtype=bool)
    worst_residual = 0.0
    for i in range(len(counts)):
        test = ids == i
        st, _ = central(x[~test], observed[~test], rooms[~test])
        w, fit = solve(st)
        worst_residual = max(worst_residual, fit["solve_relative_residual"])
        scores = x[test] @ w
        row_score[test] = scores.max(axis=1) - scores[np.arange(int(test.sum())), observed[test]]
        predicted[test] = scores.argmax(axis=1)
        site_score[i] = row_score[test].mean()
        site_is_positive[i] = changed[test].any()
    # Remove the most anomalous room (without using the injected truth to pick it).
    test = ids == int(np.argmax(site_score))
    st_full, obs_wts = central(x, observed, rooms)
    st_withdrawn, new_wts = central(x[~test], observed[~test], rooms[~test])
    st_wire = room_blocks(x[~test], observed[~test], rooms[~test])
    new_w, info = solve(st_withdrawn)
    wire_w, _ = solve(st_wire)
    naive_subtraction = gram_rhs(x[~test], observed[~test], obs_wts[~test])
    # Independently check frozen-weight subtraction in floating-point arithmetic.
    removed = gram_rhs(x[test], observed[test], obs_wts[test])
    if any(not np.allclose(a - b, c, atol=1e-12, rtol=1e-10)
           for a, b, c in zip(st_full, removed, naive_subtraction)):
        raise ArithmeticError("frozen-weight subtraction identity failed")
    return {"status": "completed", "seed": SEEDS["mislabels"], "candidate_sites": n_candidates,
            "site_count": len(counts), "rows": len(labels), "target_flipped_rows": target,
            "actual_flipped_rows": int(changed.sum()), "actual_flipped_row_fraction_all_support": float(changed.mean()),
            "sites_with_at_least_one_injected_flip": int(site_is_positive.sum()),
            "sites_with_injected_flip_fraction_all_sites": float(site_is_positive.mean()),
            "minimum_two_rooms_per_class_after_injection": True,
            "attack": "fixed_seed_uniform_different_label_on_eligible_rows_in_seeded_subset_of_rooms",
            "score": "LOSO_max_ridge_score_minus_assigned_label_score_site_mean",
            "row_AUROC_injected_flips_only": binary_auc(row_score, changed),
            "site_AUROC_any_injected_flip_only": binary_auc(site_score, site_is_positive),
            "row_mean_score_injected": float(row_score[changed].mean()),
            "row_mean_score_untouched": float(row_score[~changed].mean()) if (~changed).any() else None,
            "LOSO_agreement_with_preinjection_support_labels": float(np.mean(predicted == labels)),
            "max_LOSO_ridge_relative_residual": worst_residual,
            "withdrawal_check_top_anomaly_site": {
                "removed_rows": int(test.sum()), "site_has_injected_flip": bool(changed[test].any()),
                "remaining_mass_with_frozen_weights": float(obs_wts[~test].sum()),
                "remaining_mass_after_SGCA_reweight": float(new_wts.sum()),
                "frozen_subtraction_vs_reweighted_G": array_delta(st_withdrawn[0], naive_subtraction[0]),
                "central_vs_aggregation_reweighted": compare(st_withdrawn, new_w, st_wire, wire_w), **info},
            "scope": {"support_labels_changed_in_memory_only": True, "reference_only_preinjection_support": True,
                      "query_accuracy_claim": False, "Byzantine_resilience_claim": False}}


def run(features, labels, rooms, input_evidence):
    check_coverage(group(labels, rooms)[2], 2)
    started = perf_counter()
    stats, weights = central(features, labels, rooms)
    w, info = solve(stats)
    portable = {"schema": "HCIS_FedFold3D_cpu_probe_v1", "status": "completed", "input": input_evidence,
                "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                             "isolated": bool(sys.flags.isolated), "no_bytecode": sys.dont_write_bytecode,
                             "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
                             "requested_BLAS_threads": 2},
                "protocol": {"one_registration": True, "rows": len(labels), "features_dim": D, "class_count": K,
                             "alias_W": "ridge_coefficients_original_B_not_random_projection", "lambda_rel": REL,
                             "weighted_mass": float(weights.sum()), "centered_or_normalized": False, "intercept": False,
                             "score_fusion_or_temperature_refitting": False, "checkpoint_accessed": False,
                             "query_data_accessed": False, "support_ids_or_raw_statistics_persisted": False},
                "E2": evaluate_e2(features, labels, rooms, stats, w, info),
                "E4": evaluate_e4(features, labels, rooms, w), "E5": evaluate_e5(features, labels, rooms)}
    portable["wall_cpu_probe_seconds"] = perf_counter() - started
    return portable


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Run the trusted interpreter with -I -B")
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--bank", type=Path)
    source.add_argument("--blocked-real-reason")
    cli.add_argument("--bank-sha256")
    cli.add_argument("--authorized-bank-provenance")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.bank is not None:
        if not args.authorized_bank_provenance or not args.bank_sha256:
            cli.error("real input needs established support-only provenance and SHA-256 before access")
        x, y, rooms, _ = load_bank(args.bank, args.bank_sha256)
        result = run(x, y, rooms, {"kind": "real_authorized_support_only", "sha256": args.bank_sha256,
                                   "provenance": args.authorized_bank_provenance, "row_metadata_aligned_unique": True})
    elif args.synthetic:
        x, y, rooms, _ = synthetic()
        result = run(x, y, rooms, {"kind": "synthetic", "seed": SEEDS["synthetic"], "ground_truth_bank_used": False})
    else:
        result = {"schema": "HCIS_FedFold3D_cpu_probe_v1", "status": "not_run", "input": {"kind": "real"},
                  "reason": args.blocked_real_reason, "E2": {"status": "not_run"}, "E4": {"status": "not_run"},
                  "E5": {"status": "not_run"}}
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"{result['input']['kind']}: {result['status']} -> {args.out}")


if __name__ == "__main__":
    main()
