"""Optional FP64 draw-0 exporter for the frozen support-only DP-FedAvg v2 matrix.

Full-support refits, like E4 candidates, are distinct from the evaluated
outer-training heads. Existing 14 scopes reuse their sealed T; only the missing
Dual SC200 r1 support experiment runs the 16-draw grid. No query entry point.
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
from time import perf_counter
import types
import zipfile

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
OWNER = Path("/chencen005/users/duqifei")
PREFIX = "HCIS_fedfold3d_dp_fedavg_export_"
MATRIX_SHA = "cbd7197be9eda791b4f63ae5394dbce09a5f1c180b00640b5a48836925e29fed"
MATRIX_SEALS = {
    "hop3d": (OWNER / "HCIS_fedfold3d_dp_fedavg_matrix_20261130_run01.ouK2ZwRS/evidence",
              "0c86a5b5ffa58d988aedc9222d3cacd43e0f32760aa5fc54df15f5ab2d1eb72e"),
    "dual": (HERE / "dp_fedavg_matrix_dual_20261130_run01",
             "dc1bc03b9dc7f9d1aee982c6c6004e7c1c4622304e9fe1ff2ba4c9dd47f52c30"),
}
R1 = "sc200_k5_r1"
R1_SUPPORT = "sc200_k5_r1_support_v2.json"
EPS = (0.5, 1, 2, 5, 10, "inf")
HEADS = tuple(f"W_eps{str(e).replace('.', 'p')}_dp_fedavg_v2" for e in EPS)
DRAW0 = 0
FULL_ROLE = 0x46554C4C  # A new SeedSequence domain, distinct from holdout evaluation.
SCHEMA = "hcis_e4_dp_fedavg_full_fp64_candidates_v2"
MAX_BYTES = 4 * 1024**2
SCPP_OCCUPANCY_STAGE = OWNER / "hcis_fedfold_full_20261130_run01.k27jyP"
SCPP_LOADER_SHA = "b3c7b0de871a8a3cc9080b718bc119adb2e413060363f5c98308c027093b3e4b"
SCPP_PENDING = tuple(f"scpp_k5_r{r}" for r in range(1, 6))
# Frozen local axes, not NYU IDs or alphabetically sorted classes. Do not import a query evaluator.
AXES = {
    "ScanNet200": (("refrigerator", "desk", "curtain", "bookshelf", "bed", "table", "window", "cabinet", "door",
                    "chair", "floor", "wall", "trash can", "ceiling", "doorframe", "object", "shelf", "sink", "picture",
                    "backpack", "couch", "box", "pillow", "radiator", "mirror", "whiteboard", "lamp", "toilet", "book",
                    "monitor", "towel", "tv", "clothes", "coffee table", "office chair", "nightstand", "bag", "dresser",
                    "toilet paper", "recycling bin", "kitchen cabinet", "bathtub", "telephone", "plant", "stool", "keyboard",
                    "shoe", "jacket", "shower curtain", "armchair", "microwave", "computer tower", "bathroom vanity",
                    "kitchen counter", "shower wall", "paper towel dispenser", "file cabinet"),
                   (23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41, 5, 22, 11, 80,
                    61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31, 42, 81, 25, 36, 85, 34, 32, 39, 53,
                    103, 47, 20, 51, 54, 173, 117, 101, 71, 65)),
    "ScanNet++": (("wall", "floor", "door", "ceiling", "table", "window", "box", "ceiling lamp", "light switch",
                   "cabinet", "chair", "heater", "monitor", "whiteboard", "office chair", "bottle", "doorframe", "keyboard",
                   "window frame", "mouse", "paper", "blinds", "trash can", "telephone", "book", "shelf", "sink",
                   "windowsill", "bag", "smoke detector"),
                  (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45, 16, 81, 48, 7, 27, 61,
                   28, 18, 37, 24, 38, 76)),
}
AXIS_SOURCE_SHA = {
    "ScanNet200": {"evaluate_fold_sc200.py_static_constants_only": "cd717860f744e367d3fc11d374ecf0a1740da32784fcbb3564f3e30b7de17311"},
    "ScanNet++": {"elastic_robust.py_static_names_only": "9e3907e15d52c5ac7d4613b6d6ead5cd297a7949cb7973819802fdcf7dd0e38a",
                  "fit_dual_scpp_cpu.py_static_raw_ids_only": "73278e9305a19bf45d1c3f041add40f94bffb646d0605761a0c0ff39c18cf6bd"},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def read(path, expected):
    require(path.resolve(strict=True) == path and path.is_file() and re.fullmatch(r"[0-9a-f]{64}", expected),
            f"noncanonical file or missing external SHA-256: {path}")
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    require(0 < len(data) <= MAX_BYTES and sha(data) == expected, f"SHA-256 or size mismatch: {path}")
    return data


def publish(path, data):
    with path.open("xb") as f:
        f.write(data)
    value = sha(data)
    require(read(path, value) == data, "write read-back differed")
    return value


def module(name, expected):
    path = HERE / (name + ".py")
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(read(path, expected), str(path), "exec"), m.__dict__)
    return m


def axis(dataset):
    names, ids = AXES[dataset]
    k = 57 if dataset == "ScanNet200" else 30
    require(len(set(names)) == len(set(ids)) == len(names) == len(ids) == k, "class axis is incomplete")
    return {"class_order": "base_first_native_local_indices", "native_base_classes": 12,
            "local_class_ids": list(range(k)), "class_names": list(names), "raw_class_ids": list(ids),
            "class_order_sha256": sha(encode(names)), "ordered_name_raw_id_pairs_sha256": sha(encode(list(zip(names, ids)))),
            "source_pins": AXIS_SOURCE_SHA[dataset]}


def expected_keys(family):
    ds = ("sc200", "scpp") if family == "hop3d" else ("sc200",)
    return tuple(f"{key}_k5_r{r}" for key in ds for r in range(1, 6))


def scope_name(family, key):
    return ("hop3d_" if family == "hop3d" else "dualteacher_") + key


def rng_for(m, scope, ei, draw, *, full):
    coords = [m.NOISE_SEED, scope]
    if full:
        coords.append(FULL_ROLE)
    coords.extend((ei, draw))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(coords)))


def fit(m, clients, t, sigma=0.0, rng=None):
    for w in m.trajectory(clients, t, rng, sigma):
        pass
    require(np.isfinite(w).all(), "nonfinite W")
    return w


def missing_r1_support(m, core, x, y, rooms, norms, k, keep, identity, spectral, record):
    require((len(y), int(keep.sum()), int((~keep).sum()), k) == (7135, 5678, 1457, 57), "wrong original r1 split")
    xf = m.clip_features(x[keep], norms[keep])
    t, dev = m.pick_rounds(xf, x[keep], y[keep], rooms[keep], k, np.flatnonzero(keep))
    clients = m.Clients(xf, y[keep], rooms[keep], k)
    clean = fit(m, clients, t)[:, 0, :]
    cert = clients.certificate(clean)
    bound = clients.bounds()
    for w in (np.zeros_like(clean), clean):
        check = clients.audit_aggregate(w)
        require(check["max_abs_update_difference"] < 1e-12 and m.recheck_sensitivity(clients, w) <= 1 + 1e-12,
                "r1 sensitivity revalidation failed")
    split, e4, binding = m.import_e4("dual", R1, spectral, record, core, x, y, rooms, k, keep, identity)
    e4_slot = spectral["sensitivity"]["holdout_training"]["normalized_joint_L2_exact"] / math.sqrt(4.5)
    require(split["held_out_position_sha256"] == core.SPLIT_SHA
            and math.isclose(e4_slot, bound["max_public_slot_weight"], rel_tol=1e-12), "r1 changed E4 conditioning")
    print(f"dual/{R1}: v2 support T={t}, clean gap <= {cert['objective_gap_upper_bound']:.3g}; running 80 draws", flush=True)
    comparison = []
    xt, yt = x[~keep], y[~keep]
    scale = float(np.linalg.norm(clean))
    require(scale > 0, "r1 zero clean fit")
    for ei, eps in enumerate(EPS):
        noise = m.accountant(eps, bound["l2_used"], t)
        heads = [clean]
        if eps != "inf":
            heads = []
            for first in range(0, m.REPS, m.PACK):
                rng = [rng_for(m, 101, ei, j, full=False) for j in range(first, min(m.REPS, first + m.PACK))]
                w = fit(m, clients, t, noise["sigma"], rng)
                heads.extend(w[:, j, :] for j in range(w.shape[1]))
        metrics = [m.score(xt, yt, w, k) for w in heads]
        errors = [float(np.linalg.norm(w - clean)) / scale for w in heads]
        comparison.append({"epsilon": eps, "accountant": noise, **e4[eps], "dp_fedavg_v2": {
            "draw_count": len(heads), "metrics": {metric: m.describe([s[metric] for s in metrics]) for metric in m.METRICS},
            "relative_W_error_vs_own_clean": m.describe(errors), "relative_W_rmse": math.sqrt(float(np.mean(np.square(errors)))),
            "relative_W_error_of_draw_mean": float(np.linalg.norm(np.mean(heads, axis=0) - clean)) / scale,
            "relative_W_MC_SE_of_draw_mean": float(np.linalg.norm(np.std(heads, axis=0, ddof=1))) / (scale * math.sqrt(m.REPS))
            if eps != "inf" else None}})
    return {"schema": "hcis_e4_dp_fedavg_r1_support_v2", "status": "completed", "version": m.VERSION,
            "support_only": True, "query_accessed": False, "formal_rounds": t, "development": dev,
            "holdout_split": split, "training_positions_sha256": m.ints_sha(np.flatnonzero(keep)),
            "scope": {"family": "dual", "key": R1, "noise_scope_id": 101}, "E4_binding": binding,
            "sensitivity": bound, "clean_certificate": cert, "frozen_v2_protocol": m.protocol(), "comparison": comparison}


def norm_identity(identity, r1):
    if r1:
        return {"encoder_sha256": identity["checkpoint_sha256_from_seal_not_loaded"],
                "model_state_sha256": identity["model_state_sha256_from_seal"],
                "support_seal_sha256": identity["source_cache_seal_sha256"],
                "support_file_sha256": {k: v["sha256"] for k, v in identity["input_files"].items() if k != "reference"},
                "support_selection_seal_sha256": identity["selection_seal_sha256"],
                "support_whitelist_sha256": identity["whitelist_manifest_sha256"]}
    files = identity.get("files", {"bank": identity.get("support_npz")})
    return {"encoder_sha256": identity["encoder_sha256"], "model_state_sha256": identity["model_state_sha256"],
            "support_seal_sha256": identity["seal_sha256"], "support_file_sha256": {k: v["sha256"] for k, v in files.items()},
            "support_whitelist_sha256": identity.get("whitelist_sha256", identity.get("support_manifest_sha256"))}


def validate_npz(data, meta):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        require(z.namelist() == [n + ".npy" for n in HEADS] and sum(i.file_size for i in z.infolist()) <= MAX_BYTES,
                "unexpected NPZ members/order")
    with np.load(io.BytesIO(data), allow_pickle=False, max_header_size=4096) as z:
        for name, item in zip(HEADS, meta["heads"]):
            w = z[name]
            require(w.dtype.str == "<f8" and list(w.shape) == meta["shape"] and w.flags.c_contiguous and np.isfinite(w).all(),
                    f"invalid FP64 readout: {name}")
            require(sha(w.tobytes(order="C")) == item["W_sha256_le_f64_C"], f"wrong head hash: {name}")


def verify_pack(folder, expected):
    meta = json.loads(read(folder / "seal.json", expected))
    require(meta["schema"] == SCHEMA and meta["status"] == "complete" and meta["scope"] == folder.name
            and meta["matrix_script_sha256"] == MATRIX_SHA and meta["fit_partition"] == "full_authorized_support"
            and meta["support_only"] and not meta["query_accessed"] and meta["e4_parity_verified"]
            and meta["shape"] == [256, len(AXES[meta["dataset"]][0])] and meta["axis"] == axis(meta["dataset"]),
            "candidate metadata does not match its scope and native axis")
    require(set(p.name for p in folder.iterdir()) == {"seal.json", "readouts.npz"}, "extra files in head package")
    require([(row["array"], row["epsilon"]) for row in meta["heads"]] == list(zip(HEADS, EPS)), "head grid changed")
    for i, row in enumerate(meta["heads"]):
        require(row["draw_index"] == DRAW0 and row["seed_coordinates"] == (
            [meta["noise_seed"], meta["noise_scope_id"], FULL_ROLE, i, DRAW0] if i < len(EPS) - 1 else None),
            "draw index or seed domain changed")
        a = row["calibration"]
        require((a["delta"] == 1e-5 and a["sigma"] > 0) if i < len(EPS) - 1 else (
            a["no_noise_not_DP"] and a["sigma"] == 0 and a["delta"] is None), "wrong DP/clean head marker")
    validate_npz(read(folder / "readouts.npz", meta["npz_sha256"]), meta)
    return meta


def verify_batch(out, expected):
    b = json.loads(read(out / "batch_seal.json", expected))
    family = b["family"]
    keys = expected_keys(family)
    require(family in MATRIX_SEALS and b["schema"] == SCHEMA and b["status"] == "complete" and tuple(
            x["key"] for x in b["records"]) == keys and b["matrix_script_sha256"] == MATRIX_SHA
            and b["frozen_matrix_batch_sha256"] == MATRIX_SEALS[family][1], "wrong candidate batch or keys")
    contents = {"batch_seal.json", *(scope_name(family, key) for key in keys)}
    if family == "dual":
        contents.add(R1_SUPPORT)
        support = json.loads(read(out / R1_SUPPORT, b["additional_r1_v2_support_sha256"]))
        require(support["status"] == "completed" and support["clean_certificate"]["passes_predeclared_tol"]
                and tuple(r["epsilon"] for r in support["comparison"]) == EPS
                and [r["dp_fedavg_v2"]["draw_count"] for r in support["comparison"]] == [16] * 5 + [1]
                and not support["query_accessed"], "r1 supporting grid incomplete")
    require({x.name for x in out.iterdir()} == contents, "extra or missing candidate package files")
    total = 0
    for row in b["records"]:
        sc = scope_name(family, row["key"])
        meta = verify_pack(out / sc, row["seal_sha256"])
        require(meta["npz_sha256"] == row["npz_sha256"] and meta["key"] == row["key"] and meta["family"] == family,
                "candidate batch does not bind its individual pack")
        if family == "dual" and row["key"] == R1:
            require(meta["v2_support_sha256"] == b["additional_r1_v2_support_sha256"]
                    and meta["formal_rounds"] == support["formal_rounds"], "r1 support binding failed")
        total += len(meta["heads"])
    require(total == 6 * len(keys), "candidate count changed")
    return len(keys), total


def export_scope(family, key, m, core, loader, hop, out, matrix, spec_root, indices):
    r1 = family == "dual" and key == R1
    r = int(key[-1])
    if r1:
        x, y, rooms, ids, identity, _, _ = core.load_archive(m.DUAL_HISTORY.resolve(strict=True))
        k = 57
        manifest = core.read_json(m.DUAL_HISTORY / core.BANK / "manifest.json", core.MANIFEST_SHA)
        require(manifest["class_names"] == axis("ScanNet200")["class_names"], "r1 class axis differs from support manifest")
    else:
        if family == "hop3d":
            bank, identity, ref = loader.hop3d_snapshot(m.HOP, key, hop[key])
        else:
            bank, identity, ref = loader.dual_teacher_snapshot(m.DUAL_HISTORY.resolve(strict=True), r)
        require(ref is None and identity["role"] == "train_support" and identity["class_order"] == "base_first_native_local_indices"
                and identity["native_base_classes"] == 12, "not an authorized native support bank")
        x, y, rooms, _, k = loader.validate(bank)
        ids = bank["row_ids"]
    x, y, norms = core.validate(x, y, rooms, ids, k, 256)
    ids_bind = norm_identity(identity, r1)
    require((identity["shot"], identity["registration"], identity["row_alignment_and_label_whitelist_verified" if r1 else
            "row_alignment_and_whitelist_verified"]) == (5, r, True), "wrong snapshot identity")
    keep = core.train_mask(y, rooms, k)
    rec = indices[key]
    spectral = json.loads(read(spec_root / key / "summary.json", rec["summary_sha256"]))
    require(spectral["input"] == identity and spectral["holdout_split"]["held_out_position_sha256"] == m.ints_sha(np.flatnonzero(~keep))
            and spectral["classes"] == k and spectral["features"] == 256 and spectral["support_rows"] == len(y)
            and spectral["clip_norm"] == 4 and not spectral["query_accessed"], "E4 scope, holdout or clip mismatch")
    e4_candidate = spectral["candidate_archive"]
    require(e4_candidate["full_support"] and e4_candidate["full_draw_fixed_index"] == DRAW0 and e4_candidate["dtype"] == "<f8"
            and e4_candidate["shape"] == [256, k] and e4_candidate["checkpoint_sha256"] == ids_bind["encoder_sha256"]
            and e4_candidate["model_state_sha256"] == ids_bind["model_state_sha256"]
            and e4_candidate["sha256"] == rec["candidates_sha256"], "E4 candidate fit partition, axis or origin changed")
    if r1:
        evidence = missing_r1_support(m, core, x, y, rooms, norms, k, keep, identity, spectral, rec)
        evidence_sha = publish(out / R1_SUPPORT, encode(evidence))
    else:
        mr, mr_root = matrix[0][key], matrix[1]
        evidence_sha = mr["sha256"]
        evidence = json.loads(read(mr_root / mr["summary"], evidence_sha))
        require(evidence["status"] == "completed" and evidence["version"] == m.VERSION and evidence["formal_rounds"] == mr["rounds"]
                and evidence["scope"]["family"] == family and evidence["scope"]["key"] == key
                and evidence["scope"]["encoder_sha256"] == ids_bind["encoder_sha256"]
                and evidence["scope"]["support_seal_sha256"] == ids_bind["support_seal_sha256"]
                and evidence["clean_certificate"]["at_final"]["passes_predeclared_tol"], "sealed v2 matrix scope changed")
    require(evidence["holdout_split"] == spectral["holdout_split"]
            and evidence["training_positions_sha256"] == m.ints_sha(np.flatnonzero(keep))
            and evidence["E4_binding"]["spectral_summary_sha256"] == rec["summary_sha256"], "v2-to-E4 binding differs")
    clients = m.Clients(m.clip_features(x, norms), y, rooms, k)
    b = clients.bounds()
    e4_wmax = spectral["sensitivity"]["full"]["normalized_joint_L2_exact"] / math.sqrt(4.5)
    require(math.isclose(e4_wmax, b["max_public_slot_weight"], rel_tol=1e-12), "full support masses differ from E4")
    t = evidence["formal_rounds"]
    scope = evidence["scope"]["noise_scope_id"]
    weights, heads = {}, []
    for i, (eps, name) in enumerate(zip(EPS, HEADS)):
        noise = m.accountant(eps, b["l2_used"], t)
        rng = None if eps == "inf" else [rng_for(m, scope, i, DRAW0, full=True)]
        w = np.ascontiguousarray(fit(m, clients, t, noise["sigma"], rng)[:, 0, :], dtype="<f8")
        weights[name] = w
        heads.append({"array": name, "epsilon": eps, "draw_index": DRAW0, "calibration": noise,
                      "seed_coordinates": [m.NOISE_SEED, scope, FULL_ROLE, i, DRAW0] if rng else None,
                      "W_sha256_le_f64_C": sha(w.tobytes(order="C"))})
    final = clients.certificate(weights[HEADS[-1]])
    raw = io.BytesIO()
    np.savez(raw, **weights)
    data = raw.getvalue()
    sc = scope_name(family, key)
    meta = {"schema": SCHEMA, "status": "complete", "scope": sc, "family": family, "key": key, "dataset": identity["dataset"],
            "shot": 5, "registration": r, **ids_bind, "axis": axis(identity["dataset"]), "shape": [256, k], "dtype": "<f8",
            "fit_partition": "full_authorized_support", "fit_rows": len(y), "source_support_ordered_row_ids_sha256": m.ints_sha(ids),
            "outer_holdout_positions_sha256_for_v2_evidence_only": spectral["holdout_split"]["held_out_position_sha256"],
            "v2_support_sha256": evidence_sha, "formal_rounds": t, "matrix_script_sha256": MATRIX_SHA,
            "e4_spectral_summary_sha256": rec["summary_sha256"], "e4_full_candidates_reference_sha256": e4_candidate["sha256"],
            "e4_parity_verified": True, "version": m.VERSION, "support_only": True, "query_accessed": False,
            "support_tuning_repeated": r1, "feature_clip_l2": 4, "full_support_sensitivity": b,
            "noise_seed": m.NOISE_SEED, "noise_scope_id": scope, "heads": heads, "full_clean_certificate": final,
            "npz_sha256": sha(data), "npz_bytes": len(data), "score_contract": "FP64 raw_feat @ W, native class axis, no intercept/fusion",
            "fixed_rng_internal_experiment_not_DP_release": True}
    validate_npz(data, meta)
    folder = out / sc
    folder.mkdir(mode=0o700)
    publish(folder / "readouts.npz", data)
    sealed = publish(folder / "seal.json", encode(meta))
    verify_pack(folder, sealed)
    print(f"{sc}: 6 verified FP64 full-support W; T={t}, clean gap <= {final['objective_gap_upper_bound']:.3g}", flush=True)
    return {"key": key, "seal_sha256": sealed, "npz_sha256": meta["npz_sha256"], "rounds": t,
            "full_clean_gap_upper_bound": final["objective_gap_upper_bound"]}, evidence_sha if r1 else None


def check_future_scpp(path, expected):
    allowed = {SCPP_OCCUPANCY_STAGE / f"{key}_dual_support/result/seal.json": key for key in SCPP_PENDING}
    require(path in allowed and os.name != "nt", "expected an official new dual SCPP support seal on the private work disk")
    seal = json.loads(read(path, expected))
    ax = axis("ScanNet++")
    extra = seal["extra"]
    require(seal["key"] == allowed[path] and (seal["status"], seal["stage"]) == ("complete", "support")
            and extra["query_gt_loaded"] is False and extra["query_data_read"] is False
            and extra["class_names"] == ax["class_names"] and extra["raw_class_ids"] == ax["raw_class_ids"], "bad SCPP seal or axis")
    safe = module("support_dual_scpp", SCPP_LOADER_SHA)
    _, identity, ref = safe.load_e2_support(path.parent, expected)
    require(ref is None and identity["role"] == "train_support" and identity["row_alignment_and_whitelist_verified"],
            "SCPP support whitelist validation failed")
    print(json.dumps({"status": "validated_only", "scope": allowed[path], "support_seal_sha256": expected,
                      "candidate_written": False, "requires_new_matched_E4_and_v2_evidence": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--family", choices=("hop3d", "dual"))
    mode.add_argument("--verify", type=Path, help="read-only verify a candidate directory using its external batch SHA")
    mode.add_argument("--check-scpp-seal", type=Path, help="future support-seal validation only, no fitting")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sha256")
    a = parser.parse_args()
    if not a.family:
        require(a.out is None and a.sha256, "verification requires the external SHA-256")
        with threadpool_limits(2):
            if a.verify:
                scopes, n = verify_batch(a.verify.resolve(strict=True), a.sha256)
                print(f"Verified scopes={scopes}, W={n}, SHA-256 {a.sha256}")
            else:
                check_future_scpp(a.check_scpp_seal, a.sha256)
        return
    require(a.out is not None and a.sha256 is None, "export requires a fresh --out")
    out = a.out.resolve()
    require(out.parent == HERE and not (a.out.exists() or a.out.is_symlink()), "refusing old or out-of-lane path")
    if a.family == "hop3d":
        require(HERE.parent == OWNER and HERE.name.startswith(PREFIX) and HERE.stat().st_mode & 0o077 == 0,
                "HOP3D export must run in the fresh private /chencen005 lane")
    else:
        require(out.name.startswith("dp_fedavg_export_dual_"), "expected the new dual evidence lane")
    m = module("dp_fedavg_matrix", MATRIX_SHA)
    core, loader = m.module("dp_readout", m.CORE_SHA), m.module("fed_baselines", m.LOADER_SHA)
    require((m.EPS, m.REPS, m.CLIP, m.DELTA, core.CANDIDATE_DRAW) == (EPS, 16, 4, 1e-5, DRAW0), "frozen protocol changed")
    root, root_sha = MATRIX_SEALS[a.family]
    prior = json.loads(read(root / "batch_seal.json", root_sha))
    require(prior["status"] == "completed" and prior["family"] == a.family and prior["software"]["script_sha256"] == MATRIX_SHA
            and prior["protocol"] == json.loads(encode(m.protocol())), "wrong frozen matrix protocol")
    matrix = ({r["key"]: r for r in prior["records"]}, root)
    spec_root, spec_sha = m.SPECTRAL_ROOTS[a.family]
    spec = json.loads(read(spec_root / "batch_seal.json", spec_sha))
    indices = {r["key"]: r for r in spec["records"]}
    keys = expected_keys(a.family)
    require(spec["status"] == "complete" and spec["no_query"] and spec["family"] == a.family and set(indices) == set(keys)
            and set(matrix[0]) == set(keys if a.family == "hop3d" else keys[1:]), "incomplete E4 or old v2 scope inventory")
    os.umask(0o077)
    with threadpool_limits(2):
        pools = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
        require(pools and max(pools) <= 2, "CPU BLAS cap not verified")
        if a.family == "dual":
            for f, digest in m.R1_FROZEN.items():
                read(HERE / f, digest)
        hop = loader.hop3d_report(m.HOP) if a.family == "hop3d" else None
        out.mkdir(mode=0o700)
        records, r1_sha = [], None
        for key in keys:
            row, evidence = export_scope(a.family, key, m, core, loader, hop, out, matrix, spec_root, indices)
            records.append(row)
            r1_sha = evidence or r1_sha
        if a.family == "dual":
            for f, digest in m.R1_FROZEN.items():
                read(HERE / f, digest)
        batch = {"schema": SCHEMA, "status": "complete", "family": a.family, "records": records,
                 "matrix_script_sha256": MATRIX_SHA, "exporter_sha256": sha(Path(__file__).read_bytes()),
                 "frozen_matrix_batch_sha256": root_sha, "E4_batch_seal_sha256": spec_sha,
                 "additional_r1_v2_support_sha256": r1_sha, "only_candidate_draw": DRAW0, "gpu_used": False,
                 "query_accessed": False, "BLAS_threads_observed": pools, "numpy": np.__version__,
                 "python": sys.version.split()[0], "fixed_seed_internal_only": True,
                 "dual_scpp": {"keys": SCPP_PENDING, "status": "no_candidate_exported", "entry": "--check-scpp-seal --sha256"}}
        digest = publish(out / "batch_seal.json", encode(batch))
        count, weights = verify_batch(out, digest)
        print(f"{a.family}: {count} scopes, {weights} W; batch SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
