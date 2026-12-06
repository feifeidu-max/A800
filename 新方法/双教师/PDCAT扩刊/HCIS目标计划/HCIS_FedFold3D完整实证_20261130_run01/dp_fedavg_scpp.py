"""Run one sealed Dual ScanNet++ support registration with frozen DP-FedAvg v2.

Requires python -I -B. No checkpoint, query, GPU, job queue or backbone entry.
`--support <official result dir> --seal <external sha256> --out <fresh directory>`.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType

if not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
USER = Path("/chencen005/users/duqifei")
STAGE = USER / "hcis_fedfold_full_20261130_run01.k27jyP"
PREFIX = "HCIS_fedfold3d_dp_fedavg_scpp_"
KEYS = tuple(f"scpp_k5_r{i}" for i in range(1, 6))
EXPORT_SHA = "3828b775dd730fe59e7787e5cfbb08349853ce3e3e25d7f979a9ed5fc1db98a8"
SPECTRAL_SHA = "a3e76e1c05bda4afad5c804b71e3b547b02a55d00fe2ac83b55b36230d506985"
R1_SHA = "ec4a433fba54ae93902a449e9766bba2181d67be82685f404594b5b4644ed925"
R1_FIT_SHA = "dd4983961308094d88d4b687661bb8b6806695b1ffbeedfb9aebd1def73fe20b"
R1_ALIGNED_SHA = "7a1bf1e2040afa19c711e46b38ace9e2fbed28000f0b3e5ad0b47539537a072e"
R1_HOLDOUT = "d41f95bc55550d4ec6dcaa4f5da5955c16767f8d46f4dc5015767d427738b4d1"
SCHEMA = "hcis_e4_dp_fedavg_dual_scpp_v2_single"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def exporter():
    path = HERE / "dp_fedavg_export.py"
    raw = path.read_bytes()
    need(path.resolve(strict=True) == path and hashlib.sha256(raw).hexdigest() == EXPORT_SHA, "wrong FP64 exporter")
    mod = ModuleType("frozen_fedavg_export")
    mod.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), mod.__dict__)
    return mod


def r1_reference(ex, identity, core_sha):
    orig = STAGE / "scpp_dual_fit_cpu_r1_a1" / KEYS[0]
    aligned = STAGE / "scpp_dual_fit_aligned_r1_a1" / KEYS[0]
    fit_path, aln_path = orig / "fit_seal.json", aligned / "aligned_seal.json"
    fit = json.loads(ex.read(fit_path, R1_FIT_SHA))
    with_aligned = json.loads(ex.read(aln_path, R1_ALIGNED_SHA))
    need(fit["key"] == KEYS[0] and fit["status"] == with_aligned["status"] == "complete"
         and fit["support_seal_sha256"] == with_aligned["parent_support_sha256"] == identity["seal_sha256"] == R1_SHA
         and fit["query_accessed"] is with_aligned["query_accessed"] is False
         and with_aligned["parent_fit_seal"] == {"path": str(fit_path), "sha256": R1_FIT_SHA}
         and with_aligned["code_sha256"]["dp_spectral_damping.py"] == SPECTRAL_SHA,
         "original and aligned E4 seals do not bind this support")
    scope = with_aligned["scope"]
    need(scope["scope"] == "dualteacher_" + KEYS[0] and all(scope[f] == identity[f] for f in (
        "encoder_sha256", "model_state_sha256")), "aligned encoder/state mismatch")
    p, s = fit["files"]["e4_summary"], with_aligned["evidence"]["spectral"]
    need(Path(p["path"]) == orig / "e4/summary.json" and Path(s["path"]) == aligned / "e4_spectral.json",
         "E4 evidence was redirected")
    old = json.loads(ex.read(Path(p["path"]), p["sha256"]))
    spectral = json.loads(ex.read(Path(s["path"]), s["sha256"]))
    need(old["status"] == "completed" and old["no_query_data"] is True and old["mechanism_sha256"] == core_sha
         and all(old["input"].get(k) == v for k, v in identity.items()) and old["holdout_split"] == spectral["holdout_split"],
         "old E4 is not the same authorized support split")
    for a, b in zip(old["finite_epsilon_sweep"], spectral["finite_epsilon"]):
        need(a["epsilon"] == b["epsilon"] and len(a["holdout"]["draws"]) == len(b["draws"]) == 16, "old E4 budget grid mismatch")
        for d, e in zip(a["holdout"]["draws"], b["draws"]):
            need(d["draw_index"] == e["draw_index"] and all(abs(e["heldout"][arm][metric] - v) < 1e-12
                for arm in ("naive", "second_order") for metric, v in d[arm + "_held_out_support"].items()),
                "aligned E4 does not reproduce older draw metrics")
    return spectral, {"mode": "existing_real_e4", "original_fit_seal_sha256": R1_FIT_SHA,
                      "aligned_seal_sha256": R1_ALIGNED_SHA, "e4_original_summary_sha256": p["sha256"],
                      "e4_spectral_summary_sha256": s["sha256"]}


def paired_reference(ex, m, core, key, x, y, rooms, ids, identity):
    if key == KEYS[0]:
        return r1_reference(ex, identity, m.CORE_SHA)
    spectral = ex.module("dp_spectral_damping", SPECTRAL_SHA)
    _, old = core.evaluate(x, y, rooms, ids, identity, None, None, 30, 256)
    _, aligned = spectral.run_scope(core, (x, y, rooms, ids, identity, 30), old, None, False)
    return aligned, {"mode": "fresh_same_bank_support_only_e4", "e4_original_summary_sha256": ex.sha(ex.encode(old)),
                     "e4_spectral_summary_sha256": ex.sha(ex.encode(aligned)), "spectral_code_sha256": SPECTRAL_SHA}


def fit_scope(ex, m, core, key, bank, identity, out):
    x, y, rooms, ids = (bank[k] for k in ("features", "labels", "rooms", "row_ids"))
    x, y, norms = core.validate(x, y, rooms, ids, 30, 256)
    keep = core.train_mask(y, rooms, 30)
    if key == KEYS[0]:
        need((len(y), len(np.unique(rooms)), int(keep.sum())) == (3682, 83, 2945)
             and m.ints_sha(np.flatnonzero(~keep)) == R1_HOLDOUT, "wrong r1 support bank or split")
    xf = m.clip_features(x[keep], norms[keep])
    t, dev = m.pick_rounds(xf, x[keep], y[keep], rooms[keep], 30, np.flatnonzero(keep))
    clients = m.Clients(xf, y[keep], rooms[keep], 30)
    clean = ex.fit(m, clients, t)[:, 0, :]
    certificate, bound = clients.certificate(clean), clients.bounds()
    checks = []
    for w in (np.zeros_like(clean), clean):
        check = clients.audit_aggregate(w)
        check.pop("explicit")
        check["replacement_observed_over_bound"] = m.recheck_sensitivity(clients, w)
        checks.append(check)
    spec, link = paired_reference(ex, m, core, key, x, y, rooms, ids, identity)
    view = dict(spec, key=key, family="dual", original_e4_core_sha256=m.CORE_SHA,
                legacy_support_evidence_sha256=link["e4_original_summary_sha256"])
    split, comparisons, _ = m.import_e4("dual", key, view, {"summary_sha256": link["e4_spectral_summary_sha256"]},
                                        core, x, y, rooms, 30, keep, identity)
    full = m.Clients(m.clip_features(x, norms), y, rooms, 30)
    full_bound = full.bounds()
    for kind, limits in (("full", full_bound), ("holdout_training", bound)):
        q = spec["sensitivity"][kind]["normalized_joint_L2_exact"] / math.sqrt(4.5)
        need(math.isclose(q, limits["max_public_slot_weight"], rel_tol=1e-12), "E4 slot weight conditioning differs")
    xt, yt = x[~keep], y[~keep]
    clean_score = m.score(xt, yt, clean, 30)
    print(json.dumps({"key": key, "stage": "matched_support_clean", "rounds": t, "top1": clean_score["top1"],
                      "macro_top1": clean_score["macro_top1_observed_classes"], "clean_certificate": certificate}), flush=True)
    rows, weights, heads = [], {}, []
    scale = float(np.linalg.norm(clean))
    need(scale > 0, "zero clean head")
    scope = 110 + int(key[-1])
    for i, (eps, head) in enumerate(zip(m.EPS, ex.HEADS)):
        account = m.accountant(eps, bound["l2_used"], t)
        candidates = [clean]
        if eps != "inf":
            candidates = []
            for start in range(0, m.REPS, m.PACK):
                rng = [ex.rng_for(m, scope, i, j, full=False) for j in range(start, min(m.REPS, start + m.PACK))]
                w = ex.fit(m, clients, t, account["sigma"], rng)
                candidates.extend(w[:, j, :] for j in range(w.shape[1]))
        scores = [m.score(xt, yt, w, 30) for w in candidates]
        errors = [float(np.linalg.norm(w - clean)) / scale for w in candidates]
        rows.append({"epsilon": eps, "accountant": account, **comparisons[eps], "dp_fedavg_v2": {
            "draw_count": len(candidates), "metrics": {f: m.describe([s[f] for s in scores]) for f in m.METRICS},
            "relative_W_error_vs_own_clean": m.describe(errors), "relative_W_rmse": math.sqrt(float(np.mean(np.square(errors)))),
            "relative_W_error_of_draw_mean": float(np.linalg.norm(np.mean(candidates, axis=0) - clean)) / scale,
            "relative_W_MC_SE_of_draw_mean": float(np.linalg.norm(np.std(candidates, axis=0, ddof=1))) / (scale * math.sqrt(m.REPS))
            if eps != "inf" else None}})
        cal = m.accountant(eps, full_bound["l2_used"], t)
        rng = None if eps == "inf" else [ex.rng_for(m, scope, i, ex.DRAW0, full=True)]
        w = np.ascontiguousarray(ex.fit(m, full, t, cal["sigma"], rng)[:, 0, :], dtype="<f8")
        weights[head] = w
        heads.append({"array": head, "epsilon": eps, "draw_index": ex.DRAW0, "calibration": cal,
                      "seed_coordinates": [m.NOISE_SEED, scope, ex.FULL_ROLE, i, ex.DRAW0] if rng else None,
                      "W_sha256_le_f64_C": ex.sha(w.tobytes(order="C"))})
    evidence = {"schema": SCHEMA, "status": "completed", "scope": "dualteacher_" + key, "support_rows": len(y),
                "support_rooms": len(np.unique(rooms)), "support_seal_sha256": identity["seal_sha256"],
                "holdout_split": split, "training_positions_sha256": m.ints_sha(np.flatnonzero(keep)), "E4_binding": link,
                "formal_rounds": t, "development": dev, "clean_certificate": certificate,
                "sensitivity": bound, "sensitivity_revalidation": checks, "comparison": rows,
                "frozen_v2_protocol": m.protocol(), "query_accessed": False, "gpu_used": False}
    result = ex.publish(out / "support_v2.json", ex.encode(evidence))
    data = io.BytesIO()
    np.savez(data, **weights)
    payload = data.getvalue()
    folder = out / ("dualteacher_" + key)
    folder.mkdir(mode=0o700)
    meta = {"schema": ex.SCHEMA, "status": "complete", "scope": folder.name, "family": "dual", "key": key,
            "dataset": "ScanNet++", "shot": 5, "registration": int(key[-1]), **ex.norm_identity(identity, False),
            "axis": ex.axis("ScanNet++"), "shape": [256, 30], "dtype": "<f8", "support_only": True,
            "fit_partition": "full_authorized_support", "fit_rows": len(y),
            "ordered_support_string_ids_sha256": ex.sha(ex.encode(ids.tolist())),
            "matrix_script_sha256": ex.MATRIX_SHA, "e4_parity_verified": True, **link,
            "outer_holdout_positions_sha256_for_v2_evidence_only": split["held_out_position_sha256"],
            "v2_support_sha256": result, "formal_rounds": t, "version": m.VERSION, "feature_clip_l2": m.CLIP,
            "noise_seed": m.NOISE_SEED, "noise_scope_id": scope, "heads": heads, "full_support_sensitivity": full_bound,
            "full_clean_certificate": full.certificate(weights[ex.HEADS[-1]]),
            "npz_sha256": ex.sha(payload), "npz_bytes": len(payload), "query_accessed": False,
            "score_contract": "FP64 raw_feat @ W, native class axis, no intercept/fusion",
            "fixed_rng_internal_experiment_not_DP_release": True}
    ex.validate_npz(payload, meta)
    ex.publish(folder / "readouts.npz", payload)
    sealed = ex.publish(folder / "seal.json", ex.encode(meta))
    return evidence, {"scope": folder.name, "metadata_sha256": sealed, "readouts_sha256": meta["npz_sha256"],
                      "support_v2_sha256": result}


def verify(ex, folder, expected):
    seal = json.loads(ex.read(folder / "completed.json", expected))
    prod = seal["artifacts"]
    need(seal["status"] == "complete" and seal["schema"] == SCHEMA and seal["key"] in KEYS
         and prod["scope"] == "dualteacher_" + seal["key"] and not seal["query_accessed"], "invalid SCPP batch")
    need({p.name for p in folder.iterdir()} == {"completed.json", "support_v2.json", prod["scope"]}, "unexpected output files")
    report = json.loads(ex.read(folder / "support_v2.json", prod["support_v2_sha256"]))
    pack = ex.verify_pack(folder / prod["scope"], prod["metadata_sha256"])
    need(report["status"] == "completed" and [v["dp_fedavg_v2"]["draw_count"] for v in report["comparison"]] == [16] * 5 + [1]
         and pack["npz_sha256"] == prod["readouts_sha256"] and pack["v2_support_sha256"] == prod["support_v2_sha256"]
         and pack["support_seal_sha256"] == report["support_seal_sha256"] == seal["support_seal_sha256"],
         "support evidence and six candidates do not agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--support", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--seal", required=True, help="external SHA-256 of support seal or completion seal")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    ex = exporter()
    if a.verify:
        need(a.out is None, "verification never writes")
        with threadpool_limits(2):
            verify(ex, a.verify.resolve(strict=True), a.seal)
        print("Verified six candidates and support evidence", flush=True)
        return
    allowed = {STAGE / f"{key}_dual_support/result": key for key in KEYS}
    need(a.support in allowed and a.out is not None and HERE.parent == USER and HERE.name.startswith(PREFIX)
         and HERE.stat().st_mode & 0o077 == 0, "use official support and a new private /chencen005 lane")
    out = a.out.resolve()
    need(out.parent == HERE and not (a.out.exists() or a.out.is_symlink()), "output must be fresh and private")
    key = allowed[a.support]
    if key == KEYS[0]:
        need(a.seal == R1_SHA, "wrong registered r1 seal")
    raw = json.loads(ex.read(a.support / "seal.json", a.seal))
    axis = ex.axis("ScanNet++")
    need(raw["key"] == key and raw["status"] == "complete" and raw["stage"] == "support"
         and raw["extra"]["class_names"] == axis["class_names"] and raw["extra"]["raw_class_ids"] == axis["raw_class_ids"],
         "unapproved support role or native class axis")
    m, loader = ex.module("dp_fedavg_matrix", ex.MATRIX_SHA), ex.module("support_dual_scpp", ex.SCPP_LOADER_SHA)
    core = m.module("dp_readout", m.CORE_SHA)
    need((m.EPS, m.DELTA, m.CLIP, m.REPS) == (ex.EPS, 1e-5, 4, 16), "frozen protocol changed")
    os.umask(0o077)
    start = perf_counter()
    with threadpool_limits(2):
        pools = [j["num_threads"] for j in threadpool_info() if j["user_api"] == "blas"]
        need(pools and max(pools) <= 2, "BLAS cap not verified")
        bank, identity, ref = loader.load_e2_support(a.support, a.seal)
        need(ref is None and identity["role"] == "train_support" and identity["row_alignment_and_whitelist_verified"]
             and (identity["dataset"], identity["registration"], identity["shot"]) == ("ScanNet++", int(key[-1]), 5),
             "not sealed SCPP train support")
        out.mkdir(mode=0o700)
        result, artifacts = fit_scope(ex, m, core, key, bank, identity, out)
        need("torch" not in sys.modules, "no Torch/backbone may load")
        ex.read(a.support / "seal.json", a.seal)
        complete = {"schema": SCHEMA, "status": "complete", "key": key, "support_seal_sha256": a.seal,
                    "script_sha256": ex.sha(Path(__file__).read_bytes()), "exporter_sha256": EXPORT_SHA,
                    "matrix_script_sha256": ex.MATRIX_SHA, "e4_core_sha256": m.CORE_SHA, "artifacts": artifacts,
                    "clean_certified": result["clean_certificate"]["passes_predeclared_tol"], "query_accessed": False,
                    "gpu_used": False, "BLAS_threads": pools, "wall_seconds": perf_counter() - start}
        digest = ex.publish(out / "completed.json", ex.encode(complete))
        verify(ex, out, digest)
        print(json.dumps({"completed": str(out / "completed.json"), "sha256": digest, **artifacts}), flush=True)


if __name__ == "__main__":
    main()
