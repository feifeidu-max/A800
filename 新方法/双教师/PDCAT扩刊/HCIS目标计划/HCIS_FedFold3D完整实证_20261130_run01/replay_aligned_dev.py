"""Independent E4/E5 D12 development prediction, never ground-truth scoring."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
import types

if __name__ == "__main__" and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use Python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "2"

import numpy as np

HERE = Path(__file__).resolve().parent
HOME = Path("/chencen005/users/duqifei")
OUT = HOME / "HCIS_FedFold3D_sc200_k5r1_d12_aligned_replay_20261130_run01"
E5 = HOME / "hcis_fedfold_full_site_e5_readouts_20261130_xp3yrgIS/dualteacher_sc200_k5_r1"
E5_SHA = "ca50ed696056a9c7a17e653baf5dd3e8d7152756e2f1821956e8c8412b69f973"
E5_SEAL = "0b86e0a6634db4d43dd933542fc394e7065b5763404fa9a11537b776318f9d0d"
E5_REPORT = "site_e5_dual_sc200_k5_r1.json"
AXES = "d2ca1a0874d2ca8a6411faa4b9fca9c7fedd59c359a4f25ecea6572b9433f06b"
SPECTRAL = "e4_spectral_damping_dual_20261130_run01/sc200_k5_r1/"
INPUTS = {
    "replay_dev_readouts.py": "bb49ac25f6102f021873a181f6dab7de4cf024617944df2225cce4e61da81550",
    "dp_real.json": "aa11ed9cc29577157f6b1742a7c15bc59e3cd2e77d12d01d7c0ea55599661968",
    "dp_candidates.npz": "e8b9e2721e08de3d374408a167c4bc2a49898b1e78b3f63f125990cfec907a21",
    SPECTRAL + "summary.json": "86c42c64e72876769ba9708127263bf691f0321ed3e64a11c0a0ab066859500d",
    SPECTRAL + "dp_spectral_candidates.npz": "8d6aaf0d53e2d015f25deb07f2584fac63e16043c07f0a6b9248cb0d99271ece",
    E5_REPORT: "33df73989c7d9545f35f395368f1cc38965b89ebff5f752461ff3b4e0c6aef39",
}
D, K = 256, 57
SITE_METHODS = ("raw_sgca", "median_psd", "trimmed_psd", "loso_ce_mad")
SITE_NAMES = tuple("e5__site__" + a + "__" + m for a in
                   ("clean", *(f"{kind}__p{p}" for kind in ("semantic_near", "uniform_label") for p in (10, 20, 30, 40)))
                   for m in SITE_METHODS)
SPECTRAL_NAMES = tuple(f"W_eps{e}_spectral_damping" for e in ("inf", "0p5", "1", "2", "5", "10"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def input_bytes(name):
    data = globals()["STREAM_INPUTS"][name] if "STREAM_INPUTS" in globals() else (HERE / name).read_bytes()
    require(sha(data) == INPUTS[name], f"candidate/evidence SHA mismatch: {name}")
    return data


def cache_reader():
    core = types.ModuleType("sealed_d12_cache_reader")
    core.__file__ = str(HERE / "replay_dev_readouts.py")
    exec(compile(input_bytes("replay_dev_readouts.py"), core.__file__, "exec"), core.__dict__)
    return core


def load_w(name, keys, checks):
    with np.load(io.BytesIO(input_bytes(name)), allow_pickle=False, max_header_size=4096) as z:
        require(tuple(z.files) == keys and set(checks) == set(keys), "unexpected E4 weights axis")
        out = {k: z[k] for k in keys}
    require(all(w.shape == (D, K) and w.dtype == np.dtype("<f8") and np.isfinite(w).all()
                and sha(w.tobytes(order="C")) == checks[k] for k, w in out.items()), "invalid E4 FP64 W")
    return out


def load_e4(core):
    old, new = (json.loads(input_bytes(k)) for k in ("dp_real.json", SPECTRAL + "summary.json"))
    original, spectral = old["candidate_archive"], new["candidate_archive"]
    require(old["status"] == "completed" and old["protocol"]["query_accessed"] is False
            and new["status"] == "complete" and new["query_accessed"] is False and new["kappa"] == 1.0
            and old["input"]["checkpoint_sha256_from_seal_not_loaded"] == spectral["checkpoint_sha256"] == core.CHECKPOINT
            and old["input"]["model_state_sha256_from_seal"] == spectral["model_state_sha256"] == core.STATE
            and old["input"]["registration"] == new["input"]["registration"] == 1
            and old["input"]["shot"] == new["input"]["shot"] == 5
            and old["input"]["dataset"] == new["input"]["dataset"] == "ScanNet200"
            and original["weights_are_full_support"] and spectral["full_support"]
            and original["finite_epsilon_candidate_draw_index"] == spectral["full_draw_fixed_index"] == 0
            and old["protocol"]["noise_plan"] == new["privacy"]["noise_plan"]
            and all(all(err == 0.0 for err in row["full_baseline_relative_W_error"].values())
                    for row in new["legacy_comparator_parity"])
            and original["sha256"] == INPUTS["dp_candidates.npz"]
            and spectral["sha256"] == INPUTS[SPECTRAL + "dp_spectral_candidates.npz"], "r1 E4 candidate binding mismatch")
    a = load_w("dp_candidates.npz", core.E4_NAMES, original["weight_sha256_le_float64_C_order"])
    b = load_w(SPECTRAL + "dp_spectral_candidates.npz", SPECTRAL_NAMES, spectral["weights_sha256_le_float64_C_order"])
    require(np.array_equal(a["W_epsinf_clip_only"], b["W_epsinf_spectral_damping"]), "infinite-epsilon control differs")
    return {"e4__" + k: w for k, w in (a | b).items()}, old["protocol"]["noise_plan"]


def load_e5(core):
    evidence = json.loads(input_bytes(E5_REPORT))
    require(evidence["status"] == "complete" and evidence["query_or_checkpoint_accessed"] is False
            and len(evidence["rows"]) == 1, "E5 evidence is not the authorized r1 support run")
    report = evidence["rows"][0]
    ref, site_path = report["heads"], E5 / "readouts.npz"
    require(ref["npz_sha256"] == E5_SHA and ref["seal_sha256"] == E5_SEAL and ref["shape"] == [36, D, K]
            and ref["path"] == str(site_path), "E5 ledger does not bind the requested pack")
    seal = core.tagged_json(E5 / "seal.json", E5_SEAL)
    require(seal["status"] == "complete" and seal["npz_sha256"] == E5_SHA and seal["shape"] == [36, D, K]
            and tuple(r["name"] for r in seal["heads"]) == SITE_NAMES, "E5 remote head seal differs")
    path = core.trusted_path(site_path)
    require(0 < path.stat().st_size == seal["npz_bytes"] <= 8 * 1024**2, "E5 payload size differs")
    raw = path.read_bytes()
    require(sha(raw) == E5_SHA, "E5 remote pack SHA mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=4096) as z:
        require(set(z.files) == {"schema", "metadata", "name", "W", "bias", "class_valid", "temperature", "alpha"}
                and z["schema"].item() == "hcis_fedfold_extra_readouts_v1" and tuple(z["name"].tolist()) == SITE_NAMES,
                "E5 pack schema or ordered arms differ")
        meta = json.loads(z["metadata"].item())
        w, bias, valid, t, a = (z[k] for k in ("W", "bias", "class_valid", "temperature", "alpha"))
    require(meta == seal["scope"] and all(meta[k] == v for k, v in report["scope"].items())
            and meta["source_support_matrix_sha256"] == report["source_support_matrix_sha256"]
            and tuple(meta[k] for k in ("dataset", "shot", "registration", "encoder_sha256", "model_state_sha256",
                                       "local_classes", "class_order", "support_only", "query_accessed")) ==
            ("ScanNet200", 5, 1, core.CHECKPOINT, core.STATE, K, "frozen checkpoint native local indices [0,K)", True, False)
            and report["scope"]["scope"] == "dualteacher_sc200_k5_r1", "E5 checkpoint or training-only role differs")
    require(w.shape == (36, D, K) and bias.shape == valid.shape == (36, K) and t.shape == a.shape == (36,)
            and all(v.dtype == np.dtype("<f8") and np.isfinite(v).all() for v in (w, bias, t, a))
            and valid.dtype == np.dtype("bool") and valid.all() and (bias == 0).all()
            and (t == 1).all() and (a == 1).all(), "E5 pure readout contract differs")
    require(all(sha(v.tobytes(order="C")) == entry["W_sha256_fp64_le"] for v, entry in zip(w, seal["heads"])),
            "E5 W does not match the sealed per-head digest")
    return dict(zip(SITE_NAMES, w))


def predict(x, p0, e4, e5, block):
    result = np.empty((1 + len(e4) + len(e5), len(x)), dtype=np.uint8)
    for lo in range(0, len(x), block):
        span = slice(lo, min(lo + block, len(x)))
        raw, src = np.asarray(x[span], dtype=np.float64, order="C"), p0[span]
        require(np.isfinite(raw).all() and np.isfinite(src).all() and ((0 <= src) & (src <= 1)).all()
                and np.allclose(src.sum(axis=1, dtype=np.float64), 1., rtol=0, atol=1e-5), "invalid raw or source P0")
        result[0, span] = src.argmax(axis=1)
        for i, w in enumerate(e4.values(), 1):
            score = raw @ w
            require(np.isfinite(score).all(), "nonfinite E4 scores")
            result[i, span] = score.argmax(axis=1)
        good = np.any(raw != 0.0, axis=1)
        valid_raw = raw if good.all() else raw[good]
        for i, w in enumerate(e5.values(), 1 + len(e4)):
            result[i, span] = result[0, span]
            if len(valid_raw):
                score = valid_raw @ w
                require(np.isfinite(score).all(), "nonfinite E5 scores")
                # Same pure T=1 probability rule as the matrix scorer; zero vectors retain P0.
                score -= score.max(axis=1, keepdims=True)
                np.exp(score, out=score)
                score /= score.sum(axis=1, keepdims=True)
                result[i, span][good] = score.argmax(axis=1)
    return result


def replay(out, core, e4, e5, noise_plan, code_sha):
    wall, cpu = perf_counter(), process_time()
    records = core.read_dump()
    axis = [[r["scene"], r["points"]] for r in records]
    require(len(axis) == 12 and sha(json.dumps(axis, separators=(",", ":")).encode("ascii")) == AXES,
            "frozen D12 original-point axis changed")
    branches = ["source_p0", *e4, *e5]
    require(len(branches) == len(set(branches)) == 55, "the predeclared head axis must have 55 branches")
    require(out == OUT and HOME.resolve(strict=True) == HOME, "use only the bound fresh replay directory")
    out.mkdir(mode=0o700, exist_ok=False)
    pred_dir = out / "predictions"
    written, rows, point_sha, timing = [], [], {}, {}
    try:
        pred_dir.mkdir(mode=0o700)
        for record in records:
            t = perf_counter()
            scene, n = record["scene"], record["points"]
            x, p0, point_sha[scene] = core.load_scene(record)
            loaded = perf_counter()
            yhat = predict(x, p0, e4, e5, core.BLOCK)
            require(np.array_equal(yhat[branches.index("e4__W_epsinf_clip_only")],
                                   yhat[branches.index("e4__W_epsinf_spectral_damping")]), "infinite control prediction differs")
            inferred = perf_counter()
            buf, path = memoryview(yhat).cast("B"), pred_dir / (scene + ".bin")
            digest = sha(buf)
            with path.open("xb") as f:
                written.append(path)
                f.write(buf)
            with path.open("rb") as f:
                require(path.stat().st_size == len(branches) * n and core.stream_sha(f) == digest,
                        "prediction file byte count or SHA mismatch")
            rows.append({"scene": scene, "points": n, "sha256": digest})
            timing[scene] = {"cache_wall_seconds": loaded - t, "score_wall_seconds": inferred - loaded,
                             "write_verify_wall_seconds": perf_counter() - inferred}
            del x, p0, yhat, buf
            print(f"sealed row {len(rows)}/12: {scene}, {n} points", flush=True)
        require(core.read_dump() == records, "the bound cache metadata changed during replay")
        payload = {"schema": "hcis_fedfold_sc200_d12_prediction_seal_v1", "status": "sealed", "query_labels_read": False,
                   "checkpoint_sha256": core.CHECKPOINT, "model_state_sha256": core.STATE, "dataset": "ScanNet200",
                   "shot": 5, "registration": 1, "scope": "d12_development_only_not_full_query", "num_classes": K,
                   "branches": branches, "rows": rows, "axes_sha256": AXES, "layout": "uint8 C-order B x N",
                   "cache": str(core.CACHE), "cache_manifest_sha256": core.MANIFEST, "cache_seal_sha256": core.DUMP_SEAL,
                   "point_id_sha256_le_int64": point_sha, "total_points": sum(r["points"] for r in rows),
                   "input_candidate_sha256": {**INPUTS, str(E5 / "readouts.npz"): E5_SHA, str(E5 / "seal.json"): E5_SEAL},
                   "script_sha256": code_sha, "e4_rule": "argmax(raw float64 @ W), candidate draw 0", "e4_noise_plan": noise_plan,
                   "e5_rule": "T=1 alpha=1, all classes, zero bias, P0 fallback only on zero raw vectors",
                   "features_or_scores_written": False, "gpu_used": False,
                   "runtime": {"device": "CPU", "CUDA_VISIBLE_DEVICES": "", "blas_threads_requested": 2,
                               "python": sys.version.split()[0], "numpy": np.__version__, "isolated": bool(sys.flags.isolated),
                               "no_bytecode": sys.dont_write_bytecode, "wall_seconds": perf_counter() - wall,
                               "process_cpu_seconds": process_time() - cpu, "per_scene": timing}}
        payload["prediction_bytes"] = len(branches) * payload["total_points"]
        data = json.dumps(payload, indent=2, allow_nan=False).encode("ascii") + bytes([10])
        seal = out / "prediction_seal.json"
        with seal.open("xb") as f:
            written.append(seal)
            f.write(data)
        require(seal.read_bytes() == data, "seal readback failed")
    except BaseException:
        for path in reversed(written):
            path.unlink()
        if pred_dir.is_dir():
            pred_dir.rmdir()
        out.rmdir()
        raise
    print(json.dumps({"output": str(out), "seal_sha256": sha(data), "scenes": len(rows), "branches": len(branches),
                      "points": payload["total_points"], "bytes": payload["prediction_bytes"],
                      "wall_seconds": payload["runtime"]["wall_seconds"]}), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    core = cache_reader()
    e4, noise_plan = load_e4(core)
    e5 = load_e5(core)
    code_sha = globals().get("STREAM_SCRIPT_SHA256") or sha(Path(__file__).read_bytes())
    replay(args.out, core, e4, e5, noise_plan, code_sha)


if __name__ == "__main__":
    main()
