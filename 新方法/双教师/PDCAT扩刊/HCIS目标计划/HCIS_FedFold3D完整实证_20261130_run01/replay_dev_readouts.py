"""Replay the frozen ScanNet200 k5r1 D12 cache on CPU, without scoring."""

import argparse
import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter, process_time
import types
import zipfile

if __name__ == "__main__" and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use Python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for env in THREADS:
    os.environ[env] = "2"

import numpy as np


HOME = Path("/chencen005/users/duqifei")
CACHE = HOME / "work2_anchor_readout_20261111_v1/runs/sc200_k5_r1_dump_s20261106_a2"
CHECKPOINT = "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65"
STATE = "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b"
DUMP_SEAL = "13241e2e45b4a0d8e3edd5c5b9da2c5132863bb508dd277ab678cd91e5039b95"
MANIFEST = "b7832195df4115f43573a5e6d1244047f7c46a1c131cb7086b3f2b985e2e4045"
FROZEN_LIST = "b41b3d5f64d58b833285efbdf8dc804964f0d34ab958d82065e6910855a211d7"
SCENES = (("scene0633_00", 101007), ("scene0633_01", 99171), ("scene0701_00", 73550),
          ("scene0701_01", 77206), ("scene0701_02", 110945), ("scene0578_00", 147607),
          ("scene0578_01", 114840), ("scene0578_02", 128553), ("scene0389_00", 201003),
          ("scene0651_00", 88450), ("scene0651_01", 79213), ("scene0651_02", 124048))
E2_NAMES = ("sgca_central", "sgca_archived_mix", "central_uniform_ridge") + tuple(
    f"{t}__{m}" for t in ("iid", "dirichlet_b01", "dirichlet_b05", "one_room")
    for m in ("sgca", "local_only", "fedavg", "fedprox", "fedproto"))
E4_NAMES = ("W_epsinf_clip_only", "W_unclipped_probe_reference") + tuple(
    f"W_eps{e}_{m}" for e in ("0p5", "1", "2", "5", "10") for m in ("naive", "second_order"))
LOADER_NAMES = ("require", "head_spec", "load_readouts", "affine_scores", "normalized_prob", "softmax",
                "mix_valid_scores", "predict_from_shared")
LOADER_SHA = "ca5bfff498879778081e7d053960c9d08b43df1750e1cf855123893e1fe169ca"
INPUTS = {
    "e2_scn200_5shot_regis1_readouts.npz": "a53684e5031afbb0952d15cd0b4bfca7cbe34a7eade413459dd521b45f6ad5fe",
    "dp_candidates.npz": "e8b9e2721e08de3d374408a167c4bc2a49898b1e78b3f63f125990cfec907a21",
    "dp_real.json": "aa11ed9cc29577157f6b1742a7c15bc59e3cd2e77d12d01d7c0ea55599661968",
}
D, K, BLOCK = 256, 57, 16384
BRANCHES = ["source_p0"] + ["e2__" + x for x in E2_NAMES] + ["e4__" + x for x in E4_NAMES]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stream_sha(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
        digest.update(chunk)
    return digest.hexdigest()


def trusted_path(path):
    require(path.resolve(strict=True) == path and path.is_file(), f"invalid immutable input path: {path}")
    return path


def tagged_json(path, expected):
    data = trusted_path(path).read_bytes()
    require(sha(data) == expected, f"JSON SHA-256 mismatch: {path.name}")
    return json.loads(data)


def read_inputs(directory):
    buffers = globals().get("STREAM_INPUTS")
    loader = "fed_baselines.py"
    names = set(INPUTS) | {loader}
    if buffers is None:
        buffers = {k: trusted_path(directory / k).read_bytes() for k in names}
    require(set(buffers) == names and all(sha(buffers[k]) == v for k, v in INPUTS.items()),
            "candidate pack or E4 evidence SHA-256 mismatch")
    # Pin and run only the audited E2 loader/predictor functions, not other training code.
    text = buffers[loader].decode("utf-8")
    lines = text.splitlines()
    funcs = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in LOADER_NAMES]
    require(len(funcs) == len(LOADER_NAMES) and {n.name for n in funcs} == set(LOADER_NAMES)
            and all(not n.decorator_list for n in funcs), "E2 loader function schema changed")
    slices = {n.name: chr(10).join(lines[n.lineno - 1:n.end_lineno]) for n in funcs}
    reviewed = chr(10).join(slices[k] for k in LOADER_NAMES).encode("utf-8")
    require(sha(reviewed) == LOADER_SHA, "E2 loader or predictor implementation changed")
    e2 = types.ModuleType("e2_bound_loader")
    e2.__dict__.update(np=np, json=json, module_sha256=sha(buffers[loader]))
    exec(compile(reviewed, loader, "exec"), e2.__dict__)
    heads, meta = e2.load_readouts(io.BytesIO(buffers["e2_scn200_5shot_regis1_readouts.npz"]))
    require(tuple(meta[k] for k in ("dataset", "shot", "registration", "encoder_sha256")) ==
            ("ScanNet200", 5, 1, CHECKPOINT)
            and meta["class_order"] == "frozen checkpoint native local indices [0,K)"
            and tuple(heads) == E2_NAMES
            and all(w.shape == (D, K) and w.dtype == np.dtype("<f8") for w, *_ in heads.values()),
            "E2 checkpoint, class order or complete arm contract mismatch")
    report = json.loads(buffers["dp_real.json"])
    src, evidence = report["input"], report["candidate_archive"]
    require(report["status"] == "completed" and report["protocol"]["query_accessed"] is False
            and tuple(src[k] for k in ("dataset", "shot", "registration", "checkpoint_sha256_from_seal_not_loaded",
                                      "model_state_sha256_from_seal")) == ("ScanNet200", 5, 1, CHECKPOINT, STATE)
            and evidence["sha256"] == INPUTS["dp_candidates.npz"] and evidence["weights_are_full_support"] is True
            and evidence["finite_epsilon_candidate_draw_index"] == 0
            and evidence["scores"] == "raw float features @ W, output columns are original local class IDs by index"
            and tuple(evidence["weight_sha256_le_float64_C_order"]) == E4_NAMES, "E4 evidence contract mismatch")
    with np.load(io.BytesIO(buffers["dp_candidates.npz"]), allow_pickle=False, max_header_size=4096) as pack:
        require(tuple(pack.files) == E4_NAMES, "E4 pack has different arms")
        weights = {k: pack[k] for k in E4_NAMES}
    for key, w in weights.items():
        require(w.shape == (D, K) and w.dtype == np.dtype("<f8") and np.isfinite(w).all()
                and sha(w.tobytes(order="C")) == evidence["weight_sha256_le_float64_C_order"][key],
                f"invalid E4 FP64 candidate: {key}")
    return e2, heads, weights


def read_dump():
    require(CACHE.resolve(strict=True) == CACHE and (CACHE / "dump").resolve(strict=True) == CACHE / "dump",
            "the frozen cache path must not be redirected")
    seal = tagged_json(CACHE / "seal.json", DUMP_SEAL)
    manifest = tagged_json(CACHE / "dump_manifest.json", MANIFEST)
    records = manifest["scenes"]
    require(seal["status"] == "complete" and seal["stage"] == "dump" and seal["key"] == "sc200_k5_r1"
            and seal["seed"] == 20261106 and seal["extra"]["scope"] == manifest["scope"] == "d12"
            and seal["extra"]["model_state_sha256"] == manifest["model_state_sha256"] == STATE
            and manifest["query_gt_loaded"] is False and manifest["full_features_saved"] is True
            and tuple(seal["inputs"][x] for x in ("dataset", "shot", "regis", "checkpoint_sha256")) ==
            ("sc200", 5, 1, CHECKPOINT) and seal["files"]["dump_manifest.json"] == MANIFEST
            and tuple((r["scene"], r["points"]) for r in records) == SCENES
            and seal["extra"]["scenes"] == len(SCENES) and seal["extra"]["points"] == sum(p for _, p in SCENES),
            "D12 scope/order, checkpoint, state or zero-GT contract mismatch")
    require({p.name for p in (CACHE / "dump").iterdir()} == {s + ".npz" for s, _ in SCENES},
            "unexpected cache directory members")
    for r in records:
        relative = "dump/" + r["scene"] + ".npz"
        require(seal["files"][relative] == r["feat_sha256"] and re.fullmatch("[0-9a-f]{64}", r["feat_sha256"]),
                "cache manifest/seal SHA-256 mismatch")
        trusted_path(CACHE / relative)
    return records


def load_scene(record):
    n = record["points"]
    path = trusted_path(CACHE / "dump" / (record["scene"] + ".npz"))
    schema = {"feat.npy": ((n, D), np.dtype("<f4")), "p0.npy": ((n, K), np.dtype("<f4")),
              "point_id.npy": ((n,), np.dtype("<i8"))}
    with path.open("rb") as stream:
        start = os.fstat(stream.fileno())
        require(0 < start.st_size <= 300 * 1024**2, "cache NPZ outside known size bounds")
        with zipfile.ZipFile(stream) as archive:
            require(len(archive.infolist()) == len(schema) and set(archive.namelist()) == set(schema),
                    "unexpected cache members: expected only feat, p0 and point_id")
            for key, (shape, dtype) in schema.items():
                info = archive.getinfo(key)
                with archive.open(info) as member:
                    reader = {(1, 0): np.lib.format.read_array_header_1_0,
                              (2, 0): np.lib.format.read_array_header_2_0}.get(np.lib.format.read_magic(member))
                    require(reader is not None, "unsupported NPY member")
                    actual_shape, _, actual_dtype = reader(member, max_header_size=4096)
                    require(actual_shape == shape and actual_dtype == dtype
                            and member.tell() + math.prod(shape) * dtype.itemsize == info.file_size,
                            "cache member shape/dtype/size mismatch")
        stream.seek(0)
        require(stream_sha(stream) == record["feat_sha256"], f"cache SHA-256 mismatch: {record['scene']}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=4096) as archive:
            ids = archive["point_id"]
            require(np.array_equal(ids, np.arange(n, dtype=np.int64)), "cache is not in original raw point order")
            x, p0 = archive["feat"], archive["p0"]
        end = os.fstat(stream.fileno())
        require((start.st_size, start.st_mtime_ns, start.st_ctime_ns) ==
                (end.st_size, end.st_mtime_ns, end.st_ctime_ns), "cache changed during read")
    return x, p0, sha(ids.tobytes(order="C"))


def predictions(x, p0, e2, heads, weights):
    result = np.empty((len(BRANCHES), len(x)), dtype=np.uint8, order="C")
    for start in range(0, len(x), BLOCK):
        span = slice(start, min(start + BLOCK, len(x)))
        feat, src = np.asarray(x[span], dtype=np.float64, order="C"), p0[span]
        require(np.isfinite(feat).all(), "pure E4 cannot score a nonfinite point; do not substitute")
        require(np.isfinite(src).all() and np.all((src >= 0) & (src <= 1))
                and np.allclose(src.sum(axis=1, dtype=np.float64), 1., atol=1e-5, rtol=0), "invalid P0")
        result[0, span] = src.argmax(axis=1)
        for i, head in enumerate(heads.values(), 1):
            result[i, span] = e2.predict_from_shared(feat, head, src).argmax(axis=1)
        for i, w in enumerate(weights.values(), 1 + len(heads)):
            score = feat @ w
            require(np.isfinite(score).all(), "nonfinite E4 scores")
            result[i, span] = score.argmax(axis=1)
    return result


def replay(out, e2, heads, weights, script_sha):
    wall, cpu = perf_counter(), process_time()
    records = read_dump()
    axes_sha = sha(json.dumps(SCENES, separators=(",", ":")).encode("ascii"))
    require(axes_sha == "d2ca1a0874d2ca8a6411faa4b9fca9c7fedd59c359a4f25ecea6572b9433f06b", "D12 axes mismatch")
    require(out.parent == HOME and HOME.resolve(strict=True) == HOME
            and re.fullmatch("HCIS_FedFold3D_sc200_k5r1_d12_replay_[0-9]{8}_run[0-9]{2}", out.name),
            "write only to a fresh D12 replay directory")
    out.mkdir(mode=0o700, exist_ok=False)
    pred_dir = out / "predictions"
    created, rows, stage_times, axes = [], [], {}, {}
    try:
        pred_dir.mkdir(mode=0o700)
        for r in records:
            scene, n = r["scene"], r["points"]
            t0 = perf_counter()
            x, p0, axes[scene] = load_scene(r)
            t1 = perf_counter()
            pred = predictions(x, p0, e2, heads, weights)
            t2 = perf_counter()
            path = pred_dir / (scene + ".bin")
            with path.open("xb") as f:
                created.append(path)
                f.write(memoryview(pred).cast("B"))
            expected = sha(memoryview(pred).cast("B"))
            with path.open("rb") as f:
                require(path.stat().st_size == len(BRANCHES) * n and stream_sha(f) == expected,
                        "serialized prediction SHA-256 or byte count mismatch")
            rows.append({"scene": scene, "points": n, "sha256": expected})
            stage_times[scene] = {"input_wall_seconds": t1 - t0, "inference_wall_seconds": t2 - t1,
                                  "output_wall_seconds": perf_counter() - t2}
            del x, p0, pred
            print(f"sealed row {len(rows)}/{len(records)}: {scene}, {n} points", flush=True)
        read_dump()
        payload = {"schema": "hcis_fedfold_sc200_d12_prediction_seal_v1", "status": "sealed",
                   "query_labels_read": False, "scope": "d12_development_only_not_full_query",
                   "dataset": "ScanNet200", "shot": 5, "registration": 1, "checkpoint_sha256": CHECKPOINT,
                   "model_state_sha256": STATE, "branches": BRANCHES, "rows": rows, "layout": "uint8 C-order B x N",
                   "num_classes": K, "total_points": sum(r["points"] for r in rows),
                   "prediction_bytes": len(BRANCHES) * sum(r["points"] for r in rows),
                   "point_order": "point_id == arange(N) verified for each immutable cache in this replay",
                   "point_id_sha256_le_int64": axes, "axes_sha256": axes_sha, "cache": str(CACHE),
                   "dump_seal_sha256": DUMP_SEAL, "cache_manifest_sha256": MANIFEST,
                   "frozen_d12_lists_sha256": FROZEN_LIST, "input_candidate_sha256": INPUTS,
                   "script_sha256": script_sha, "e2_loader_module_sha256": e2.module_sha256,
                   "e2_loader_functions_sha256": LOADER_SHA,
                   "e2_branch_parameters": {name: {"temperature": h[-2], "alpha": h[-1]} for name, h in heads.items()},
                   "e4_rule": "pure argmax(raw_float64_feat @ bound_FP64_W); no fitting or fusion",
                   "source_rule": "argmax(p0)", "runtime": {"device": "CPU", "CUDA_VISIBLE_DEVICES": "",
                       "numpy": np.__version__, "python": sys.version.split()[0], "isolated": bool(sys.flags.isolated),
                       "no_bytecode": sys.dont_write_bytecode, "blas_threads_requested": 2,
                       "wall_seconds": perf_counter() - wall, "process_cpu_seconds": process_time() - cpu,
                       "per_scene": stage_times}, "features_or_scores_written": False}
        data = json.dumps(payload, indent=2, allow_nan=False).encode("ascii") + bytes([10])
        seal_path = out / "prediction_seal.json"
        with seal_path.open("xb") as f:
            created.append(seal_path)
            f.write(data)
        require(seal_path.read_bytes() == data, "prediction seal readback mismatch")
    except BaseException:
        for path in reversed(created):
            path.unlink()
        if pred_dir.is_dir():
            pred_dir.rmdir()
        out.rmdir()
        raise
    print(json.dumps({"output": str(out), "seal_sha256": sha(data), "scenes": len(rows), "branches": len(BRANCHES),
                      "total_points": payload["total_points"], "bytes": payload["prediction_bytes"],
                      "wall_seconds": payload["runtime"]["wall_seconds"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-dir", type=Path, default=Path(__file__).resolve().parent)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs-only", action="store_true")
    mode.add_argument("--out", type=Path)
    args = p.parse_args()
    e2, heads, weights = read_inputs(args.candidate_dir.resolve())
    if args.check_inputs_only:
        print(f"verified {len(heads)} E2 and {len(weights)} E4 candidates for {CHECKPOINT}")
        return
    script_sha = globals().get("STREAM_SCRIPT_SHA256") or sha(Path(__file__).read_bytes())
    replay(args.out, e2, heads, weights, script_sha)


if __name__ == "__main__":
    main()
