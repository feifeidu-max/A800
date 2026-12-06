#!/usr/bin/env python3
"""N7-B source-only support cache. Fresh independent worker; no native runtime/GT.
Reuse the frozen complete-fragment extractor, saving only the original 7135 rows.
CPU imports/tests are possible; real extraction requires GPU7 and an explicit budget.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "4"
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D")
EXTRACTOR = ROOT / "dual_teacher_v4/work2_joint_20261106/code/feature_io.py"
CONFIG = ROOT / "dual_teacher_v4/work2/cfg_regis1.py"
CHECKPOINT = Path("/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth")
BANK_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
CONTROL_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
EXTRACTOR_SHA = "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360"
CONFIG_SHA = "4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2"
CHECKPOINT_SHA = "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65"
MODEL_SHA = "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b"
REGISTRATION_SHA = "b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945"
SEED, POINTS, SCAN_COUNT, ROOM_COUNT = 20261106, 7135, 237, 191
IDENTITY_KEYS = ("scene", "point_id", "coord")
OUTPUT_KEYS = {"row_index", "scene", "point_id", "coord", "prob", "feat"}
GEOMETRY = ("coord", "color", "normal")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_npz(path, arrays):
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return sha(path)


def read_bank_identity(path):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == {"scene", "point_id", "coord", "feat", "label", "patch"} and len(f.files) == 6, "bank schema mismatch")
        return {key: f[key] for key in IDENTITY_KEYS}  # Never decompress label/feat/patch.


def scene_seed(scene):
    return int(json_sha([SEED, "train", scene])[:8], 16)


def plan_rows(identity, manifest):
    scans, ids, coord = (identity[k] for k in IDENTITY_KEYS)
    require(scans.shape == ids.shape == (POINTS,) and coord.shape == (POINTS, 3), "support identity shape")
    require(scans.dtype.kind == "U" and ids.dtype == np.int64 and coord.dtype == np.float32 and np.isfinite(coord).all() and np.all(ids >= 0), "support identity dtype/range")
    require(all(re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", str(s)) for s in scans), "support scene name")
    require(len(set(zip(scans.tolist(), ids.tolist()))) == POINTS, "duplicate raw support point")
    scenes = sorted(np.unique(scans).tolist())
    require(len(scenes) == SCAN_COUNT and len({s[:9] for s in scenes}) == ROOM_COUNT and set(scenes) == set(manifest["memory_scenes"]), "support scan/physical room inventory")
    records = {r["scene"]: r for r in manifest["scene_records"]}
    require(set(records) == set(scenes), "support scene records incomplete")
    rows = []
    for scene in scenes:
        indices = np.flatnonzero(scans == scene)
        n = records[scene]["checks"]["raw_points"]
        require(type(n) is int and n > 0 and np.all(ids[indices] < n), "support ID outside original scene")
        rows.append(dict(scene=scene, raw_points=n, bank_rows=indices.tolist(), seed=scene_seed(scene)))
    return rows


def select_rows(extracted, identity, row):
    require(set(extracted) == {"point_id", "coord", "prob", "feat", "timings", "checks"}, "unexpected extractor fields")
    n = row["raw_points"]
    require(extracted["point_id"].dtype == np.int64 and np.array_equal(extracted["point_id"], np.arange(n)), "extractor raw point IDs shuffled/missing")
    coord, prob, feat = (extracted[k] for k in ("coord", "prob", "feat"))
    require(coord.shape == (n, 3) and coord.dtype == np.float32 and prob.shape == (n, 57) and prob.dtype == np.float32
            and feat.shape == (n, 256) and feat.dtype == np.float32, "source same-forward array schema")
    indices = np.asarray(row["bank_rows"], dtype=np.int64); ids = identity["point_id"][indices]
    require(np.all(identity["scene"][indices] == row["scene"]), "support scene/row disagreement")
    selected_coord = coord[ids]
    require(selected_coord.tobytes() == identity["coord"][indices].tobytes(), "support original coordinate bytes differ")
    p, f = prob[ids].copy(), feat[ids].copy()
    require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, rtol=0, atol=1e-5) and np.isfinite(f).all(), "invalid selected source probabilities/features")
    checks = extracted["checks"]
    require(checks["same_forward"] is True and checks["query_gt_loaded"] is False and checks["point_id_is_raw_row"] is True
            and checks["amp"] is False and checks["scene_seed"] == row["seed"] and checks["raw_points"] == n
            and checks["min_point_visits"] >= 1, "extractor scene RNG/identity/no-GT contract")
    return dict(row_index=indices, scene=identity["scene"][indices].copy(), point_id=ids.copy(), coord=selected_coord.copy(), prob=p, feat=f)


def assemble(identity, payloads):
    n = len(identity["point_id"])
    arrays = dict(row_index=np.arange(n, dtype=np.int64), **{k: v.copy() for k, v in identity.items()},
                  prob=np.empty((n, 57), dtype=np.float32), feat=np.empty((n, 256), dtype=np.float32))
    filled = np.zeros(n, dtype=bool)
    for part in payloads:
        require(set(part) == OUTPUT_KEYS, "scene payload fields")
        rows = part["row_index"]
        require(rows.dtype == np.int64 and rows.ndim == 1 and len(np.unique(rows)) == len(rows) and np.all((rows >= 0) & (rows < n)) and not filled[rows].any(), "scene row assigned twice/out of range")
        for key in IDENTITY_KEYS:
            require(part[key].dtype == identity[key].dtype and part[key].tobytes() == identity[key][rows].tobytes(), "assembled row identity differs: " + key)
        arrays["prob"][rows], arrays["feat"][rows] = part["prob"], part["feat"]
        filled[rows] = True
    require(filled.all(), "incomplete support cache; no seal")
    return arrays


def state_snapshot(torch):
    numpy_state = np.random.get_state()
    rng = dict(python=json_sha(random.getstate()), numpy=json_sha([numpy_state[0], numpy_state[2], numpy_state[3], numpy_state[4]]) + hashlib.sha256(numpy_state[1].tobytes()).hexdigest(),
               torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
               torch_cuda=hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest())
    backend = dict(cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), default_dtype=str(torch.get_default_dtype()),
                   matmul_precision=torch.get_float32_matmul_precision(), cpu_threads=torch.get_num_threads())
    return dict(rng=rng, backend=backend)


def load_extractor(manifest):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "source worker only GPU7")
    require(not any(n == "pcseg" or n.startswith("pcseg.") or n == "softgroup_ops" or n == "clip_tokenizer" or n.startswith("pointcept") for n in sys.modules), "fresh source process required; no preimported native/pointcept modules")
    require(sha(EXTRACTOR) == EXTRACTOR_SHA and sha(CONFIG) == CONFIG_SHA, "fixed extractor/config changed")
    spec = importlib.util.spec_from_file_location("_n7_frozen_source_feature_io", str(EXTRACTOR))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    extractor = module.FrozenExtractor(CONFIG, CHECKPOINT, device="cuda:0", seed=SEED)
    require(extractor.config_sha256 == CONFIG_SHA and extractor.checkpoint_sha256 == CHECKPOINT_SHA
            and extractor.support_manifest["sha256"] == REGISTRATION_SHA, "source config/checkpoint/registration changed")
    require(extractor.source_sha256 == manifest["source_sha256"] and extractor.class_names == manifest["class_names"]
            and extractor.num_classes == 57 and extractor.num_base == 12 and extractor.shot == 5 and extractor.regis == 1, "source code/class-space identity changed")
    import torch
    torch.set_num_threads(4)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "exactly one visible GPU7 required")
    torch.cuda.set_device(0)
    initial = state_snapshot(torch)
    require(extractor.sha256_model() == MODEL_SHA, "loaded source model state mismatch")
    require(state_snapshot(torch) == initial, "source construction changed external RNG/backend state")
    loaded = {}
    for name, mod in list(sys.modules.items()):
        if name == "pointcept" or name.startswith("pointcept."):
            path = Path(mod.__file__).resolve()
            require(ROOT.resolve() in path.parents, "pointcept import escaped frozen source checkout")
            loaded[name] = str(path)
    runtime = dict(python=sys.version, executable=sys.executable, numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                   module_paths=loaded, source_model_state=MODEL_SHA, initial=initial, seed=SEED,
                   scene_seed_rule="int(sha256(canonical JSON [20261106,train,scene])[:8],16)",
                   backend_policy="existing source defaults preserved, no native runtime imports or backend changes", native_model_loaded=False)
    return extractor, torch, runtime


def execute(bank, dev, out, progress, publish):
    inputs = {}
    def bind(path, expected=None):
        path = Path(path).resolve(); digest = sha(path)
        require(expected is None or digest == expected, "input SHA mismatch: " + str(path))
        require(str(path) not in inputs or inputs[str(path)] == digest, "input changed: " + str(path))
        inputs[str(path)] = digest
        return digest
    progress("verify_fixed_source_inputs_CPU", 0, SCAN_COUNT)
    bind(bank / "manifest.json", BANK_SHA); bind(bank / "control_memory.npz", CONTROL_SHA); bind(dev / "run.json", DEV_SHA)
    manifest, dev_run = read_json(bank / "manifest.json"), read_json(dev / "run.json")
    require(manifest["status"] == dev_run["status"] == "completed" and manifest["control_memory_sha256"] == CONTROL_SHA
            and manifest["control_nodes"] == POINTS and manifest["seed"] == SEED and manifest["num_classes"] == 57 and manifest["num_base"] == 12, "frozen bank contract")
    require(manifest["config_sha256"] == CONFIG_SHA and manifest["checkpoint_sha256"] == CHECKPOINT_SHA and manifest["feature_io_sha256"] == EXTRACTOR_SHA
            and manifest["model_sha256_before"] == manifest["model_sha256_after"] == MODEL_SHA, "bank source identity")
    require(dev_run["identity"]["bank_manifest_sha256"] == BANK_SHA and dev_run["identity"]["partition"] == "development"
            and dev_run["model_sha256_before"] == dev_run["model_sha256_after"] == MODEL_SHA, "fixed DEV source binding")
    identity = read_bank_identity(bank / "control_memory.npz"); rows = plan_rows(identity, manifest)
    source_hashes = {name: bind(Path(__file__).resolve().with_name(name)) for name in ("cache_source.py", "test_cache_source.py")}
    progress("load_one_source_model_GPU7", 0, SCAN_COUNT)
    extractor, torch, runtime = load_extractor(manifest)
    inputs[str(CHECKPOINT.resolve())] = extractor.checkpoint_sha256  # Actual SHA computed in constructor before model load.
    inputs[str(CONFIG.resolve())] = extractor.config_sha256
    bind(EXTRACTOR, EXTRACTOR_SHA); bind(extractor.support_manifest["path"], REGISTRATION_SHA)
    for relative, digest in manifest["source_sha256"].items():
        bind(ROOT / relative, digest)
    progress("freeze_geometry_before_read_CPU", 0, SCAN_COUNT)
    for index, row in enumerate(rows):
        paths = {k: (extractor.data_root / "train" / row["scene"] / (k + ".npy")).resolve() for k in GEOMETRY}
        row["geometry_paths"] = {k: str(p) for k, p in paths.items()}
        row["geometry_sha256"] = {k: bind(p) for k, p in paths.items()}
        progress("freeze_geometry_before_read_CPU", index + 1, SCAN_COUNT)
    cache_identity = dict(bank_manifest_sha256=BANK_SHA, control_memory_sha256=CONTROL_SHA, dev_run_sha256=DEV_SHA,
                          source_sha256=source_hashes, extractor_sha256=EXTRACTOR_SHA, config_sha256=CONFIG_SHA,
                          checkpoint_sha256=CHECKPOINT_SHA, model_state_sha256=MODEL_SHA, seed=SEED,
                          scenes=[{k: r[k] for k in ("scene", "raw_points", "bank_rows", "seed", "geometry_sha256")} for r in rows])
    identity_hash = json_sha(cache_identity)
    record = dict(status="running", completed=False, calibration_allowed=False, identity=cache_identity, identity_sha256=identity_hash,
                  support_points=POINTS, scans=SCAN_COUNT, physical_rooms=ROOM_COUNT, scenes_completed=0, commits={},
                  labels_read=False, query_GT_read=False, development_arrays_read=False, native_runtime_imported=False,
                  method_success=False, formal_eligible=False, unlock_locked_validation=False)
    publish("runtime.json", runtime); publish("manifest.json", record)
    parts, costs = [], []
    stage_initial = state_snapshot(torch)
    for index, row in enumerate(rows):
        scene = row["scene"]; progress("extract_full_source_scene_GPU7", index, SCAN_COUNT, scene)
        for key, path in row["geometry_paths"].items():
            bind(path, row["geometry_sha256"][key])
        started = time.monotonic(); initial = state_snapshot(torch)
        extracted = extractor.extract_scene(scene, split="train")
        torch.cuda.synchronize(0)
        part = select_rows(extracted, identity, row)
        require(state_snapshot(torch) == initial, "scene extraction changed external RNG/backend state")
        require(extractor.sha256_model() == MODEL_SHA, "source model parameters/buffers changed")
        after_geometry = {key: bind(path, row["geometry_sha256"][key]) for key, path in row["geometry_paths"].items()}
        partial = out / ".partial" / scene; partial.mkdir(parents=True, exist_ok=False)
        digest = save_npz(partial / "source_rows.npz", part)
        commit = dict(status="committed", scene=scene, role="source_support", identity_sha256=identity_hash, bank_rows=row["bank_rows"],
                      raw_points=row["raw_points"], selected_points=len(part["point_id"]), source_rows_sha256=digest, model_state_sha256=MODEL_SHA,
                      geometry_sha256_before=row["geometry_sha256"], geometry_sha256_after=after_geometry, seed=row["seed"], split="train",
                      extractor_checks=extracted["checks"], extractor_timings=extracted["timings"], elapsed_seconds=time.monotonic() - started,
                      coord_bitwise_equal=True, labels_read=False, same_forward=True, source_sha256=source_hashes)
        publish(str(Path(".partial") / scene / "commit.json"), commit)
        final = out / "scenes" / scene; final.parent.mkdir(exist_ok=True); os.replace(partial, final)
        record["commits"][scene] = dict(directory=f"scenes/{scene}", source_rows_sha256=digest, commit_sha256=sha(final / "commit.json"))
        record["scenes_completed"] = index + 1
        parts.append(part); costs.append(dict(scene=scene, wall_seconds=commit["elapsed_seconds"], **extracted["timings"]))
        publish("manifest.json", record)
        progress("source_scene_committed", index + 1, SCAN_COUNT, scene)
        del extracted
    require(state_snapshot(torch) == stage_initial and extractor.sha256_model() == MODEL_SHA, "final source RNG/backend/model differs")
    aggregate = assemble(identity, parts)
    aggregate_sha = save_npz(out / "source_support.npz", aggregate)
    for path, expected in list(inputs.items()):
        progress("verify_all_inputs_after_CPU", 0, len(inputs), Path(path).name)
        bind(path, expected)
    publish("input_identity.json", dict(input_sha256=inputs, all_inputs_unchanged=True, scene_point_row_identity=True, labels_read=False))
    publish("model_state.json", dict(before=MODEL_SHA, after=MODEL_SHA, parameters_and_buffers_unchanged=True,
                                    RNG_backend_before=stage_initial, RNG_backend_after=state_snapshot(torch)))
    artifacts = {name: sha(out / name) for name in ("source_support.npz", "runtime.json", "input_identity.json", "model_state.json")}
    for scene, item in record["commits"].items():
        for filename, digest in (("source_rows.npz", item["source_rows_sha256"]), ("commit.json", item["commit_sha256"])):
            relative = f"scenes/{scene}/{filename}"
            require(sha(out / relative) == digest, "committed source scene changed")
            artifacts[relative] = digest
    require(len(record["commits"]) == SCAN_COUNT and len(artifacts) == 4 + 2 * SCAN_COUNT, "complete source cache seal required")
    seal_identity = dict(control_memory_sha256=CONTROL_SHA, bank_manifest_sha256=BANK_SHA, dev_run_sha256=DEV_SHA,
                         source_checkpoint_sha256=CHECKPOINT_SHA, source_config_sha256=CONFIG_SHA, source_model_state_sha256=MODEL_SHA,
                         extractor_sha256=EXTRACTOR_SHA, seed=SEED, identity_sha256=identity_hash)
    publish("cache_seal.json", dict(schema_version=1, status="sealed", cache_kind="source", complete_source_support=True,
                                  files=artifacts, input_identity=seal_identity, labels_read=False, calibration_executed=False,
                                  method_success=False, formal_eligible=False))
    record.update(status="completed", completed=True, calibration_allowed=True, source_support_sha256=aggregate_sha,
                  cache_seal_sha256=sha(out / "cache_seal.json"), artifact_sha256=artifacts, input_sha256=inputs, scene_costs=costs,
                  model_state_before=MODEL_SHA, model_state_after=MODEL_SHA, all_rows_written_once=True,
                  probability_definition="original fragment seg_logits softmax, sum then row-normalize, inverse to original points; never head(mean feature)",
                  feature_definition="same backbone passes; unnormalized 256D fragment mean",
                  disclosures=["Support has source training exposure; OOF will isolate calibration only.",
                               "Source-only cache in a separate worker; no native model or inference algorithm executed."])
    return record


class BudgetExceeded(RuntimeError):
    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank-dir", "dev-dir", "out-dir"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True, help="Freeze explicitly in dispatch before first run; no resume")
    args = parser.parse_args(argv)
    require(math.isfinite(args.wall_seconds) and args.wall_seconds > 0, "positive finite explicit wall budget required")
    bank, dev, out = (Path(v).resolve() for v in (args.bank_dir, args.dev_dir, args.out_dir))
    require(all(out != root and out not in root.parents and root not in out.parents for root in (bank, dev, CONFIG.parent, CHECKPOINT.parent, EXTRACTOR.parent)), "OUT overlaps immutable inputs/code")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "OUT nonempty; preserve prior attempt, no overwrite/resume")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", phase="start", index=0, total=SCAN_COUNT, device="cuda:0", physical_gpu=7, cpu_threads=4,
                 pid=os.getpid(), wall_seconds=args.wall_seconds, completed=False, calibration_allowed=False, labels_read=False, method_success=False, formal_eligible=False)
    with (out / "run.json").open("x", encoding="utf-8") as f:
        json.dump(state, f)
    def check():
        if time.monotonic() - started >= args.wall_seconds:
            raise BudgetExceeded("source cache wall budget exhausted")
    def publish(name, value):
        with lock:
            require(state["status"] == "running", "publish after terminal state")
            check(); write_json(out / name, value); check()
    def progress(phase, index, total, scene=None):
        with lock:
            check(); state.update(phase=phase, index=index, total=total, scene=scene, elapsed_seconds=time.monotonic() - started)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
            check(); print(f"[SOURCE] {phase} {index}/{total} {scene or ''}", flush=True)
    def fail(status, error):
        with lock:
            state.update(status=status, completed=False, calibration_allowed=False, error=error, elapsed_seconds=time.monotonic() - started, next_task=False)
            path = out / "manifest.json"; record = read_json(path) if path.exists() else {}
            record.update(state)
            write_json(path, record)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
    def expire():
        with lock:
            if state["status"] == "running":
                try:
                    fail("budget_exhausted", "source cache wall budget exhausted")
                finally:
                    os._exit(2)
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True; timer.start()
    try:
        progress("start", 0, SCAN_COUNT)
        result = execute(bank, dev, out, progress, publish)
        with lock:
            check(); result.update(wall_seconds=args.wall_seconds, elapsed_seconds=time.monotonic() - started)
            write_json(out / "manifest.json", result)
            final = dict(state, status="completed", completed=True, calibration_allowed=True, phase="finished", index=SCAN_COUNT, total=SCAN_COUNT, elapsed_seconds=time.monotonic() - started)
            for name in ("run.json", "progress.json"):
                write_json(out / name, final)
            check(); state.update(final)
        return 0
    except BudgetExceeded as error:
        fail("budget_exhausted", str(error)); return 2
    except Exception as error:
        fail("failed", type(error).__name__ + ": " + str(error)); return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
