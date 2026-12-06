"""Geometry-only, seven-arm original-scene predictions; score in a separate process.

One FrozenSource forward per shared fragment, then six head forwards plus S0.
The CLI requires the completed live gate and training/cache identities. No query
annotation reader is called here. The adapter's formal_eval lock/metadata stay
unchanged; gate_verified is recorded independently. Output is resumable only
with identical code, inputs, ordered 50 scenes, and committed artifact hashes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from protocol import digest_json

SEEDS = (20261106, 20261107)
ARMS = ("S0",) + tuple("%s_%d" % (arm, seed) for seed in SEEDS for arm in ("Sinit", "B1", "A1"))
RUN_SCHEMA = "cross_domain_query_predictions_v1"
SCENE_SCHEMA = "cross_domain_query_scene_v1"
SOURCE_SHA = "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d"
CONFIG_SHA = "d8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549"
BASE_SHAPES = {"base_proto": (12, 256), "classifier.0.weight": (256, 256),
               "classifier.2.weight": (256, 256), "classifier.4.weight": (1, 256)}
HEAD_SHAPES = dict(BASE_SHAPES, novel_proto=(18, 256))
HEAD_SHAPES.update({"classifier_n.%d.weight" % i: BASE_SHAPES["classifier.%d.weight" % i] for i in (0, 2, 4)})
IMPLEMENTATIONS = ("protocol.py", "target_data.py", "target_adapter.py", "novel_head.py", "head_train.py",
                   "live_model.py", "verify_live.py", "build_support_cache.py", "run_head_training.py",
                   "run_query_predictions.py", "score_predictions.py")
NUMERICS = dict(softmax="torch.nn.functional.softmax", softmax_dtype="torch.float32", softmax_device="cpu",
    accumulator_dtype="torch.float32", accumulator_device="cpu", operation="sum[index, :] += softmax(logits)",
    columns=30, s0="softmax(source12), then pad 18 zero probabilities", raw_order="argmax30 then raw inverse",
    head_chunk_points=4096, feature_aggregation="none; all heads consume the same per-fragment features")


class PredictionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise PredictionError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha(value, name):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "Missing/invalid SHA256: " + name)
    return value


def self_digest(value, field):
    require(require_sha(value.get(field), field) == digest_json({k: v for k, v in value.items() if k != field}),
            "Canonical identity changed: " + field)


def safe_child(root, relative):
    root = Path(root).resolve()
    require(isinstance(relative, str) and not Path(relative).is_absolute(), "Artifact path must be relative")
    path = (root / relative).resolve()
    require(root in path.parents, "Artifact path escapes output directory")
    return path


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    content = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(content))


@contextmanager
def output_lock(directory):
    """Advisory OS lock releases automatically even if inference is interrupted."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prediction.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def validate_protocol(protocol):
    self_digest(protocol, "protocol_sha256")
    require(protocol.get("num_internal_classes") == 30 and protocol.get("num_evaluation_base") == 7
            and protocol.get("num_evaluation_novel") == 18 and len(protocol["evaluation_class_names"]) == 25,
            "Expected the fixed 30-output/7+18 protocol")
    require(protocol.get("internal_to_eval") == [-2] * 5 + list(range(25)), "Changed private-class mapping")
    mapping = protocol["target_raw_to_eval"]
    require(sorted(v for v in mapping.values() if v >= 0) == list(range(25)), "Incomplete raw evaluation mapping")


def validate_spec(spec, protocol):
    require(spec.get("gpu_execution_allowed") is True and spec.get("allowed_future_gpu") == 7,
            "The authorized GPU7 execution spec is required")
    require(spec.get("initialization_seeds") == list(SEEDS) and spec.get("feature_seed") == SEEDS[0]
            and spec.get("arms") == ["S0", "Sinit", "B1", "A1"], "Predeclared seeds/arms changed")
    require((spec.get("first_shot"), spec.get("first_trial")) == (5, 1), "Only 5-shot trial 1 is authorized here")
    require(spec.get("source_checkpoint_sha256") == SOURCE_SHA and spec.get("source_config_sha256") == CONFIG_SHA
            and spec.get("protocol_sha256") == protocol["protocol_sha256"], "Source/protocol spec mismatch")
    expected = dict(internal_classes=30, evaluation_base_classes=7, evaluation_novel_classes=18,
        frozen_backbone_mode="eval", trainable_parameters=["novel_proto", "classifier_n"],
        frozen_parameters=["backbone", "base_proto", "classifier"])
    require(all(spec.get(k) == v for k, v in expected.items()), "Class/freeze policy changed")
    ev = spec.get("evaluation", {})
    require(ev.get("original_scenes") == 50 and ev.get("argmax_internal_classes") == 30
            and ev.get("feature_forward_shared_across_arms") is True
            and ev.get("probability_accumulation_dtype") == "torch.float32"
            and ev.get("source_private_predictions_count_as_error") is True
            and ev.get("live_verification_required") is True, "Evaluation policy changed")
    gate = spec.get("early_continuation_gate", {})
    require(gate.get("HM_gain_over_B1_percentage_points") == 0.3 and gate.get("Base_change_min_percentage_points") == -0.3
            and gate.get("both_seeds_same_direction") is True and gate.get("evaluation_original_scenes") == 50,
            "Predeclared continuation thresholds changed")
    gpu = spec.get("gpu_execution", {})
    require(gpu.get("cuda_visible_devices") == "7" and gpu.get("device") == "cuda:0"
            and gpu.get("torch_memory_fraction") == 0.35 and gpu.get("max_fragment_points") == 102400,
            "Expected GPU7/cuda:0, 0.35 cap and 102400-point fragment bound")


def read_splits(target_root, registration, train_path=None, val_path=None):
    root = Path(target_root)
    train_path = Path(train_path) if train_path else root / "splits/nvs_sem_train.txt"
    val_path = Path(val_path) if val_path else root / "splits/nvs_sem_val.txt"
    require(sha256_file(train_path) == registration["train_split_sha256"], "Official train split hash mismatch")
    require(sha256_file(val_path) == registration["val_split_sha256"], "Official val split hash mismatch")
    train, val = train_path.read_text().splitlines(), val_path.read_text().splitlines()
    require(len(val) == 50 and len(set(val)) == 50 and all(re.fullmatch(r"[0-9a-f]{10}", s) for s in val),
            "Exactly 50 ordered original val scenes are required")
    require(len(train) == 230 and len(set(train)) == 230 and not set(train).intersection(val), "Invalid train/val split")
    return train, val


def validate_live_report(path, args, protocol, registration, spec, recipes):
    """Consume verify_live.py's exact schema; missing provenance never grants access."""
    report = read_json(path)
    self_digest(report, "report_sha256")
    require(report.get("gate_pass") is True and report.get("real_official_preparation_verified") is True
            and report.get("query_gt_loaded") is False and not report.get("error"), "Live verification did not pass")
    require(report.get("adapter_formal_eval_lock_changed") is False, "Adapter lock must remain untouched")
    checks = report.get("checks", {})
    required_checks = {"recorded_runtime", "real_support_preparation", "query_mapping", "query_fragment_count",
        "no_query_gt_read", "head_one_step", "aggregation_finite", "source_still_frozen_eval",
        "source_parameters_and_buffers_unchanged", "backbone_parameters_and_buffers_unchanged",
        "execution_spec_unchanged_during_gate", "authored_code_unchanged_during_gate", "fifty_original_val_scenes"}
    require(required_checks.issubset(checks) and all(v is True for v in checks.values()), "Incomplete/failed live checks")
    b = report["bindings"]
    expected = dict(execution_spec_sha256=sha256_file(args.execution_spec), protocol_file_sha256=sha256_file(args.protocol),
        registration_file_sha256=sha256_file(args.registration), protocol_sha256=protocol["protocol_sha256"],
        registration_sha256=registration["manifest_sha256"], source_checkpoint_sha256=SOURCE_SHA)
    require(all(b.get(k) == v for k, v in expected.items()), "Live gate is for different inputs")
    sources = b.get("source_sha256", {})
    gate_sources = {"live_model.py", "target_adapter.py", "target_data.py", "novel_head.py", "protocol.py", "verify_live.py"}
    require(gate_sources.issubset(sources), "Live gate must bind all six verified core source hashes")
    for name, value in sources.items():
        require(Path(name).name == name and name.endswith(".py"), "Invalid authored source path")
        require(sha256_file(HERE / name) == require_sha(value, name), "Authored source changed after gate: " + name)
    from verify_live import SNAPSHOT_HASHES, LIVE_SOURCES
    require(b.get("snapshot_sha256") == SNAPSHOT_HASHES, "Audited snapshot identity changed")
    for name, value in SNAPSHOT_HASHES.items():
        require(sha256_file(Path(args.snapshot_dir) / name) == value, "Snapshot changed: " + name)
    live_paths = {str((Path(args.repository) / rel).resolve()): SNAPSHOT_HASHES[name] for name, rel in LIVE_SOURCES.items()}
    live_paths[str(Path(args.source_config).resolve())] = CONFIG_SHA
    target_config = report.get("arguments", {}).get("target_config")
    require(isinstance(target_config, str), "Gate target config path missing")
    live_paths[str(Path(target_config).resolve())] = SNAPSHOT_HASHES["pp_phase2.py"]
    require(b.get("live_source_sha256") == live_paths, "Gate refers to different live source/config paths")
    for name, value in live_paths.items():
        require(sha256_file(name) == value, "Live source changed: " + name)
    # Newer verifier versions may additionally bind every imported module. The
    # mandatory live_source set above already binds model/transform/test/config.
    loaded = b.get("loaded_pointcept_modules_sha256", {})
    for name, value in loaded.items():
        require(Path(name).is_absolute() and sha256_file(name) == require_sha(value, name),
                "Loaded Pointcept source changed: " + name)
    arguments = report["arguments"]
    for key, requested in (("root", args.repository), ("target_root", args.target_root),
                           ("source_config", args.source_config), ("weight", args.source_weight)):
        require(Path(arguments[key]).resolve() == Path(requested).resolve(), "Gate path mismatch: " + key)
    require(arguments.get("seed") == spec["feature_seed"], "Gate feature seed differs")
    source = report["source"]
    require(source.get("config_sha256") == CONFIG_SHA and source.get("weight_sha256") == SOURCE_SHA,
            "Gate source config/weight mismatch")
    for key in ("state_sha256", "backbone_sha256"):
        require_sha(source.get(key), key)
    require(report.get("state_after") == dict(source_sha256=source["state_sha256"], backbone_sha256=source["backbone_sha256"]),
            "Gate frozen state hashes changed")
    require(report["head_one_step"].get("passed") is True and report["aggregation"].get("finite") is True,
            "Gate head/aggregation diagnostics incomplete")
    require(report["query_preparation"]["fragment_count"] == len(report["query_preparation"]["fragments"]) > 0
            and all(v.get("passed") is True for v in report["query_preparation"]["fragments"]), "Missing live fragment comparisons")
    require(recipes["test_recipe"]["snapshot_sha256"] == {k: SNAPSHOT_HASHES[k] for k in ("source_phase1.py", "pp_phase2.py")},
            "Query recipe is not bound to verified snapshots")
    # Resolve trusted live config exactly as the verifier did; no dataset is built.
    from live_model import activate_repository, load_live_config
    activate_repository(args.repository)
    config = load_live_config(target_config)
    resolved = digest_json(dict(test=config.data.test, support=config.data.regis1))
    require(b.get("resolved_target_recipe_sha256") == resolved, "Resolved official recipe changed")
    return report


def validate_tensor_state(state, shapes):
    import torch
    require(isinstance(state, dict) and set(state) == set(shapes), "Expected exact head tensor keys; no backbone or omitted tensors")
    for name, shape in shapes.items():
        value = state[name]
        require(isinstance(value, torch.Tensor) and tuple(value.shape) == shape and value.dtype == torch.float32
                and value.device.type == "cpu" and value.layout == torch.strided and torch.isfinite(value).all().item(),
                "Invalid CPU float32 head tensor: " + name)


def load_heads(training_dir, cache_dir, spec, protocol, registration, recipe, target_root):
    """Restricted CPU loading; never load support feature shards or a backbone here."""
    import torch
    from novel_head import CrossDomainHead, SOURCE_BASE_NAMES
    from head_train import tensor_state_hash
    summary_path = Path(training_dir) / "training_summary.json"
    cache_path = Path(cache_dir) / "manifest.json"
    summary, cache = read_json(summary_path), read_json(cache_path)
    require(summary.get("schema") == "cross_domain_training_summary_v1" and summary.get("status") == "complete",
            "Training summary is missing/incomplete")
    require(cache.get("schema") == "cross_domain_support_cache_v1" and cache.get("status") == "complete",
            "Support cache identity is incomplete")
    identity, token = cache["identity"], require_sha(cache.get("cache_identity_sha256"), "cache identity")
    require(token == digest_json(identity) == summary.get("cache_identity_sha256"), "Cache identity mismatch")
    expected_identity = dict(protocol_sha256=protocol["protocol_sha256"], registration_manifest_sha256=digest_json(registration),
        registration_sha256=registration["registration_sha256"], train_split_sha256=registration["train_split_sha256"],
        val_split_sha256=registration["val_split_sha256"], source_checkpoint_sha256=SOURCE_SHA,
        source_config_sha256=CONFIG_SHA, recipe_sha256=digest_json(recipe), execution_spec_sha256=digest_json(spec),
        target_root=str(Path(target_root).resolve()), cache_seed=spec["feature_seed"])
    require(all(identity.get(k) == v for k, v in expected_identity.items()), "Training cache inputs differ from query experiment")
    require(len(cache.get("entries", [])) == 90 and len({e["entry_id"] for e in cache["entries"]}) == 90,
            "Expected all 90 registered support entries")
    require({e["entry_id"] for e in cache["entries"]} == {e["relative_path"] for e in registration["entries"]},
            "Cache registration identities differ")
    implementation = identity.get("implementation_sha256", {})
    require({"target_adapter.py", "target_data.py", "novel_head.py", "live_model.py", "build_support_cache.py"}.issubset(implementation),
            "Missing cache implementation hashes")
    for name, value in implementation.items():
        require(Path(name).name == name and sha256_file(HERE / name) == require_sha(value, name), "Cache implementation changed")
    expected_summary = dict(protocol_sha256=protocol["protocol_sha256"], source_checkpoint_sha256=SOURCE_SHA,
        execution_spec_sha256=digest_json(spec), recipe_sha256=digest_json(recipe), seeds=list(SEEDS), shot=5, trial=1)
    require(all(summary.get(k) == v for k, v in expected_summary.items()), "Training summary identity mismatch")
    source_meta = cache["source_head"]
    source_file = safe_child(cache_dir, source_meta["file"])
    source_sha = sha256_file(source_file)
    require(source_sha == require_sha(source_meta.get("file_sha256"), "source_head file")
            == summary.get("source_head_file_sha256"), "Source-head file hash mismatch")
    source_state = torch.load(str(source_file), weights_only=True, map_location="cpu")
    validate_tensor_state(source_state, BASE_SHAPES)
    require(len(summary.get("initializations", [])) == 2 and len(summary.get("runs", [])) == 4
            and len(summary.get("paired_checks", [])) == 2, "Missing/duplicate training arms")
    inits = {v["seed"]: v for v in summary["initializations"]}
    runs = {(v["seed"], v["arm"]): v for v in summary["runs"]}
    paired = {v["seed"]: v for v in summary["paired_checks"]}
    require(set(inits) == set(SEEDS) == set(paired) and set(runs) == {(s, a) for s in SEEDS for a in ("B1", "A1")},
            "Training arm/seed identities differ")
    for seed in SEEDS:
        require(all(paired[seed].get(k) is True for k in ("same_initialization", "same_sampling", "same_exposure", "same_frozen_base")),
                "Training pairing did not pass")
        b, a = runs[(seed, "B1")], runs[(seed, "A1")]
        for key in ("initial_head_sha256", "sampling_fingerprint", "frozen_base_sha256", "cache_identity_sha256", "cache_sha256"):
            require(require_sha(b.get(key), key) == require_sha(a.get(key), key), "B1/A1 pairing hash mismatch: " + key)
        expected_exposure = {e["relative_path"]: spec["head_training"]["steps_per_entry"] for e in registration["entries"]}
        require(b.get("exposure") == a.get("exposure") == expected_exposure, "B1/A1 support exposure differs")
    heads, records = {}, {}
    for seed in SEEDS:
        initial = CrossDomainHead.from_source_state(source_state, SOURCE_BASE_NAMES, seed=seed)
        initial_hash = tensor_state_hash(initial)
        base_hash = tensor_state_hash(initial, ("base_proto", "classifier"))
        require(base_hash == source_meta["tensor_sha256"], "Source-head tensor hash differs")
        require(inits[seed].get("initial_head_sha256") == initial_hash, "Sinit seed/hash is not reproducible")
        for arm in ("Sinit", "B1", "A1"):
            label = "%s_%d" % (arm, seed)
            meta = inits[seed] if arm == "Sinit" else runs[(seed, arm)]
            filename = "head_%s.pth" % label
            require(meta.get("checkpoint") == filename, "Only predeclared final checkpoint names are accepted")
            path = Path(training_dir) / filename
            file_hash = sha256_file(path)
            require(file_hash == require_sha(meta.get("checkpoint_sha256"), filename), "Checkpoint bytes differ from summary")
            payload = torch.load(str(path), weights_only=True, map_location="cpu")
            require(isinstance(payload, dict), "Head checkpoint must be a mapping")
            expected = dict(schema="cross_domain_head_v1", arm=arm, seed=seed, initial_head_sha256=initial_hash,
                frozen_base_sha256=base_hash, cache_identity_sha256=token, protocol_sha256=protocol["protocol_sha256"],
                source_checkpoint_sha256=SOURCE_SHA, source_head_file_sha256=source_sha, num_internal_classes=30)
            require(all(payload.get(k) == v for k, v in expected.items()), "Head checkpoint identity mismatch: " + label)
            validate_tensor_state(payload.get("state_dict"), HEAD_SHAPES)
            head = CrossDomainHead.from_source_state(source_state, SOURCE_BASE_NAMES, seed=seed)
            head.load_state_dict(payload["state_dict"], strict=True)
            head_hash = tensor_state_hash(head)
            require(head_hash == require_sha(payload.get("head_sha256"), "head state")
                    and tensor_state_hash(head, ("base_proto", "classifier")) == base_hash, "Loaded tensor hash mismatch")
            step = 0 if arm == "Sinit" else len(registration["entries"]) * spec["head_training"]["steps_per_entry"]
            require(type(payload.get("step")) is int and payload["step"] == step, "Incomplete/future checkpoint step")
            if arm == "Sinit":
                require(head_hash == initial_hash and meta.get("frozen_base_sha256") == base_hash,
                        "Sinit is not the untouched initialization")
            else:
                require(meta.get("initial_head_sha256") == initial_hash and meta.get("frozen_base_sha256") == base_hash
                        and meta.get("cache_identity_sha256") == token, "Training run hash differs from its checkpoint")
                require(meta.get("status") == "complete" and meta.get("steps") == step
                        and meta.get("final_head_sha256") == head_hash and meta.get("frozen_base_unchanged") is True
                        and meta.get("target_validation_accessed") is False and meta.get("hyperparameter_search") is False,
                        "Training completion/information boundary mismatch")
            heads[label] = head.requires_grad_(False).eval()
            records[label] = dict(arm=arm, seed=seed, step=step, checkpoint_sha256=file_hash, head_sha256=head_hash,
                initial_head_sha256=initial_hash, frozen_base_sha256=base_hash)
            del payload
    require(require_sha(cache.get("source_frozen_before"), "cache frozen source") == cache.get("source_frozen_after"),
            "Cache source state was not frozen")
    evidence = dict(training_summary_sha256=sha256_file(summary_path), cache_manifest_sha256=sha256_file(cache_path),
        cache_identity_sha256=token, source_head_file_sha256=source_sha, source_state_sha256=cache["source_frozen_before"],
        frozen_base_sha256=source_meta["tensor_sha256"], heads=records, training_costs=[{
            k: r[k] for k in ("arm", "seed", "steps", "elapsed_seconds", "peak_memory", "training_metrics")
        } for r in summary["runs"]])
    return heads, evidence


class Float32Accumulator:
    """Official row-wise torch float32 softmax then indexed +=; never average features."""
    def __init__(self, query):
        import torch
        from target_adapter import _validate_raw_mapping
        n = query["num_points"]
        require(type(n) is int and n > 0, "Invalid prepared point count")
        ids, inverse = _validate_raw_mapping(n, query["point_id"], query["inverse"])
        order = np.argsort(ids) if inverse is None else inverse
        require(len(order) == query["num_raw_points"], "Raw inverse length mismatch")
        self.order = np.asarray(order, dtype=np.int64)
        self.total = torch.zeros((n, 30), dtype=torch.float32, device="cpu")
        self.count = np.zeros(n, dtype=np.int64)

    def add_logits(self, index, logits, *, source_only=False):
        import torch
        from target_adapter import _indices
        index = _indices(index, len(self.count), unique=True)
        require(isinstance(logits, torch.Tensor) and logits.dtype == torch.float32
                and tuple(logits.shape) == (len(index), 12 if source_only else 30)
                and torch.isfinite(logits).all().item(), "Expected finite float32 per-fragment logits")
        probability = torch.nn.functional.softmax(logits.detach().to(device="cpu", dtype=torch.float32), dim=-1)
        if source_only:
            probability = torch.nn.functional.pad(probability, (0, 18), value=0.)
        # Indices are unique within this update, exactly as the official tester requires.
        self.total[torch.from_numpy(index), :] += probability
        self.count[index] += 1

    def finalize(self):
        require(np.all(self.count > 0), "Missing prediction coverage")
        require(bool(self.total.isfinite().all().item()), "Non-finite accumulated probability")
        prepared = self.total.argmax(dim=1).numpy().astype(np.uint8)
        return dict(point_id=np.arange(len(self.order), dtype=np.int64), pred_internal=prepared[self.order])


def validate_prediction_arrays(point_id, pred, n):
    require(type(n) is int and n > 0, "Invalid raw point count")
    require(isinstance(point_id, np.ndarray) and point_id.dtype == np.int64 and point_id.shape == (n,)
            and np.array_equal(point_id, np.arange(n, dtype=np.int64)), "Missing/repeated/out-of-order original int64 point IDs")
    require(isinstance(pred, np.ndarray) and pred.shape == (n,) and pred.dtype in (np.dtype("uint8"), np.dtype("int64"))
            and bool(np.all((pred >= 0) & (pred < 30))), "Prediction must be uint8/int64 in internal range 0..29")


def prediction_relative(scene, arm):
    require(re.fullmatch(r"[0-9a-f]{10}", scene) is not None and arm in ARMS, "Invalid scene/arm")
    return "predictions/%s/%s.rawint64.npz" % (scene, arm)


def save_prediction(path, arrays):
    require(set(arrays) == {"point_id", "pred_internal"}, "Prediction artifact must contain only IDs and internal predictions")
    validate_prediction_arrays(arrays["point_id"], arrays["pred_internal"], len(arrays["point_id"]))
    atomic_write(path, lambda stream: np.savez(stream, **arrays))
    return dict(sha256=sha256_file(path), bytes=Path(path).stat().st_size,
                num_raw_points=len(arrays["point_id"]), point_id_dtype="int64", prediction_dtype=str(arrays["pred_internal"].dtype))


def read_prediction(path, metadata, expected_points):
    require(sha256_file(path) == require_sha(metadata.get("sha256"), "prediction file"), "Prediction SHA256 mismatch")
    require(Path(path).stat().st_size == metadata.get("bytes") and metadata.get("num_raw_points") == expected_points,
            "Prediction byte/point count mismatch")
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {"point_id", "pred_internal"} and len(data.files) == 2, "Unexpected NPZ contents")
        point_id, pred = data["point_id"], data["pred_internal"]
    validate_prediction_arrays(point_id, pred, expected_points)
    require(metadata.get("point_id_dtype") == "int64" and metadata.get("prediction_dtype") == str(pred.dtype), "Stored dtype mismatch")
    return pred


def geometry_hashes(root, scene):
    return {name: sha256_file(Path(root) / "val" / scene / (name + ".npy")) for name in ("coord", "color", "normal")}


def validate_scene(directory, scene, index, identity_sha256, *, geometry=None):
    marker_path = Path(directory) / "scenes" / (scene + ".complete.json")
    marker = read_json(marker_path)
    self_digest(marker, "marker_sha256")
    require(marker.get("schema") == SCENE_SCHEMA and marker.get("scene") == scene and marker.get("scene_index") == index
            and marker.get("run_identity_sha256") == identity_sha256 and marker.get("complete") is True,
            "Scene marker identity/order mismatch")
    require(marker.get("arms") == list(ARMS) and set(marker.get("predictions", {})) == set(ARMS), "Missing/extra scene arms")
    require(set(marker.get("geometry_sha256", {})) == {"coord", "color", "normal"}, "Missing query geometry hashes")
    for value in marker["geometry_sha256"].values():
        require_sha(value, "geometry")
    if geometry is not None:
        require(marker["geometry_sha256"] == geometry, "Query geometry changed since prediction")
    require(marker.get("coverage_complete") is True and marker.get("query_gt_loaded") is False
            and marker.get("gate_verified", {}).get("passed") is True, "Scene information boundary/coverage missing")
    n = marker["num_raw_points"]
    for arm in ARMS:
        meta = marker["predictions"][arm]
        relative = prediction_relative(scene, arm)
        require(meta.get("file") == relative, "Prediction filename/arm identity mismatch")
        read_prediction(safe_child(directory, relative), meta, n)
    return marker


def validate_complete_predictions(directory, *, expected_scenes=None, geometry_root=None):
    """Stream all 350 NPZ validations before the scoring process may open any GT."""
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    self_digest(manifest, "manifest_sha256")
    require(manifest.get("schema") == RUN_SCHEMA and manifest.get("status") == "complete", "Predictions are not complete")
    identity = manifest["identity"]
    require(manifest.get("run_identity_sha256") == digest_json(identity), "Run identity mismatch")
    scenes = identity.get("scenes", [])
    require(len(scenes) == 50 and len(set(scenes)) == 50 and all(re.fullmatch(r"[0-9a-f]{10}", s) for s in scenes),
            "Exactly 50 original scenes are required")
    if expected_scenes is not None:
        require(scenes == list(expected_scenes), "Original val scene count/order changed")
    require(identity.get("arms") == list(ARMS) and identity.get("numerics") == NUMERICS, "Seven-arm float32 contract changed")
    require(manifest.get("query_gt_loaded") is False and manifest.get("gate_verified", {}).get("passed") is True,
            "Prediction gate/information boundary invalid")
    records = manifest.get("scenes", [])
    require([r.get("scene") for r in records] == scenes and [r.get("scene_index") for r in records] == list(range(50)),
            "Completion manifest scene order/count mismatch")
    expected_files = {prediction_relative(scene, arm) for scene in scenes for arm in ARMS}
    actual_files = {p.relative_to(directory).as_posix() for p in (directory / "predictions").rglob("*.npz")}
    require(actual_files == expected_files, "Missing/extra prediction files")
    require({p.name for p in (directory / "scenes").glob("*.complete.json")} == {s + ".complete.json" for s in scenes},
            "Missing/extra scene markers")
    markers = []
    for index, (scene, record) in enumerate(zip(scenes, records)):
        relative = "scenes/" + scene + ".complete.json"
        require(record.get("file") == relative and sha256_file(directory / relative) == record.get("sha256"), "Scene marker SHA256 mismatch")
        geometry = geometry_hashes(geometry_root, scene) if geometry_root is not None else None
        marker = validate_scene(directory, scene, index, manifest["run_identity_sha256"], geometry=geometry)
        require(marker["gate_verified"] == manifest["gate_verified"], "Mixed verification evidence across scenes")
        markers.append(marker)  # metadata only; all prediction arrays have already been released.
    return manifest, markers


def process_peak_memory():
    """Process-wide peak RSS on POSIX; explicit unavailable field on other systems."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(process_peak_rss_bytes=int(rss if sys.platform == "darwin" else rss * 1024))
    except ImportError:
        return dict(process_peak_rss_bytes=None, process_peak_rss_note="resource module unavailable")


def infer_scene(query, source, heads, *, scene, maximum_points=102400):
    import torch
    from target_adapter import MODEL_INPUT_KEYS, _indices
    require(set(heads) == set(ARMS) - {"S0"}, "Exactly six expanded heads are required")
    accumulators = {arm: Float32Accumulator(query) for arm in ARMS}
    started, forward_seconds, head_seconds = time.perf_counter(), 0., {arm: 0. for arm in ARMS}
    feature_hash = hashlib.sha256()
    base_difference = 0.
    for number, fragment in enumerate(query["fragment_list"]):
        tick = time.perf_counter()
        inputs = fragment["model_input"]
        index = _indices(fragment["index"], query["num_points"], unique=True)
        require(set(inputs) == MODEL_INPUT_KEYS and len(index) <= maximum_points, "Invalid/oversized fragment")
        require(np.array_equal(fragment["point_id"], query["point_id"][index]), "Shared fragment raw identity mismatch")
        # Hash geometry/model inputs plus mapping, in order; labels are never present.
        for key, value in [(k, inputs[k]) for k in sorted(inputs)] + [("index", index)]:
            value = np.ascontiguousarray(value)
            feature_hash.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
            feature_hash.update(memoryview(value).cast("B"))
        source.assert_frozen(check_hash=False)
        with torch.inference_mode():
            output = source.infer_fragment(inputs)
            require(set(output) == {"features", "base_logits"}, "FrozenSource output contract changed")
            features, base_logits = output["features"], output["base_logits"]
            require(tuple(features.shape) == (len(index), 256) and tuple(base_logits.shape) == (len(index), 12)
                    and features.dtype == torch.float32 and base_logits.dtype == torch.float32
                    and not features.requires_grad and not base_logits.requires_grad, "Invalid same-forward source tensors")
            # Moving source logits to CPU synchronizes the source timing.
            base_cpu = base_logits.cpu()
            forward_seconds += time.perf_counter() - tick
            tick_s0 = time.perf_counter()
            accumulators["S0"].add_logits(index, base_cpu, source_only=True)
            head_seconds["S0"] += time.perf_counter() - tick_s0
            for arm in ARMS[1:]:
                tick_head = time.perf_counter()
                head = heads[arm]
                require(not head.training and all(not p.requires_grad and p.grad is None for p in head.parameters()),
                        "Prediction head must be frozen/eval")
                for start in range(0, len(index), NUMERICS["head_chunk_points"]):
                    stop = min(start + NUMERICS["head_chunk_points"], len(index))
                    logits = head(features[start:stop]).float().cpu()
                    difference = float((logits[:, :12] - base_cpu[start:stop]).abs().max())
                    base_difference = max(base_difference, difference)
                    require(torch.allclose(logits[:, :12], base_cpu[start:stop], atol=5e-5, rtol=1e-4),
                            "Expanded head changed the frozen source logits")
                    accumulators[arm].add_logits(index[start:stop], logits)
                    del logits
                head_seconds[arm] += time.perf_counter() - tick_head
        source.assert_frozen(check_hash=False)
        print(json.dumps(dict(stage="query_fragment", scene=scene, fragment=number + 1,
            fragments=len(query["fragment_list"]), points=len(index), elapsed_seconds=time.perf_counter() - started)), flush=True)
        del output, features, base_logits, base_cpu
    require(len(query["fragment_list"]) > 0, "Empty query fragments")
    counts = accumulators["S0"].count
    require(all(np.array_equal(acc.count, counts) for acc in accumulators.values()), "Arms did not share coverage")
    stats = dict(fragments=len(query["fragment_list"]), backbone_forwards=len(query["fragment_list"]),
        contribution_min=int(counts.min()), contribution_max=int(counts.max()),
        shared_model_inputs_sha256=feature_hash.hexdigest(), source_base_max_abs_error=base_difference,
        source_forward_seconds=forward_seconds, head_softmax_accumulation_seconds=head_seconds,
        inference_seconds=time.perf_counter() - started,
        accumulator_bytes=sum(a.total.numel() * a.total.element_size() + a.count.nbytes for a in accumulators.values()))
    return accumulators, stats


def _commit_manifest(path, manifest):
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = digest_json(manifest)
    atomic_json(path, manifest)


def run_predictions(args):
    from target_adapter import TargetSceneAdapter, recipes_from_snapshots
    from live_model import FrozenSource, activate_repository
    spec, protocol, registration = [read_json(p) for p in (args.execution_spec, args.protocol, args.registration)]
    validate_protocol(protocol)
    validate_spec(spec, protocol)
    self_digest(registration, "manifest_sha256")
    require(registration["protocol_sha256"] == protocol["protocol_sha256"]
            and (registration["shot"], registration["trial"]) == (5, 1), "Registration protocol/budget mismatch")
    train, val = read_splits(args.target_root, registration, args.train_split, args.val_split)
    require(sha256_file(args.source_weight) == SOURCE_SHA and sha256_file(args.source_config) == CONFIG_SHA,
            "Actual source checkpoint/config changed")
    snapshots = Path(args.snapshot_dir)
    recipes = recipes_from_snapshots(snapshots / "source_phase1.py", snapshots / "pp_phase2.py")
    require(recipes["test_recipe"]["crop"] == dict(type="SphereCrop", point_max=102400, mode="all"), "Changed query fragment recipe")
    report = validate_live_report(args.live_verification, args, protocol, registration, spec, recipes)
    import torch
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "Launch with CUDA_VISIBLE_DEVICES=7; no other GPU is permitted")
    runtime = report["environment"]
    require(runtime.get("torch") == str(torch.__version__) and runtime.get("numpy") == np.__version__
            and runtime.get("python") == sys.version and Path(runtime["executable"]).resolve() == Path(sys.executable).resolve(),
            "Runtime differs from live verification")
    torch.set_num_threads(spec["gpu_execution"].get("threads", 4))
    heads, training = load_heads(args.training_dir, args.cache_dir, spec, protocol, registration,
                                 recipes["test_recipe"], args.target_root)
    require(training["source_state_sha256"] == report["source"]["state_sha256"], "Gate and training source states differ")
    gate_verified = dict(passed=True, report_sha256=report["report_sha256"], file_sha256=sha256_file(args.live_verification),
        real_official_preparation_verified=True, adapter_formal_eval_flag=False,
        scope=report["scope"], limitations=report["limitations"])
    code = {name: sha256_file(HERE / name) for name in IMPLEMENTATIONS}
    identity = dict(scenes=val, arms=list(ARMS), initialization_seeds=list(SEEDS), feature_seed=spec["feature_seed"],
        protocol_sha256=protocol["protocol_sha256"], protocol_file_sha256=sha256_file(args.protocol),
        registration_sha256=registration["manifest_sha256"], registration_file_sha256=sha256_file(args.registration),
        val_split_sha256=registration["val_split_sha256"], execution_spec_sha256=sha256_file(args.execution_spec),
        execution_spec_canonical_sha256=digest_json(spec), source_checkpoint_sha256=SOURCE_SHA,
        source_config_sha256=CONFIG_SHA, source_state_sha256=report["source"]["state_sha256"],
        source_backbone_sha256=report["source"]["backbone_sha256"], test_recipe_sha256=digest_json(recipes["test_recipe"]),
        gate_report_sha256=report["report_sha256"], implementation_sha256=code, training=training,
        numerics=NUMERICS, target_root=str(Path(args.target_root).resolve()), runtime=runtime)
    token = digest_json(identity)
    output = Path(args.out)
    path = output / "manifest.json"
    started = time.perf_counter()
    source = None
    with output_lock(output):
        if path.exists():
            require(args.resume, "Output exists; use --resume with identical inputs")
            manifest = read_json(path)
            self_digest(manifest, "manifest_sha256")
            require(manifest.get("schema") == RUN_SCHEMA and manifest.get("run_identity_sha256") == token
                    and manifest.get("identity") == identity, "Resume identity mismatch")
        else:
            require(not list(output.rglob("*.npz")) and not list(output.rglob("*.complete.json")), "Orphaned output without run identity")
            manifest = dict(schema=RUN_SCHEMA, status="running", identity=identity, run_identity_sha256=token,
                gate_verified=gate_verified, query_gt_loaded=False, scenes=[], sessions=[], started_unix=time.time())
            _commit_manifest(path, manifest)
        if manifest["status"] == "complete":
            validate_complete_predictions(output, expected_scenes=val, geometry_root=args.target_root)
            print(json.dumps(dict(stage="query_complete", reused_scenes=50, out=str(output))), flush=True)
            return manifest
        adapter = TargetSceneAdapter(args.target_root, protocol, registration, train, val, seed=spec["feature_seed"], **recipes)
        committed, reused = [], 0
        for index, scene in enumerate(val):
            scene_started = time.perf_counter()
            print(json.dumps(dict(stage="query_scene_start", scene=scene, scene_index=index + 1, total=50)), flush=True)
            hashes = geometry_hashes(args.target_root, scene)
            marker_path = output / "scenes" / (scene + ".complete.json")
            if marker_path.exists():
                require(args.resume, "Completed scene exists; explicit --resume is required")
                marker = validate_scene(output, scene, index, token, geometry=hashes)
                require(marker["gate_verified"] == gate_verified, "Resume gate evidence differs")
                reused += 1
                print(json.dumps(dict(stage="query_scene_reused", scene=scene, scene_index=index + 1)), flush=True)
            else:
                if source is None:
                    torch.cuda.set_device(0)
                    torch.cuda.set_per_process_memory_fraction(0.35, 0)
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    activate_repository(args.repository)
                    source = FrozenSource(args.source_config, args.source_weight, spec["feature_seed"], device="cuda:0")
                    source.assert_frozen(check_hash=True)
                    require(source.initial_state_sha256 == identity["source_state_sha256"]
                            and source.initial_backbone_sha256 == identity["source_backbone_sha256"], "Frozen source state differs from gate")
                    from head_train import tensor_state_hash
                    reference = source.make_head(SEEDS[0])
                    require(tensor_state_hash(reference, ("base_proto", "classifier")) == training["frozen_base_sha256"],
                            "Live source and trained heads have different base tensors")
                    del reference
                    heads = {arm: head.to("cuda:0").eval() for arm, head in heads.items()}
                torch.cuda.reset_peak_memory_stats(0)
                tick = time.perf_counter()
                query = adapter.prepare_query(scene, seed=spec["feature_seed"], formal_eval=False)
                preparation_seconds = time.perf_counter() - tick
                print(json.dumps(dict(stage="query_prepared", scene=scene, raw_points=query["num_raw_points"],
                    prepared_points=query["num_points"], fragments=len(query["fragment_list"]), seconds=preparation_seconds)), flush=True)
                accumulators, statistics = infer_scene(query, source, heads, scene=scene)
                records = {}
                tick = time.perf_counter()
                for arm in ARMS:
                    arrays = accumulators[arm].finalize()
                    relative = prediction_relative(scene, arm)
                    records[arm] = dict(file=relative, **save_prediction(output / relative, arrays))
                    del arrays
                save_seconds = time.perf_counter() - tick
                require(geometry_hashes(args.target_root, scene) == hashes, "Geometry changed during scene prediction")
                marker = dict(schema=SCENE_SCHEMA, complete=True, scene=scene, scene_index=index,
                    run_identity_sha256=token, arms=list(ARMS), predictions=records, geometry_sha256=hashes,
                    num_raw_points=int(query["num_raw_points"]), num_prepared_points=int(query["num_points"]),
                    coverage_complete=True, query_gt_loaded=False, gate_verified=gate_verified,
                    preparation_metadata=query["metadata"], feature_seed=spec["feature_seed"],
                    statistics=dict(statistics, preparation_seconds=preparation_seconds, save_seconds=save_seconds,
                        total_seconds=time.perf_counter() - scene_started),
                    peak_memory=dict(cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                        cuda_reserved_bytes=int(torch.cuda.max_memory_reserved(0)), **process_peak_memory()))
                marker["marker_sha256"] = digest_json(marker)
                atomic_json(marker_path, marker)  # commit only after all seven atomically saved predictions
                del accumulators, query
                print(json.dumps(dict(stage="query_scene_complete", scene=scene, scene_index=index + 1,
                    total=50, seconds=marker["statistics"]["total_seconds"], peak_memory=marker["peak_memory"])), flush=True)
            committed.append(dict(scene=scene, scene_index=index, file="scenes/" + scene + ".complete.json", sha256=sha256_file(marker_path)))
            manifest["scenes"] = committed
            _commit_manifest(path, manifest)
        if source is not None:
            source.assert_frozen(check_hash=True)
            require(source.state_hash() == identity["source_state_sha256"], "Source state changed during prediction")
            from head_train import tensor_state_hash
            for arm, head in heads.items():
                require(tensor_state_hash(head) == training["heads"][arm]["head_sha256"], "Head state changed during prediction")
        require(all(sha256_file(HERE / name) == value for name, value in code.items()), "Code changed during inference")
        manifest["sessions"].append(dict(elapsed_seconds=time.perf_counter() - started, reused_scenes=reused,
            predicted_scenes=50 - reused, **process_peak_memory()))
        manifest.update(status="complete", completed_unix=time.time(), source_frozen_verified=True)
        _commit_manifest(path, manifest)
        validate_complete_predictions(output, expected_scenes=val)
    print(json.dumps(dict(stage="query_complete", scenes=50, arms=7, predictions=350, out=str(output))), flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repository", "--repository-root", "--root", required=True)
    ap.add_argument("--source-config", "--config", required=True)
    ap.add_argument("--source-weight", "--weight", required=True)
    ap.add_argument("--target-root", required=True)
    ap.add_argument("--training-dir", required=True)
    ap.add_argument("--cache-dir", "--cache", required=True)
    ap.add_argument("--live-verification", required=True)
    ap.add_argument("--execution-spec", default=str(HERE / "execution_spec_gpu.json"))
    ap.add_argument("--protocol", default=str(HERE / "evidence/protocol_7plus18_candidate.json"))
    ap.add_argument("--registration", "--registration-manifest", default=str(HERE / "evidence/target_k5_trial1_manifest.json"))
    ap.add_argument("--snapshot-dir", default=str(HERE / "evidence/source_snapshot_20261106"))
    ap.add_argument("--train-split")
    ap.add_argument("--val-split")
    ap.add_argument("--out", "--output", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_predictions(args)


if __name__ == "__main__":
    main()
