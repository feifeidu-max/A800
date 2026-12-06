"""Fixed-policy numerical version of frozen registry inference on all 50 scenes.
Source weights/geometry retain the old gate; new sparse algorithms require an
independent numerical-validation report. No GT or checkpoint/model selection.
CPU float32 accumulation and per4096 registered-head arithmetic are unchanged.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
FIXED_VARIANT = "shared_source_fixed_spconv_v1"
RUNTIME_VARIANT = "spconv_fixed_single_descriptor_v1"
SCHEMA = "cross_domain_frozen_predictions_v1"
REGISTRY_SCHEMA = "cross_domain_frozen_heads_v1"
NUMERICS = dict(head_chunk_points=4096, head_forward="unchanged registered prototype/linear head.forward",
    softmax="torch.float32 CPU per4096 chunk", accumulation="CPU float32 indexed += in fragment order",
    transfer="one full-fragment logits30 CPU transfer per head", columns=30, features="same fragment forward; no averaging")
OLD_FILES = ("live_model.py", "target_adapter.py", "target_data.py", "novel_head.py", "protocol.py",
             "verify_live.py", "head_train.py", "run_query_predictions.py", "score_predictions.py")
NEW_FILES = ("run_frozen_head_predictions.py", "score_frozen_heads.py", "test_frozen_head_predictions.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def old_code(root=None):
    root = Path(root or HERE.parent).resolve()
    sys.path.insert(0, str(root))
    names = ("run_query_predictions", "score_predictions", "target_adapter", "target_data", "novel_head", "head_train", "live_model")
    modules = {}
    for name in names:
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == root / (name + ".py"), "Conflicting old-code import: " + name)
        modules[name] = module
    return SimpleNamespace(root=root, p=modules["run_query_predictions"], score=modules["score_predictions"],
        adapter=modules["target_adapter"], data=modules["target_data"], head=modules["novel_head"],
        train=modules["head_train"], live=modules["live_model"])


def code_hashes(old):
    return {**{"old/" + n: old.p.sha256_file(old.root / n) for n in OLD_FILES},
            **{"round2/" + n: old.p.sha256_file(HERE / n) for n in NEW_FILES}}


def linear_code(root, old):
    require(root is not None, "Linear heads require explicit --linear-code-root")
    path = (Path(root).resolve() / "linear_head.py").resolve()
    require(path.is_file(), "Missing authored linear_head.py")
    binding = dict(path=str(path), sha256=old.p.sha256_file(path))
    spec = importlib.util.spec_from_file_location("_registered_frozen_linear_head", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(old.p.sha256_file(path) == binding["sha256"], "Linear head source changed during import")
    return module.LinearNovelHead, binding


def validate_linear_binding(identity, old):
    if any(r.get("head_type", "prototype") == "linear" for r in identity["registry"]["models"]):
        binding = identity.get("head_binding", {}).get("linear_code") or {}
        require(isinstance(binding, dict), "Missing linear source binding")
        path = Path(binding.get("path", ""))
        require(path.is_absolute() and path.name == "linear_head.py" and
                old.p.sha256_file(path) == old.p.require_sha(binding.get("sha256"), "linear source"), "Linear head source identity changed")


def shared_binding(root, evidence, linear_root, old):
    require(root is not None and evidence is not None and linear_root is not None,
            "Shared forward requires --shared-forward-root, --shared-forward-evidence and --linear-code-root")
    paths = {n: Path(root).resolve() / n for n in ("shared_head_forward.py", "verify_shared_forward.py")}
    paths["linear_head.py"] = Path(linear_root).resolve() / "linear_head.py"
    return dict(evidence_path=str(Path(evidence).resolve()), evidence_sha256=old.p.sha256_file(evidence),
        files={n: dict(path=str(p.resolve()), sha256=old.p.sha256_file(p)) for n, p in paths.items()})


def validate_shared_binding(binding, old, *, runtime=False):
    require(isinstance(binding, dict), "Missing shared-forward binding")
    path = Path(binding.get("evidence_path", ""))
    require(path.is_absolute() and old.p.sha256_file(path) == old.p.require_sha(binding.get("evidence_sha256"), "shared evidence"),
            "Shared-forward evidence file changed")
    report = old.p.read_json(path)
    require(report.get("schema") == "shared_source_forward_equivalence_v1" and report.get("verified") is True
            and report.get("device") == "cuda:0", "Shared-forward evidence must be verified on cuda:0")
    old.p.require_sha(report.get("source_cache_identity"), "shared verification cache")
    names = {"shared_head_forward.py", "verify_shared_forward.py", "linear_head.py"}
    require(set(binding.get("files", {})) == names and set(report.get("code_sha256", {})) == names,
            "Shared-forward source bindings incomplete")
    for name, record in binding["files"].items():
        source = Path(record.get("path", ""))
        require(source.is_absolute() and source.name == name and old.p.sha256_file(source) ==
                old.p.require_sha(record.get("sha256"), name) == report["code_sha256"][name], "Shared-forward code hash mismatch: " + name)
    heads = {"Sinit_20261106", "B1_20261106", "A1_20261106"} | {
        "linear_%s_%d" % (space, seed) for space in ("full", "residual") for seed in (20261106, 20261107)}
    points = {"real_cached": 12001, "random": 8193}
    checks = report.get("checks", [])
    require(isinstance(checks, list) and len(checks) == 14 and
            {(r.get("features"), r.get("head")) for r in checks} == {(f, h) for f in points for h in heads},
            "Shared-forward evidence requires all 14 real/random head checks")
    for row in checks:
        require(type(row.get("points")) is int and row["points"] == points[row["features"]]
                and row.get("logits_max_abs") == 0 and all(row.get(k) is True for k in
                ("logits_exact", "softmax_exact", "overlap_sums_exact", "raw_predictions_exact")), "Shared-forward equivalence check failed")
    if runtime:
        import torch
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7" and torch.version.cuda is not None
                and str(torch.__version__) == report.get("torch"), "Shared forward requires the verified CUDA runtime on GPU7")
    return report


def numerical_binding(runtime_root, policy_path, validation_path, old):
    require(runtime_root and policy_path and validation_path, "Fixed prediction requires runtime/policy/numerical-validation")
    runtime_path = Path(runtime_root).resolve() / "fixed_spconv_runtime.py"
    policy_path, validation_path = Path(policy_path).resolve(), Path(validation_path).resolve()
    policy, validation = old.p.read_json(policy_path), old.p.read_json(validation_path)
    old.p.self_digest(policy, "policy_sha256")
    old.p.self_digest(validation, "report_sha256")
    binding = dict(schema="fixed_spconv_prediction_binding_v1", execution_variant=RUNTIME_VARIANT,
        runtime_module=dict(path=str(runtime_path), sha256=old.p.sha256_file(runtime_path)),
        policy=dict(path=str(policy_path), file_sha256=old.p.sha256_file(policy_path), canonical_sha256=policy["policy_sha256"]),
        validation=dict(path=str(validation_path), file_sha256=old.p.sha256_file(validation_path), report_sha256=validation["report_sha256"]),
        runtime_identity=validation["runtime_identity"], runtime_identity_sha256=validation["runtime_identity_sha256"],
        static_library_sha256=old.p.digest_json(validation["runtime_identity"]["installed_library"]))
    validate_numerical_binding(binding, old)
    return binding


def validate_process_evidence(report, path, validation, binding, old):
    require(report.get("schema") == "fixed_spconv_multiscene_probe_v1" and report.get("status") == "complete"
        and report.get("complete") is True and report.get("query_gt_loaded") is False and report.get("exit_code") == 0,
        "Numerical process report incomplete/inexact")
    require(report["runtime_identity"] == binding["runtime_identity"]
        and report["runtime_identity_sha256"] == binding["runtime_identity_sha256"]
        and report["validation_reference_registry"] == validation["validation_reference_registry"], "Process runtime/reference differs")
    expected_source = dict(state_sha256=validation["source_binding"]["source_state_sha256"],
                           backbone_sha256=validation["source_binding"]["source_backbone_sha256"])
    require(report["source_state_before"] == report["source_state_after"] == expected_source
        and report["head_states_before"] == report["head_states_after"] and len(report["head_states_before"]) == 68,
        "Process source/heads not frozen")
    check_runtime_state(report["runtime_state_before"], binding, old, installed=True, require_calls=False)
    check_runtime_state(report["runtime_state_after_forward"], binding, old, installed=True)
    check_runtime_state(report["runtime_state_after_remove"], binding, old, installed=False)
    require(report["cleanup"]["runtime_removed"] is True and report["cleanup"]["errors"] == [], "Process runtime cleanup failed")
    require([r["scene"] for r in report["scenes"]] == validation["scenes"] and
            [r["scene_index"] for r in report["scenes"]] == list(range(3)), "Process lacks full first-three scenes")
    signatures = []
    for number, item in enumerate(report["scenes"]):
        scene = item["scene"]
        require(item["file"] == scene + "/scene.json", "Invalid numerical scene evidence path")
        scene_path = old.p.safe_child(Path(path).parent, item["file"])
        require(old.p.sha256_file(scene_path) == item["file_sha256"], "Numerical scene evidence bytes changed")
        record = old.p.read_json(scene_path)
        old.p.self_digest(record, "report_sha256")
        require(record["report_sha256"] == item["report_sha256"] and record["schema"] == "fixed_spconv_scene_evidence_v1"
            and record["scene"] == scene and record["scene_index"] == number and record["complete"] is True
            and record["query_gt_loaded"] is False and record["raw_direct_shared_exact"] is True
            and record["source_state_before"] == record["source_state_after"] == expected_source
            and record["geometry_sha256"] == validation["source_binding"]["geometry_sha256"][scene], "Scene numerical evidence identity/frozen check failed")
        fragments = record["fragments"]
        require(len(fragments) == record["fragment_count"] == item["fragments"] > 0 and
            [f["fragment"] for f in fragments] == list(range(1, len(fragments) + 1)), "Incomplete numerical fragment coverage")
        fragment_signatures = []
        for f in fragments:
            require(f["source_primary"] == f["source_repeat"] and all(f["repeat_exact"].get(k) is True for k in ("features", "base_logits"))
                and f["same_features_direct_shared_exact"] is True
                and f["head_logits"]["direct"] == f["head_logits"]["shared_full68"]
                and f["head_softmax_sha256"]["direct"] == f["head_softmax_sha256"]["shared_full68"]
                and f["rng"]["restored"] is True and f["rng"]["repeat_starts_same"] is True, "Numerical fragment not exact")
            for k, columns in (("features", 256), ("base_logits", 12)):
                tensor = f["source_primary"][k]
                require(tensor["dtype"] == "torch.float32" and tensor["shape"] == [f["points"], columns], "Source numerical tensor shape differs")
                old.p.require_sha(tensor["sha256"], "numerical source tensor")
            old.p.require_sha(f["input_sha256"], "numerical fragment input")
            old.p.require_sha(f["head_softmax_sha256"]["direct"], "numerical softmax")
            fragment_signatures.append({k: f[k] for k in ("fragment", "points", "input_sha256", "source_primary", "head_logits", "head_softmax_sha256")})
        require(set(record["predictions"]) == {"direct", "shared_full68"}, "Missing raw numerical replay routes")
        predictions = {}
        for route, artifact in record["predictions"].items():
            require(artifact["file"] == route + ".rawint64.npz", "Invalid replay artifact filename")
            raw_path = old.p.safe_child(scene_path.parent, artifact["file"])
            prediction = old.p.read_prediction(raw_path, artifact, record["num_raw_points"])
            expected_ids = np.arange(len(prediction), dtype=np.int64)
            require(artifact["array_sha256"] == dict(point_id=hashlib.sha256(expected_ids.tobytes()).hexdigest(),
                pred_internal=hashlib.sha256(prediction.tobytes()).hexdigest()), "Replay raw array hash changed")
            predictions[route] = prediction
        require(np.array_equal(predictions["direct"], predictions["shared_full68"]), "Replay raw routes differ")
        for sample in record["feature_samples"].values():
            sample_path = old.p.safe_child(scene_path.parent, sample["file"])
            require(old.p.sha256_file(sample_path) == sample["sha256"] and sample_path.stat().st_size == sample["bytes"], "Feature sample bytes changed")
            array = np.load(sample_path, allow_pickle=False)
            require(list(array.shape) == sample["shape"] and str(array.dtype) == sample["dtype"]
                and hashlib.sha256(array.tobytes()).hexdigest() == sample["array_sha256"], "Feature sample array changed")
        signatures.append(dict(scene=scene, fragments=fragment_signatures, raw_array_sha256=record["predictions"]["direct"]["array_sha256"],
            geometry_sha256=record["geometry_sha256"], shared_inputs_sha256=record["shared_inputs_sha256"], num_raw_points=record["num_raw_points"]))
    return signatures


def validate_numerical_binding(binding, old):
    """CPU file validation only; scorer never imports/installs the CUDA runtime."""
    require(isinstance(binding, dict) and binding.get("schema") == "fixed_spconv_prediction_binding_v1"
            and binding.get("execution_variant") == RUNTIME_VARIANT, "Missing fixed numerical-runtime binding")
    for key, hash_key in (("runtime_module", "sha256"), ("policy", "file_sha256"), ("validation", "file_sha256")):
        item = binding[key]
        path = Path(item["path"])
        require(path.is_absolute() and path.is_file() and old.p.sha256_file(path) == old.p.require_sha(item[hash_key], key),
                "Numerical-runtime file changed: " + key)
    policy, validation = old.p.read_json(binding["policy"]["path"]), old.p.read_json(binding["validation"]["path"])
    old.p.self_digest(policy, "policy_sha256")
    old.p.self_digest(validation, "report_sha256")
    require(policy["schema"] == "spconv_fixed_algorithm_policy_v1" and policy["policy_sha256"] == binding["policy"]["canonical_sha256"], "Policy identity changed")
    require(validation.get("schema") == "fixed_spconv_numerical_validation_v1" and validation.get("status") == "passed"
        and validation.get("passed") is True
        and validation.get("execution_variant") == RUNTIME_VARIANT
        and validation["report_sha256"] == binding["validation"]["report_sha256"]
        and validation["runtime_source_sha256"] == binding["runtime_module"]["sha256"]
        and validation["policy_sha256"] == policy["policy_sha256"], "New numerical-runtime validation missing/failed")
    required = ("two_fresh_processes", "same_source_binding", "same_runtime_identity", "first_three_scenes_complete",
        "all_fragments_covered", "source_features_repeat_exact", "source_features_cross_process_exact",
        "source_base_logits_exact", "same_features_direct_shared_exact", "raw_predictions_within_process_exact",
        "raw_predictions_cross_process_exact", "source_and_heads_frozen", "runtime_clean", "artifact_hashes_verified")
    require(all(validation.get("checks", {}).get(k) is True for k in required), "Incomplete fixed numerical-validation checks")
    identity = binding["runtime_identity"]
    require(identity == validation["runtime_identity"] and old.p.digest_json(identity) == binding["runtime_identity_sha256"]
        == validation["runtime_identity_sha256"] and identity["runtime_source_sha256"] == binding["runtime_module"]["sha256"]
        and identity["policy_sha256"] == policy["policy_sha256"] and identity["execution_variant"] == RUNTIME_VARIANT
        and identity["synthetic_cpu_backend"] is False, "Runtime static identity differs")
    require(binding["static_library_sha256"] == old.p.digest_json(identity["installed_library"])
            == validation["static_library_sha256"], "Static library digest differs")
    for item in identity["installed_library"]["modules"].values():
        path = Path(item["path"])
        require(path.is_absolute() and old.p.sha256_file(path) == item["sha256"], "Installed sparse-library code changed")
    evidence = validation.get("evidence_reports", [])
    require(isinstance(evidence, list) and len(evidence) == 2, "Numerical validation needs exactly two fresh-process reports")
    require(len({x["process"]["pid"] for x in evidence}) == 2 and len({x["process"]["uuid"] for x in evidence}) == 2,
            "Numerical evidence must come from distinct processes")
    source_binding = validation["source_binding"]
    require(validation["scenes"] == source_binding["scenes"] and len(validation["scenes"]) == 3
            and len(set(validation["scenes"])) == 3 and set(source_binding["geometry_sha256"]) == set(validation["scenes"]),
            "Numerical validation must cover three whole scenes")
    process_signatures = []
    for item in evidence:
        path = Path(item["path"])
        require(path.is_absolute() and old.p.sha256_file(path) == item["file_sha256"], "Numerical evidence bytes changed")
        report = old.p.read_json(path)
        old.p.self_digest(report, "report_sha256")
        require(report["report_sha256"] == item["report_sha256"]
            and item["source_binding_sha256"] == old.p.digest_json(source_binding)
            and item["runtime_identity_sha256"] == binding["runtime_identity_sha256"]
            and report["source_binding"] == source_binding and report["process"] == item["process"],
            "Numerical evidence identity/source/process changed")
        process_signatures.append(validate_process_evidence(report, path, validation, binding, old))
    require(process_signatures[0] == process_signatures[1], "Fresh-process source/logits/raw-array evidence differs")
    require({old.p.digest_json(e["policy_key"]) for e in policy["entries"]} ==
            {old.p.digest_json(k) for k in identity["policy_keys"]}, "Policy key set differs")
    return policy


def validate_numerical_source(binding, prediction_identity, old, *, live_gate=None, geometry_root=None):
    validation = old.p.read_json(binding["validation"]["path"])
    source, reference = validation["source_binding"], validation["validation_reference_registry"]
    identity = prediction_identity
    registry, registration = identity["registry"], identity["registration"]
    expected = dict(source_checkpoint_sha256=old.p.SOURCE_SHA, source_config_sha256=old.p.CONFIG_SHA,
        source_state_sha256=identity["source_state_sha256"], source_backbone_sha256=identity["source_backbone_sha256"],
        source_head_file_sha256=identity["head_binding"]["source_head_sha256"],
        frozen_base_sha256=identity["head_binding"]["frozen_base_sha256"], protocol_sha256=registry["protocol_sha256"],
        protocol_file_sha256=identity["protocol_file_sha256"], registration_sha256=old.p.digest_json(registration),
        train_split_sha256=registration["train_split_sha256"], val_split_sha256=registration["val_split_sha256"],
        recipe_sha256=identity["recipe_sha256"], feature_seed=registry["feature_seed"],
        live_gate_report_sha256=identity["gate"]["report_sha256"], scenes=identity["scenes"][:3])
    require(all(source.get(k) == value for k, value in expected.items()), "New runtime validation refers to different source/geometry")
    require(reference["model_count"] == 68, "Reference validation registry must retain its original 68-model scope")
    for field in ("registry_sha256", "registry_file_sha256", "target_checkpoint_sha256", "target_head_sha256"):
        old.p.require_sha(reference[field], "validation reference " + field)
    target = next((r for r in registry["models"] if r["id"] == reference["target_model_id"]), None)
    require(target is not None and target["head_sha256"] == reference["target_head_sha256"]
        and target.get("checkpoint_sha256", target.get("sha256")) == reference["target_checkpoint_sha256"],
        "Validated reference B2 checkpoint/head is absent from new registry")
    for group in ("live_source_sha256", "loaded_pointcept_modules_sha256"):
        for name, expected_sha in source[group].items():
            require(Path(name).is_absolute() and old.p.sha256_file(name) == expected_sha, "Validated live source changed")
        if live_gate is not None:
            require(source[group] == live_gate["bindings"].get(group, {}), "Runtime validation live modules differ from source gate")
    if geometry_root is not None:
        for scene in expected["scenes"]:
            require(old.p.geometry_hashes(geometry_root, scene) == source["geometry_sha256"][scene],
                    "Validation-scene geometry changed")
    return source


def check_runtime_state(state, binding, old, *, installed, require_calls=True):
    old.p.self_digest(state, "state_sha256")
    require(state["installed"] is installed and state["poisoned"] is False and state["failures"] == []
        and state["identity"] == binding["runtime_identity"]
        and state["identity_sha256"] == binding["runtime_identity_sha256"], "Runtime state failed or identity changed")
    if require_calls:
        require(type(state["calls"]) is int and state["calls"] > 0, "No fixed sparse operations executed")
    expected = {old.p.digest_json(k) for k in binding["runtime_identity"]["policy_keys"]}
    actual = [old.p.digest_json(row["policy_key"]) for row in state["per_key"]]
    require(len(actual) == len(set(actual)) and set(actual) == expected, "Runtime key coverage/identity changed")
    require(sum(row["calls"] for row in state["per_key"]) == state["calls"]
        and all(row["constructor_candidates"] == 1 and row["calls"] == row["cache_verified_calls"] + row["center_only_calls"]
                for row in state["per_key"]), "Runtime singleton/call accounting failed")
    if require_calls:
        require(all(row["calls"] > 0 for row in state["per_key"]), "Not every registered sparse key was exercised")
    return state


class NumericalRuntimeSession:
    def __init__(self, module, binding, old, output):
        self.module, self.binding, self.old, self.output = module, binding, old, Path(output)
        self.state, self.before, self.after, self.removed, self.receipt = None, None, None, None, None

    def install(self):
        require(self.state is None, "Runtime already installed")
        policy = validate_numerical_binding(self.binding, self.old)
        self.state = self.module.install(policy, expected_policy_sha256=self.binding["policy"]["canonical_sha256"])
        self.before = check_runtime_state(self.state.metadata(), self.binding, self.old, installed=True, require_calls=False)
        return self.state

    def checkpoint(self):
        require(self.state is not None, "Runtime was not installed before forward")
        return check_runtime_state(self.state.metadata(), self.binding, self.old, installed=True)

    def close(self, execution_error=None):
        if self.receipt is not None:
            return self.receipt
        if self.state is None:
            return None  # Read-only resume must not replace the previous real cleanup receipt.
        cleanup_error = None
        try:
            if self.state is not None:
                self.after = self.state.metadata()
        finally:
            if self.state is not None:
                try:
                    self.state.remove()
                except BaseException as exc:
                    cleanup_error = dict(type=type(exc).__name__, message=str(exc))
                finally:
                    self.removed = self.state.metadata()
            receipt = dict(schema="fixed_spconv_prediction_runtime_receipt_v1", numerical_runtime=self.binding,
                installed_in_this_process=self.state is not None, before=self.before, after_forward=self.after,
                after_remove=self.removed, execution_error=execution_error, cleanup_error=cleanup_error)
            receipt["receipt_sha256"] = self.old.p.digest_json(receipt)
            self.old.p.atomic_json(self.output / "numerical_runtime_cleanup.json", receipt)
            self.receipt = receipt
        require(cleanup_error is None, "Failed to restore runtime ops aliases")
        if self.state is not None:
            check_runtime_state(self.removed, self.binding, self.old, installed=False,
                                require_calls=execution_error is None)
        return receipt


@contextmanager
def numerical_runtime_session(binding, old, output):
    path = binding["runtime_module"]["path"]
    spec = importlib.util.spec_from_file_location("_fixed_prediction_numerical_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(old.p.sha256_file(path) == binding["runtime_module"]["sha256"], "Runtime changed on import")
    session, failure = NumericalRuntimeSession(module, binding, old, output), None
    try:
        yield session
    except BaseException as exc:
        failure = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        session.close(failure)


def validate_execution_variant(identity, old):
    require(identity.get("execution_variant") == FIXED_VARIANT, "This code requires the new fixed numerical execution version")
    binding = identity.get("sharedforward")
    validate_shared_binding(binding, old)
    linear = identity.get("head_binding", {}).get("linear_code")
    if linear is not None:
        require(linear == binding["files"]["linear_head.py"], "Shared forward and registry use different linear code")
    validate_numerical_binding(identity.get("numerical_runtime"), old)
    require(identity["registry"].get("fixed86", {}).get("numerical_runtime") == identity["numerical_runtime"],
            "Registry fixed86 numerical binding differs from prediction identity")


def load_shared_forward(root, evidence, linear_root, old):
    binding = shared_binding(root, evidence, linear_root, old)
    validate_shared_binding(binding, old, runtime=True)
    path = binding["files"]["shared_head_forward.py"]["path"]
    spec = importlib.util.spec_from_file_location("_verified_shared_forward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    validate_shared_binding(binding, old, runtime=True)
    return SimpleNamespace(forward=module.shared_fragment_logits_cpu, binding=binding, first_query_check=None)


def check_shared_chunk(features, heads, forward):
    import torch
    part = features[:4096]
    require(0 < len(part) <= 4096 and part.dtype == torch.float32, "Invalid first-query verification features")
    with torch.inference_mode():
        shared = forward(part, heads)
        require(set(shared) == set(heads), "Shared forward omitted/added a registered head")
        for mid, head in heads.items():
            expected, actual = head(part).cpu(), shared[mid]
            require(actual.device.type == "cpu" and actual.dtype == expected.dtype == torch.float32
                    and actual.shape == expected.shape == (len(part), 30) and torch.equal(expected, actual),
                    "First-query shared logits are not exactly equal: " + mid)
    return dict(device=str(part.device), points=len(part), model_ids=list(heads),
        logits_exact={mid: True for mid in heads}, feature_sha256=hashlib.sha256(part.cpu().contiguous().numpy().tobytes()).hexdigest())


def validate_registry(registry, protocol, old):
    require(registry.get("schema") == REGISTRY_SCHEMA and registry.get("protocol_sha256") == protocol["protocol_sha256"]
            and registry.get("source_checkpoint_sha256") == old.p.SOURCE_SHA and registry.get("feature_seed") == 20261106,
            "Registry protocol/source/feature seed mismatch")
    models = registry.get("models")
    require(isinstance(models, list) and len(models) > 0, "Empty registry")
    ids, tuples, bases = set(), set(), set()
    for row in models:
        mid = row.get("id")
        require(isinstance(mid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", mid) and mid not in ids,
                "Invalid/duplicate model ID")
        ids.add(mid)
        require(isinstance(row.get("candidate"), str) and row["candidate"] and row.get("role") in ("baseline", "method", "ablation"), "Candidate/role required")
        require(type(row.get("shot")) is int and row["shot"] in (1, 5) and type(row.get("trial")) is int
                and 1 <= row["trial"] <= 5 and type(row.get("seed")) is int and row["seed"] in (20261106, 20261107), "Invalid shot/trial/seed")
        head_type = row.get("head_type", "prototype")
        require(head_type in ("prototype", "linear"), "Unknown registry head_type")
        require(row.get("feature_space") in ("full", "residual") if head_type == "linear" else "feature_space" not in row,
                "Linear feature_space must be explicit full/residual; prototype has no feature_space field")
        key = (row["candidate"], row["shot"], row["trial"], row["seed"])
        require(key not in tuples, "Duplicate candidate/shot/trial/seed")
        tuples.add(key)
        require(isinstance(row.get("checkpoint"), str) and Path(row["checkpoint"]).is_absolute(), "Checkpoint must be an absolute path")
        sha = row.get("checkpoint_sha256", row.get("sha256"))
        old.p.require_sha(sha, "checkpoint")
        require("sha256" not in row or row["sha256"] == sha, "Ambiguous checkpoint hashes")
        for name in ("head_sha256", "frozen_base_sha256", "cache_identity_sha256"):
            old.p.require_sha(row.get(name), name)
        bases.add(row["frozen_base_sha256"])
    require(len(bases) == 1, "All registered heads must share exactly one frozen source head")
    lookup = {r["id"]: r for r in models}
    for row in models:
        if row["role"] in ("method", "ablation"):
            base = lookup.get(row.get("baseline_id"), {})
            require(base.get("role") == "baseline" and all(base.get(k) == row[k] for k in ("shot", "trial", "seed"))
                    and base.get("cache_identity_sha256") == row["cache_identity_sha256"], "Method needs explicit same-budget/cache baseline_id")
    return models


def load_heads(registry, source_head, source_head_sha256, protocol, old, *, linear_code_root=None):
    import torch
    models = validate_registry(registry, protocol, old)
    linear_factory, linear_binding = (linear_code(linear_code_root, old)
        if any(r.get("head_type", "prototype") == "linear" for r in models) else (None, None))
    require(old.p.sha256_file(source_head) == old.p.require_sha(source_head_sha256, "source-head file"), "Source-head file hash mismatch")
    state = torch.load(str(source_head), map_location="cpu", weights_only=True)
    old.p.validate_tensor_state(state, old.p.BASE_SHAPES)
    source = old.head.CrossDomainHead.from_source_state(state, old.head.SOURCE_BASE_NAMES, seed=registry["feature_seed"])
    base_hash = old.train.tensor_state_hash(source, ("base_proto", "classifier"))
    heads, bindings = {}, {}
    for row in models:
        path = Path(row["checkpoint"])
        expected_sha = row.get("checkpoint_sha256", row.get("sha256"))
        require(old.p.sha256_file(path) == expected_sha, "Checkpoint bytes mismatch: " + row["id"])
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        head_type = row.get("head_type", "prototype")
        schema = "cross_domain_linear_head_v1" if head_type == "linear" else "cross_domain_head_v1"
        expected = dict(schema=schema, candidate=row["candidate"], shot=row["shot"], trial=row["trial"],
            seed=row["seed"], head_sha256=row["head_sha256"], frozen_base_sha256=base_hash,
            cache_identity_sha256=row["cache_identity_sha256"], protocol_sha256=protocol["protocol_sha256"],
            source_checkpoint_sha256=old.p.SOURCE_SHA, num_internal_classes=30)
        if head_type == "linear":
            expected["feature_space"] = row["feature_space"]
        require(isinstance(payload, dict) and all(payload.get(k) == v for k, v in expected.items()), "Checkpoint identity mismatch: " + row["id"])
        require(payload.get("head_type", head_type) == head_type, "Checkpoint head_type differs from registry")
        require(row["frozen_base_sha256"] == base_hash and isinstance(payload.get("arm"), str) and payload["arm"], "Missing arm/changed source base")
        require(type(payload.get("step")) is int and payload["step"] == 18 * row["shot"] * 10, "Only fixed final full-support checkpoints are accepted")
        initial = old.p.require_sha(payload.get("initial_head_sha256"), "initial head")
        require("initial_head_sha256" not in row or row["initial_head_sha256"] == initial, "Initial head identity mismatch")
        # Support imprinting changes initialization: never substitute a random Sinit hash.
        shapes = (dict(old.p.BASE_SHAPES, **{"novel_classifier.weight": (18, 256), "novel_classifier.bias": (18,)})
                  if head_type == "linear" else old.p.HEAD_SHAPES)
        old.p.validate_tensor_state(payload.get("state_dict"), shapes)
        head = (linear_factory(source, seed=row["seed"], feature_space=row["feature_space"]) if head_type == "linear"
                else old.head.CrossDomainHead.from_source_state(state, old.head.SOURCE_BASE_NAMES, seed=row["seed"]))
        head.load_state_dict(payload["state_dict"], strict=True)
        require(old.train.tensor_state_hash(head) == row["head_sha256"] and
                old.train.tensor_state_hash(head, ("base_proto", "classifier")) == base_hash, "Head tensor hash mismatch")
        if "source_head_file_sha256" in payload:
            old.p.require_sha(payload["source_head_file_sha256"], "training source-head serialization")
        heads[row["id"]] = head.requires_grad_(False).eval()
        bindings[row["id"]] = dict(initial_head_sha256=initial, step=payload["step"], arm=payload["arm"],
                                   head_type=head_type, feature_space=row.get("feature_space"))
    return heads, dict(source_head_sha256=source_head_sha256, frozen_base_sha256=base_hash,
                       checkpoints=bindings, linear_code=linear_binding)


def relative_prediction(scene, model):
    return "predictions/%s/%s.rawint64.npz" % (scene, model)


def seal(path, value, field, old):
    value.pop(field, None)
    value[field] = old.p.digest_json(value)
    old.p.atomic_json(path, value)


def validate_scene(directory, scene, index, identity, old, *, geometry=None):
    marker = old.p.read_json(Path(directory) / "scenes" / (scene + ".complete.json"))
    old.p.self_digest(marker, "marker_sha256")
    ids = [r["id"] for r in identity["registry"]["models"]]
    require(marker.get("schema") == SCHEMA and marker.get("complete") is True and marker.get("scene") == scene
            and marker.get("scene_index") == index and marker.get("identity_sha256") == old.p.digest_json(identity)
            and marker.get("model_ids") == ids and set(marker.get("predictions", {})) == set(ids), "Scene identity/order/coverage mismatch")
    require(marker.get("coverage_complete") is True and marker.get("query_gt_loaded") is False, "Scene coverage/GT boundary failed")
    require(set(marker.get("geometry_sha256", {})) == {"coord", "color", "normal"}, "Missing geometry identity")
    check_runtime_state(marker.get("numerical_runtime_state", {}), identity["numerical_runtime"], old, installed=True)
    first_feature = marker.get("statistics", {}).get("first_fragment_features", {})
    require(first_feature.get("scene") == scene and first_feature.get("fragment") == 1
        and type(first_feature.get("points")) is int and 0 < first_feature["points"] <= 4096
        and first_feature.get("device") == "cuda:0", "Missing per-scene first-fragment feature anchor")
    old.p.require_sha(first_feature.get("feature_sha256"), "first fragment feature")
    for value in marker["geometry_sha256"].values():
        old.p.require_sha(value, "geometry")
    if geometry is not None:
        require(marker["geometry_sha256"] == geometry, "Scene geometry changed")
    for mid in ids:
        record = marker["predictions"][mid]
        relative = relative_prediction(scene, mid)
        require(record.get("file") == relative, "Prediction/model identity mismatch")
        old.p.read_prediction(old.p.safe_child(directory, relative), record, marker["num_raw_points"])
    return marker


def validate_complete(directory, protocol, old, *, expected_scenes=None, geometry_root=None):
    manifest = old.p.read_json(Path(directory) / "manifest.json")
    old.p.self_digest(manifest, "manifest_sha256")
    identity = manifest["identity"]
    require(manifest.get("schema") == SCHEMA and manifest.get("status") == "complete" and manifest.get("query_gt_loaded") is False
            and manifest.get("identity_sha256") == old.p.digest_json(identity) and manifest.get("frozen_verified") is True,
            "Incomplete/changed prediction manifest")
    models = validate_registry(identity["registry"], protocol, old)
    validate_linear_binding(identity, old)
    validate_execution_variant(identity, old)
    validate_numerical_source(identity["numerical_runtime"], identity, old, geometry_root=geometry_root)
    require(identity.get("registry_sha256") == old.p.digest_json(identity["registry"]) and identity.get("numerics") == NUMERICS
            and identity.get("code_sha256") == code_hashes(old), "Registry/numerics/code identity changed")
    gate = identity.get("gate", {})
    require(gate.get("source_geometry_verified") is True and gate.get("new_methods_verified_by_old_gate") is False,
            "Missing source/geometry gate or invalid method claim")
    old.p.require_sha(gate.get("report_sha256"), "source/geometry gate")
    scenes = identity["scenes"]
    require(len(scenes) == len(set(scenes)) == 50 and all(re.fullmatch(r"[0-9a-f]{10}", s) for s in scenes), "Require 50 original scenes")
    require(expected_scenes is None or scenes == list(expected_scenes), "Original scene order/count changed")
    records = manifest.get("scenes", [])
    require([r["scene"] for r in records] == scenes and [r["scene_index"] for r in records] == list(range(50)), "Commit order/count mismatch")
    expected = {relative_prediction(s, r["id"]) for s in scenes for r in models}
    actual = {p.relative_to(directory).as_posix() for p in (Path(directory) / "predictions").rglob("*.npz")}
    require(actual == expected and {p.name for p in (Path(directory) / "scenes").glob("*.complete.json")} ==
            {s + ".complete.json" for s in scenes}, "Missing/extra prediction or scene commit")
    markers = []
    for index, record in enumerate(records):
        scene = scenes[index]
        relative = "scenes/" + scene + ".complete.json"
        require(record["file"] == relative and old.p.sha256_file(Path(directory) / relative) == record["sha256"], "Scene commit file hash changed")
        markers.append(validate_scene(directory, scene, index, identity, old,
            geometry=None if geometry_root is None else old.p.geometry_hashes(geometry_root, scene)))
    if identity.get("execution_variant") == FIXED_VARIANT:
        first = next((m["statistics"].get("shared_first_query_check") for m in markers
                      if m["statistics"].get("shared_first_query_check") is not None), None)
        ids = [r["id"] for r in models]
        require(isinstance(first, dict) and first.get("device") == "cuda:0" and type(first.get("points")) is int
                and 0 < first["points"] <= 4096 and first.get("model_ids") == ids
                and first.get("logits_exact") == {mid: True for mid in ids}, "Missing actual-query all-head equivalence check")
        old.p.require_sha(first.get("feature_sha256"), "first-query features")
    runtime_final = manifest.get("numerical_runtime_final", {})
    check_runtime_state(runtime_final.get("after_forward", {}), identity["numerical_runtime"], old, installed=True)
    check_runtime_state(runtime_final.get("after_remove", {}), identity["numerical_runtime"], old, installed=False)
    require(runtime_final.get("cleanup_error") is None and runtime_final.get("execution_error") is None,
            "Runtime failed or did not clean up")
    old.p.self_digest(runtime_final, "receipt_sha256")
    require(runtime_final["numerical_runtime"] == identity["numerical_runtime"], "Runtime final receipt binding differs")
    return manifest, markers  # only metadata survives preflight, never all 50 arrays


def fragment_logits_cpu(head, features):
    import torch
    # Same head, same chunk boundaries, same matrix shapes; only transfer grouping changes.
    return torch.cat([head(part) for part in features.split(4096)], dim=0).cpu()


def infer_query(query, source, heads, old, scene, *, shared=None):
    import torch
    require(all(not head.training and all(not p.requires_grad and p.grad is None for p in head.parameters())
                for head in heads.values()), "All prediction heads must remain frozen/eval")
    acc = {mid: old.p.Float32Accumulator(query) for mid in heads}
    started, source_seconds = time.perf_counter(), 0.
    head_seconds, digest, max_error = {mid: 0. for mid in heads}, hashlib.sha256(), 0.
    shared_seconds, equivalence_seconds, first_check, first_feature = 0., 0., None, None
    require(len(query["fragment_list"]) > 0, "No query fragments")
    for number, fragment in enumerate(query["fragment_list"]):
        inputs, index = fragment["model_input"], fragment["index"]
        index = old.adapter._indices(index, query["num_points"], unique=True)
        require(set(inputs) == old.adapter.MODEL_INPUT_KEYS and len(index) <= 102400
                and np.array_equal(fragment["point_id"], query["point_id"][index]), "Invalid shared geometry fragment")
        for key, value in [(k, inputs[k]) for k in sorted(inputs)] + [("index", index)]:
            value = np.ascontiguousarray(value)
            digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
            digest.update(memoryview(value).cast("B"))
        source.assert_frozen(check_hash=False)
        tick = time.perf_counter()
        with torch.inference_mode():
            output = source.infer_fragment(inputs)
            features, base = output["features"], output["base_logits"].cpu()
            require(features.shape == (len(index), 256) and features.dtype == base.dtype == torch.float32
                    and base.shape == (len(index), 12), "Source output shape/precision mismatch")
            source_seconds += time.perf_counter() - tick
            if number == 0:
                anchor = features[:4096].detach().cpu().contiguous()
                first_feature = dict(scene=scene, fragment=1, points=len(anchor), device=str(features.device),
                    feature_sha256=hashlib.sha256(anchor.numpy().tobytes()).hexdigest())
                del anchor
            shared_logits = None
            if shared is not None:
                require(features.device == torch.device("cuda:0") and all(next(h.parameters()).device == features.device for h in heads.values()),
                        "Production shared forward must execute on cuda:0")
                if shared.first_query_check is None:
                    tick_check = time.perf_counter()
                    first_check = check_shared_chunk(features, heads, shared.forward)
                    first_check.update(scene=scene, fragment=number + 1)
                    shared.first_query_check = first_check
                    equivalence_seconds += time.perf_counter() - tick_check
                tick_shared = time.perf_counter()
                shared_logits = shared.forward(features, heads)
                require(set(shared_logits) == set(heads), "Shared forward omitted/added a head")
                shared_seconds += time.perf_counter() - tick_shared
            for mid, head in heads.items():
                tick = time.perf_counter()
                logits = fragment_logits_cpu(head, features) if shared_logits is None else shared_logits.pop(mid)
                error = float((logits[:, :12] - base).abs().max())
                max_error = max(max_error, error)
                require(torch.allclose(logits[:, :12], base, atol=5e-5, rtol=1e-4), "Head changed frozen base logits")
                for start in range(0, len(index), 4096):
                    acc[mid].add_logits(index[start:start + 4096], logits[start:start + 4096])
                head_seconds[mid] += time.perf_counter() - tick
                del logits
        del output, features, base
        source.assert_frozen(check_hash=False)
        print(json.dumps(dict(stage="registry_query", scene=scene, fragment=number + 1,
            fragments=len(query["fragment_list"]), models=len(heads), elapsed_seconds=time.perf_counter() - started)), flush=True)
    return acc, dict(backbone_forwards=len(query["fragment_list"]), source_seconds=source_seconds,
        head_seconds=head_seconds, shared_head_seconds=shared_seconds, shared_first_query_check=first_check,
        shared_equivalence_seconds=equivalence_seconds, first_fragment_features=first_feature,
        head_seconds_scope="per-head CPU validation/softmax/index accumulation only" if shared is not None else "per-head forward/transfer/CPU accumulation",
        elapsed_seconds=time.perf_counter() - started, shared_inputs_sha256=digest.hexdigest(), base_max_abs_error=max_error)


def run(args):
    import torch
    old = old_code(args.code_root)
    args.protocol = args.protocol or str(old.root / "evidence/protocol_7plus18_candidate.json")
    args.registration = args.registration or str(old.root / "evidence/target_k5_trial1_manifest.json")
    args.snapshot_dir = args.snapshot_dir or str(old.root / "evidence/source_snapshot_20261106")
    args.execution_spec = args.gate_execution_spec or str(old.root / "execution_spec_gpu.json")
    protocol, registration, spec, registry = map(old.p.read_json, (args.protocol, args.registration, args.execution_spec, args.registry))
    old.p.validate_protocol(protocol)
    old.p.validate_spec(spec, protocol)
    old.p.self_digest(registration, "manifest_sha256")
    train, scenes = old.p.read_splits(args.target_root, registration)
    recipes = old.adapter.recipes_from_snapshots(Path(args.snapshot_dir) / "source_phase1.py", Path(args.snapshot_dir) / "pp_phase2.py")
    report = old.p.validate_live_report(args.live_verification, args, protocol, registration, spec, recipes)
    require(old.p.sha256_file(args.source_weight) == old.p.SOURCE_SHA and old.p.sha256_file(args.source_config) == old.p.CONFIG_SHA, "Source files changed")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7" and 0 < args.memory_fraction <= .85, "Only GPU7 with memory fraction <=.85")
    env = report["environment"]
    require(env["torch"] == str(torch.__version__) and env["numpy"] == np.__version__ and env["python"] == sys.version
            and Path(env["executable"]).resolve() == Path(sys.executable).resolve(), "Runtime differs from source/geometry gate")
    heads, head_binding = load_heads(registry, args.source_head, args.source_head_sha256, protocol, old,
                                    linear_code_root=args.linear_code_root)
    require(args.shared_forward_root and args.shared_forward_evidence, "Fixed production requires verified shared-head execution")
    shared = load_shared_forward(args.shared_forward_root, args.shared_forward_evidence, args.linear_code_root, old)
    fixed_binding = numerical_binding(args.runtime_code_root, args.runtime_policy, args.numerical_validation, old)
    require(registry.get("status") == "complete" and registry.get("fixed86", {}).get("numerical_runtime") == fixed_binding,
            "Registry must be complete and bind this exact numerical execution version")
    old.p.self_digest(registry, "manifest_sha256")
    identity = dict(registry=registry, registry_sha256=old.p.digest_json(registry), registry_file_sha256=old.p.sha256_file(args.registry),
        execution_variant=FIXED_VARIANT, sharedforward=shared.binding, numerical_runtime=fixed_binding,
        head_binding=head_binding, scenes=scenes, protocol_file_sha256=old.p.sha256_file(args.protocol),
        registration=registration, val_split_sha256=registration["val_split_sha256"], numerics=NUMERICS, code_sha256=code_hashes(old),
        source_state_sha256=report["source"]["state_sha256"], source_backbone_sha256=report["source"]["backbone_sha256"],
        target_root=str(Path(args.target_root).resolve()), recipe_sha256=old.p.digest_json(recipes["test_recipe"]),
        resources=dict(gpu=7, device="cuda:0", construction_memory_fraction=.35, inference_memory_fraction=args.memory_fraction),
        gate=dict(source_geometry_verified=True, new_methods_verified_by_old_gate=False,
            fixed_numerical_runtime_verified_by_old_gate=False, report_sha256=report["report_sha256"],
            gate_spec_sha256=old.p.sha256_file(args.execution_spec), limitations=report["limitations"]),
        query_history="previously seen fixed validation set; no candidate or checkpoint selection here")
    validate_execution_variant(identity, old)
    validate_numerical_source(fixed_binding, identity, old, live_gate=report, geometry_root=args.target_root)
    output, token, source = Path(args.out), old.p.digest_json(identity), None
    started = time.perf_counter()
    with old.p.output_lock(output), numerical_runtime_session(fixed_binding, old, output) as runtime_session:
        path = output / "manifest.json"
        if path.exists():
            require(args.resume, "Use --resume for an existing output")
            manifest = old.p.read_json(path)
            old.p.self_digest(manifest, "manifest_sha256")
            require(manifest.get("identity") == identity and manifest.get("identity_sha256") == token, "Resume identity changed")
        else:
            require(not list(output.rglob("*.npz")) and not list(output.rglob("*.complete.json")), "Orphan prediction output")
            manifest = dict(schema=SCHEMA, status="running", identity=identity, identity_sha256=token, query_gt_loaded=False, scenes=[], sessions=[])
            seal(path, manifest, "manifest_sha256", old)
        if manifest["status"] == "complete":
            validate_complete(output, protocol, old, expected_scenes=scenes, geometry_root=args.target_root)
            return manifest
        adapter = old.adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, scenes, seed=registry["feature_seed"], **recipes)
        committed, reused = [], 0
        for index, scene in enumerate(scenes):
            print(json.dumps(dict(stage="scene_start", scene=scene, scene_index=index + 1, total=50)), flush=True)
            geometry = old.p.geometry_hashes(args.target_root, scene)
            marker_path = output / "scenes" / (scene + ".complete.json")
            if marker_path.exists():
                require(args.resume, "Scene exists; require --resume")
                validate_scene(output, scene, index, identity, old, geometry=geometry)
                reused += 1
            else:
                if source is None:
                    torch.set_num_threads(4)
                    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                    old.live.activate_repository(args.repository)
                    source = old.live.FrozenSource(args.source_config, args.source_weight, registry["feature_seed"], device="cuda:0")
                    runtime_session.install()  # After frozen source construction, before ANY fragment forward.
                    source.assert_frozen(check_hash=True)
                    require(source.state_hash() == identity["source_state_sha256"] and source.backbone_hash() == identity["source_backbone_sha256"], "Source state differs from gate")
                    reference = source.make_head(registry["feature_seed"])
                    require(old.train.tensor_state_hash(reference, ("base_proto", "classifier")) == head_binding["frozen_base_sha256"], "Source four tensors differ from live model")
                    del reference
                    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
                    heads = {mid: head.to("cuda:0").eval() for mid, head in heads.items()}
                torch.cuda.reset_peak_memory_stats(0)
                tick = time.perf_counter()
                query = adapter.prepare_query(scene, seed=registry["feature_seed"], formal_eval=False)
                preparation_seconds = time.perf_counter() - tick
                accumulators, stats = infer_query(query, source, heads, old, scene, shared=shared)
                runtime_state = runtime_session.checkpoint()
                records = {}
                for mid, acc in accumulators.items():
                    arrays, relative = acc.finalize(), relative_prediction(scene, mid)
                    records[mid] = dict(file=relative, **old.p.save_prediction(output / relative, arrays))
                    del arrays
                require(old.p.geometry_hashes(args.target_root, scene) == geometry, "Geometry changed during inference")
                marker = dict(schema=SCHEMA, complete=True, scene=scene, scene_index=index, identity_sha256=token,
                    model_ids=[r["id"] for r in registry["models"]], predictions=records, num_raw_points=int(query["num_raw_points"]),
                    geometry_sha256=geometry, coverage_complete=True, query_gt_loaded=False, preparation_metadata=query["metadata"],
                    numerical_runtime_state=runtime_state,
                    statistics=dict(stats, preparation_seconds=preparation_seconds, total_seconds=time.perf_counter() - tick),
                    peak_memory=dict(cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                        cuda_reserved_bytes=int(torch.cuda.max_memory_reserved(0)), **old.p.process_peak_memory()))
                seal(marker_path, marker, "marker_sha256", old)
                del accumulators, acc, query
            committed.append(dict(scene=scene, scene_index=index, file="scenes/" + scene + ".complete.json", sha256=old.p.sha256_file(marker_path)))
            manifest["scenes"] = committed
            seal(path, manifest, "manifest_sha256", old)
        if source is not None:
            source.assert_frozen(check_hash=True)
            for row in registry["models"]:
                require(old.train.tensor_state_hash(heads[row["id"]]) == row["head_sha256"], "Prediction head state changed")
        validate_linear_binding(identity, old)
        validate_execution_variant(identity, old)
        require(code_hashes(old) == identity["code_sha256"] and old.p.sha256_file(args.registry) == identity["registry_file_sha256"], "Code/registry changed during run")
        if source is not None:
            manifest["numerical_runtime_final"] = runtime_session.close()
        elif "numerical_runtime_final" not in manifest:
            receipt_path = output / "numerical_runtime_cleanup.json"
            require(receipt_path.is_file(), "No completed runtime receipt for all-reused scene commits")
            receipt = old.p.read_json(receipt_path)
            old.p.self_digest(receipt, "receipt_sha256")
            require(receipt["numerical_runtime"] == fixed_binding and receipt["execution_error"] is None
                    and receipt["cleanup_error"] is None, "Prior runtime receipt incomplete")
            manifest["numerical_runtime_final"] = receipt
        manifest.update(status="complete", frozen_verified=True)
        manifest["sessions"].append(dict(seconds=time.perf_counter() - started, reused_scenes=reused, predicted_scenes=50-reused))
        seal(path, manifest, "manifest_sha256", old)
        validate_complete(output, protocol, old, expected_scenes=scenes)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("code-root", "registry", "repository", "source-config", "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification", "out"):
        ap.add_argument("--" + key, required=True)
    for key in ("protocol", "registration", "snapshot-dir", "gate-execution-spec", "linear-code-root", "shared-forward-root", "shared-forward-evidence"):
        ap.add_argument("--" + key)
    for key in ("runtime-code-root", "runtime-policy", "numerical-validation"):
        ap.add_argument("--" + key, required=True)
    ap.add_argument("--memory-fraction", type=float, default=.85)
    ap.add_argument("--accumulator-device", choices=("cpu",), default="cpu", help="GPU accumulation requires separate numerical validation; not enabled")
    ap.add_argument("--resume", action="store_true")
    result = run(ap.parse_args())
    print(json.dumps(dict(status=result["status"], scenes=50, models=len(result["identity"]["registry"]["models"]))), flush=True)


if __name__ == "__main__":
    main()
