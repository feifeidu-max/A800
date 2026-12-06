"""Independent CPU evidence validation for two fixed-runtime three-scene probes.

Reads report JSON and actual NPY/NPZ artifacts; never imports probe/runtime/model
code, reads GT, or invokes CUDA. Full source-feature equality uses all-element
SHA256 streams (large features intentionally not persisted); first-fragment
samples and complete B2 direct/shared raw arrays are additionally compared.
No synthetic report can be emitted by --self-test. Python 3.8 + NumPy only.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import traceback

SCHEMA = "fixed_spconv_numerical_validation_v1"
MODEL_ID = "B2_ORTH_k5_trial1_seed20261106"
CHECKS = ("two_fresh_processes", "same_source_binding", "same_runtime_identity", "first_three_scenes_complete",
    "all_fragments_covered", "source_features_repeat_exact", "source_features_cross_process_exact", "source_base_logits_exact",
    "same_features_direct_shared_exact", "raw_predictions_within_process_exact", "raw_predictions_cross_process_exact",
    "source_and_heads_frozen", "runtime_clean", "artifact_hashes_verified")
SOURCE_FIELDS = frozenset(("source_checkpoint_sha256", "source_config_sha256", "source_state_sha256", "source_backbone_sha256",
    "source_head_file_sha256", "frozen_base_sha256", "protocol_sha256", "protocol_file_sha256", "registration_sha256",
    "train_split_sha256", "val_split_sha256", "recipe_sha256", "feature_seed", "target_root", "live_gate_report_sha256",
    "live_source_sha256", "loaded_pointcept_modules_sha256", "scenes", "geometry_sha256"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_value(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "Invalid SHA256 field")
    return value


def sealed(value, field="report_sha256"):
    require(hash_value(value[field]) == digest({k: v for k, v in value.items() if k != field}), "Canonical self hash differs: " + field)


def read(path):
    def unique(rows):
        result = {}
        for k, v in rows:
            require(k not in result, "Duplicate JSON key: " + k)
            result[k] = v
        return result
    def bad(v):
        raise ValueError("Nonfinite JSON: " + v)
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=bad)


def child(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(root in path.parents and not Path(relative).is_absolute(), "Evidence path escapes its run")
    return path


class Evidence:
    def __init__(self):
        self.files = {}
    def file(self, path, expected=None):
        path = Path(path).resolve()
        value = sha(path)
        require(expected is None or value == expected, "File SHA differs: " + str(path))
        require(path not in self.files or self.files[path] == value, "Evidence changed during read: " + str(path))
        self.files[path] = value
        return value
    def json(self, path, expected=None):
        self.file(path, expected)
        return read(path)
    def finish(self):
        for path, expected in self.files.items():
            require(sha(path) == expected, "Evidence changed during validation: " + str(path))
        return dict(files=len(self.files), ledger_sha256=digest([dict(path=str(p), sha256=h)
            for p, h in sorted(self.files.items(), key=lambda v: str(v[0]))]))


def tensor(record, shape):
    require(set(record) == {"dtype", "shape", "sha256"} and record["dtype"] == "torch.float32"
            and record["shape"] == shape, "Tensor byte-hash shape/dtype differs")
    return hash_value(record["sha256"])


def feature_file(root, meta, evidence, points):
    import numpy as np
    path = child(root, meta["file"])
    evidence.file(path, meta["sha256"])
    require(path.stat().st_size == meta["bytes"], "Feature file byte count differs")
    array = np.load(path, allow_pickle=False)
    require(array.dtype == np.float32 and array.shape == (min(4096, points), 256) and np.isfinite(array).all(),
            "Invalid source feature sample")
    require(meta["dtype"] == str(array.dtype) and meta["shape"] == list(array.shape)
            and meta["array_sha256"] == hashlib.sha256(array.tobytes()).hexdigest(), "Feature sample data hash differs")
    return array


def raw_file(root, meta, evidence, points):
    import numpy as np
    path = child(root, meta["file"])
    evidence.file(path, meta["sha256"])
    require(path.stat().st_size == meta["bytes"] and meta["num_raw_points"] == points, "Raw artifact byte/count differs")
    with np.load(path, allow_pickle=False) as stored:
        require(len(stored.files) == 2 and set(stored.files) == {"point_id", "pred_internal"}, "Unexpected raw NPZ arrays")
        ids, predictions = stored["point_id"], stored["pred_internal"]
    require(ids.dtype == np.int64 and ids.shape == (points,) and np.array_equal(ids, np.arange(points, dtype=np.int64)),
            "Raw point IDs are incomplete, repeated or reordered")
    require(predictions.dtype in (np.dtype("uint8"), np.dtype("int64")) and predictions.shape == (points,)
            and np.all((predictions >= 0) & (predictions < 30)), "Invalid internal raw predictions")
    require(meta["point_id_dtype"] == "int64" and meta["prediction_dtype"] == str(predictions.dtype)
            and meta["array_sha256"] == {"point_id": hashlib.sha256(ids.tobytes()).hexdigest(),
                                        "pred_internal": hashlib.sha256(predictions.tobytes()).hexdigest()}, "Raw array hashes/dtypes differ")
    return predictions


def runtime_report(report, evidence, verify_libraries=True):
    identity = report["runtime_identity"]
    token = digest(identity)
    require(token == report["runtime_identity_sha256"] and identity["execution_variant"] == report["execution_variant"] == "spconv_fixed_single_descriptor_v1"
            and identity["runtime_source_sha256"] == report["runtime_source_sha256"]
            and identity["policy_sha256"] == report["policy_sha256"] and identity["synthetic_cpu_backend"] is False,
            "Runtime/policy identity differs or uses synthetic backend")
    require(report["static_library_sha256"] == digest(identity["installed_library"]), "Static library identity differs")
    for name in ("runtime_state_before", "runtime_state_after_forward", "runtime_state_after_remove"):
        state = report[name]
        sealed(state, "state_sha256")
        require(state["identity"] == identity and state["identity_sha256"] == token and state["poisoned"] is False and not state["failures"],
                "Runtime state is poisoned/failed or changed identity")
    before, after, removed = (report[k] for k in ("runtime_state_before", "runtime_state_after_forward", "runtime_state_after_remove"))
    require(before["installed"] is True and before["calls"] == 0 and after["installed"] is True and after["calls"] > 0
            and removed["installed"] is False and removed["calls"] == after["calls"]
            and removed["per_key"] == after["per_key"] and report["cleanup"] == {"runtime_removed": True, "errors": []},
            "Runtime installation/use/cleanup not complete")
    per_key = after["per_key"]
    require(isinstance(per_key, list) and per_key and len({digest(r["policy_key"]) for r in per_key}) == len(per_key),
            "Missing/duplicate actual policy-key counters")
    for row in per_key:
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("calls", "cache_verified_calls", "center_only_calls"))
                and row["calls"] == row["cache_verified_calls"] + row["center_only_calls"]
                and row["constructor_candidates"] == 1 and bool(row["descriptor_repr"]),
                "Policy key calls were not verified against a single descriptor")
    require(sum(row["calls"] for row in per_key) == after["calls"], "Runtime total/per-key calls differ")
    binding = report["binding"]
    require(binding["runtime_module"]["sha256"] == report["runtime_source_sha256"]
            and binding["policy"]["canonical_sha256"] == report["policy_sha256"], "Runtime artifact binding differs")
    if verify_libraries:
        evidence.file(binding["runtime_module"]["path"], report["runtime_source_sha256"])
        policy = evidence.json(binding["policy"]["path"], binding["policy"]["file_sha256"])
        sealed(policy, "policy_sha256")
        require(policy["policy_sha256"] == report["policy_sha256"], "Actual policy differs")
        entries = {digest(row["policy_key"]): row for row in policy["entries"]}
        require(len(entries) == len(policy["entries"]) and set(entries) == {digest(r["policy_key"]) for r in per_key},
                "Runtime counters do not cover the fixed policy keys")
        for row in per_key:
            entry = entries[digest(row["policy_key"])]
            require(entry["descriptor_repr"] == row["descriptor_repr"] and entry["splitk"] == 1, "Runtime descriptor differs from actual policy")
        require(identity["installed_library"]["modules"], "Missing installed library file evidence")
        for module in identity["installed_library"]["modules"].values():
            evidence.file(module["path"], module["sha256"])
    return identity


def reference(directory, evidence):
    directory = Path(directory).resolve()
    manifest = evidence.json(directory / "manifest.json")
    sealed(manifest, "manifest_sha256")
    identity = manifest["identity"]
    require(manifest["status"] == "complete" and manifest["query_gt_loaded"] is False and manifest["frozen_verified"] is True
            and manifest["identity_sha256"] == digest(identity), "Original reference is not complete")
    rows = identity["registry"]["models"]
    require(len(rows) == len({r["id"] for r in rows}) == 68, "Validation reference must contain original68")
    wanted = next(r for r in rows if r["id"] == MODEL_ID)
    scene_ids = identity["scenes"]
    require(len(scene_ids) == len(set(scene_ids)) == 50, "Original50 scene list incomplete")
    markers = []
    for i, scene in enumerate(scene_ids[:3]):
        record = manifest["scenes"][i]
        require(record["scene"] == scene and record["scene_index"] == i, "Original scene order differs")
        marker = evidence.json(child(directory, record["file"]), record["sha256"])
        sealed(marker, "marker_sha256")
        require(marker["scene"] == scene and marker["scene_index"] == i and marker["complete"] is True
                and marker["query_gt_loaded"] is False and marker["identity_sha256"] == manifest["identity_sha256"], "Invalid original marker")
        markers.append(marker)
    registry = dict(registry_sha256=digest(identity["registry"]), registry_file_sha256=identity["registry_file_sha256"],
        model_count=68, target_model_id=MODEL_ID, target_checkpoint_sha256=wanted["checkpoint_sha256"], target_head_sha256=wanted["head_sha256"])
    return manifest, markers, registry


def one_run(path, reference_data, evidence):
    path = Path(path).resolve()
    path = path / "multiscene_probe.json" if path.is_dir() else path
    report = evidence.json(path)
    sealed(report)
    require(report["schema"] == "fixed_spconv_multiscene_probe_v1" and report["status"] == "complete" and report["complete"] is True
            and report["query_gt_loaded"] is False and report["exit_code"] in (0, 2), "Probe did not finish its three scenes")
    manifest, markers, registry = reference_data
    identity = manifest["identity"]
    source = report["source_binding"]
    require(set(source) == SOURCE_FIELDS and digest(source) == report["source_binding_sha256"], "Source binding schema/hash differs")
    expected = dict(source_checkpoint_sha256=identity["registry"]["source_checkpoint_sha256"],
        source_state_sha256=identity["source_state_sha256"], source_backbone_sha256=identity["source_backbone_sha256"],
        protocol_sha256=identity["registry"]["protocol_sha256"], protocol_file_sha256=identity["protocol_file_sha256"],
        registration_sha256=digest(identity["registration"]), train_split_sha256=identity["registration"]["train_split_sha256"],
        val_split_sha256=identity["registration"]["val_split_sha256"], recipe_sha256=identity["recipe_sha256"],
        feature_seed=identity["registry"]["feature_seed"], live_gate_report_sha256=identity["gate"]["report_sha256"],
        frozen_base_sha256=identity["head_binding"]["frozen_base_sha256"],
        source_head_file_sha256=identity["head_binding"]["source_head_sha256"], scenes=identity["scenes"][:3],
        geometry_sha256={m["scene"]: m["geometry_sha256"] for m in markers})
    require(all(source[k] == v for k, v in expected.items()), "Source identity differs from the fixed reference")
    for k, v in source.items():
        if k.endswith("sha256") and isinstance(v, str): hash_value(v)
    require(report["validation_reference_registry"] == registry and report["numerics"] == identity["numerics"]
            and report["shared_code_binding"] == identity["sharedforward"], "Reference target head or numerical route differs")
    require(report["formal_reference"]["manifest_sha256"] == manifest["manifest_sha256"]
            and report["formal_reference"]["identity_sha256"] == manifest["identity_sha256"], "Reference manifest changed")
    recorded_manifest = evidence.json(Path(report["arguments"]["predictions"]) / "manifest.json",
                                      report["formal_reference"]["manifest_file_sha256"])
    require(recorded_manifest == manifest, "Run refers to a different original prediction manifest")
    require(report["scene_ids"] == identity["scenes"][:3] and len(report["scenes"]) == 3
            and report["scene_policy"] == "first_three_original_query_scenes_all_fragments_repeat_source_every_fragment", "Only first three full scenes accepted")
    runtime_report(report, evidence)
    before = dict(state_sha256=source["source_state_sha256"], backbone_sha256=source["source_backbone_sha256"])
    require(report["source_state_before"] == report["source_state_after"] == before, "Frozen source hash changed")
    expected_heads = {r["id"]: r["head_sha256"] for r in identity["registry"]["models"]}
    require(report["head_states_before"] == report["head_states_after"] == expected_heads, "Head tensors changed")
    gate = evidence.json(report["arguments"]["live_verification"])
    sealed(gate)
    require(gate["gate_pass"] is True and gate["query_gt_loaded"] is False
            and gate["report_sha256"] == source["live_gate_report_sha256"]
            and gate["source"]["config_sha256"] == source["source_config_sha256"]
            and gate["source"]["weight_sha256"] == source["source_checkpoint_sha256"]
            and gate["source"]["state_sha256"] == source["source_state_sha256"]
            and gate["source"]["backbone_sha256"] == source["source_backbone_sha256"]
            and gate["bindings"]["live_source_sha256"] == source["live_source_sha256"]
            and gate["bindings"]["loaded_pointcept_modules_sha256"] == source["loaded_pointcept_modules_sha256"],
            "Actual source/live gate evidence differs")
    # These are library/source files only. No raw target geometry/GT is opened.
    for table in (source["live_source_sha256"], source["loaded_pointcept_modules_sha256"]):
        require(isinstance(table, dict) and table, "Missing actual source library hashes")
        for file, expected_hash in table.items(): evidence.file(file, expected_hash)
    evidence.file(report["arguments"]["source_config"], source["source_config_sha256"])
    for i, record in enumerate(report["scenes"]):
        require(record["scene"] == identity["scenes"][i] and record["scene_index"] == i
                and record["file"] == record["scene"] + "/scene.json", "Probe scene order differs")
    return report, path


def scene_evidence(report, path, i, marker, evidence):
    record = report["scenes"][i]
    scene_path = child(path.parent, record["file"])
    data = evidence.json(scene_path, record["file_sha256"])
    sealed(data)
    require(data["report_sha256"] == record["report_sha256"] and data["schema"] == "fixed_spconv_scene_evidence_v1"
            and data["complete"] is True and data["query_gt_loaded"] is False, "Scene evidence incomplete")
    require(data["scene"] == marker["scene"] and data["scene_index"] == i and data["num_raw_points"] == marker["num_raw_points"]
            and data["fragment_count"] == record["fragments"] == marker["statistics"]["backbone_forwards"]
            and len(data["fragments"]) == data["fragment_count"] and data["shared_inputs_sha256"] == marker["statistics"]["shared_inputs_sha256"]
            and data["geometry_sha256"] == marker["geometry_sha256"] and data["formal_marker_sha256"] == marker["marker_sha256"],
            "Original scene geometry/fragment/point coverage differs")
    require(data["source_state_before"] == data["source_state_after"] == report["source_state_before"], "Scene source changed")
    for number, row in enumerate(data["fragments"], 1):
        require(row["fragment"] == number and type(row["points"]) is int and 0 < row["points"] <= 102400, "Missing/reordered fragment")
        hash_value(row["input_sha256"])
        for name in ("source_primary", "source_repeat"):
            tensor(row[name]["features"], [row["points"], 256])
            tensor(row[name]["base_logits"], [row["points"], 12])
        for route in ("direct", "shared_full68"):
            tensor(row["head_logits"][route], [row["points"], 30]); hash_value(row["head_softmax_sha256"][route])
        require(row["rng"]["before"] == row["rng"]["after_first"] == row["rng"]["before_repeat"] == row["rng"]["after_repeat"], "Source RNG was not reset/restored")
    points = data["fragments"][0]["points"]
    require(set(data["feature_samples"]) == {"primary", "repeat"} and set(data["predictions"]) == {"direct", "shared_full68"}, "Missing array evidence routes")
    for family, meta in data["feature_samples"].items():
        require(meta["file"] == family + "_features4096.npy", "Unexpected feature sample artifact path")
    for route, meta in data["predictions"].items():
        require(meta["file"] == route + ".rawint64.npz", "Unexpected prediction artifact path")
    samples = {k: feature_file(scene_path.parent, v, evidence, points) for k, v in data["feature_samples"].items()}
    arrays = {k: raw_file(scene_path.parent, v, evidence, data["num_raw_points"]) for k, v in data["predictions"].items()}
    if points <= 4096:
        for label, source_key in (("primary", "source_primary"), ("repeat", "source_repeat")):
            require(data["feature_samples"][label]["array_sha256"] == data["fragments"][0][source_key]["features"]["sha256"],
                    "Saved entire small fragment does not match its feature log")
    return data, samples, arrays


def compare_fragment(a, b):
    require(a["fragment"] == b["fragment"] and a["points"] == b["points"] and a["input_sha256"] == b["input_sha256"], "Cross-process fragment input differs")
    feature_hashes = [r[name]["features"]["sha256"] for r in (a, b) for name in ("source_primary", "source_repeat")]
    base_hashes = [r[name]["base_logits"]["sha256"] for r in (a, b) for name in ("source_primary", "source_repeat")]
    within = all(r["source_primary"]["features"] == r["source_repeat"]["features"] for r in (a, b))
    heads = all(r["head_logits"]["direct"] == r["head_logits"]["shared_full68"]
                and r["head_softmax_sha256"]["direct"] == r["head_softmax_sha256"]["shared_full68"] for r in (a, b))
    return dict(fragment=a["fragment"], points=a["points"], input_sha256=a["input_sha256"],
        source_feature_hashes=feature_hashes, source_base_hashes=base_hashes,
        source_repeat_exact=within, source_cross_process_exact=len(set(feature_hashes)) == 1,
        source_base_exact=len(set(base_hashes)) == 1, direct_shared_exact=heads,
        head_logits_cross_process_exact=a["head_logits"] == b["head_logits"],
        softmax_cross_process_exact=a["head_softmax_sha256"] == b["head_softmax_sha256"])


def validate(args):
    import numpy as np
    evidence = Evidence()
    output = dict(schema=SCHEMA, status="failed", passed=False, checks={k: False for k in CHECKS},
                  evidence_reports=[], scene_comparisons=[], validator_source_sha256=sha(__file__))
    try:
        ref = reference(args.reference_predictions, evidence)
        reports = [one_run(p, ref, evidence) for p in (args.run_a, args.run_b)]
        (a, apath), (b, bpath) = reports
        require(apath != bpath and a["process"]["uuid"] != b["process"]["uuid"] and a["process"]["pid"] != b["process"]["pid"]
                and a["process"]["host"] == b["process"]["host"] and a["process"]["started_unix"] != b["process"]["started_unix"], "Need two distinct fresh OS processes on the same host")
        checks = output["checks"]
        checks["two_fresh_processes"] = True
        require(a["source_binding"] == b["source_binding"] and a["validation_reference_registry"] == b["validation_reference_registry"], "Cross-process source identity differs")
        require(a["runtime_identity"] == b["runtime_identity"] and a["runtime_identity_sha256"] == b["runtime_identity_sha256"]
                and a["probe_source_sha256"] == b["probe_source_sha256"], "Cross-process runtime/probe identity differs")
        checks.update(same_source_binding=True, same_runtime_identity=True, first_three_scenes_complete=True,
                      source_and_heads_frozen=True, runtime_clean=True)
        for name in ("execution_variant", "runtime_source_sha256", "policy_sha256", "runtime_identity", "runtime_identity_sha256",
                     "static_library_sha256", "source_binding", "validation_reference_registry"):
            output[name] = deepcopy(a[name])
        output["scenes"] = a["scene_ids"]
        for report, path in reports:
            output["evidence_reports"].append(dict(path=str(path), file_sha256=evidence.files[path], report_sha256=report["report_sha256"],
                process=report["process"], source_binding_sha256=report["source_binding_sha256"], runtime_identity_sha256=report["runtime_identity_sha256"]))
        all_fragments, raw_within, raw_cross, samples_exact = [], True, True, True
        for i, marker in enumerate(ref[1]):
            left, lsamples, larrays = scene_evidence(a, apath, i, marker, evidence)
            right, rsamples, rarrays = scene_evidence(b, bpath, i, marker, evidence)
            require(left["prepared_points"] == right["prepared_points"], "Prepared scene point count differs")
            comparisons = [compare_fragment(x, y) for x, y in zip(left["fragments"], right["fragments"])]
            all_fragments.extend(comparisons)
            sample_equal = all(np.array_equal(lsamples["primary"], array) for array in (lsamples["repeat"], rsamples["primary"], rsamples["repeat"]))
            within = np.array_equal(larrays["direct"], larrays["shared_full68"]) and np.array_equal(rarrays["direct"], rarrays["shared_full68"])
            cross = all(np.array_equal(larrays["direct"], array) for array in (rarrays["direct"], rarrays["shared_full68"]))
            samples_exact &= sample_equal; raw_within &= within; raw_cross &= cross
            output["scene_comparisons"].append(dict(scene=marker["scene"], scene_index=i, fragment_count=len(comparisons),
                num_raw_points=left["num_raw_points"], geometry_sha256=left["geometry_sha256"], fragment_comparisons=comparisons,
                feature_sample_arrays_exact=sample_equal, raw_predictions_within_process_exact=bool(within),
                raw_predictions_cross_process_exact=bool(cross), raw_mismatches_cross_process=int(np.count_nonzero(larrays["direct"] != rarrays["direct"])),
                scene_reports=[dict(file_sha256=a["scenes"][i]["file_sha256"], report_sha256=left["report_sha256"]),
                               dict(file_sha256=b["scenes"][i]["file_sha256"], report_sha256=right["report_sha256"])],
                actual_array_artifacts=[dict(feature_samples=left["feature_samples"], predictions=left["predictions"]),
                                        dict(feature_samples=right["feature_samples"], predictions=right["predictions"])]))
        checks.update(all_fragments_covered=bool(all_fragments),
            source_features_repeat_exact=all(r["source_repeat_exact"] for r in all_fragments),
            source_features_cross_process_exact=samples_exact and all(r["source_cross_process_exact"] for r in all_fragments),
            source_base_logits_exact=all(r["source_base_exact"] for r in all_fragments),
            same_features_direct_shared_exact=all(r["direct_shared_exact"] and r["head_logits_cross_process_exact"]
                                                  and r["softmax_cross_process_exact"] for r in all_fragments),
            raw_predictions_within_process_exact=bool(raw_within), raw_predictions_cross_process_exact=bool(raw_cross))
        output["artifact_verification"] = evidence.finish()
        checks["artifact_hashes_verified"] = True
        output.update(passed=all(checks.values()), status="passed" if all(checks.values()) else "differences",
            total_fragments_per_process=len(all_fragments), source_forwards_per_process=2*len(all_fragments),
            source_binding_sha256=digest(output["source_binding"]),
            limitations=["Whole source feature equality is supported by full float32 tensor byte hashes; only first-fragment samples are saved as feature arrays.",
                "Complete B2 direct/shared raw predictions are independently reloaded and compared point by point; no GT opened.",
                "Three fixed previously seen scenes and two fresh processes bound to these exact code/library/source identities, not all-scene determinism.",
                "Validation reference has original68 heads; a later86 registry is distinct and must include the same checked target B2 weights.",
                "No claim of reproducing historical free-tuner predictions, new-method effectiveness, or an independent query test."])
    except BaseException as caught:
        output.update(status="failed", passed=False, error=dict(type=type(caught).__name__, message=str(caught), traceback=traceback.format_exc(limit=8)))
    output["report_sha256"] = digest(output)
    return output


def self_test():
    import numpy as np
    def record(h, columns): return dict(dtype="torch.float32", shape=[2, columns], sha256=h * 64)
    row = dict(fragment=1, points=2, input_sha256="0"*64,
        source_primary=dict(features=record("1", 256), base_logits=record("2", 12)),
        source_repeat=dict(features=record("1", 256), base_logits=record("2", 12)),
        head_logits=dict(direct=record("3", 30), shared_full68=record("3", 30)),
        head_softmax_sha256=dict(direct="4"*64, shared_full68="4"*64))
    require(compare_fragment(row, deepcopy(row))["source_cross_process_exact"], "Exact bytes rejected")
    changed = deepcopy(row); changed["source_repeat"]["features"]["sha256"] = "f" * 64
    require(not compare_fragment(row, changed)["source_cross_process_exact"], "Repeated/cross-run feature difference ignored")
    changed = deepcopy(row); changed["head_logits"]["shared_full68"]["sha256"] = "f" * 64
    require(not compare_fragment(row, changed)["direct_shared_exact"], "Direct/shared difference ignored")
    failures = 0
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        ids, pred = np.arange(3, dtype=np.int64), np.array([1, 2, 3], dtype=np.uint8)
        path = root / "raw.npz"; np.savez(path, point_id=ids, pred_internal=pred)
        meta = dict(file="raw.npz", sha256=sha(path), bytes=path.stat().st_size, num_raw_points=3,
            point_id_dtype="int64", prediction_dtype="uint8", array_sha256={"point_id":hashlib.sha256(ids.tobytes()).hexdigest(),
            "pred_internal":hashlib.sha256(pred.tobytes()).hexdigest()})
        require(np.array_equal(raw_file(root, meta, Evidence(), 3), pred), "Real synthetic NPZ read failed")
        for bad in (dict(meta, sha256="0"*64), dict(meta, file="../escape.npz"), dict(meta, num_raw_points=2)):
            try: raw_file(root, bad, Evidence(), 3)
            except ValueError: failures += 1
            else: raise AssertionError("Invalid artifact accepted")
        np.savez(path, point_id=np.array([0, 0, 2], dtype=np.int64), pred_internal=pred)
        bad = dict(meta, sha256=sha(path), bytes=path.stat().st_size)
        try: raw_file(root, bad, Evidence(), 3)
        except ValueError: failures += 1
        else: raise AssertionError("Duplicate raw point IDs accepted")
    lineage_checks = synthetic_lineage_test()
    return dict(passed=True, cpu_only=True, synthetic_only=True, fragment_hash_checks=3, artifact_rejection_checks=failures,
                complete_lineage_checks=lineage_checks, real_gpu_evidence_produced=False)


def synthetic_lineage_test():
    """Exercise real JSON/NPY/NPZ readers in an isolated temporary fixture.

    Synthetic success is kept in memory and discarded; it is never delivered as
    real validation evidence. No model or CUDA module is imported.
    """
    import numpy as np
    from types import SimpleNamespace
    def dump(path, value, field="report_sha256"):
        value.pop(field, None); value[field] = digest(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return value
    def tensor_fixture(array):
        return dict(dtype="torch.float32", shape=list(array.shape), sha256=hashlib.sha256(array.tobytes()).hexdigest())
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        lib = root / "synthetic_library.bin"; lib.write_bytes(b"CPU synthetic bytes only")
        policy_path = root / "policy.json"
        fixture_key = dict(family="implicit", dtypes=[0,0,0], K=256, C=256, arch=[8,0], op="forward")
        policy = dump(policy_path, dict(schema="spconv_fixed_algorithm_policy_v1", entries=[dict(policy_key=fixture_key,
            descriptor_repr="synthetic-Simt", splitk=1)], fixture=True), "policy_sha256")
        runtime_identity = dict(execution_variant="spconv_fixed_single_descriptor_v1", runtime_source_sha256=sha(lib),
            policy_sha256=policy["policy_sha256"], synthetic_cpu_backend=False,
            installed_library=dict(modules={"synthetic": dict(path=str(lib), sha256=sha(lib))}))
        def state(installed, calls):
            result = dict(identity=runtime_identity, identity_sha256=digest(runtime_identity), installed=installed,
                          poisoned=False, failures=[], calls=calls, per_key=[dict(policy_key=fixture_key, calls=calls,
                              cache_verified_calls=calls, center_only_calls=0, descriptor_repr="synthetic-Simt", constructor_candidates=1)])
            result["state_sha256"] = digest(result)
            return result
        scenes = ["%010x" % (i+1) for i in range(50)]
        geom = {k:"a"*64 for k in ("coord","color","normal")}
        registration = dict(train_split_sha256="1"*64, val_split_sha256="2"*64)
        source_state, backbone = "3"*64, "4"*64
        gate = dict(gate_pass=True, query_gt_loaded=False, source=dict(config_sha256=sha(lib), weight_sha256="5"*64,
            state_sha256=source_state, backbone_sha256=backbone), bindings=dict(live_source_sha256={str(lib):sha(lib)},
            loaded_pointcept_modules_sha256={str(lib):sha(lib)}))
        gate_path = root / "gate.json"; dump(gate_path, gate)
        models = [dict(id=MODEL_ID if i==0 else "model_%d"%i, checkpoint_sha256="6"*64, head_sha256="7"*64) for i in range(68)]
        registry = dict(models=models, source_checkpoint_sha256="5"*64, protocol_sha256="8"*64, feature_seed=20261106)
        identity = dict(registry=registry, registry_file_sha256="9"*64, scenes=scenes,
            source_state_sha256=source_state, source_backbone_sha256=backbone, protocol_file_sha256="b"*64,
            registration=registration, recipe_sha256="c"*64, gate=dict(report_sha256=gate["report_sha256"]),
            head_binding=dict(frozen_base_sha256="d"*64, source_head_sha256="e"*64),
            sharedforward=dict(synthetic="test-only"), numerics=dict(synthetic="test-only"))
        ref_dir = root / "reference"
        manifest = dict(status="complete", query_gt_loaded=False, frozen_verified=True, identity=identity,
                        identity_sha256=digest(identity), scenes=[])
        markers = []
        for i, scene in enumerate(scenes[:3]):
            marker = dict(scene=scene, scene_index=i, complete=True, query_gt_loaded=False,
                identity_sha256=digest(identity), num_raw_points=3, geometry_sha256=geom,
                statistics=dict(backbone_forwards=1, shared_inputs_sha256="f"*64))
            dump(ref_dir / "scenes" / (scene+".complete.json"), marker, "marker_sha256")
            manifest["scenes"].append(dict(scene=scene, scene_index=i, file="scenes/"+scene+".complete.json",
                sha256=sha(ref_dir/"scenes"/(scene+".complete.json"))))
            markers.append(marker)
        dump(ref_dir/"manifest.json", manifest, "manifest_sha256")
        source_binding = dict(source_checkpoint_sha256="5"*64, source_config_sha256=sha(lib),
            source_state_sha256=source_state, source_backbone_sha256=backbone, source_head_file_sha256="e"*64,
            frozen_base_sha256="d"*64, protocol_sha256="8"*64, protocol_file_sha256="b"*64,
            registration_sha256=digest(registration), train_split_sha256="1"*64, val_split_sha256="2"*64,
            recipe_sha256="c"*64, feature_seed=20261106, target_root="/synthetic/no-dataset",
            live_gate_report_sha256=gate["report_sha256"], live_source_sha256={str(lib):sha(lib)},
            loaded_pointcept_modules_sha256={str(lib):sha(lib)}, scenes=scenes[:3], geometry_sha256={s:geom for s in scenes[:3]})
        ref_registry = dict(registry_sha256=digest(registry), registry_file_sha256="9"*64, model_count=68,
            target_model_id=MODEL_ID, target_checkpoint_sha256="6"*64, target_head_sha256="7"*64)
        frozen = dict(state_sha256=source_state, backbone_sha256=backbone)
        process_reports = []
        for run in range(2):
            directory = root / ("run%d" % run)
            report = dict(schema="fixed_spconv_multiscene_probe_v1", status="complete", complete=True, query_gt_loaded=False,
                exit_code=0, process=dict(uuid="synthetic-%d"%run,pid=101+run,started_unix=1.+run,host="synthetic"),
                source_binding=source_binding, source_binding_sha256=digest(source_binding), validation_reference_registry=ref_registry,
                numerics=identity["numerics"], shared_code_binding=identity["sharedforward"],
                formal_reference=dict(manifest_sha256=manifest["manifest_sha256"], identity_sha256=manifest["identity_sha256"],
                    manifest_file_sha256=sha(ref_dir/"manifest.json")),
                arguments=dict(predictions=str(ref_dir), live_verification=str(gate_path), source_config=str(lib)),
                scene_ids=scenes[:3], scene_policy="first_three_original_query_scenes_all_fragments_repeat_source_every_fragment",
                scenes=[], source_state_before=frozen, source_state_after=frozen,
                head_states_before={r["id"]:r["head_sha256"] for r in models}, head_states_after={r["id"]:r["head_sha256"] for r in models},
                runtime_identity=runtime_identity, runtime_identity_sha256=digest(runtime_identity),
                execution_variant=runtime_identity["execution_variant"], runtime_source_sha256=sha(lib), policy_sha256=policy["policy_sha256"],
                static_library_sha256=digest(runtime_identity["installed_library"]), runtime_state_before=state(True,0),
                runtime_state_after_forward=state(True,6), runtime_state_after_remove=state(False,6),
                cleanup=dict(runtime_removed=True,errors=[]), probe_source_sha256="a"*64,
                binding=dict(runtime_module=dict(path=str(lib),sha256=sha(lib)),policy=dict(path=str(policy_path),file_sha256=sha(policy_path),canonical_sha256=policy["policy_sha256"])))
            for i, marker in enumerate(markers):
                scene_dir = directory/marker["scene"]; scene_dir.mkdir(parents=True)
                features=np.ones((3,256),dtype=np.float32); logits=np.ones((3,30),dtype=np.float32); base=np.ones((3,12),dtype=np.float32)
                fragment=dict(fragment=1,points=3,input_sha256="0"*64,
                    source_primary=dict(features=tensor_fixture(features),base_logits=tensor_fixture(base)),
                    source_repeat=dict(features=tensor_fixture(features),base_logits=tensor_fixture(base)),
                    head_logits=dict(direct=tensor_fixture(logits),shared_full68=tensor_fixture(logits)),
                    head_softmax_sha256=dict(direct="1"*64,shared_full68="1"*64),
                    rng={n:{"synthetic":"2"*64} for n in ("before","after_first","before_repeat","after_repeat")})
                sample_meta={}
                for route in ("primary","repeat"):
                    f=scene_dir/(route+"_features4096.npy"); np.save(f,features)
                    sample_meta[route]=dict(file=f.name,sha256=sha(f),bytes=f.stat().st_size,dtype="float32",shape=[3,256],array_sha256=hashlib.sha256(features.tobytes()).hexdigest())
                raw_meta={}
                for route in ("direct","shared_full68"):
                    f=scene_dir/(route+".rawint64.npz"); ids=np.arange(3,dtype=np.int64); predictions=np.array([1,2,3],dtype=np.uint8)
                    np.savez(f,point_id=ids,pred_internal=predictions)
                    raw_meta[route]=dict(file=f.name,sha256=sha(f),bytes=f.stat().st_size,num_raw_points=3,point_id_dtype="int64",prediction_dtype="uint8",
                        array_sha256=dict(point_id=hashlib.sha256(ids.tobytes()).hexdigest(),pred_internal=hashlib.sha256(predictions.tobytes()).hexdigest()))
                scene_report=dict(schema="fixed_spconv_scene_evidence_v1",scene=marker["scene"],scene_index=i,complete=True,query_gt_loaded=False,
                    num_raw_points=3,prepared_points=3,fragment_count=1,shared_inputs_sha256="f"*64,geometry_sha256=geom,
                    formal_marker_sha256=marker["marker_sha256"],source_state_before=frozen,source_state_after=frozen,
                    fragments=[fragment],feature_samples=sample_meta,predictions=raw_meta)
                dump(scene_dir/"scene.json",scene_report)
                report["scenes"].append(dict(scene=marker["scene"],scene_index=i,file=marker["scene"]+"/scene.json",file_sha256=sha(scene_dir/"scene.json"),
                    report_sha256=scene_report["report_sha256"],fragments=1,num_raw_points=3))
            dump(directory/"multiscene_probe.json",report)
            process_reports.append(report)
        arguments=SimpleNamespace(run_a=str(root/"run0"),run_b=str(root/"run1"),reference_predictions=str(ref_dir))
        result=validate(arguments)
        require(result["passed"] is True, "Synthetic complete lineage failed: "+str(result.get("error")))
        require(set(result["checks"])==set(CHECKS) and all(result["checks"].values()) and result["schema"]==SCHEMA,
                "Final validation schema/checks changed")
        sealed(result)
        first_process = deepcopy(process_reports[1]["process"])
        process_reports[1]["process"] = deepcopy(process_reports[0]["process"])
        dump(root/"run1"/"multiscene_probe.json", process_reports[1])
        require(validate(arguments)["passed"] is False, "Same process accepted as two fresh processes")
        process_reports[1]["process"] = first_process
        dump(root/"run1"/"multiscene_probe.json", process_reports[1])
        # A validly re-signed feature change must produce scientific differences,
        # even if no convenient Boolean says so and sample hashes still match.
        scene_path = root/"run1"/scenes[0]/"scene.json"
        changed_scene = read(scene_path)
        original_scene = deepcopy(changed_scene)
        changed_scene["fragments"][0]["source_primary"]["base_logits"]["sha256"] = "0"*64
        dump(scene_path, changed_scene)
        process_reports[1]["scenes"][0].update(file_sha256=sha(scene_path), report_sha256=changed_scene["report_sha256"])
        dump(root/"run1"/"multiscene_probe.json", process_reports[1])
        changed_result = validate(arguments)
        require(changed_result["status"] == "differences" and not changed_result["passed"]
                and not changed_result["checks"]["source_base_logits_exact"], "Re-signed numerical difference accepted")
        dump(scene_path, original_scene)
        process_reports[1]["scenes"][0].update(file_sha256=sha(scene_path), report_sha256=original_scene["report_sha256"])
        dump(root/"run1"/"multiscene_probe.json", process_reports[1])
        # Tampering a real raw artifact must fail even though JSON still claims exactness.
        raw_path=root/"run1"/scenes[0]/"direct.rawint64.npz"
        raw_path.write_bytes(b"tampered")
        rejected=validate(arguments)
        require(rejected["status"]=="failed" and rejected["passed"] is False, "Corrupt raw artifact accepted")
        return ["complete_two_process_three_scene_chain", "fixed_top_level_schema", "all_14_checks_recomputed",
                "same_process_rejected", "resigned_numerical_difference_retained", "raw_artifact_tamper_rejected"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run-a", "run-b", "reference-predictions", "out"):
        parser.add_argument("--" + flag)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return 0
    if any(getattr(args, n) is None for n in ("run_a", "run_b", "reference_predictions", "out")):
        parser.error("--run-a --run-b --reference-predictions --out are required")
    output = Path(args.out).resolve()
    require(not output.exists(), "Output evidence must be a new file")
    for input_path in (args.run_a, args.run_b, args.reference_predictions):
        root = Path(input_path).resolve()
        root = root if root.is_dir() else root.parent
        require(output != root and root not in output.parents, "Validation output must be outside input roots")
    result = validate(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps(dict(schema=SCHEMA, status=result["status"], passed=result["passed"], out=str(output), report_sha256=result["report_sha256"])))
    return 0 if result["passed"] else 2 if result["status"] == "differences" else 1


if __name__ == "__main__":
    raise SystemExit(main())
