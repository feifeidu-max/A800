"""Three fixed original query scenes, all fragments, two source calls per fragment.

New fixed-runtime numerical diagnostic; no GT, training or formal artifact edits.
Uses frozen predcode03/adapter/CPU float32 accumulation unchanged. Full68 shared
head forward is evaluated but only target B2 logits/raw arrays survive. Whole
source features are byte-hashed, never permanently cached. Run twice in fresh
processes and validate with validate_fixed_spconv_numerics.py.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
import uuid

sys.dont_write_bytecode = True
MODEL_ID = "B2_ORTH_k5_trial1_seed20261106"
PRED_SHA = "07a09e280afc9815d5247051744ac74edbcc12882c5e4c2377d1aaa3f784c880"
REPLAY_SHA = "14c54fc63f1ef7c53e18f704efc12d75a9e2a61f26b0fee09d82318a8a4bdad0"
ROUTES = ("direct", "shared_full68")


def require(value, message):
    if not value:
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


def load(path, name, expected):
    path = Path(path).resolve()
    require(sha(path) == expected, "Authored implementation hash differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def error(exc):
    return dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=10))


def tensor_record(value):
    import torch
    value = value.detach().cpu().contiguous()
    require(value.dtype == torch.float32 and bool(torch.isfinite(value).all()), "Expected finite float32 evidence")
    return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=hashlib.sha256(value.numpy().tobytes()).hexdigest())


def probability_hash(logits):
    import torch
    h = hashlib.sha256()
    for part in logits.split(4096):
        h.update(torch.softmax(part, dim=-1).contiguous().numpy().tobytes())
    return h.hexdigest()


def input_digest(fragment, digestor=None):
    import numpy as np
    own = hashlib.sha256()
    for name, value in [(k, fragment["model_input"][k]) for k in sorted(fragment["model_input"])] + [("index", fragment["index"])]:
        value = np.ascontiguousarray(value)
        header = json.dumps([name, str(value.dtype), list(value.shape)]).encode()
        raw = memoryview(value).cast("B")
        own.update(header); own.update(raw)
        if digestor is not None:
            digestor.update(header); digestor.update(raw)
    return own.hexdigest()


def source_snapshot(source):
    source.assert_frozen(check_hash=True)
    return dict(state_sha256=source.state_hash(), backbone_sha256=source.backbone_hash())


def numpy_artifact(path, array, old):
    import numpy as np
    old.p.atomic_write(path, lambda stream: np.save(stream, array, allow_pickle=False))
    return dict(file=path.name, sha256=sha(path), bytes=path.stat().st_size,
                dtype=str(array.dtype), shape=list(array.shape), array_sha256=hashlib.sha256(array.tobytes()).hexdigest())


def scene_probe(scene, scene_index, query, source, heads, shared, pred, old, diagnostic, directory, marker):
    import numpy as np
    import torch
    output = directory / scene
    output.mkdir(exist_ok=False)
    accumulators = {name: old.p.Float32Accumulator(query) for name in ROUTES}
    target = heads[MODEL_ID]
    rows, aggregate = [], hashlib.sha256()
    small = {}
    frozen_before = source_snapshot(source)
    for number, fragment in enumerate(query["fragment_list"], 1):
        index = old.adapter._indices(fragment["index"], query["num_points"], unique=True)
        require(set(fragment["model_input"]) == old.adapter.MODEL_INPUT_KEYS and len(index) <= 102400
                and np.array_equal(fragment["point_id"], query["point_id"][index]), "Fragment index/raw-point boundary differs")
        row = dict(fragment=number, points=len(index), input_sha256=input_digest(fragment, aggregate))
        before_rng = diagnostic.rng_hashes()
        with torch.inference_mode():
            first = source.infer_fragment(fragment["model_input"])
            torch.cuda.synchronize(0)
            first_rng = diagnostic.rng_hashes()
            row["source_primary"] = {k: tensor_record(first[k]) for k in ("features", "base_logits")}
            shared_logits = shared.forward(first["features"], heads)
            require(set(shared_logits) == set(heads), "Full68 shared forward omitted a registered head")
            shared_target = shared_logits.pop(MODEL_ID)
            del shared_logits
            direct = pred.fragment_logits_cpu(target, first["features"])
            row["head_logits"] = {"direct": tensor_record(direct), "shared_full68": tensor_record(shared_target)}
            row["head_softmax_sha256"] = {"direct": probability_hash(direct), "shared_full68": probability_hash(shared_target)}
            row["same_features_direct_shared_exact"] = bool(torch.equal(direct, shared_target))
            repeat_before = diagnostic.rng_hashes()
            second = source.infer_fragment(fragment["model_input"])
            torch.cuda.synchronize(0)
            repeat_after = diagnostic.rng_hashes()
            row["source_repeat"] = {k: tensor_record(second[k]) for k in ("features", "base_logits")}
            row["repeat_exact"] = {k: bool(torch.equal(first[k], second[k])) for k in ("features", "base_logits")}
            row["rng"] = dict(before=before_rng, after_first=first_rng, before_repeat=repeat_before, after_repeat=repeat_after,
                restored=before_rng == first_rng and repeat_before == repeat_after, repeat_starts_same=before_rng == repeat_before)
            if number == 1:
                for label, value in (("primary", first["features"]), ("repeat", second["features"])):
                    small[label] = numpy_artifact(output / (label + "_features4096.npy"),
                                                  value[:4096].detach().cpu().contiguous().numpy(), old)
            for name, logits in (("direct", direct), ("shared_full68", shared_target)):
                require(logits.device.type == "cpu" and logits.dtype == torch.float32 and logits.shape == (len(index), 30),
                        "Head output contract changed")
                for begin in range(0, len(index), 4096):
                    accumulators[name].add_logits(index[begin:begin+4096], logits[begin:begin+4096])
            del first, second, direct, shared_target
        rows.append(row)
        print(json.dumps(dict(stage="fixed_multiscene_fragment", scene=scene, scene_index=scene_index,
            completed=number, total=len(query["fragment_list"]), repeat_exact=row["repeat_exact"],
            direct_shared_exact=row["same_features_direct_shared_exact"])), flush=True)
    source_after = source_snapshot(source)
    require(frozen_before == source_after, "Source changed during scene")
    artifacts, arrays = {}, {}
    for route in ROUTES:
        arrays[route] = accumulators[route].finalize()
        filename = route + ".rawint64.npz"
        artifacts[route] = dict(file=filename, **old.p.save_prediction(output / filename, arrays[route]),
            array_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays[route].items()})
    within = all(np.array_equal(arrays["direct"][k], arrays["shared_full68"][k]) for k in arrays["direct"])
    del arrays, accumulators
    require(aggregate.hexdigest() == marker["statistics"]["shared_inputs_sha256"], "Prepared all-fragment geometry differs from original scene")
    result = dict(schema="fixed_spconv_scene_evidence_v1", scene=scene, scene_index=scene_index,
        query_gt_loaded=False, complete=True, num_raw_points=query["num_raw_points"], prepared_points=query["num_points"],
        fragment_count=len(query["fragment_list"]), shared_inputs_sha256=aggregate.hexdigest(),
        geometry_sha256=marker["geometry_sha256"], formal_marker_sha256=marker["marker_sha256"],
        source_state_before=frozen_before, source_state_after=source_after, fragments=rows,
        feature_samples=small, predictions=artifacts, raw_direct_shared_exact=within)
    diagnostic.atomic_json(output / "scene.json", result)
    return dict(scene=scene, scene_index=scene_index, file=scene + "/scene.json", file_sha256=sha(output / "scene.json"),
                report_sha256=result["report_sha256"], fragments=len(rows), num_raw_points=query["num_raw_points"])


def prepare(args, pred, old, diagnostic, report):
    manifest_path = Path(args.predictions) / "manifest.json"
    manifest = old.p.read_json(manifest_path)
    old.p.self_digest(manifest, "manifest_sha256")
    identity = manifest["identity"]
    require(manifest["status"] == "complete" and manifest["frozen_verified"] is True and manifest["query_gt_loaded"] is False
            and manifest["identity_sha256"] == old.p.digest_json(identity), "Formal reference is incomplete")
    protocol_path = old.root / "evidence/protocol_7plus18_candidate.json"
    protocol = old.p.read_json(protocol_path)
    old.p.validate_protocol(protocol)
    models = pred.validate_registry(identity["registry"], protocol, old)
    require(len(models) == 68 and len({m["id"] for m in models}) == 68, "Reference must be the original complete68")
    require(old.p.read_json(args.registry) == identity["registry"] and sha(args.registry) == identity["registry_file_sha256"],
            "Original reference registry differs")
    report["completed_score_binding"] = diagnostic.bind_completed_score(args, manifest, [m["id"] for m in models])
    require(identity["code_sha256"] == pred.code_hashes(old) and identity["numerics"] == pred.NUMERICS, "Frozen prediction implementation changed")
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    require(identity["execution_variant"] == "shared_source_v1", "Reference must use frozen shared forward")
    registration = identity["registration"]
    old.p.self_digest(registration, "manifest_sha256")
    train, scenes = old.p.read_splits(args.target_root, registration)
    require(len(scenes) == 50 and scenes == identity["scenes"] and str(Path(args.target_root).resolve()) == identity["target_root"],
            "Original query order or target root differs")
    args.protocol = str(protocol_path)
    args.registration = str(old.root / "evidence/target_k5_trial1_manifest.json")
    args.snapshot_dir = str(old.root / "evidence/source_snapshot_20261106")
    args.execution_spec = str(old.root / "execution_spec_gpu.json")
    require(old.p.read_json(args.registration) == registration, "Gate registration differs")
    execution = old.p.read_json(args.execution_spec)
    old.p.validate_spec(execution, protocol)
    recipes = old.adapter.recipes_from_snapshots(Path(args.snapshot_dir) / "source_phase1.py", Path(args.snapshot_dir) / "pp_phase2.py")
    require(old.p.digest_json(recipes["test_recipe"]) == identity["recipe_sha256"], "Recipe differs")
    gate = old.p.validate_live_report(args.live_verification, args, protocol, registration, execution, recipes)
    require(gate["report_sha256"] == identity["gate"]["report_sha256"]
            and sha(args.execution_spec) == identity["gate"]["gate_spec_sha256"], "Live gate binding differs")
    markers = []
    for index, scene in enumerate(scenes[:3]):
        record = manifest["scenes"][index]
        require(record["scene"] == scene and record["scene_index"] == index and record["file"] == "scenes/" + scene + ".complete.json", "Scene order differs")
        path = old.p.safe_child(args.predictions, record["file"])
        require(sha(path) == record["sha256"], "Scene marker bytes differ")
        marker = old.p.read_json(path)
        old.p.self_digest(marker, "marker_sha256")
        require(marker["complete"] is True and marker["query_gt_loaded"] is False and marker["coverage_complete"] is True
                and marker["model_ids"] == [r["id"] for r in models] and marker["identity_sha256"] == manifest["identity_sha256"], "Invalid reference scene marker")
        require(old.p.geometry_hashes(args.target_root, scene) == marker["geometry_sha256"], "Original scene geometry changed")
        markers.append(marker)
    return manifest, identity, protocol, registration, train, scenes, recipes, gate, markers


def execute(args, output, report, pred, old, diagnostic, runtime):
    import numpy as np
    import torch
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "Only selected GPU7 is authorized")
    manifest, identity, protocol, registration, train, scenes, recipes, gate, markers = prepare(args, pred, old, diagnostic, report)
    env = gate["environment"]
    require(env["python"] == sys.version and env["torch"] == str(torch.__version__) and env["numpy"] == np.__version__
            and Path(env["executable"]).resolve() == Path(sys.executable).resolve(), "Runtime differs from fixed source gate")
    policy = old.p.read_json(args.policy)
    require(policy["policy_sha256"] == digest({k: v for k, v in policy.items() if k != "policy_sha256"}) == args.expected_policy_sha256,
            "Fixed policy canonical hash differs")
    # Follow formal head loading and precision sequence. No warmup is added.
    heads, head_binding = pred.load_heads(identity["registry"], args.source_head, args.source_head_sha256, protocol, old,
                                         linear_code_root=args.linear_code_root)
    shared = pred.load_shared_forward(args.shared_forward_root, args.shared_forward_evidence, args.linear_code_root, old)
    require(head_binding == identity["head_binding"] and shared.binding == identity["sharedforward"], "Shared/head code binding differs")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    old.live.activate_repository(args.repository)
    source = old.live.FrozenSource(args.source_config, args.source_weight, identity["registry"]["feature_seed"], device="cuda:0")
    before = source_snapshot(source)
    require(before == dict(state_sha256=identity["source_state_sha256"], backbone_sha256=identity["source_backbone_sha256"]), "Frozen source state differs")
    state = None
    report["cleanup"] = dict(runtime_removed=False, errors=[])
    report["source_state_before"] = before
    try:
        state = runtime.install(policy, expected_policy_sha256=args.expected_policy_sha256)
        report["runtime_state_before"] = state.metadata()
        reference_head = source.make_head(identity["registry"]["feature_seed"])
        require(old.train.tensor_state_hash(reference_head, ("base_proto", "classifier")) == head_binding["frozen_base_sha256"], "Source head tensors differ")
        del reference_head
        torch.cuda.set_per_process_memory_fraction(.85, 0)
        heads = {mid: head.to("cuda:0").requires_grad_(False).eval() for mid, head in heads.items()}
        adapter = old.adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, scenes,
                                                seed=identity["registry"]["feature_seed"], **recipes)
        runtime_identity = report["runtime_state_before"]["identity"]
        require(runtime_identity["runtime_source_sha256"] == args.expected_runtime_sha256 and runtime_identity["policy_sha256"] == args.expected_policy_sha256,
                "Installed runtime identity differs")
        target_row = next(m for m in identity["registry"]["models"] if m["id"] == MODEL_ID)
        report["source_binding"] = dict(source_checkpoint_sha256=sha(args.source_weight), source_config_sha256=sha(args.source_config),
            source_state_sha256=before["state_sha256"], source_backbone_sha256=before["backbone_sha256"],
            source_head_file_sha256=sha(args.source_head), frozen_base_sha256=head_binding["frozen_base_sha256"],
            protocol_sha256=protocol["protocol_sha256"], protocol_file_sha256=sha(args.protocol),
            registration_sha256=digest(registration), train_split_sha256=registration["train_split_sha256"],
            val_split_sha256=registration["val_split_sha256"], recipe_sha256=identity["recipe_sha256"],
            feature_seed=identity["registry"]["feature_seed"], target_root=str(Path(args.target_root).resolve()),
            live_gate_report_sha256=gate["report_sha256"], live_source_sha256=gate["bindings"]["live_source_sha256"],
            loaded_pointcept_modules_sha256=gate["bindings"]["loaded_pointcept_modules_sha256"],
            scenes=scenes[:3], geometry_sha256={m["scene"]: m["geometry_sha256"] for m in markers})
        require(report["source_binding"]["source_checkpoint_sha256"] == old.p.SOURCE_SHA
                and report["source_binding"]["source_config_sha256"] == old.p.CONFIG_SHA, "Source file bytes differ")
        report["source_binding_sha256"] = digest(report["source_binding"])
        report["validation_reference_registry"] = dict(registry_sha256=digest(identity["registry"]),
            registry_file_sha256=sha(args.registry), model_count=68, target_model_id=MODEL_ID,
            target_checkpoint_sha256=sha(target_row["checkpoint"]), target_head_sha256=target_row["head_sha256"])
        report.update(runtime_identity=runtime_identity, runtime_identity_sha256=digest(runtime_identity),
            execution_variant=runtime_identity["execution_variant"], runtime_source_sha256=args.expected_runtime_sha256,
            policy_sha256=args.expected_policy_sha256, static_library_sha256=digest(runtime_identity["installed_library"]),
            numerics=deepcopy(pred.NUMERICS), shared_code_binding=shared.binding,
            formal_reference=dict(manifest_file_sha256=sha(Path(args.predictions) / "manifest.json"),
                                  manifest_sha256=manifest["manifest_sha256"], identity_sha256=manifest["identity_sha256"], scenes=scenes,
                                  first_three=[dict(scene=m["scene"], scene_index=i,
                                      marker_sha256=m["marker_sha256"], marker_file_sha256=manifest["scenes"][i]["sha256"],
                                      fragment_count=m["statistics"]["backbone_forwards"], num_raw_points=m["num_raw_points"],
                                      shared_inputs_sha256=m["statistics"]["shared_inputs_sha256"], geometry_sha256=m["geometry_sha256"])
                                      for i, m in enumerate(markers)]),
            scene_policy="first_three_original_query_scenes_all_fragments_repeat_source_every_fragment",
            scenes=[], scene_ids=scenes[:3])
        diagnostic.atomic_json(output / "multiscene_probe.json", report)
        for number, (scene, marker) in enumerate(zip(scenes[:3], markers)):
            query = adapter.prepare_query(scene, seed=identity["registry"]["feature_seed"], formal_eval=False)
            require(query["num_raw_points"] == marker["num_raw_points"]
                    and len(query["fragment_list"]) == marker["statistics"]["backbone_forwards"], "Prepared scene coverage differs")
            report["scenes"].append(scene_probe(scene, number, query, source, heads, shared, pred, old, diagnostic, output, marker))
            require(old.p.geometry_hashes(args.target_root, scene) == marker["geometry_sha256"], "Geometry changed during probe")
            del query
            diagnostic.atomic_json(output / "multiscene_probe.json", report)
        report["source_state_after"] = source_snapshot(source)
        report["head_states_after"] = {mid: old.train.tensor_state_hash(head) for mid, head in heads.items()}
        require(report["source_state_after"] == before
                and report["head_states_after"] == {m["id"]: m["head_sha256"] for m in identity["registry"]["models"]}, "Source/head state changed")
        report["head_states_before"] = {m["id"]: m["head_sha256"] for m in identity["registry"]["models"]}
        require(old.p.validate_live_report(args.live_verification, args, protocol, registration,
            old.p.read_json(args.execution_spec), recipes) == gate, "Source library/gate inputs changed")
        require(pred.code_hashes(old) == identity["code_sha256"], "Frozen code changed during probe")
    finally:
        if state is not None:
            try:
                report["runtime_state_after_forward"] = state.metadata()
            finally:
                try:
                    state.remove()
                    report["cleanup"]["runtime_removed"] = True
                except BaseException as caught:
                    report["cleanup"]["errors"].append(error(caught))
                    raise
                finally:
                    report["runtime_state_after_remove"] = state.metadata()
    after = report["runtime_state_after_remove"]
    require(not after["installed"] and not after["poisoned"] and not after["failures"] and after["calls"] > 0,
            "Fixed runtime failed or did not cleanly execute/remove")
    rows = [old.p.read_json(output / r["file"]) for r in report["scenes"]]
    exact = all(s["raw_direct_shared_exact"] and all(f["repeat_exact"]["features"] and f["repeat_exact"]["base_logits"]
        and f["same_features_direct_shared_exact"] and f["head_softmax_sha256"]["direct"] == f["head_softmax_sha256"]["shared_full68"]
        and f["rng"]["restored"] and f["rng"]["repeat_starts_same"] for f in s["fragments"]) for s in rows)
    report.update(status="complete", complete=True, outcome="within_process_exact" if exact else "differences_found",
                  query_gt_loaded=False, cross_process_validated=False)
    return 0 if exact else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("code-root", "prediction-code-root", "replay-code-root", "linear-code-root", "registry", "predictions", "repository",
        "source-config", "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification",
        "shared-forward-root", "shared-forward-evidence", "score-report", "score-audit", "runtime-code-root", "policy",
        "expected-runtime-sha256", "expected-policy-sha256", "out"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    output = Path(args.out).resolve()
    require(not output.exists(), "Each fresh process requires a new output directory")
    for field in ("code_root", "prediction_code_root", "replay_code_root", "linear_code_root", "predictions", "runtime_code_root", "target_root", "shared_forward_root"):
        root = Path(getattr(args, field)).resolve()
        require(output != root and root not in output.parents, "Output must not modify inputs or frozen code")
    pred = load(Path(args.prediction_code_root) / "run_frozen_head_predictions.py", "_multiscene_prediction", PRED_SHA)
    diagnostic = load(Path(args.replay_code_root) / "diagnose_single_model_replay.py", "_multiscene_diagnostic", REPLAY_SHA)
    runtime = load(Path(args.runtime_code_root) / "fixed_spconv_runtime.py", "_multiscene_runtime", args.expected_runtime_sha256)
    old = pred.old_code(args.code_root)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    report = dict(schema="fixed_spconv_multiscene_probe_v1", status="running", complete=False, query_gt_loaded=False,
        arguments=vars(args), process=dict(pid=os.getpid(), uuid=str(uuid.uuid4()), started_unix=started, host=socket.gethostname()),
        probe_source_sha256=sha(__file__), binding=dict(runtime_module=dict(path=str(Path(runtime.__file__).resolve()), sha256=sha(runtime.__file__)),
            policy=dict(path=str(Path(args.policy).resolve()), file_sha256=sha(args.policy), canonical_sha256=args.expected_policy_sha256),
            prediction_code_sha256=PRED_SHA, replay_code_sha256=REPLAY_SHA), scenes=[])
    diagnostic.atomic_json(output / "multiscene_probe.json", report)
    code = 1
    try:
        code = execute(args, output, report, pred, old, diagnostic, runtime)
        require(sha(__file__) == report["probe_source_sha256"] and sha(runtime.__file__) == args.expected_runtime_sha256
                and sha(args.policy) == report["binding"]["policy"]["file_sha256"], "Probe/runtime/policy changed during execution")
    except BaseException as caught:
        report.update(status="failed", complete=False, outcome="execution_error", error=error(caught))
        code = 1
    report.update(exit_code=code, finished_unix=time.time(), elapsed_seconds=time.time()-started)
    diagnostic.atomic_json(output / "multiscene_probe.json", report)
    print(json.dumps(dict(status=report["status"], exit_code=code, scenes=len(report["scenes"]), out=str(output),
                         report_sha256=report["report_sha256"])), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
