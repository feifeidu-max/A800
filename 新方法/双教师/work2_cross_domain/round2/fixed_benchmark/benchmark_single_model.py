"""Single-model cost for the separately validated fixed-spconv numerical version.

Invoke once per fresh process for B2_ORTH/LF0/LF01 k5 trial1 seed20261106.
All N*50 formal predictions (4300 for N=86) must pass preflight before loading
heads/source or installing the runtime. Only original val indices 0,1,2 are
measured. No GT, training, shared-head cost allocation, or old costcode changes.
The prediction module owns the numerical-validation schema and cleanup logic.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import numpy as np

sys.dont_write_bytecode = True
MODEL_IDS = tuple(c + "_k5_trial1_seed20261106" for c in ("B2_ORTH", "LF0", "LF01"))
SCENE_INDICES = (0, 1, 2)
FIXED_VARIANT = "shared_source_fixed_spconv_v1"
SCHEMA = "cross_domain_fixed_single_model_cost_v1"
_PROCESS_CLAIMED = None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_prediction_code(root):
    path = Path(root).resolve() / "run_frozen_head_predictions.py"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location("_fixed_single_model_prediction", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(before == hashlib.sha256(path.read_bytes()).hexdigest(), "Prediction code changed during import")
    require(getattr(module, "FIXED_VARIANT", None) == FIXED_VARIANT,
            "Use the new fixed_prediction implementation, not the historical predictor")
    for name in ("old_code", "code_hashes", "validate_registry", "validate_complete", "load_heads",
                 "validate_linear_binding", "validate_execution_variant", "numerical_binding",
                 "validate_numerical_source", "check_runtime_state", "numerical_runtime_session",
                 "fragment_logits_cpu", "infer_query", "relative_prediction"):
        require(callable(getattr(module, name, None)), "Prediction API unavailable: " + name)
    return module


def claim_fresh_process(torch):
    global _PROCESS_CLAIMED
    require(_PROCESS_CLAIMED != os.getpid() and not torch.cuda.is_initialized(),
            "Each model requires a fresh process with no existing CUDA context")
    _PROCESS_CLAIMED = os.getpid()
    return dict(pid=os.getpid(), uuid=uuid.uuid4().hex, hostname=socket.gethostname(),
                executable=str(Path(sys.executable).resolve()), single_model=True)


def gpu_snapshot():
    try:
        text = subprocess.check_output([
            "nvidia-smi", "-i", "7",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        name, utilization, used, total, free = [x.strip() for x in text.split(",")]
        return dict(gpu=7, name=name, utilization_percent=int(utilization), used_mib=int(used),
                    total_mib=int(total), free_mib=int(free), scope="whole GPU7, not this process")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(gpu=7, available=False, reason=str(exc))


def bind_numerics(args, pred, old, identity, gate):
    binding = pred.numerical_binding(args.runtime_code_root, args.runtime_policy, args.numerical_validation, old)
    require(binding == identity.get("numerical_runtime"),
            "Runtime module/policy/validation must exactly match manifest.identity.numerical_runtime")
    registry = identity["registry"]
    old.p.self_digest(registry, "manifest_sha256")
    require(registry.get("status") == "complete" and registry.get("fixed86", {}).get("numerical_runtime") == binding,
            "Require the completed new registry bound to this numerical runtime")
    pred.validate_numerical_source(binding, identity, old, live_gate=gate, geometry_root=args.target_root)
    return binding


def prepare(args, pred, old):
    """Read-only full preflight. Never constructs a source or imports the runtime."""
    directory = Path(args.predictions).resolve()
    manifest_path = directory / "manifest.json"
    manifest_sha = old.p.sha256_file(manifest_path)
    manifest = old.p.read_json(manifest_path)
    old.p.self_digest(manifest, "manifest_sha256")
    identity = manifest["identity"]
    require(manifest.get("schema") == pred.SCHEMA and manifest.get("status") == "complete"
            and manifest.get("query_gt_loaded") is False and manifest.get("frozen_verified") is True
            and manifest.get("identity_sha256") == old.p.digest_json(identity),
            "Require complete, frozen, GT-free new formal predictions")
    require(identity.get("execution_variant") == FIXED_VARIANT, "Historical predictions are not fixed-runtime references")
    args.protocol = args.protocol or str(old.root / "evidence/protocol_7plus18_candidate.json")
    args.registration = args.registration or str(old.root / "evidence/target_k5_trial1_manifest.json")
    args.snapshot_dir = args.snapshot_dir or str(old.root / "evidence/source_snapshot_20261106")
    args.execution_spec = args.gate_execution_spec or str(old.root / "execution_spec_gpu.json")
    protocol, registration, spec = map(old.p.read_json, (args.protocol, args.registration, args.execution_spec))
    old.p.validate_protocol(protocol)
    old.p.validate_spec(spec, protocol)
    old.p.self_digest(registration, "manifest_sha256")
    require(registration == identity["registration"], "Gate registration differs from formal prediction")
    require(old.p.sha256_file(args.protocol) == identity["protocol_file_sha256"], "Protocol file changed")
    require(identity["code_sha256"] == pred.code_hashes(old) and identity["numerics"] == pred.NUMERICS,
            "Formal prediction code or numerics changed")
    require(identity["registry_sha256"] == old.p.digest_json(identity["registry"]), "Registry digest changed")
    models = pred.validate_registry(identity["registry"], protocol, old)
    require(args.model_id in MODEL_IDS, "Only the three predeclared cost models are allowed")
    row = next((r for r in models if r["id"] == args.model_id), None)
    require(row is not None and (row["candidate"], row["shot"], row["trial"], row["seed"]) ==
            (args.model_id.split("_k5_trial1_seed")[0], 5, 1, 20261106), "Selected model tuple differs or is absent")
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    require(identity["gate"].get("source_geometry_verified") is True
            and identity["gate"].get("new_methods_verified_by_old_gate") is False
            and identity["gate"].get("fixed_numerical_runtime_verified_by_old_gate") is False,
            "Source geometry gate must not certify the new numerical version")
    require(str(Path(args.target_root).resolve()) == identity["target_root"], "Target geometry root changed")
    train, scenes = old.p.read_splits(args.target_root, registration)
    require(scenes == identity["scenes"] and len(scenes) == 50, "Fixed original val order changed")
    recipes = old.adapter.recipes_from_snapshots(Path(args.snapshot_dir) / "source_phase1.py",
                                                Path(args.snapshot_dir) / "pp_phase2.py")
    require(old.p.digest_json(recipes["test_recipe"]) == identity["recipe_sha256"], "Query recipe changed")
    gate = old.p.validate_live_report(args.live_verification, args, protocol, registration, spec, recipes)
    require(gate["report_sha256"] == identity["gate"]["report_sha256"]
            and old.p.sha256_file(args.execution_spec) == identity["gate"]["gate_spec_sha256"], "Live source gate changed")
    binding = bind_numerics(args, pred, old, identity, gate)
    tick = time.perf_counter()
    checked, markers = pred.validate_complete(directory, protocol, old,
        expected_scenes=scenes, geometry_root=args.target_root)
    seconds = time.perf_counter() - tick
    require(checked == manifest and len(markers) == len(scenes)
            and all(len(m["predictions"]) == len(models) for m in markers)
            and old.p.sha256_file(manifest_path) == manifest_sha, "Formal predictions changed during full preflight")
    return SimpleNamespace(directory=directory, manifest_path=manifest_path, manifest_sha=manifest_sha,
        manifest=manifest, identity=identity, row=row, protocol=protocol, registration=registration, spec=spec,
        train=train, scenes=scenes, recipes=recipes, gate=gate, numerical_runtime=binding,
        markers=markers[:len(SCENE_INDICES)], preflight=dict(models=len(models), scenes=len(scenes),
            predictions=len(models) * len(scenes), seconds=seconds))


def check_frozen(source, head, identity, row, old):
    source.assert_frozen(check_hash=True)
    require(source.state_hash() == identity["source_state_sha256"]
            and source.backbone_hash() == identity["source_backbone_sha256"], "Frozen source state/backbone changed")
    require(not head.training and all(not p.requires_grad and p.grad is None for p in head.parameters())
            and old.train.tensor_state_hash(head) == row["head_sha256"], "Selected head changed or is not frozen")
    return dict(source_state_sha256=identity["source_state_sha256"],
                source_backbone_sha256=identity["source_backbone_sha256"], head_sha256=row["head_sha256"])


def check_runtime_progress(before, after, binding, pred, old):
    pred.check_runtime_state(before, binding, old, installed=True, require_calls=False)
    pred.check_runtime_state(after, binding, old, installed=True)
    previous = {old.p.digest_json(r["policy_key"]): r["calls"] for r in before["per_key"]}
    deltas = {old.p.digest_json(r["policy_key"]): r["calls"] - previous[old.p.digest_json(r["policy_key"])]
              for r in after["per_key"]}
    require(after["calls"] > before["calls"] and all(n > 0 for n in deltas.values()),
            "Each measured scene must exercise every fixed sparse key, independently of warmup")
    return dict(calls=after["calls"] - before["calls"], per_key_calls=deltas)


def warm_first_fragment(query, source, head, pred, torch):
    torch.cuda.synchronize()
    tick = time.perf_counter()
    with torch.inference_mode():
        warm = source.infer_fragment(query["fragment_list"][0]["model_input"])
        logits = pred.fragment_logits_cpu(head, warm["features"])
        require(logits.device.type == "cpu" and logits.dtype == torch.float32, "Warmup must retain CPU float32 logits")
        for part in logits.split(4096):
            part.softmax(-1)
        torch.cuda.synchronize()
    return time.perf_counter() - tick


def infer_and_finalize(query, source, head, model_id, pred, old, scene, torch):
    """One head only; delegate all forward/chunk/softmax/index order to prediction."""
    torch.cuda.synchronize()
    tick = time.perf_counter()
    accumulators, stats = pred.infer_query(query, source, {model_id: head}, old, scene, shared=None)
    torch.cuda.synchronize()
    infer_seconds = time.perf_counter() - tick
    require(set(accumulators) == {model_id}, "Unexpected additional model accumulator")
    tick = time.perf_counter()
    arrays = accumulators[model_id].finalize()
    torch.cuda.synchronize()
    finalize_seconds = time.perf_counter() - tick
    require(stats["shared_head_seconds"] == 0. and stats["shared_first_query_check"] is None
            and stats["shared_equivalence_seconds"] == 0. and set(stats["head_seconds"]) == {model_id}
            and stats["backbone_forwards"] == len(query["fragment_list"]), "Single-model execution unexpectedly shared heads")
    return arrays, stats, infer_seconds, finalize_seconds


def check_raw_predictions(arrays, reference, raw_points, old):
    old.p.validate_prediction_arrays(arrays["point_id"], arrays["pred_internal"], raw_points)
    actual = arrays["pred_internal"]
    require(actual.dtype == reference.dtype and np.array_equal(actual, reference),
            "Single-model raw predictions differ bit-for-bit from the new formal artifact")


def measure(args, prepared, pred, old, torch, runtime_session, head, source):
    identity, row, binding = prepared.identity, prepared.row, prepared.numerical_runtime
    adapter = old.adapter.TargetSceneAdapter(args.target_root, prepared.protocol, prepared.registration,
        prepared.train, prepared.scenes, seed=identity["registry"]["feature_seed"], **prepared.recipes)
    results, warmup_seconds = [], None
    frozen_before = check_frozen(source, head, identity, row, old)
    for index in SCENE_INDICES:
        scene, marker = prepared.scenes[index], prepared.markers[index]
        record = prepared.manifest["scenes"][index]
        marker_path = old.p.safe_child(prepared.directory, record["file"])
        require(record["file"] == "scenes/" + scene + ".complete.json"
                and old.p.sha256_file(marker_path) == record["sha256"], "Formal scene marker changed")
        geometry = old.p.geometry_hashes(args.target_root, scene)
        require(geometry == marker["geometry_sha256"], "Query geometry changed")
        meta = marker["predictions"][args.model_id]
        relative = pred.relative_prediction(scene, args.model_id)
        require(meta["file"] == relative, "Formal prediction record path changed")
        reference_path = old.p.safe_child(prepared.directory, relative)
        reference = old.p.read_prediction(reference_path, meta, marker["num_raw_points"])
        check_frozen(source, head, identity, row, old)
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(dict(stage="fixed_single_model_cost_start", model=args.model_id,
            scene=scene, scene_index=index, total=len(SCENE_INDICES))), flush=True)
        tick = time.perf_counter()
        query = adapter.prepare_query(scene, seed=identity["registry"]["feature_seed"], formal_eval=False)
        preparation_seconds = time.perf_counter() - tick
        require(query["num_raw_points"] == marker["num_raw_points"], "Raw point count changed")
        if warmup_seconds is None:
            warmup_seconds = warm_first_fragment(query, source, head, pred, torch)
            runtime_session.checkpoint()
            check_frozen(source, head, identity, row, old)
            gc.collect()
            torch.cuda.empty_cache()
        before = runtime_session.checkpoint()
        torch.cuda.reset_peak_memory_stats(0)
        arrays, stats, inference_seconds, finalize_seconds = infer_and_finalize(
            query, source, head, args.model_id, pred, old, scene, torch)
        after = runtime_session.checkpoint()
        delta = check_runtime_progress(before, after, binding, pred, old)
        check_raw_predictions(arrays, reference, query["num_raw_points"], old)
        require(stats["shared_inputs_sha256"] == marker["statistics"]["shared_inputs_sha256"]
                and stats["first_fragment_features"] == marker["statistics"]["first_fragment_features"],
                "Fixed geometry inputs or first-fragment features differ from new formal prediction")
        check_frozen(source, head, identity, row, old)
        require(old.p.geometry_hashes(args.target_root, scene) == geometry
                and old.p.sha256_file(reference_path) == meta["sha256"]
                and old.p.sha256_file(marker_path) == record["sha256"], "Geometry/formal reference changed during measurement")
        pipeline = preparation_seconds + inference_seconds + finalize_seconds
        results.append(dict(scene=scene, scene_index=index, raw_points=query["num_raw_points"],
            prepared_points=query["num_points"], fragments=len(query["fragment_list"]),
            preparation_seconds=preparation_seconds, inference_seconds=inference_seconds, finalize_seconds=finalize_seconds,
            inference_and_finalize_seconds=inference_seconds + finalize_seconds, warm_pipeline_seconds=pipeline,
            raw_points_per_warm_pipeline_second=query["num_raw_points"] / pipeline, statistics=stats,
            predictions_exact=True, reference_file_sha256=meta["sha256"], numerical_runtime_state=after,
            numerical_runtime_scene_delta=delta, peak_memory=dict(
                cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                cuda_reserved_bytes=int(torch.cuda.max_memory_reserved(0)), **old.p.process_peak_memory())))
        print(json.dumps(dict(stage="fixed_single_model_cost", model=args.model_id, scene=scene,
            completed=len(results), total=len(SCENE_INDICES), warm_pipeline_seconds=pipeline,
            predictions_exact=True)), flush=True)
        del query, arrays, reference
    return results, warmup_seconds, frozen_before, check_frozen(source, head, identity, row, old)


def run(args):
    import torch
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "Only GPU7 is authorized")
    process = claim_fresh_process(torch)
    output = Path(args.out).resolve()
    cleanup_dir = output.with_name(output.name + ".runtime")
    require(not output.exists() and not cleanup_dir.exists(), "Refuse to overwrite prior cost/cleanup artifacts")
    for root in (Path(args.predictions).resolve(), Path(args.target_root).resolve()):
        require(output != root and root not in output.parents, "Cost output must be outside formal predictions and geometry")
    pred = load_prediction_code(args.prediction_code_root)
    old = pred.old_code(args.code_root)
    prepared = prepare(args, pred, old)  # ALL N*50 artifacts, before head/source loading or runtime install.
    identity, binding = prepared.identity, prepared.numerical_runtime
    env = prepared.gate["environment"]
    require(env["torch"] == str(torch.__version__) and env["numpy"] == np.__version__ and env["python"] == sys.version
            and Path(env["executable"]).resolve() == Path(sys.executable).resolve(), "Environment differs from source live gate")
    code_sha = dict(pred.code_hashes(old), fixed_benchmark=old.p.sha256_file(__file__))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.35, 0)
    before_gpu = gpu_snapshot()
    if before_gpu.get("free_mib") is not None:
        require(before_gpu["free_mib"] >= 33000, "Need the same 33000 MiB free-memory gate")
    tick = time.perf_counter()
    heads, head_binding = pred.load_heads(identity["registry"], args.source_head, args.source_head_sha256,
        prepared.protocol, old, linear_code_root=args.linear_code_root)
    require(head_binding == identity["head_binding"], "Head/source binding differs from formal run")
    head = heads.pop(args.model_id)
    del heads
    gc.collect()
    head_loading_seconds = time.perf_counter() - tick
    cleanup_dir.mkdir(parents=True, exist_ok=False)
    with pred.numerical_runtime_session(binding, old, cleanup_dir) as runtime_session:
        old.live.activate_repository(args.repository)
        tick = time.perf_counter()
        source = old.live.FrozenSource(args.source_config, args.source_weight,
            identity["registry"]["feature_seed"], device="cuda:0")
        torch.cuda.synchronize()
        source_loading_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        runtime_session.install()  # Source constructor has no forward. Install BEFORE even the warmup.
        runtime_install_seconds = time.perf_counter() - tick
        pred.check_runtime_state(runtime_session.before, binding, old, installed=True, require_calls=False)
        require(runtime_session.before["calls"] == 0, "Fresh runtime already executed sparse operations")
        require(old.train.tensor_state_hash(source.make_head(), ("base_proto", "classifier")) == head_binding["frozen_base_sha256"],
                "Live source head differs from registered source")
        tick = time.perf_counter()
        head = head.to("cuda:0").requires_grad_(False).eval()
        torch.cuda.synchronize()
        head_transfer_seconds = time.perf_counter() - tick
        results, warmup_seconds, frozen_before, frozen_after = measure(
            args, prepared, pred, old, torch, runtime_session, head, source)
        require(frozen_before == frozen_after, "Source/head frozen hashes changed")
        pred.validate_linear_binding(identity, old)
        pred.validate_execution_variant(identity, old)
        gate_after = old.p.validate_live_report(args.live_verification, args, prepared.protocol,
            prepared.registration, prepared.spec, prepared.recipes)
        require(gate_after == prepared.gate and bind_numerics(args, pred, old, identity, gate_after) == binding,
                "Live gate or numerical evidence changed during benchmark")
    # The production context manager removes ops aliases in finally, including every failure path.
    receipt = runtime_session.receipt
    old.p.self_digest(receipt, "receipt_sha256")
    require(receipt["numerical_runtime"] == binding and receipt["installed_in_this_process"] is True
            and receipt["execution_error"] is None and receipt["cleanup_error"] is None, "Runtime cleanup did not complete")
    pred.check_runtime_state(receipt["after_forward"], binding, old, installed=True)
    pred.check_runtime_state(receipt["after_remove"], binding, old, installed=False)
    require(receipt["after_forward"]["calls"] == receipt["after_remove"]["calls"], "Runtime calls changed during removal")
    require(old.p.sha256_file(prepared.manifest_path) == prepared.manifest_sha, "Formal manifest changed during measurement")
    require(code_sha == dict(pred.code_hashes(old), fixed_benchmark=old.p.sha256_file(__file__)), "Benchmark code changed")
    elapsed, raw_points = sum(r["warm_pipeline_seconds"] for r in results), sum(r["raw_points"] for r in results)
    cleanup_path = cleanup_dir / "numerical_runtime_cleanup.json"
    report = dict(schema=SCHEMA, complete=True, query_gt_loaded=False, model=prepared.row, process=process,
        scene_indices=list(SCENE_INDICES), scenes=[prepared.scenes[i] for i in SCENE_INDICES], records=results,
        formal_prediction_manifest_file_sha256=prepared.manifest_sha,
        formal_prediction_identity_sha256=prepared.manifest["identity_sha256"], code_sha256=code_sha,
        numerical_runtime=binding, numerical_runtime_final=receipt,
        runtime_cleanup=dict(path=str(cleanup_path), sha256=old.p.sha256_file(cleanup_path)),
        frozen_before=frozen_before, frozen_after=frozen_after, complete_preflight=prepared.preflight,
        live_gate_report_sha256=prepared.gate["report_sha256"],
        initialization=dict(head_loading_and_other_head_release_seconds=head_loading_seconds,
            cpu_registry_heads_loaded=prepared.preflight["models"], gpu_heads_measured=1,
            selected_head_device_transfer_seconds=head_transfer_seconds, source_loading_seconds=source_loading_seconds,
            fixed_runtime_install_seconds=runtime_install_seconds, first_fragment_warmup_seconds=warmup_seconds),
        aggregate=dict(raw_points=raw_points, warm_pipeline_seconds=elapsed, raw_points_per_second=raw_points / elapsed,
            mean_scene_seconds=elapsed / len(results),
            peak_cuda_allocated_bytes=max(r["peak_memory"]["cuda_allocated_bytes"] for r in results),
            peak_cuda_reserved_bytes=max(r["peak_memory"]["cuda_reserved_bytes"] for r in results)),
        environment=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0), visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            cpu_threads=torch.get_num_threads(), memory_fraction=.35), gpu_before=before_gpu, gpu_after=gpu_snapshot(),
        scope=["one head on GPU in a fresh process; full source forward, never divided by registry size",
            "first three original val scenes only; not full-50-scene deployment latency",
            "unchanged prediction infer_query(shared=None), per4096 CPU float32 softmax and indexed += in fragment order",
            "geometry/inference/finalize measured separately; validation inside infer_query/finalize remains included",
            "initialization retains full-registry CPU head validation/loading and release; not single-head-only disk loading",
            "warm pipeline excludes full preflight, loading, fixed-runtime install, first-fragment warmup, reference I/O and external hash checks",
            "one warmup fragment only; first-seen shapes may still profile the fixed singleton descriptor during measured inference",
            "OS file cache uncontrolled; GPU snapshots include other processes; process peak RSS includes initialization",
            "no GT or accuracy evaluation; raw integer predictions and original point order exactly match the new formal artifacts"])
    report["report_sha256"] = old.p.digest_json(report)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(complete=True, model=args.model_id, scenes=len(results),
        prevalidated_predictions=prepared.preflight["predictions"], predictions_exact=True,
        mean_scene_seconds=report["aggregate"]["mean_scene_seconds"], report_sha256=report["report_sha256"])), flush=True)
    return report


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("code-root", "prediction-code-root", "linear-code-root", "predictions", "repository", "source-config",
                 "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification",
                 "runtime-code-root", "runtime-policy", "numerical-validation", "out"):
        ap.add_argument("--" + name, required=True)
    for name in ("protocol", "registration", "snapshot-dir", "gate-execution-spec"):
        ap.add_argument("--" + name)
    ap.add_argument("--model-id", required=True, choices=MODEL_IDS)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
