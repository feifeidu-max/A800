"""Fixed first-scene replay diagnosis. Never changes frozen code or formal artifacts.

CPU-only --self-test/--help are safe. Production requires explicit GPU7 and a new
output directory. Exit 0=all tested exact; 2=diagnosed numerical differences;
1=execution/binding failure. Differences never skip final arrays/report.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
MODEL_ID = "B2_ORTH_k5_trial1_seed20261106"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def self_hash(value, name):
    require(value.get(name) == digest({k: v for k, v in value.items() if k != name}), "Self hash mismatch: " + name)


def atomic_json(path, report):
    report.pop("report_sha256", None)
    report["report_sha256"] = digest(report)
    fd, temporary = tempfile.mkstemp(prefix=".diagnostic-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_module(path, name):
    path = Path(path).resolve()
    require(path.is_file(), "Missing authored module: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rng_hashes():
    import numpy as np
    import torch
    state = np.random.get_state()
    return dict(python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        numpy=digest([state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])]),
        torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        cuda0=hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest())


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def tensor_difference(first, second):
    import torch
    a, b = first.detach().cpu(), second.detach().cpu()
    require(a.shape == b.shape and a.dtype == b.dtype, "Compared tensor shapes/dtypes differ")
    require(bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), "Nonfinite compared tensor")
    delta = (a.double() - b.double()).abs()
    mismatch = a != b
    return dict(exact=bool(torch.equal(a, b)), elements=a.numel(), unequal_elements=int(mismatch.sum()),
        unequal_rows=int(mismatch.reshape(len(a), -1).any(-1).sum()) if len(a) else 0,
        max_abs=float(delta.max()) if delta.numel() else 0., mean_abs=float(delta.mean()) if delta.numel() else 0.)


def margin_summary(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return dict(points=0)
    return dict(points=len(values), minimum=float(values.min()), mean=float(values.mean()),
        p01=float(np.quantile(values, .01)), p50=float(np.quantile(values, .5)),
        zero=int((values == 0).sum()), le_1e_7=int((values <= 1e-7).sum()), le_1e_5=int((values <= 1e-5).sum()))


def compare_logits(first, second):
    import torch
    exact = tensor_difference(first, second)
    probabilities = [[], []]
    for a, b in zip(first.split(4096), second.split(4096)):
        probabilities[0].append(torch.softmax(a, dim=-1))
        probabilities[1].append(torch.softmax(b, dim=-1))
    pa, pb = (torch.cat(parts) for parts in probabilities)
    changed = first.argmax(-1) != second.argmax(-1)
    ma = first.topk(2, dim=-1).values
    mb = second.topk(2, dim=-1).values
    exact.update(softmax=tensor_difference(pa, pb), argmax_mismatches=int(changed.sum()),
        first_logit_margin=margin_summary((ma[:, 0] - ma[:, 1]).numpy()),
        second_logit_margin=margin_summary((mb[:, 0] - mb[:, 1]).numpy()),
        first_margin_on_changed_argmax=margin_summary((ma[:, 0] - ma[:, 1])[changed].numpy()))
    return exact


def prediction_difference(reference, current):
    """Rows=reference prediction; columns=replayed prediction. No GT/confusion score."""
    import numpy as np
    a, b = np.asarray(reference), np.asarray(current)
    require(a.shape == b.shape and a.ndim == 1 and bool(((a >= 0) & (a < 30)).all())
            and bool(((b >= 0) & (b < 30)).all()), "Invalid raw prediction comparison")
    changed = a != b
    matrix = np.bincount(a.astype(np.int64) * 30 + b.astype(np.int64), minlength=900).reshape(30, 30)
    difference = matrix - np.diag(np.bincount(a.astype(np.int64), minlength=30))
    return dict(exact=bool(np.array_equal(a, b)), points=len(a), mismatch_count=int(changed.sum()),
        mismatch_fraction=float(changed.mean()) if len(a) else 0.,
        max_abs_class_id_difference=int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()) if len(a) else 0,
        class_id_difference_has_no_metric_distance_meaning=True,
        reference_to_replay_counts=matrix.tolist(), delta_from_reference_self_diagonal=difference.tolist(),
        per_class_prediction_count_change=(matrix.sum(0) - matrix.sum(1)).tolist(),
        first_mismatch_raw_ids=np.flatnonzero(changed)[:32].tolist(), ground_truth_used=False)


def accumulator_margins(acc, changed_raw):
    import numpy as np
    import torch
    prepared = acc.total.topk(2, dim=1).values
    summed = (prepared[:, 0] - prepared[:, 1]).numpy()
    mean_probability = summed / acc.count
    raw = mean_probability[acc.order]
    # Raw order is the same mapping used by the frozen accumulator.finalize().
    return dict(mean_probability_top1_top2_all=margin_summary(raw),
        mean_probability_margin_on_changed_raw=margin_summary(raw[changed_raw]),
        sum_probability_top1_top2_on_changed_raw=margin_summary(summed[acc.order][changed_raw]))


def bind_completed_score(args, manifest, model_ids):
    score, audit = read_json(args.score_report), read_json(args.score_audit)
    self_hash(score, "report_sha256")
    self_hash(audit, "audit_sha256")
    require(score.get("schema") == "cross_domain_frozen_head_scores_v1" and score.get("status") == "complete"
        and score.get("completed_original_scenes") == 50 and score.get("predictions_prevalidated") == 3400,
        "Completed all-model scoring preflight is required")
    require(score["prediction_manifest_sha256"] == sha(Path(args.predictions) / "manifest.json")
        and score["identity_sha256"] == manifest["identity_sha256"]
        and score["registry_sha256"] == manifest["identity"]["registry_sha256"]
        and len(score["models"]) == len(model_ids) == 68
        and {r["id"] for r in score["models"]} == set(model_ids), "Score is for another formal prediction")
    require(audit.get("schema") == "cross_domain_final_score_audit_v1" and audit.get("passed") is True
        and audit["inputs"]["score"]["file_sha256"] == sha(args.score_report)
        and audit["checks"]["models_checked"] == 68 and audit["checks"]["upstream_predictions_prevalidated_claim"] == 3400,
        "Final score audit does not bind this completed score")
    return dict(score_file_sha256=sha(args.score_report), score_report_sha256=score["report_sha256"],
        score_audit_file_sha256=sha(args.score_audit), score_audit_sha256=audit["audit_sha256"],
        complete_payload_preflight_reused=True, local_diagnosis_reads_gt=False,
        score_metrics_used=False, note="Reuse existing completed scoring preflight; do not scan all 3400 NPZ again")


def synchronize(report, stage):
    import torch
    report["active_stage"] = stage
    torch.cuda.synchronize(0)  # Makes asynchronous CUDA failures attributable to the nearest phase.


def run(args, output, report):
    import numpy as np
    import torch
    pred = load_module(Path(args.prediction_code_root) / "run_frozen_head_predictions.py", "_diagnostic_prediction")
    old = pred.old_code(args.code_root)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "Only CUDA_VISIBLE_DEVICES=7")
    require(args.model_id == MODEL_ID and args.memory_fraction in (.35, .85), "Fixed target/resource contract")
    directory = Path(args.predictions).resolve()
    manifest_path = directory / "manifest.json"
    manifest = old.p.read_json(manifest_path)
    old.p.self_digest(manifest, "manifest_sha256")
    identity = manifest["identity"]
    require(manifest["schema"] == pred.SCHEMA and manifest["status"] == "complete"
        and manifest["frozen_verified"] is True and manifest["query_gt_loaded"] is False
        and manifest["identity_sha256"] == old.p.digest_json(identity), "Formal manifest incomplete/changed")
    protocol = old.p.read_json(old.root / "evidence/protocol_7plus18_candidate.json")
    old.p.validate_protocol(protocol)
    pred.validate_registry(identity["registry"], protocol, old)
    mids = [r["id"] for r in identity["registry"]["models"]]
    require(len(mids) == len(set(mids)) == 68 and MODEL_ID in mids, "Require fixed full68 registry")
    report["completed_score_binding"] = bind_completed_score(args, manifest, mids)
    require(identity["registry_sha256"] == old.p.digest_json(identity["registry"])
        and identity["code_sha256"] == pred.code_hashes(old) and identity["numerics"] == pred.NUMERICS,
        "Formal registry/code/numerics mismatch")
    require(identity["execution_variant"] == "shared_source_v1", "Expected formal shared variant")
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    registration = identity["registration"]
    old.p.self_digest(registration, "manifest_sha256")
    require(str(Path(args.target_root).resolve()) == identity["target_root"], "Target geometry root differs")
    train, scenes = old.p.read_splits(args.target_root, registration)
    require(scenes == identity["scenes"] and len(scenes) == 50, "Fixed scene order changed")
    require([r["scene"] for r in manifest["scenes"]] == scenes and
            [r["scene_index"] for r in manifest["scenes"]] == list(range(50)), "Scene commit order differs")
    markers = []
    for i, record in enumerate(manifest["scenes"]):
        require(record["file"] == "scenes/" + scenes[i] + ".complete.json", "Invalid scene path")
        marker_path = old.p.safe_child(directory, record["file"])
        require(old.p.sha256_file(marker_path) == record["sha256"], "Scene marker changed since formal/score")
        marker = old.p.read_json(marker_path)
        old.p.self_digest(marker, "marker_sha256")
        require(marker["model_ids"] == mids and set(marker["predictions"]) == set(mids)
            and marker["identity_sha256"] == manifest["identity_sha256"] and marker["scene_index"] == i
            and marker["scene"] == scenes[i] and marker["complete"] is True
            and marker["coverage_complete"] is True and marker["query_gt_loaded"] is False, "Scene metadata incomplete")
        markers.append(marker)
    scene, marker = scenes[0], markers[0]
    reference_record = marker["predictions"][MODEL_ID]
    require(reference_record["file"] == pred.relative_prediction(scene, MODEL_ID), "Reference prediction path differs")
    reference = old.p.read_prediction(old.p.safe_child(directory, reference_record["file"]), reference_record, marker["num_raw_points"])
    geometry = old.p.geometry_hashes(args.target_root, scene)
    require(geometry == marker["geometry_sha256"], "First-scene geometry differs")
    historical = marker["statistics"]["shared_first_query_check"]
    require(historical["scene"] == scene and historical["fragment"] == 1 and historical["points"] == 4096
        and historical["model_ids"] == mids and historical["logits_exact"] == {m: True for m in mids}, "Missing first-fragment anchor")
    recipes = old.adapter.recipes_from_snapshots(old.root / "evidence/source_snapshot_20261106/source_phase1.py",
                                               old.root / "evidence/source_snapshot_20261106/pp_phase2.py")
    require(old.p.digest_json(recipes["test_recipe"]) == identity["recipe_sha256"], "Query recipe changed")
    args.protocol = str(old.root / "evidence/protocol_7plus18_candidate.json")
    args.registration = str(old.root / "evidence/target_k5_trial1_manifest.json")
    args.snapshot_dir = str(old.root / "evidence/source_snapshot_20261106")
    args.execution_spec = str(old.root / "execution_spec_gpu.json")
    spec = old.p.read_json(args.execution_spec)
    old.p.validate_spec(spec, protocol)
    require(old.p.read_json(args.registration) == registration, "Gate registration differs")
    gate = old.p.validate_live_report(args.live_verification, args, protocol, registration, spec, recipes)
    require(gate["report_sha256"] == identity["gate"]["report_sha256"] and
        old.p.sha256_file(args.execution_spec) == identity["gate"]["gate_spec_sha256"], "Live gate differs")
    env = gate["environment"]
    require(env["torch"] == str(torch.__version__) and env["numpy"] == np.__version__ and env["python"] == sys.version
        and Path(env["executable"]).resolve() == Path(sys.executable).resolve(), "Runtime differs from verified formal run")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.35, 0)
    shared = pred.load_shared_forward(args.shared_forward_root, args.shared_forward_evidence, args.linear_code_root, old)
    require(shared.binding == identity["sharedforward"], "Shared forward source/evidence changed")
    heads, binding = pred.load_heads(identity["registry"], args.source_head, args.source_head_sha256,
                                   protocol, old, linear_code_root=args.linear_code_root)
    require(binding == identity["head_binding"], "Head binding changed")
    old.live.activate_repository(args.repository)
    source = old.live.FrozenSource(args.source_config, args.source_weight, identity["registry"]["feature_seed"], device="cuda:0")
    source.assert_frozen(check_hash=True)
    require(source.state_hash() == identity["source_state_sha256"] and source.backbone_hash() == identity["source_backbone_sha256"], "Frozen source state differs")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    heads = {mid: head.to("cuda:0").requires_grad_(False).eval() for mid, head in heads.items()}
    target = heads[MODEL_ID]
    adapter = old.adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, scenes,
        seed=identity["registry"]["feature_seed"], **recipes)
    query = adapter.prepare_query(scene, seed=identity["registry"]["feature_seed"], formal_eval=False)
    require(query["num_raw_points"] == marker["num_raw_points"] and len(query["fragment_list"]) == marker["statistics"]["backbone_forwards"], "Geometry replay shape differs")
    code = dict(pred.code_hashes(old), diagnostic=sha(__file__))
    report.update(scene=scene, scene_index=0, raw_points=query["num_raw_points"], prepared_points=query["num_points"],
        total_fragments=len(query["fragment_list"]), model_id=MODEL_ID, full_registry_order=mids,
        identity_sha256=manifest["identity_sha256"], manifest_file_sha256=sha(manifest_path),
        reference_prediction_sha256=reference_record["sha256"], source_metadata=source.metadata,
        source_state_sha256=source.state_hash(), source_backbone_sha256=source.backbone_hash(),
        code_sha256=code, live_modules_sha256=gate["bindings"].get("loaded_pointcept_modules_sha256", {}),
        live_source_sha256=gate["bindings"]["live_source_sha256"], shared_code_binding=shared.binding,
        historical_first_feature_sha256=historical["feature_sha256"],
        execution=dict(warmup=args.warmup, repeat_source=args.repeat_source, memory_fraction=args.memory_fraction,
            formal_memory_fraction=identity["resources"]["inference_memory_fraction"],
            cpu_threads=torch.get_num_threads(), torch=str(torch.__version__), cuda=torch.version.cuda,
            cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            branch_order=["shared_full68", "direct", "shared_single", "repeat_source_direct"],
            inference_mode=True, all68_heads_resident=True,
            not_latency_benchmark=True, source_rng_policy="reset and restore seed per fragment",
            diagnostic_all68_retains_only_target_logits_after_original_full68_function_returns=True),
        boundaries=["All branches use identical source features except explicitly labelled repeat-source branch.",
            "Full68 calls unchanged shared_fragment_logits_cpu with formal registry ordering/shapes, discards other logits afterwards.",
            "Diagnostic synchronization/hashing and concurrent source outputs change scheduling/memory; not an exact costprocess environment.",
            "Formal stored probabilities/features are unavailable except first4096 feature hash and final class predictions.",
            "Transition matrices compare predictions to predictions, never GT; class-ID subtraction is not a semantic distance."])
    if args.warmup == "cost":
        before = rng_hashes()
        with torch.inference_mode():
            warm = source.infer_fragment(query["fragment_list"][0]["model_input"])
            synchronize(report, "warmup_source")
            report["warmup"] = dict(first_source_feature_sha256=tensor_hash(warm["features"][:4096]),
                historical_feature_exact=tensor_hash(warm["features"][:4096]) == historical["feature_sha256"])
            warm_logits = pred.fragment_logits_cpu(target, warm["features"])
            warm_logits.softmax(-1)
            synchronize(report, "warmup_head")
        report["warmup"].update(rng_before=before, rng_after=rng_hashes(), source_rng_restored=before == rng_hashes())
        del warm, warm_logits
        gc.collect()
        torch.cuda.empty_cache()
    accumulators = {name: old.p.Float32Accumulator(query) for name in ("direct", "shared_full68", "shared_single", "repeat_source_direct")}
    input_digest = hashlib.sha256()
    report["fragments"] = []
    atomic_json(output / "diagnostic.json", report)
    for number, fragment in enumerate(query["fragment_list"], 1):
        inputs, index = fragment["model_input"], fragment["index"]
        index = old.adapter._indices(index, query["num_points"], unique=True)
        require(set(inputs) == old.adapter.MODEL_INPUT_KEYS and len(index) <= 102400
            and np.array_equal(fragment["point_id"], query["point_id"][index]), "Fragment mapping invalid")
        for key, value in [(k, inputs[k]) for k in sorted(inputs)] + [("index", index)]:
            value = np.ascontiguousarray(value)
            input_digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
            input_digest.update(memoryview(value).cast("B"))
        row = dict(fragment=number, points=len(index), comparisons={}, source_repeat=None)
        started = time.perf_counter()
        before = rng_hashes()
        with torch.inference_mode():
            first = source.infer_fragment(inputs)
            synchronize(report, "fragment_%d_source" % number)
            row["source_rng_restored"] = before == rng_hashes()
            features, source_base = first["features"], first["base_logits"]
            if number == 1:
                anchor_hash = tensor_hash(features[:4096])
                report["replay_first_feature_anchor"] = dict(sha256=anchor_hash,
                    historical_sha256=historical["feature_sha256"], exact=anchor_hash == historical["feature_sha256"],
                    points=4096, source_rng_before=before, source_rng_after=rng_hashes())
            full = shared.forward(features, heads)
            synchronize(report, "fragment_%d_shared_full68" % number)
            require(set(full) == set(heads), "Full68 forward omitted heads")
            full_target = full.pop(MODEL_ID)
            del full
            direct = pred.fragment_logits_cpu(target, features)
            synchronize(report, "fragment_%d_direct" % number)
            single = shared.forward(features, {MODEL_ID: target})[MODEL_ID]
            synchronize(report, "fragment_%d_shared_single" % number)
            row["comparisons"]["direct_vs_full68"] = compare_logits(direct, full_target)
            row["comparisons"]["direct_vs_shared_single"] = compare_logits(direct, single)
            row["comparisons"]["shared_single_vs_full68"] = compare_logits(single, full_target)
            row["source_base_vs_target_base"] = tensor_difference(source_base.cpu(), direct[:, :12])
            repeat_direct = direct
            if args.repeat_source == "all" or number == 1:
                repeat_before = rng_hashes()
                second = source.infer_fragment(inputs)
                synchronize(report, "fragment_%d_repeat_source" % number)
                row["source_repeat"] = dict(features=tensor_difference(features, second["features"]),
                    base_logits=tensor_difference(source_base, second["base_logits"]),
                    rng_restored=repeat_before == rng_hashes(), rng_before_equal_to_primary=repeat_before == before)
                if number == 1:
                    row["source_repeat"]["first4096_feature_sha256"] = tensor_hash(second["features"][:4096])
                    row["source_repeat"]["historical_feature_exact"] = tensor_hash(second["features"][:4096]) == historical["feature_sha256"]
                repeat_direct = pred.fragment_logits_cpu(target, second["features"])
                synchronize(report, "fragment_%d_repeat_direct" % number)
                row["comparisons"]["primary_vs_repeat_source_direct"] = compare_logits(direct, repeat_direct)
                del second
            branches = dict(direct=direct, shared_full68=full_target, shared_single=single, repeat_source_direct=repeat_direct)
            for name, logits in branches.items():
                require(logits.device.type == "cpu" and logits.dtype == torch.float32 and logits.shape == (len(index), 30), "Wrong diagnostic logits")
                for begin in range(0, len(index), 4096):
                    accumulators[name].add_logits(index[begin:begin + 4096], logits[begin:begin + 4096])
            del branches, repeat_direct, direct, full_target, single, first, features, source_base
        synchronize(report, "fragment_%d_complete" % number)
        row["diagnostic_elapsed_seconds_not_latency"] = time.perf_counter() - started
        report["fragments"].append(row)
        report["completed_fragments"] = number
        atomic_json(output / "diagnostic.json", report)
        print(json.dumps(dict(stage="diagnose_fragment", fragment=number, total=len(query["fragment_list"]),
            direct_full68_exact=row["comparisons"]["direct_vs_full68"]["exact"],
            repeat_source_exact=None if row["source_repeat"] is None else row["source_repeat"]["features"]["exact"])), flush=True)
    report["shared_inputs_sha256"] = input_digest.hexdigest()
    report["formal_geometry_inputs_exact"] = input_digest.hexdigest() == marker["statistics"]["shared_inputs_sha256"]
    predictions, report["prediction_comparisons"], report["saved_predictions"] = {}, {}, {}
    for name, acc in accumulators.items():
        arrays = acc.finalize()
        prediction = arrays["pred_internal"]
        predictions[name] = prediction
        comparison = prediction_difference(reference, prediction)
        comparison["margins"] = accumulator_margins(acc, prediction != reference)
        report["prediction_comparisons"][name + "_vs_formal"] = comparison
        if args.save_predictions:
            path = output / (name + ".rawint64.npz")
            report["saved_predictions"][name] = dict(file=path.name, **old.p.save_prediction(path, arrays))
    for name in ("shared_full68", "shared_single", "repeat_source_direct"):
        report["prediction_comparisons"][name + "_vs_direct"] = prediction_difference(predictions["direct"], predictions[name])
    source.assert_frozen(check_hash=True)
    for model in identity["registry"]["models"]:
        require(old.train.tensor_state_hash(heads[model["id"]]) == model["head_sha256"], "Diagnostic changed a frozen head")
    require(old.p.geometry_hashes(args.target_root, scene) == geometry and sha(manifest_path) == report["manifest_file_sha256"], "Formal input changed")
    require(code == dict(pred.code_hashes(old), diagnostic=sha(__file__)), "Prediction/diagnostic source changed")
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    require(old.p.validate_live_report(args.live_verification, args, protocol, registration, spec, recipes) == gate, "Live source changed during diagnosis")
    report["frozen_source_and_all_heads_verified_after"] = True
    same_feature = all(v["exact"] and v["softmax"]["exact"] for f in report["fragments"]
        for k, v in f["comparisons"].items() if k != "primary_vs_repeat_source_direct")
    repeat_exact = all(f["source_repeat"]["features"]["exact"] and f["source_repeat"]["base_logits"]["exact"]
                       for f in report["fragments"] if f["source_repeat"] is not None)
    raw_exact = all(v["exact"] for v in report["prediction_comparisons"].values())
    rng_exact = all(f["source_rng_restored"] and (f["source_repeat"] is None or f["source_repeat"]["rng_restored"])
                    for f in report["fragments"])
    anchor_exact = report["replay_first_feature_anchor"]["exact"]
    report["conclusions"] = dict(same_source_features_three_head_routes_exact=same_feature,
        repeated_source_forward_exact_on_checked_fragments=repeat_exact,
        historical_first4096_feature_exact=anchor_exact, all_raw_predictions_equal_formal_and_each_other=raw_exact,
        per_fragment_rng_restored=rng_exact,
        repeat_source_checked_fragments=sum(f["source_repeat"] is not None for f in report["fragments"]),
        scope="Observed diagnostics only; first-feature historical hash is not a whole-scene historical feature archive.")
    exact = same_feature and repeat_exact and raw_exact and rng_exact and anchor_exact and report["formal_geometry_inputs_exact"]
    report.update(status="diagnosed", outcome="exact_pass" if exact else "differences_found", complete=True,
                  exit_code=0 if exact else 2)
    return report["exit_code"]


def self_test():
    import numpy as np
    import torch
    a = torch.tensor([[1., 1., 0.], [3., 0., 1.]], dtype=torch.float32)
    b = a.clone()
    require(tensor_difference(a, b)["exact"], "Exact comparison failed")
    b[0, 1] = 1.00001
    comparison = compare_logits(a, b)
    require(not comparison["exact"] and comparison["argmax_mismatches"] == 1, "Numerical mismatch not retained")
    comparison = prediction_difference(np.array([1, 2, 2], dtype=np.uint8), np.array([1, 3, 2], dtype=np.uint8))
    require(comparison["mismatch_count"] == 1 and comparison["reference_to_replay_counts"][2][3] == 1
            and comparison["delta_from_reference_self_diagonal"][2][2] == -1, "Prediction transition wrong")
    require(margin_summary(np.array([]))["points"] == 0, "Empty changed margin failed")
    return dict(passed=True, exact_comparison=True, near_margin_change_detected=True,
                no_gt_prediction_transition=True, training_executed=False, cuda_called=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    required = ("code-root", "prediction-code-root", "linear-code-root", "predictions", "repository", "source-config",
        "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification",
        "shared-forward-root", "shared-forward-evidence", "score-report", "score-audit", "out")
    for flag in required:
        parser.add_argument("--" + flag)
    parser.add_argument("--model-id", choices=(MODEL_ID,), default=MODEL_ID)
    parser.add_argument("--repeat-source", choices=("first", "all"), default="first")
    parser.add_argument("--warmup", choices=("none", "cost"), default="none")
    parser.add_argument("--memory-fraction", type=float, choices=(.35, .85), default=.85)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    missing = ["--" + f for f in required if not getattr(args, f.replace("-", "_"))]
    if missing:
        parser.error("required arguments: " + ", ".join(missing))
    output = Path(args.out).resolve()
    require(not output.exists(), "Diagnostic output must be a new directory")
    for name in ("predictions", "target_root", "code_root", "prediction_code_root", "linear_code_root", "shared_forward_root"):
        source = Path(getattr(args, name)).resolve()
        require(output != source and source not in output.parents, "Output must not alter declared input directories")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema="cross_domain_single_model_replay_diagnostic_v1", status="running", complete=False,
        outcome=None, query_gt_loaded=False, formal_artifacts_modified=False, completed_fragments=0,
        diagnostic_source_sha256=sha(__file__), arguments=vars(args))
    started, code = time.perf_counter(), 1
    atomic_json(output / "diagnostic.json", report)
    try:
        code = run(args, output, report)
    except BaseException as error:
        report.update(status="failed", outcome="execution_error", complete=False, exit_code=1,
            error=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc(limit=10)))
    report["elapsed_seconds"] = time.perf_counter() - started
    atomic_json(output / "diagnostic.json", report)
    print(json.dumps(dict(status=report["status"], outcome=report["outcome"], exit_code=code,
        output=str(output), report_sha256=report["report_sha256"])), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
