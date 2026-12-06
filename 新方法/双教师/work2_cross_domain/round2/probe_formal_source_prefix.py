"""Two fresh-process startup prefixes, two source forwards of formal scene0/fragment0.

No head inference, training or GT. Run formal and diagnostic in SEPARATE new
processes/output directories. 0=historical anchor+repeat exact, 2=differences,
1=execution/binding failure. CPU --self-test/--help never initialize CUDA.
"""
from __future__ import annotations
import argparse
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


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def self_hash(value, field):
    require(value[field] == digest({k: v for k, v in value.items() if k != field}), "Hash mismatch: " + field)


def save_report(path, report):
    report.pop("report_sha256", None)
    report["report_sha256"] = digest(report)
    fd, name = tempfile.mkstemp(prefix=".prefix-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, str(path))
    finally:
        if os.path.exists(name):
            os.unlink(name)


def precision_flags(torch):
    """Only getters; do not import spconv/cumm or change any runtime flag."""
    mm, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    result = dict(matmul_allow_tf32=mm.allow_tf32, cudnn_allow_tf32=cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=cudnn.benchmark, cudnn_deterministic=cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        pythonhashseed_environment=os.environ.get("PYTHONHASHSEED"),
        python_hash_randomization=sys.flags.hash_randomization)
    for name in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
        result[name] = getattr(mm, name, None)
    return result


def rng_hashes(torch, np):
    s = np.random.get_state()
    return dict(python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        numpy=digest([s[0], s[1].tolist(), int(s[2]), int(s[3]), float(s[4])]),
        torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        cuda0=hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest())


def raw_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def compare(a, b, torch):
    require(a.shape == b.shape and a.dtype == b.dtype, "Repeat shape/dtype mismatch")
    delta = (a.double() - b.double()).abs()
    return dict(exact=bool(torch.equal(a, b)), unequal_elements=int((a != b).sum()),
                max_abs=float(delta.max()), mean_abs=float(delta.mean()))


def simple(value):
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (list, tuple)) and all(x is None or type(x) in (bool, int, float, str) for x in value):
        return list(value)
    return {"type": type(value).__module__ + "." + type(value).__name__}


def algorithm_summary(value, depth=0):
    """Bounded existing-object inspection; never invoke a tuner/cache method."""
    result = simple(value)
    if value is None or type(value) in (bool, int, float, str):
        return result
    if isinstance(value, (dict, list, tuple, set)):
        from itertools import islice
        items = list(islice(value.items(), 8)) if isinstance(value, dict) else list(islice(enumerate(value), 8))
        return dict(type=type(value).__name__, length=len(value), entries=[
            dict(key=str(k)[:160], value=algorithm_summary(v, depth + 1) if depth < 1 else simple(v)) for k, v in items])
    # Read only already-existing instance attributes with known diagnostic meanings.
    attrs = getattr(value, "__dict__", {})
    known = ("algo", "algo_desp", "algo_descriptor", "splitk", "split_k", "arch", "is_nvrtc",
             "cache", "gemm_cache", "conv_cache", "cache_forward", "cache_backward", "profile_res")
    if isinstance(attrs, dict) and depth < 2:
        result["known_attributes"] = {k: algorithm_summary(attrs[k], depth + 1) for k in known if k in attrs}
    if type(value).__module__.startswith(("spconv", "cumm")):
        result["repr"] = repr(value)[:240]
    return result


def module_observations(hash_files=True):
    """Inspect only modules already imported by live source construction/forward."""
    observations = []
    for name, module in sorted(list(sys.modules.items())):
        if module is None or not (name == "spconv" or name.startswith("spconv.") or name == "cumm" or name.startswith("cumm.")):
            continue
        values = vars(module)
        filename = values.get("__file__")
        row = dict(module=name, version=simple(values.get("__version__")), file=filename,
                   file_sha256=sha(filename) if hash_files and isinstance(filename, str) and Path(filename).is_file() else None)
        exposed = {}
        for key, value in values.items():
            if any(token in key.lower() for token in ("algo", "tuner", "cache", "tf32")) and not callable(value):
                exposed[key] = algorithm_summary(value)
        row["already_exposed_algorithm_cache_attributes"] = exposed
        observations.append(row)
    return observations


def source_attributes(source):
    keys = ("training", "patch_size", "patch_size_max", "enable_flash", "shuffle_orders", "order",
            "order_index", "enable_rpe", "upcast_attention", "upcast_softmax", "algo", "indice_key")
    return {name: {key: algorithm_summary(vars(module)[key]) for key in keys if key in vars(module)}
            for name, module in source.model.named_modules() if any(key in vars(module) for key in keys if key != "training")}


def object_description(torch, source, heads, query):
    return dict(source_parameters={"dtypes": sorted({str(p.dtype) for p in source.model.parameters()}),
        "devices": sorted({str(p.device) for p in source.model.parameters()}),
        "all_eval": all(not m.training for m in source.model.modules()),
        "trainable_parameters": [n for n, p in source.model.named_parameters() if p.requires_grad]},
        head_parameters={"dtypes": sorted({str(p.dtype) for h in heads.values() for p in h.parameters()}),
            "devices": sorted({str(p.device) for h in heads.values() for p in h.parameters()}),
            "all_eval": all(not h.training for h in heads.values())},
        fragment_input={k: dict(shape=list(v.shape), dtype=str(v.dtype), device="cpu_numpy")
                        for k, v in query["fragment_list"][0]["model_input"].items()})


def bind(args, pred, old):
    manifest_path = Path(args.predictions) / "manifest.json"
    manifest = read(manifest_path)
    self_hash(manifest, "manifest_sha256")
    identity = manifest["identity"]
    require(manifest["status"] == "complete" and manifest["frozen_verified"] is True and manifest["query_gt_loaded"] is False
        and manifest["identity_sha256"] == digest(identity), "Formal predictions not complete")
    expected = {"%s_k%d_trial%d_seed%d" % (c, k, t, s) for c in ("B2_ORTH", "LF0", "LF01")
                for k in (1, 5) for t in range(1, 6) for s in (20261106, 20261107)}
    expected |= {"%s_k5_trial1_seed%d" % (c, s) for c in ("B1", "A1", "LR0", "LF1") for s in (20261106, 20261107)}
    mids = [r["id"] for r in identity["registry"]["models"]]
    require(len(mids) == 68 and set(mids) == expected, "Require fixed formal68")
    require(read(args.registry) == identity["registry"] and sha(args.registry) == identity["registry_file_sha256"], "Registry changed")
    score, audit = read(args.score_report), read(args.score_audit)
    self_hash(score, "report_sha256")
    self_hash(audit, "audit_sha256")
    require(score["status"] == "complete" and score["prediction_manifest_sha256"] == sha(manifest_path)
        and score["identity_sha256"] == manifest["identity_sha256"] and score["predictions_prevalidated"] == 3400
        and score["completed_original_scenes"] == 50 and audit["passed"] is True
        and audit["inputs"]["score"]["file_sha256"] == sha(args.score_report), "Completed scoring/audit binding differs")
    require(identity["code_sha256"] == pred.code_hashes(old) and identity["numerics"] == pred.NUMERICS, "Frozen code/numerics changed")
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    require(identity["execution_variant"] == "shared_source_v1", "Require formal shared execution")
    marker = None
    # Diagnostic originally scans all marker metadata; formal reads just metadata needed for this probe.
    wanted = manifest["scenes"] if args.prefix == "diagnostic" else manifest["scenes"][:1]
    for i, record in enumerate(wanted):
        require(record["file"] == "scenes/" + identity["scenes"][i] + ".complete.json", "Invalid marker path")
        path = old.p.safe_child(args.predictions, record["file"])
        require(sha(path) == record["sha256"], "Marker changed")
        item = read(path)
        self_hash(item, "marker_sha256")
        require(item["identity_sha256"] == manifest["identity_sha256"] and item["model_ids"] == mids
            and item["scene_index"] == i and item["complete"] is True and item["query_gt_loaded"] is False, "Marker identity changed")
        if i == 0:
            marker = item
    reference = None
    if args.prefix == "diagnostic":
        entry = marker["predictions"][MODEL_ID]
        reference = old.p.read_prediction(old.p.safe_child(args.predictions, entry["file"]), entry, marker["num_raw_points"])
    return manifest, marker, reference


def run(args, output, report):
    import numpy as np
    import torch
    spec = importlib.util.spec_from_file_location("_prefix_prediction", Path(args.prediction_code_root) / "run_frozen_head_predictions.py")
    pred = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pred)
    old = pred.old_code(args.code_root)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "Only GPU7 is allowed")
    manifest, marker, retained_reference = bind(args, pred, old)
    identity, scene = manifest["identity"], manifest["identity"]["scenes"][0]
    args.protocol = str(old.root / "evidence/protocol_7plus18_candidate.json")
    args.registration = str(old.root / "evidence/target_k5_trial1_manifest.json")
    args.snapshot_dir = str(old.root / "evidence/source_snapshot_20261106")
    args.execution_spec = str(old.root / "execution_spec_gpu.json")
    protocol, registration, execution_spec = map(read, (args.protocol, args.registration, args.execution_spec))
    old.p.validate_protocol(protocol)
    old.p.validate_spec(execution_spec, protocol)
    old.p.self_digest(registration, "manifest_sha256")
    require(registration == identity["registration"], "Registration changed")
    train, scenes = old.p.read_splits(args.target_root, registration)
    require(scenes == identity["scenes"] and str(Path(args.target_root).resolve()) == identity["target_root"], "Scene/root changed")
    recipes = old.adapter.recipes_from_snapshots(Path(args.snapshot_dir) / "source_phase1.py", Path(args.snapshot_dir) / "pp_phase2.py")
    require(old.p.digest_json(recipes["test_recipe"]) == identity["recipe_sha256"], "Recipe changed")
    geometry = old.p.geometry_hashes(args.target_root, scene) if args.prefix == "diagnostic" else None
    report["events"] = []
    def observe(name):
        report["events"].append(dict(stage=name, precision=precision_flags(torch)))
    observe("before_live_gate")
    gate = old.p.validate_live_report(args.live_verification, args, protocol, registration, execution_spec, recipes)
    require(gate["report_sha256"] == identity["gate"]["report_sha256"] and
            sha(args.execution_spec) == identity["gate"]["gate_spec_sha256"], "Live gate changed")
    env = gate["environment"]
    require(env["torch"] == str(torch.__version__) and env["numpy"] == np.__version__ and env["python"] == sys.version
            and Path(env["executable"]).resolve() == Path(sys.executable).resolve(), "Runtime differs from formal")
    observe("after_live_gate")
    fraction = identity["resources"]["inference_memory_fraction"]
    require(fraction == .85, "Formal resource fraction changed")
    if args.prefix == "formal":
        # predcode03 loads all CPU heads BEFORE setting torch threads/TF32 and before loading shared implementation.
        heads, binding = pred.load_heads(identity["registry"], args.source_head, args.source_head_sha256,
                                         protocol, old, linear_code_root=args.linear_code_root)
        report["events"].append(dict(stage="load_heads_cpu_then_shared"))
        shared = pred.load_shared_forward(args.shared_forward_root, args.shared_forward_evidence, args.linear_code_root, old)
        adapter = old.adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, scenes,
            seed=identity["registry"]["feature_seed"], **recipes)
        geometry = old.p.geometry_hashes(args.target_root, scene)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        observe("formal_after_precision_set")
        old.live.activate_repository(args.repository)
        source = old.live.FrozenSource(args.source_config, args.source_weight, identity["registry"]["feature_seed"], device="cuda:0")
        source.assert_frozen(check_hash=True)
        require(source.state_hash() == identity["source_state_sha256"] and source.backbone_hash() == identity["source_backbone_sha256"], "Source mismatch")
        reference = source.make_head(identity["registry"]["feature_seed"])
        require(old.train.tensor_state_hash(reference, ("base_proto", "classifier")) == binding["frozen_base_sha256"], "Source four tensors differ")
        del reference
        report["events"].append(dict(stage="formal_source_make_head_hash_delete", gc_collect=False, empty_cache=False))
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        heads = {mid: head.to("cuda:0").eval() for mid, head in heads.items()}
        torch.cuda.reset_peak_memory_stats(0)
        query = adapter.prepare_query(scene, seed=identity["registry"]["feature_seed"], formal_eval=False)
        accumulator_names = list(heads)
    else:
        # replaycode01 sets precision first, then shared implementation, then CPU heads; no source.make_head.
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.35, 0)
        observe("diagnostic_after_precision_set")
        shared = pred.load_shared_forward(args.shared_forward_root, args.shared_forward_evidence, args.linear_code_root, old)
        heads, binding = pred.load_heads(identity["registry"], args.source_head, args.source_head_sha256,
                                         protocol, old, linear_code_root=args.linear_code_root)
        report["events"].append(dict(stage="load_shared_then_heads_cpu"))
        old.live.activate_repository(args.repository)
        source = old.live.FrozenSource(args.source_config, args.source_weight, identity["registry"]["feature_seed"], device="cuda:0")
        source.assert_frozen(check_hash=True)
        require(source.state_hash() == identity["source_state_sha256"] and source.backbone_hash() == identity["source_backbone_sha256"], "Source mismatch")
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        heads = {mid: head.to("cuda:0").requires_grad_(False).eval() for mid, head in heads.items()}
        adapter = old.adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, scenes,
            seed=identity["registry"]["feature_seed"], **recipes)
        query = adapter.prepare_query(scene, seed=identity["registry"]["feature_seed"], formal_eval=False)
        # replaycode01 report construction computes these again before its four accumulators.
        source.state_hash()
        source.backbone_hash()
        accumulator_names = ["direct", "shared_full68", "shared_single", "repeat_source_direct"]
    require(binding == identity["head_binding"] and shared.binding == identity["sharedforward"], "Head/shared binding changed")
    require(geometry == marker["geometry_sha256"] and query["num_raw_points"] == marker["num_raw_points"]
        and len(query["fragment_list"]) == marker["statistics"]["backbone_forwards"], "Prepared geometry differs")
    require(all(not h.training and all(not p.requires_grad and p.grad is None for p in h.parameters()) for h in heads.values()), "Heads not frozen")
    accumulators = {mid: old.p.Float32Accumulator(query) for mid in accumulator_names}
    fragment = query["fragment_list"][0]
    index = old.adapter._indices(fragment["index"], query["num_points"], unique=True)
    model_input = fragment["model_input"]
    require(set(model_input) == old.adapter.MODEL_INPUT_KEYS and len(index) <= 102400
        and np.array_equal(fragment["point_id"], query["point_id"][index]), "Invalid first fragment")
    fragment_digest = hashlib.sha256()
    for name, value in [(k, model_input[k]) for k in sorted(model_input)] + [("index", index)]:
        value = np.ascontiguousarray(value)
        fragment_digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        fragment_digest.update(memoryview(value).cast("B"))
    if args.prefix == "formal":
        source.assert_frozen(check_hash=False)
    observe("immediately_before_first_source_forward")
    report["already_imported_algorithm_state_before"] = module_observations(hash_files=False)
    before_rng = rng_hashes(torch, np)
    report.update(scene=scene, scene_index=0, fragment=1, fragment_points=len(index), raw_points=query["num_raw_points"],
        prepared_points=query["num_points"], fragment_input_sha256=fragment_digest.hexdigest(), geometry_sha256=geometry,
        historical_first4096_feature_sha256=marker["statistics"]["shared_first_query_check"]["feature_sha256"],
        accumulator_count=len(accumulators), warmup=False, empty_cache_called=False,
        source_state_sha256=identity["source_state_sha256"], source_backbone_sha256=identity["source_backbone_sha256"],
        source_metadata=source.metadata, input_arrays=object_description(torch, source, heads, query),
        code_sha256=dict(pred.code_hashes(old), probe=sha(__file__)), shared_code_binding=shared.binding,
        formal_manifest_sha256=sha(Path(args.predictions) / "manifest.json"),
        limitations=["Startup compute order matches the selected prefix; metadata binding/getters/reporting add read-only instrumentation.",
            "Only two identical source fragment forwards; no 68-head inference, prediction accumulation, final scoring or GT.",
            "Formal historical feature hash was recorded after first shared-head check; this probe hashes source output directly.",
            "The second forward retains the first output; it tests within-process stability, not an independent fresh process.",
            "Run formal and diagnostic in separate fresh processes; matching history supports prefix association, not one-operation causality.",
            "Identical replaycode01 already differed in one fresh process and matched in another; a matching prefix probe does not close cross-process stability."])
    save_report(output / "prefix_probe.json", report)
    with torch.inference_mode():
        report["active_stage"] = "first_source_forward"
        first = source.infer_fragment(model_input)
        torch.cuda.synchronize(0)
        # Match formal base D2H before observing source output; diagnostic originally retained base on GPU.
        formal_base_cpu = first["base_logits"].cpu() if args.prefix == "formal" else None
        first_rng = rng_hashes(torch, np)
        first_small = first["features"][:4096].detach().cpu().contiguous()
        np.save(output / "first_features4096.npy", first_small.numpy(), allow_pickle=False)
        first_info = dict(features_sha256=raw_hash(first["features"]), base_logits_sha256=raw_hash(first["base_logits"]),
            first4096_sha256=raw_hash(first_small), features_dtype=str(first["features"].dtype),
            features_device=str(first["features"].device), base_dtype=str(first["base_logits"].dtype),
            base_device=str(first["base_logits"].device), rng_before=before_rng, rng_after=first_rng,
            rng_restored=before_rng == first_rng,
            features_file="first_features4096.npy", features_file_sha256=sha(output / "first_features4096.npy"))
        report["first"] = first_info
        observe("after_first_source_forward")
        save_report(output / "prefix_probe.json", report)
        report["active_stage"] = "second_source_forward"
        second_before = rng_hashes(torch, np)
        second = source.infer_fragment(model_input)
        torch.cuda.synchronize(0)
        second_after = rng_hashes(torch, np)
        second_small = second["features"][:4096].detach().cpu().contiguous()
        np.save(output / "second_features4096.npy", second_small.numpy(), allow_pickle=False)
        report["second"] = dict(features_sha256=raw_hash(second["features"]), base_logits_sha256=raw_hash(second["base_logits"]),
            first4096_sha256=raw_hash(second_small), rng_before=second_before, rng_after=second_after,
            rng_restored=second_before == second_after, features_file="second_features4096.npy",
            features_file_sha256=sha(output / "second_features4096.npy"))
        report["repeat"] = dict(features=compare(first["features"], second["features"], torch),
                                base_logits=compare(first["base_logits"], second["base_logits"], torch))
    observe("after_second_source_forward")
    source.assert_frozen(check_hash=True)
    require(source.state_hash() == identity["source_state_sha256"] and source.backbone_hash() == identity["source_backbone_sha256"], "Source changed")
    require(old.p.geometry_hashes(args.target_root, scene) == geometry, "Geometry changed")
    require(sha(Path(args.predictions) / "manifest.json") == report["formal_manifest_sha256"], "Formal manifest changed")
    report["source_model_config"] = json.loads(json.dumps(dict(source.cfg.model), default=lambda x: simple(x)))
    report["source_non_tensor_attributes"] = source_attributes(source)
    report["already_imported_spconv_cumm"] = module_observations()
    report["source_verified_after"] = True
    report["historical_feature_exact"] = report["first"]["first4096_sha256"] == report["historical_first4096_feature_sha256"]
    exact = report["historical_feature_exact"] and report["repeat"]["features"]["exact"] and report["repeat"]["base_logits"]["exact"]
    report.update(status="diagnosed", outcome="exact_pass" if exact else "differences_found", complete=True)
    return 0 if exact else 2


def self_test():
    import torch
    first = torch.tensor([[1., 2.], [3., 4.]])
    second = first.clone()
    require(compare(first, second, torch)["exact"], "Exact comparison failed")
    second[0, 0] += .01
    require(not compare(first, second, torch)["exact"], "Mismatch not detected")
    flags = precision_flags(torch)
    require("matmul_allow_tf32" in flags and "allow_bf16_reduced_precision_reduction" in flags, "Missing actual precision flags")
    return dict(passed=True, comparison=True, actual_precision_getters=True, cuda_initialized=torch.cuda.is_initialized())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("code-root", "prediction-code-root", "linear-code-root", "registry", "predictions", "repository",
        "source-config", "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification",
        "shared-forward-root", "shared-forward-evidence", "score-report", "score-audit", "out")
    for name in names:
        parser.add_argument("--" + name)
    parser.add_argument("--prefix", choices=("formal", "diagnostic"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    missing = ["--" + n for n in names if not getattr(args, n.replace("-", "_"))]
    if args.prefix is None:
        missing.append("--prefix")
    if missing:
        parser.error("required: " + ", ".join(missing))
    output = Path(args.out).resolve()
    require(not output.exists(), "Use a new output directory for every fresh process")
    for name in ("code_root", "prediction_code_root", "linear_code_root", "predictions", "target_root", "shared_forward_root"):
        root = Path(getattr(args, name)).resolve()
        require(output != root and root not in output.parents, "Output must be outside declared input directories")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema="cross_domain_source_prefix_probe_v1", prefix=args.prefix, status="running", complete=False,
                  query_gt_loaded=False, arguments=vars(args), probe_source_sha256=sha(__file__))
    started, code = time.perf_counter(), 1
    save_report(output / "prefix_probe.json", report)
    try:
        code = run(args, output, report)
    except BaseException as exc:
        report.update(status="failed", outcome="execution_error", complete=False,
            error=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=10)))
    report.update(exit_code=code, elapsed_seconds=time.perf_counter() - started)
    save_report(output / "prefix_probe.json", report)
    print(json.dumps(dict(status=report["status"], outcome=report.get("outcome"), exit_code=code,
                         out=str(output), report_sha256=report["report_sha256"])), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
