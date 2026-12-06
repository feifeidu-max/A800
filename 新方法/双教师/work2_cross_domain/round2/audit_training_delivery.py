"""只读审计正式主表60模型+消融14模型；唯一写入为显式 --out JSON。

仅导入四个显式作者代码目录，不从缓存/结果/下载目录导入代码；CPU、无训练、
无模型推理、无原始数据/GT。--self-test 为本文件的内存边界测试，不写文件。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
SPECS = {"main": "main_ten_trials.json", "ablation": "ablation_k5_trial1.json"}
BASE_SHAPES = {"base_proto": (12, 256), "classifier.0.weight": (256, 256),
               "classifier.2.weight": (256, 256), "classifier.4.weight": (1, 256)}
PROTOTYPE_SHAPES = {"novel_proto": (18, 256), "classifier_n.0.weight": (256, 256),
                    "classifier_n.2.weight": (256, 256), "classifier_n.4.weight": (1, 256)}
LINEAR_SHAPES = {"novel_classifier.weight": (18, 256), "novel_classifier.bias": (18,)}
TRAIN_CHECKS = ("frozen_base_unchanged", "source_gradients_absent", "source_logits_unchanged",
    "cache_unchanged", "exact_complete_registration", "exact_exposure", "finite",
    "no_query_evaluation", "no_support_evaluation")
SUMMARY_CHECKS = ("all_models_complete", "all_sources_identical", "all_pairs_verified",
                  "all_training_checks_pass", "no_evaluation")


class AuditError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise AuditError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def omit(value, key):
    return {k: v for k, v in value.items() if k != key}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def self_hash(value, field, context):
    require(value.get(field) == digest(omit(value, field)), context + ": canonical hash mismatch")


def hash_string(value, context):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, context + ": invalid SHA256")


def all_checks(value, expected, context):
    require(set(value) == set(expected) and all(value[k] is True for k in expected), context + ": missing/failed check")


def exact_index(rows, key, expected, context):
    require(isinstance(rows, list), context + ": not a list")
    identifiers = [r[key] for r in rows]
    require(len(identifiers) == len(set(identifiers)), context + ": duplicate IDs")
    require(set(identifiers) == set(expected), context + ": missing=%s extra=%s" %
            (sorted(set(expected) - set(identifiers)), sorted(set(identifiers) - set(expected))))
    return {r[key]: r for r in rows}


def expected_models(spec):
    expected = {}
    for experiment in spec["experiments"]:
        for seed in spec["seeds"]:
            for candidate in spec["candidates"]:
                mid = "%s_k%d_trial%d_seed%d" % (candidate["id"], experiment["shot"], experiment["trial"], seed)
                require(mid not in expected, "Spec repeats model " + mid)
                expected[mid] = dict(candidate=candidate, shot=experiment["shot"], trial=experiment["trial"], seed=seed)
    return expected


def source_shapes(kind):
    require(kind in ("prototype", "linear"), "Unknown head_type")
    return dict(BASE_SHAPES, **(LINEAR_SHAPES if kind == "linear" else PROTOTYPE_SHAPES))


def tensor_state_hash(state, names=None):
    """Byte-for-byte equivalent to authored head_train.tensor_state_hash, no head construction."""
    h = hashlib.sha256()
    for name in sorted(state if names is None else names):
        value = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.reshape(-1).view(__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()


def validate_state(state, source, kind, expected_base):
    import torch
    shapes = source_shapes(kind)
    require(set(state) == set(shapes), "Checkpoint contains missing/extra head state")
    require(set(source) == set(BASE_SHAPES), "Source must have exactly four tensors")
    for name, shape in shapes.items():
        value = state[name]
        require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                and value.dtype == torch.float32 and value.layout == torch.strided
                and tuple(value.shape) == shape and bool(torch.isfinite(value).all()), "Invalid tensor " + name)
    for name in BASE_SHAPES:
        require(torch.equal(state[name], source[name]), "Frozen source tensor changed: " + name)
    base_hash = tensor_state_hash(state, BASE_SHAPES)
    require(base_hash == tensor_state_hash(source) == expected_base, "Frozen source tensor hash mismatch")
    return dict(head_sha256=tensor_state_hash(state), frozen_base_sha256=base_hash,
                tensors={name: tensor_state_hash({name: state[name]}) for name in sorted(state)})


def replay_sampling(entries, seed, hp, sample, fingerprint):
    import torch
    generator = torch.Generator(device="cpu").manual_seed(seed)
    exposure, chain, step, positive, unlabelled, records = {e["entry_id"]: 0 for e in entries}, "0" * 64, 0, 0, 0, {}
    pools = [(torch.nonzero(e["support_target"] >= 0).flatten(),
              torch.nonzero(e["support_target"] == -1).flatten()) for e in entries]
    for _ in range(hp["passes"]):
        for index in torch.randperm(len(entries), generator=generator).tolist():
            e = entries[index]
            pos = sample(pools[index][0], hp["positive_points"], generator)
            unlab = sample(pools[index][1], hp["unlabelled_points"], generator)
            ids = torch.cat((pos, unlab))
            chain = fingerprint(chain, e["entry_id"], e["point_id"][ids])
            exposure[e["entry_id"]] += 1
            positive += len(pos)
            unlabelled += len(unlab)
            step += 1
            if step % 90 == 0 or step == len(entries) * hp["passes"]:
                records[step] = dict(sampling_fingerprint=chain, positive_points=len(pos), unlabelled_points=len(unlab))
    return dict(steps=step, exposure=exposure, sampling_fingerprint=chain,
                positive_points=positive, unlabelled_points=unlabelled, records=records)


def validate_training(training, replay, cache_hash, tensor_proof, expected_entries, hp, kind):
    all_checks(training["checks"], TRAIN_CHECKS, "training")
    for field in ("steps", "exposure", "sampling_fingerprint"):
        require(training[field] == replay[field], "Replayed training differs: " + field)
    require(training["entry_count"] == expected_entries and training["cache_sha256"] == cache_hash,
            "Training data/count differs")
    require(training["final_head_sha256"] == tensor_proof["head_sha256"]
            and training["frozen_base_sha256"] == tensor_proof["frozen_base_sha256"], "Training tensor hash differs")
    totals, means = training["totals"], training["means"]
    require(set(totals) == set(means) == {"ce", "anchor", "orth", "loss", "positive_points", "unlabelled_points", "protected_points"},
            "Incomplete training totals")
    for k in totals:
        require(math.isfinite(totals[k]) and math.isfinite(means[k])
                and math.isclose(totals[k] / replay["steps"], means[k], rel_tol=1e-9, abs_tol=1e-9), "Invalid training totals: " + k)
    for k in ("positive_points", "unlabelled_points"):
        require(totals[k] == replay[k], "Replayed point budget differs: " + k)
    require(0 <= totals["protected_points"] <= totals["unlabelled_points"], "Protected point budget invalid")
    if kind == "linear":
        require(totals["orth"] == 0, "Linear head must not use prototype orthogonality")
    records = exact_index(training["records"], "step", replay["records"], "training records")
    for step, expected in replay["records"].items():
        row = records[step]
        require(row["total_steps"] == replay["steps"] and all(row[k] == v for k, v in expected.items()),
                "Intermediate sampler record differs")
        require(all(math.isfinite(row[k]) for k in ("ce", "anchor", "orth", "loss", "gradient_norm")), "Nonfinite record")
    shapes = source_shapes(kind)
    trainable = LINEAR_SHAPES if kind == "linear" else PROTOTYPE_SHAPES
    counts = training["parameter_counts"]
    by = {n: dict(numel=math.prod(shape), requires_grad=n in trainable) for n, shape in shapes.items()}
    require(counts == dict(total=sum(x["numel"] for x in by.values()),
        trainable=sum(by[n]["numel"] for n in trainable),
        frozen_source_head=sum(by[n]["numel"] for n in BASE_SHAPES), backbone_loaded=False, by_parameter=by),
        "Parameter count/frozen declaration differs")
    require(training["elapsed_seconds"] >= 0 and math.isfinite(training["elapsed_seconds"]), "Invalid elapsed time")


def compare_runs(current, baseline):
    for k in ("shot", "trial", "seed", "steps", "cache_sha256", "cache_identity_sha256",
              "registration_sha256", "source_head_file_sha256", "frozen_base_sha256",
              "sampling_fingerprint", "exposure"):
        require(current[k] == baseline[k], "Paired artifact differs: " + k)
    same_family = current["head_type"] == baseline["head_type"]
    if same_family:
        require(current["random_initial_head_sha256"] == baseline["random_initial_head_sha256"],
                "Same-family random initialization differs")
    return dict(same_support_sampling_budget=True, same_frozen_source=True, same_head_family=same_family,
                initialization_hash_comparison="checked" if same_family else "not_applicable_across_head_families")


def duplicates_and_union(main, ablation):
    common = sorted(set(main) & set(ablation))
    require((len(main), len(ablation), len(common), len(set(main) | set(ablation))) == (60, 14, 6, 68),
            "Expected 60 main + 14 ablation, six repeated models, 68 unique")
    repeated = []
    for mid in common:
        a, b = main[mid], ablation[mid]
        compare_runs(a, b)
        for k in ("head_sha256", "tensor_sha256", "initial_head_sha256", "candidate_config", "head_type"):
            require(a[k] == b[k], "Repeated model differs: %s / %s" % (mid, k))
        repeated.append(dict(id=mid, head_sha256=a["head_sha256"], frozen_base_sha256=a["frozen_base_sha256"],
                             tensor_hashes_identical=True, checkpoint_bytes_required_identical=False))
    return dict(main=60, ablation=14, repeated=6, unique=68, repeated_models=repeated)


def guarded_child(directory, name):
    directory = Path(directory).resolve()
    path = directory / name
    require(path.is_file() and path.resolve().parent == directory, "Missing or external artifact: " + str(path))
    return path


def load_author_code(args, report):
    path = Path(args.training_code_root).resolve() / "train_registered_trials.py"
    require(path.is_file(), "Missing explicit authored training module")
    report["code_hashes"] = dict(audit_training_delivery_py=file_hash(__file__), train_registered_trials_py=file_hash(path))
    loader = importlib.util.spec_from_file_location("authored_delivery_training", path)
    trainer = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(trainer)
    dev, old = trainer.load_modules(args.code_root, args.development_code_root)
    linear = trainer.load_linear_module(args.linear_code_root)
    report["code_hashes"].update(run_development_py=file_hash(dev.__file__), linear_head_py=file_hash(linear.__file__),
                                  old_code=dict(old.source_hashes))
    require(Path(trainer.__file__).resolve() == path, "Training module origin differs")
    import torch
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    report["runtime"] = dict(python=sys.version.split()[0], torch=torch.__version__, device="cpu", training_executed=False,
        inference_executed=False, query_gt_read=False, raw_dataset_read=False)
    return trainer, dev, old, linear


def audit_bundle_metadata(args, label, trainer, old, dev, linear, protocol, splits, registrations):
    root = Path(getattr(args, label)).resolve()
    spec_path = guarded_child(args.spec_dir, SPECS[label])
    spec = json_read(spec_path)
    baseline = trainer.validate_spec(spec, old.cache.SOURCE_SHA256)
    require(baseline == "B2_ORTH", "Fixed confirmation baseline must be B2_ORTH")
    required_ids = {"B2_ORTH", "LF0", "LF01"} | ({"B1", "A1", "LR0", "LF1"} if label == "ablation" else set())
    require({c["id"] for c in spec["candidates"]} == required_ids, "Unexpected frozen candidate scope")
    experiments = {(e["shot"], e["trial"]) for e in spec["experiments"]}
    require(experiments == ({(5, 1)} if label == "ablation" else {(k, t) for k in (1, 5) for t in range(1, 6)}),
            "Unexpected frozen shot/trial scope")
    for experiment in spec["experiments"]:
        key = "k%d_trial%d" % (experiment["shot"], experiment["trial"])
        if key not in registrations:
            path = guarded_child(args.registrations_dir, key + ".json")
            reg = json_read(path)
            trainer.validate_registration(old, reg, protocol, splits, experiment)
            registrations[key] = dict(value=reg, path=str(path), file_sha256=file_hash(path))
    expected = expected_models(spec)
    paths = {n: guarded_child(root, n) for n in ("training_summary.json", "models.json", "progress.json")}
    summary, registry, progress = (json_read(paths[n]) for n in ("training_summary.json", "models.json", "progress.json"))
    require(summary["schema"] == "cross_domain_confirmation_summary_v1" and summary["status"] == "complete", "Training summary not complete")
    require(registry["schema"] == "cross_domain_frozen_heads_v1" and registry["status"] == "complete", "Models registry not complete")
    self_hash(summary, "summary_sha256", label + " summary")
    self_hash(registry, "manifest_sha256", label + " models")
    all_checks(summary["checks"], SUMMARY_CHECKS, label + " summary")
    require(summary["query_gt_used"] is False and summary["support_scoring_used"] is False, "Unexpected evaluation declaration")
    binding = dict(spec_sha256=digest(spec), protocol_sha256=spec["protocol_sha256"],
        source_checkpoint_sha256=spec["source_checkpoint_sha256"], selected_from_development=spec["selected_from_development"],
        feature_seed=trainer.FEATURE_SEED, old_code_sha256=old.source_hashes, development_code_sha256=file_hash(dev.__file__),
        linear_code_sha256=file_hash(linear.__file__), runner_sha256=file_hash(trainer.__file__),
        registrations_sha256={"k%d_trial%d" % (e["shot"], e["trial"]): digest(registrations["k%d_trial%d" % (e["shot"], e["trial"])]["value"])
                               for e in spec["experiments"]})
    require(summary["binding"] == binding, "Frozen code/spec/registration binding differs")
    for key in ("protocol_sha256", "source_checkpoint_sha256", "selected_from_development", "spec_sha256", "feature_seed"):
        require(registry[key] == binding[key], "Registry binding differs: " + key)
    require(summary["models_manifest_sha256"] == registry["manifest_sha256"]
            and summary["models_file_sha256"] == file_hash(paths["models.json"]), "Summary/registry bytes differ")
    require(summary["completed"] == summary["total"] == len(expected), "Summary model count differs")
    runs = exact_index(summary["runs"], "id", expected, label + " summary runs")
    models = exact_index(registry["models"], "id", expected, label + " registry models")
    pairs = exact_index(summary["paired_checks"], "model_id", expected, label + " pairing records")
    total_steps = sum(18 * e["shot"] * 10 for e in expected.values())
    require(progress["status"] == "complete" and progress["completed"] == progress["total"] == len(expected)
            and progress["completed_steps"] == progress["total_steps"] == total_steps
            and progress["binding_sha256"] == digest(binding) and progress["active"] is None
            and progress["active_step"] == 0 and progress["eta_seconds"] == 0, "Progress not completely finalized")
    for pattern, wanted in (("head_*.pth", {"head_" + mid + ".pth" for mid in expected}),
                            ("result_*.json", {"result_" + mid + ".json" for mid in expected})):
        require({p.name for p in root.glob(pattern)} == wanted, "Extra/missing run files in " + label)
    return dict(root=root, spec=spec, baseline=baseline, expected=expected, binding=binding, summary=summary,
        registry=registry, models=models, runs=runs, pairs=pairs, audited={}, results={},
        evidence=dict(spec=str(spec_path), spec_canonical_sha256=digest(spec), spec_file_sha256=file_hash(spec_path),
            directory=str(root), expected_models=len(expected), expected_optimizer_steps=total_steps,
            summary_sha256=summary["summary_sha256"], models_manifest_sha256=registry["manifest_sha256"],
            artifact_file_sha256={n: file_hash(p) for n, p in paths.items()}))


def audit_one(bundle, mid, cache, replay, trainer, old):
    import torch
    root, requested = bundle["root"], bundle["expected"][mid]
    candidate, shot, trial, seed = requested["candidate"], requested["shot"], requested["trial"], requested["seed"]
    kind = trainer.head_kind(candidate)
    result_path = guarded_child(root, "result_" + mid + ".json")
    checkpoint = guarded_child(root, "head_" + mid + ".pth")
    result = json_read(result_path)
    self_hash(result, "result_sha256", mid)
    require(result.get("schema") == "cross_domain_confirmation_run_v1" and result.get("status") == "complete", "Incomplete result " + mid)
    for k, v in dict(model_id=mid, candidate=candidate["id"], role=candidate["role"], head_type=kind,
                     shot=shot, trial=trial, seed=seed, checkpoint=checkpoint.name).items():
        require(result[k] == v, "Result identity differs: " + k)
    identity = dict(binding=bundle["binding"], candidate=candidate, shot=shot, trial=trial, seed=seed, head_type=kind,
        device=bundle["spec"]["resources"]["device"], training=bundle["spec"]["training"], expected_steps=18 * shot * 10,
        registration_sha256=cache["registration_sha256"], cache_identity_sha256=cache["manifest"]["cache_identity_sha256"],
        cache_manifest_sha256=digest(cache["manifest"]), cache_sha256=cache["data_sha256"],
        source_head_file_sha256=cache["manifest"]["source_head"]["file_sha256"],
        source_tensor_sha256=cache["manifest"]["source_head"]["tensor_sha256"])
    require(result["run_identity"] == identity and result["run_identity_sha256"] == digest(identity), "Result run identity differs")
    require(file_hash(checkpoint) == result["checkpoint_sha256"], "Checkpoint bytes changed")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict), "Invalid checkpoint container")
    schema = "cross_domain_linear_head_v1" if kind == "linear" else "cross_domain_head_v1"
    expected_payload = dict(schema=schema, status="complete", arm=candidate["id"], candidate=candidate["id"],
        candidate_config=candidate, head_type=kind, shot=shot, trial=trial, seed=seed, step=identity["expected_steps"],
        config=identity["training"], spec_sha256=bundle["binding"]["spec_sha256"], cache_sha256=identity["cache_sha256"],
        data_sha256=identity["cache_sha256"], registration_sha256=identity["registration_sha256"],
        cache_identity_sha256=identity["cache_identity_sha256"], protocol_sha256=bundle["spec"]["protocol_sha256"],
        source_checkpoint_sha256=bundle["spec"]["source_checkpoint_sha256"], source_head_file_sha256=identity["source_head_file_sha256"],
        selected_from_development=bundle["spec"]["selected_from_development"], run_identity_sha256=digest(identity),
        source_base_names=list(old.head.SOURCE_BASE_NAMES), num_internal_classes=30)
    if kind == "linear":
        expected_payload["feature_space"] = trainer.feature_space(candidate)
    require(all(payload.get(k) == v for k, v in expected_payload.items()), "Checkpoint metadata differs")
    require("optimizer_state_dict" not in payload, "Unexpected resumable optimizer checkpoint")
    tensor_proof = validate_state(payload["state_dict"], cache["source"], kind, identity["source_tensor_sha256"])
    for field in ("head_sha256", "frozen_base_sha256"):
        require(payload[field] == result[field] == tensor_proof[field], "Checkpoint actual tensor hash differs: " + field)
    init = result["initialization"]
    require(init["init"] == candidate["init"] and init["frozen_base_sha256"] == tensor_proof["frozen_base_sha256"], "Initialization source differs")
    require(payload["initial_head_sha256"] == result["initial_head_sha256"] == init["initial_head_sha256"], "Initial hash chain differs")
    hash_string(init["initial_head_sha256"], "initial head")
    hash_string(init["random_initial_head_sha256"], "random initial head")
    if kind == "linear":
        require(init["feature_space"] == trainer.feature_space(candidate) and init["seed"] == seed,
                "Linear initialization metadata differs")
    validate_training(result["training"], replay, cache["data_sha256"], tensor_proof, shot * 18, bundle["spec"]["training"], kind)
    require(result["elapsed_seconds"] >= result["training"]["elapsed_seconds"] >= 0
            and math.isfinite(result["elapsed_seconds"]), "Run timings inconsistent")
    require(set(result["peak_memory"]) == {"cuda_allocated_bytes", "cuda_reserved_bytes"}
            and all(type(v) is int and v >= 0 for v in result["peak_memory"].values()), "Invalid peak memory record")
    expected_summary_row = dict(id=mid, result=result_path.name, result_sha256=result["result_sha256"],
        checkpoint_sha256=result["checkpoint_sha256"], steps=result["training"]["steps"], checks=result["training"]["checks"])
    require(bundle["runs"][mid] == expected_summary_row, "Summary/result row mismatch")
    require(bundle["models"][mid] == trainer.model_row(result, root, bundle["baseline"]), "Prediction registry row mismatch")
    row = bundle["models"][mid]
    require(Path(row["checkpoint"]).is_absolute() and Path(row["checkpoint"]).resolve() == checkpoint.resolve(), "Checkpoint path is not the actual absolute file")
    if candidate["role"] != "baseline":
        base_id = "B2_ORTH_k%d_trial%d_seed%d" % (shot, trial, seed)
        require(row["baseline_id"] == base_id and bundle["models"][base_id]["role"] == "baseline", "baseline_id wrong/missing")
    proof = dict(id=mid, candidate_config=candidate, head_type=kind, shot=shot, trial=trial, seed=seed,
        steps=result["training"]["steps"], head_sha256=tensor_proof["head_sha256"], frozen_base_sha256=tensor_proof["frozen_base_sha256"],
        tensor_sha256=tensor_proof["tensors"], initial_head_sha256=init["initial_head_sha256"],
        random_initial_head_sha256=init["random_initial_head_sha256"], cache_sha256=cache["data_sha256"],
        cache_identity_sha256=identity["cache_identity_sha256"], registration_sha256=identity["registration_sha256"],
        source_head_file_sha256=identity["source_head_file_sha256"], sampling_fingerprint=replay["sampling_fingerprint"],
        exposure=replay["exposure"], checkpoint_sha256=result["checkpoint_sha256"], checkpoint=str(checkpoint),
        result_sha256=result["result_sha256"], result_file_sha256=file_hash(result_path),
        baseline_id=row.get("baseline_id"), replayed_sampling_verified=True, actual_tensor_hashes_verified=True)
    bundle["audited"][mid], bundle["results"][mid] = proof, result


def audit_delivery(args, report):
    trainer, dev, old, linear = load_author_code(args, report)
    protocol_path = old.root / "evidence/protocol_7plus18_candidate.json"
    protocol = json_read(protocol_path)
    self_hash(protocol, "protocol_sha256", "protocol")
    splits = {}
    for split in ("train", "val"):
        path = old.root / ("evidence/remote_registration_20261106/nvs_sem_" + split + ".txt")
        splits[split] = path.read_text(encoding="utf-8").splitlines()
        splits[split + "_sha256"] = file_hash(path)
    require(not set(splits["train"]) & set(splits["val"]), "Official split overlap")
    registrations, bundles = {}, {}
    for label in ("main", "ablation"):
        report["stage"] = "metadata_" + label
        bundles[label] = audit_bundle_metadata(args, label, trainer, old, dev, linear, protocol, splits, registrations)
    for key in ("protocol_sha256", "source_checkpoint_sha256", "selected_from_development", "training", "seeds", "resources"):
        require(bundles["main"]["spec"][key] == bundles["ablation"]["spec"][key], "Two specs differ on shared contract: " + key)
    require(bundles["main"]["spec"]["protocol_sha256"] == protocol["protocol_sha256"], "Spec/protocol mismatch")
    report["inputs"] = dict(protocol_file_sha256=file_hash(protocol_path), protocol_sha256=protocol["protocol_sha256"],
        source_checkpoint_sha256=old.cache.SOURCE_SHA256, source_config_sha256=old.cache.CONFIG_SHA256,
        selected_from_development=bundles["main"]["spec"]["selected_from_development"],
        train_split_sha256=splits["train_sha256"], val_split_sha256=splits["val_sha256"], registrations={
            k: dict(path=v["path"], file_sha256=v["file_sha256"], canonical_sha256=digest(v["value"])) for k, v in registrations.items()})
    source_hash, cache_evidence = None, []
    for key, registered in sorted(registrations.items()):
        report["stage"] = "cache_" + key
        directory = Path(args.cache_root).resolve() / key
        entries, source, manifest = old.cache.load_cache(directory, registered["value"], require_all=True)
        trainer.validate_full_entries(old, entries, registered["value"])
        trainer.validate_cache(old, manifest, registered["value"], bundles["main"]["spec"])
        require(manifest["identity"].get("source_config_sha256") == old.cache.CONFIG_SHA256,
                "Cache source configuration hash differs")
        entries = sorted(entries, key=lambda e: e["entry_id"])
        actual_source = tensor_state_hash(source)
        require(actual_source == manifest["source_head"]["tensor_sha256"], "Cache source tensor hash mismatch")
        if source_hash is None:
            source_hash = actual_source
        require(actual_source == source_hash, "Frozen source tensors differ across caches")
        cache = dict(manifest=manifest, source=source, data_sha256=old.train.cache_hash(entries),
                     registration_sha256=digest(registered["value"]))
        replays = {seed: replay_sampling(entries, seed, bundles["main"]["spec"]["training"],
                    old.train._sample, old.runner._sampling_fingerprint) for seed in bundles["main"]["spec"]["seeds"]}
        for label, bundle in bundles.items():
            for mid, expected in bundle["expected"].items():
                if key == "k%d_trial%d" % (expected["shot"], expected["trial"]):
                    report["stage"] = label + ":" + mid
                    audit_one(bundle, mid, cache, replays[expected["seed"]], trainer, old)
                    report["audited_models"] = report.get("audited_models", 0) + 1
        cache_evidence.append(dict(key=key, entries=len(entries), parents=len({e["parent_scene"] for e in entries}),
            manifest_file_sha256=file_hash(directory / "manifest.json"), manifest_canonical_sha256=digest(manifest),
            cache_identity_sha256=manifest["cache_identity_sha256"], cache_sha256=cache["data_sha256"],
            source_head_file_sha256=manifest["source_head"]["file_sha256"], source_tensor_sha256=actual_source,
            replay_fingerprint_by_seed={str(s): r["sampling_fingerprint"] for s, r in replays.items()}))
        del entries, source, cache
    report["stage"] = "pairing_and_duplicates"
    report["bundles"] = {}
    for label, bundle in bundles.items():
        require(set(bundle["audited"]) == set(bundle["expected"]), "Unverified model coverage")
        for mid, proof in bundle["audited"].items():
            baseline_id = "B2_ORTH_k%d_trial%d_seed%d" % (proof["shot"], proof["trial"], proof["seed"])
            compare_runs(proof, bundle["audited"][baseline_id])
            expected_pair = trainer.paired_check(bundle["results"][mid], bundle["results"][baseline_id])
            require(bundle["pairs"][mid] == expected_pair, "Saved pairing record differs")
        # LF0/LF01/LR0/LF1 share a linear initializer even though B2 is a different family.
        by_family = {}
        for proof in bundle["audited"].values():
            key = (proof["shot"], proof["trial"], proof["seed"], proof["head_type"])
            if key in by_family:
                compare_runs(proof, by_family[key])
            else:
                by_family[key] = proof
        require(bundle["summary"]["frozen_base_sha256"] == bundle["registry"]["frozen_base_sha256"] == source_hash,
                "Summary/registry source hash differs")
        report["bundles"][label] = dict(bundle["evidence"], models=[bundle["audited"][mid] for mid in sorted(bundle["audited"])])
    report["coverage"] = duplicates_and_union(bundles["main"]["audited"], bundles["ablation"]["audited"])
    report["cache_evidence"] = cache_evidence
    report["frozen_base_sha256"] = source_hash
    report["checks"] = dict(exact_60_and_14_models=True, exact_68_unique=True, six_duplicate_tensor_states_identical=True,
        all_source_tensors_frozen=True, actual_cache_files_validated=True, source_spec_code_hashes_bound=True,
        sampler_replayed=True, per_entry_ten_exposures=True, exact_180_or_900_steps=True,
        all_checkpoint_states_verified=True, baseline_ids_paired=True, cross_family_initial_hash_not_required=True)
    report["limitations"] = ["只审计已提交产物及缓存，不重新训练、不重新推理；历史声明不能替代独立运行监控。",
        "完整源骨干checkpoint和开发选择summary未作为参数提供，仅核对其登记哈希链；实际缓存源头四张量已逐项验证。",
        "不重新生成初始化权重，不以本地CPU初始化替代原运行的初始化哈希；同family记录作配对核对。",
        "同一50-query集合不因不同support trial成为独立query数据；本审计不读取query或评估性能。"]


def self_test():
    import torch
    checks = []
    def rejects(action, name):
        try:
            action()
        except (AuditError, KeyError):
            checks.append(name)
        else:
            raise AssertionError("Did not reject " + name)
    exact_index([dict(id="a"), dict(id="b")], "id", {"a", "b"}, "test")
    rejects(lambda: exact_index([dict(id="a")], "id", {"a", "b"}, "test"), "missing_model")
    rejects(lambda: exact_index([dict(id="a"), dict(id="a")], "id", {"a"}, "test"), "duplicate_model")
    rejects(lambda: exact_index([dict(id="a"), dict(id="c")], "id", {"a", "b"}, "test"), "extra_model")
    source = {name: torch.ones(shape, dtype=torch.float32) for name, shape in BASE_SHAPES.items()}
    state = dict(source, **{name: torch.zeros(shape, dtype=torch.float32) for name, shape in LINEAR_SHAPES.items()})
    base = tensor_state_hash(source)
    proof = validate_state(state, source, "linear", base)
    require(proof["frozen_base_sha256"] == base, "Synthetic source hash mismatch")
    altered = {k: v.clone() for k, v in state.items()}
    altered["base_proto"][0, 0] += 1.
    rejects(lambda: validate_state(altered, source, "linear", base), "frozen_source_changed")
    altered = dict(state, **{"novel_classifier.bias": torch.zeros(17)})
    rejects(lambda: validate_state(altered, source, "linear", base), "linear_shape_changed")
    rejects(lambda: validate_state(dict(state, unexpected=torch.zeros(1)), source, "linear", base), "extra_tensor")
    a = dict(shot=5, trial=1, seed=20261106, steps=900, cache_sha256="c", cache_identity_sha256="i",
        registration_sha256="r", source_head_file_sha256="s", frozen_base_sha256=base,
        sampling_fingerprint="p", exposure={"entry": 10}, head_type="prototype", random_initial_head_sha256="x")
    b = dict(a, head_type="linear", random_initial_head_sha256="y")
    require(compare_runs(a, b)["initialization_hash_comparison"] == "not_applicable_across_head_families", "Cross-family false rejection")
    rejects(lambda: compare_runs(a, dict(b, sampling_fingerprint="wrong")), "sampler_mismatch")
    rejects(lambda: compare_runs(a, dict(a, random_initial_head_sha256="wrong")), "same_family_initial_mismatch")
    main_spec = dict(experiments=[dict(shot=k, trial=t) for k in (1, 5) for t in range(1, 6)], seeds=[20261106, 20261107],
                     candidates=[dict(id=c) for c in ("B2_ORTH", "LF0", "LF01")])
    ablation_spec = dict(experiments=[dict(shot=5, trial=1)], seeds=main_spec["seeds"],
        candidates=[dict(id=c) for c in ("B2_ORTH", "LF0", "LF01", "B1", "A1", "LR0", "LF1")])
    def fake(spec):
        return {mid: dict(a, **{k: v for k, v in e.items() if k != "candidate"},
            head_sha256="h", tensor_sha256={"weight": "w"}, initial_head_sha256="init",
            candidate_config=e["candidate"]) for mid, e in expected_models(spec).items()}
    main, ablation = fake(main_spec), fake(ablation_spec)
    require(duplicates_and_union(main, ablation)["unique"] == 68, "Union count wrong")
    first = next(mid for mid in ablation if mid in main)
    ablation[first]["head_sha256"] = "different"
    rejects(lambda: duplicates_and_union(main, ablation), "repeated_model_tensor_mismatch")
    return dict(passed=True, rejection_tests=checks, cross_family_comparison_passed=True, exact_union_test_passed=True,
                no_training_or_disk_artifacts=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = ("code-root", "development-code-root", "linear-code-root", "training-code-root", "cache-root",
             "registrations-dir", "spec-dir", "main", "ablation", "out")
    for flag in flags:
        parser.add_argument("--" + flag)
    parser.add_argument("--self-test", action="store_true", help="只做内存边界测试，不写文件")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
        return 0
    missing = ["--" + f for f in flags if not getattr(args, f.replace("-", "_"))]
    if missing:
        parser.error("required arguments: " + ", ".join(missing))
    output = Path(args.out).resolve()
    # Protect all declared inputs; the only write is a new user-selected evidence JSON.
    for flag in flags[:-1]:
        root = Path(getattr(args, flag.replace("-", "_"))).resolve()
        require(output != root and root not in output.parents, "Evidence output must be outside every declared input directory")
    require(not output.exists() and output.parent.is_dir(), "Use a new JSON path in an existing evidence directory")
    report = dict(schema="cross_domain_training_delivery_audit_v1", status="running", passed=False,
        code_hashes=dict(audit_training_delivery_py=file_hash(__file__)), audited_models=0,
        input_paths={f: str(Path(getattr(args, f.replace("-", "_"))).resolve()) for f in flags[:-1]})
    started = time.perf_counter()
    exit_code = 0
    try:
        audit_delivery(args, report)
        report.update(status="complete", passed=True, stage="complete")
    except Exception as exc:
        report.update(status="failed", passed=False, error=dict(type=type(exc).__name__, message=str(exc)))
        exit_code = 1
    report["elapsed_seconds"] = time.perf_counter() - started
    report["audit_sha256"] = digest(report)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=report["status"], passed=report["passed"], out=str(output),
        audited_models=report["audited_models"], audit_sha256=report["audit_sha256"], error=report.get("error")), ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
