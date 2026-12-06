"""LF1 post-query supplement only: inspect spec, merge checked heads, summarize CMs.

No SSH, subprocess, CUDA, training or prediction launcher. Never modifies an input
or the original 68-model contract. Python 3.8; explicit authored imports under -I.
The merge command writes a reviewable registry but cannot authorize prediction.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SPEC = HERE / "lf1_missing_nine_trials.json"
SEEDS = (20261106, 20261107)
PAIRS = tuple((k, t) for k in (1, 5) for t in range(1, 6))
MISSING = tuple(p for p in PAIRS if p != (5, 1))
CANDIDATES = ("B2_ORTH", "LF0", "LF01", "LF1")
METRICS = ("base", "novel", "all", "hm", "novel_macro_recall", "novel_micro_recall")
CODE_HASHES = {
    "train_registered_trials.py": "c77729b574383d48f09efc090198339e2e0c158fd86ee0a448b376449edbce94",
    "run_development.py": "dd876938f7dba5b22cfa9835a052abc9945e77f5a1025d94fc2a8a1ee0d02391",
    "linear_head.py": "133ae645586ed6da9eb2e0ec534ea910b652baf8c13808ae5204d3540f1726d8",
    "run_frozen_head_predictions.py": "07a09e280afc9815d5247051744ac74edbcc12882c5e4c2377d1aaa3f784c880",
    "audit_final_score.py": "8a00127188f747e88bafa854f294f203ed5c5e9aeedb17835af05e02c9904817",
    "audit_training_delivery.py": "80630b5afa754a3258d76ae70d15bf6bcbab9b2d960c0971b8a6e320262c5e3c"}
ROW_MATCH = ("id", "candidate", "role", "shot", "trial", "seed", "head_sha256", "frozen_base_sha256",
             "cache_identity_sha256", "initial_head_sha256", "steps", "head_type", "baseline_id",
             "feature_space", "source_head_file_sha256", "registration_sha256")
DISCLOSURE = "查看既有50场景及原68结果后的固定LF1补证；非预选winner、非独立query验证；原主表不变。"


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def sealed(value, field):
    require(value.get(field) == digest({k: v for k, v in value.items() if k != field}), "Canonical hash differs: " + field)


def load(root, name):
    path = Path(root).resolve() / name
    require(sha(path) == CODE_HASHES[name], "Frozen implementation changed: " + name)
    spec = importlib.util.spec_from_file_location("supplement_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def key(row):
    return tuple(row[k] for k in ("candidate", "shot", "trial", "seed"))


def keys(candidates, pairs=PAIRS):
    return {(c, k, t, s) for c in candidates for k, t in pairs for s in SEEDS}


def index(rows, expected=None):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, "Duplicate model tuple: " + str(k))
        result[k] = row
    if expected is not None:
        require(set(result) == expected, "Exact model coverage differs; missing=%s extra=%s" %
                (sorted(expected-set(result)), sorted(set(result)-expected)))
    return result


def registry(path):
    value = read(path)
    sealed(value, "manifest_sha256")
    require(value["schema"] == "cross_domain_frozen_heads_v1" and value["status"] == "complete", "Incomplete registry")
    index(value["models"])
    return value


def check_spec(trainer_root):
    trainer = load(trainer_root, "train_registered_trials.py")
    spec = read(SPEC)
    require(spec["protocol_sha256"] == "9383535441dc3d979a4ca721d9914943bbb9c60cc043f1c5b19e175debcec1e0",
            "Wrong fixed protocol")
    require(trainer.validate_spec(spec, "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d") == "B2_ORTH", "Wrong paired baseline")
    require([(r["shot"], r["trial"]) for r in spec["experiments"]] == list(MISSING), "Only nine missing trials are permitted")
    require([c["id"] for c in spec["candidates"]] == ["B2_ORTH", "LF1"] and spec["candidates"][1]["role"] == "ablation", "No additional candidates")
    return dict(spec_sha256=digest(spec), experiments=9, new_lf1=18, repeated_b2=18,
                total_training_runs=36, total_training_steps=18000, final_lf1=20, disclosure=DISCLOSURE)


def compare_duplicates(previous, current):
    for field in ROW_MATCH:
        require(previous.get(field) == current.get(field), "Repeated B2 tensor/data/identity mismatch: " + field + " " + previous["id"])
    # Different specs legitimately produce different checkpoint bytes/result hashes.
    return dict(id=previous["id"], head_sha256=previous["head_sha256"],
                old_checkpoint_sha256=previous["checkpoint_sha256"], new_checkpoint_sha256=current["checkpoint_sha256"],
                tensor_equal=True, separate_spec_serialization=True)


def validate_checkpoint(row, audit, path=None):
    import torch
    path = Path(path or row["checkpoint"])
    require(path.is_absolute() and sha(path) == row["checkpoint_sha256"], "Checkpoint bytes differ: " + row["id"])
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    kind = row.get("head_type", "prototype")
    require(payload.get("schema") == ("cross_domain_linear_head_v1" if kind == "linear" else "cross_domain_head_v1")
            and payload.get("status") == "complete", "Checkpoint type/completion differs")
    for name in ("candidate", "shot", "trial", "seed", "cache_identity_sha256", "head_sha256", "frozen_base_sha256", "initial_head_sha256"):
        require(payload.get(name) == row[name], "Checkpoint binding differs: " + name)
    require(payload["step"] == row["steps"] == row["shot"] * 180, "Wrong fixed endpoint")
    if kind == "linear":
        require(payload["feature_space"] == row["feature_space"] == "full", "LF1/linear reference must use full features")
    state = payload["state_dict"]
    source = {n: state[n] for n in audit.BASE_SHAPES}
    proof = audit.validate_state(state, source, kind, row["frozen_base_sha256"])
    require(proof["head_sha256"] == row["head_sha256"], "Recomputed head tensor hash differs")
    return payload


def training_results(root, reg, trainer, audit, spec=None):
    root = Path(root).resolve()
    summary = read(root / "training_summary.json")
    sealed(summary, "summary_sha256")
    require(summary["status"] == "complete" and summary["completed"] == summary["total"] == len(reg["models"]), "Training summary coverage differs")
    require(summary["models_manifest_sha256"] == reg["manifest_sha256"] and summary["models_file_sha256"] == sha(root / "models.json"), "Training summary registry differs")
    require(summary["binding"]["runner_sha256"] == CODE_HASHES["train_registered_trials.py"]
            and summary["binding"]["development_code_sha256"] == CODE_HASHES["run_development.py"]
            and summary["binding"]["linear_code_sha256"] == CODE_HASHES["linear_head.py"], "Training source bindings changed")
    if spec is not None:
        require(summary["binding"]["spec_sha256"] == reg["spec_sha256"] == digest(spec), "Supplement spec differs")
    summaries = {r["id"]: r for r in summary["runs"]}
    require(len(summaries) == len(reg["models"]) and set(summaries) == {r["id"] for r in reg["models"]}, "Summary run coverage differs")
    results = {}
    for row in reg["models"]:
        result = read(root / ("result_" + row["id"] + ".json"))
        sealed(result, "result_sha256")
        identity = result["run_identity"]
        if spec is not None:
            configured = {c["id"]: c for c in spec["candidates"]}
            require(identity["candidate"] == configured[row["candidate"]], "Committed candidate differs from fixed LF1 supplement")
        require(result["run_identity_sha256"] == digest(identity) and result["status"] == "complete", "Incomplete result")
        require(identity["binding"] == summary["binding"] and result["result_sha256"] == row["result_sha256"] == summaries[row["id"]]["result_sha256"], "Result/summary identity differs")
        require(result["checkpoint_sha256"] == row["checkpoint_sha256"] == summaries[row["id"]]["checkpoint_sha256"], "Result checkpoint bytes differ")
        payload = validate_checkpoint(row, audit)
        require(payload["run_identity_sha256"] == result["run_identity_sha256"] and payload["candidate_config"] == identity["candidate"], "Payload run identity differs")
        require(identity["training"] == trainer.TRAINING and identity["expected_steps"] == row["steps"]
                and identity["source_tensor_sha256"] == row["frozen_base_sha256"], "Training endpoint/source differs")
        for field in ("cache_identity_sha256", "registration_sha256", "source_head_file_sha256"):
            require(identity[field] == row[field], "Training data binding differs: " + field)
        trained = result["training"]
        require(trained["steps"] == row["steps"] and trained["entry_count"] == 18 * row["shot"]
                and len(trained["exposure"]) == trained["entry_count"] and set(trained["exposure"].values()) == {10}
                and trained["final_head_sha256"] == row["head_sha256"] and trained["cache_sha256"] == identity["cache_sha256"]
                and set(trained["checks"]) == set(audit.TRAIN_CHECKS) and all(v is True for v in trained["checks"].values()), "Invalid training exposure/checks")
        require(all(row.get(k) == v for k, v in trainer.model_row(result, root, "B2_ORTH").items()), "Registry row differs from committed result")
        results[key(row)] = result
    return results


def build_registry(base, rows, policy, sources):
    common = {k: base[k] for k in ("protocol_sha256", "source_checkpoint_sha256", "feature_seed", "frozen_base_sha256")}
    result = dict(schema="cross_domain_frozen_heads_v1", status="complete", **common,
                  models=rows, supplement=policy, source_registries=sources, selection=DISCLOSURE)
    result["manifest_sha256"] = digest(result)
    return result


def merge_rows(original, trained, include_reference_linear):
    old = index(original["models"])
    new = index(trained["models"], keys(("B2_ORTH", "LF1"), MISSING))
    require(keys(("B2_ORTH", "LF0", "LF01")) | keys(("LF1",), ((5, 1),)) <= set(old), "Missing original comparator/old LF1 rows")
    duplicates = [compare_duplicates(old[k], new[k]) for k in sorted(keys(("B2_ORTH",), MISSING))]
    for field in ("protocol_sha256", "source_checkpoint_sha256", "feature_seed", "frozen_base_sha256"):
        require(original[field] == trained[field], "Registry common source differs: " + field)
    prediction = [deepcopy(new[k]) for k in sorted(new)]
    if include_reference_linear:
        prediction += [deepcopy(old[k]) for k in sorted(keys(("LF0", "LF01"), MISSING))]
    all_lf1 = [deepcopy(old[k] if k[1:3] == (5, 1) else new[k]) for k in sorted(keys(("LF1",)))]
    full40 = [deepcopy(old[k]) for k in sorted(keys(("B2_ORTH",)))] + all_lf1
    index(prediction, keys(CANDIDATES if include_reference_linear else ("B2_ORTH", "LF1"), MISSING))
    index(full40, keys(("B2_ORTH", "LF1")))
    return prediction, full40, duplicates


def new_dir(path, inputs=()):
    path = Path(path).resolve()
    protected = [Path(p).resolve() for p in inputs] + [HERE]
    require(not path.exists() and all(path != p and p not in path.parents for p in protected), "Output must be new and outside input/code directories")
    path.mkdir(parents=True, exist_ok=False)
    return path


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def merge(args):
    check_spec(args.trainer_code_root)
    trainer = load(args.trainer_code_root, "train_registered_trials.py")
    audit = load(args.audit_code_root, "audit_training_delivery.py")
    final_audit = load(args.audit_code_root, "audit_final_score.py")
    pred = load(args.prediction_code_root, "run_frozen_head_predictions.py")
    original, trained = registry(args.original_registry), registry(Path(args.training_root) / "models.json")
    final_audit.registry_check(original)  # Retains, rather than edits, the old 68-model gate.
    main, ablation = registry(Path(args.main_training_root) / "models.json"), registry(Path(args.ablation_training_root) / "models.json")
    require(len(main["models"]) == 60 and len(ablation["models"]) == 14, "Original main/ablation coverage differs")
    old_rows = index(original["models"])
    for row in main["models"] + ablation["models"]:
        compare_duplicates(old_rows[key(row)], row)
    new_results = training_results(args.training_root, trained, trainer, audit, read(SPEC))
    # Read only the 18 repeated B2 result files plus their original tensors.
    main_rows = index(main["models"])
    reproducibility = []
    for k in sorted(keys(("B2_ORTH",), MISSING)):
        prior = read(Path(args.main_training_root) / ("result_" + main_rows[k]["id"] + ".json"))
        sealed(prior, "result_sha256")
        require(prior["result_sha256"] == main_rows[k]["result_sha256"], "Original B2 result changed")
        validate_checkpoint(main_rows[k], audit)
        trainer.paired_check(new_results[k], prior)
        require(prior["head_sha256"] == new_results[k]["head_sha256"], "Repeated B2 final tensors are not exact")
        reproducibility.append(compare_duplicates(main_rows[k], index(trained["models"])[k]))
    for k in sorted(keys(("LF1",), MISSING)):
        trainer.paired_check(new_results[k], new_results[("B2_ORTH",) + k[1:]])
    for k in sorted(keys(("LF1",), ((5, 1),))):
        row = index(ablation["models"])[k]
        validate_checkpoint(row, audit)
        old_result = read(Path(args.ablation_training_root) / ("result_" + row["id"] + ".json"))
        sealed(old_result, "result_sha256")
        require(old_result["result_sha256"] == row["result_sha256"] and old_result["training"]["final_head_sha256"] == row["head_sha256"], "Existing two LF1 results changed")
    rows, full, duplicates = merge_rows(original, trained, args.include_reference_linear)
    for row in rows:
        validate_checkpoint(row, audit)
    policy = dict(schema="lf1_post_query_registry_v1", spec_sha256=digest(read(SPEC)),
        include_reference_linear=args.include_reference_linear, post_query_extension=True,
        prediction_execution_authorized=False, prediction_requires_diagnostic_closure=True,
        reference_comparison="same-forward for all four candidates" if args.include_reference_linear else "cross-run LF0/LF01 requires exact rawpred closure",
        original_68_unchanged=True, query_score_used_to_select_subset=False, disclosure=DISCLOSURE)
    sources = [dict(path=str(Path(p).resolve()), file_sha256=sha(p)) for p in (args.original_registry, str(Path(args.training_root) / "models.json"))]
    prediction = build_registry(original, rows, policy, sources)
    complete = build_registry(original, full, dict(policy, purpose="LF1 complete20 plus B2 complete20 inventory; not a prediction identity"), sources)
    old = pred.old_code(args.code_root)
    protocol = old.p.read_json(Path(args.code_root) / "evidence/protocol_7plus18_candidate.json")
    pred.validate_registry(prediction, protocol, old)
    pred.validate_registry(complete, protocol, old)
    output = new_dir(args.out, (Path(args.original_registry).parent, args.training_root, args.main_training_root, args.ablation_training_root))
    write(output / "prediction_registry.json", prediction)
    write(output / "lf1_complete20_with_b2.json", complete)
    write(output / "merge_checks.json", dict(schema="lf1_supplement_merge_checks_v1", passed=True,
        prediction_models=len(rows), lf1_complete=20, duplicate_b2_checks=reproducibility,
        existing_lf1_reused=2, prediction_registry_sha256=digest(prediction), spec_sha256=digest(read(SPEC)),
        helper_sha256=sha(__file__), disclosure=DISCLOSURE, prediction_still_blocked_pending_closure=True))
    print(json.dumps(dict(output=str(output), prediction_models=len(rows), repeated_b2_exact=len(duplicates), prediction_launched=False)))


def validate_closure(value, include_reference_linear):
    # Attestation is written only by the main session AFTER its numerical diagnosis.
    # It is not a replacement for the linked raw evidence; never auto-generate one.
    sealed(value, "manifest_sha256")
    require(value.get("schema") == "lf1_prediction_numerics_closure_v1" and value.get("status") == "closed"
            and value.get("prediction_code_sha256") == CODE_HASHES["run_frozen_head_predictions.py"], "Numerical diagnosis is not closed for predcode03")
    mode = "same_forward72" if include_reference_linear else "cross_run_exact36"
    require(value.get("mode") == mode and value.get("decision_basis") == "numerical_diagnosis_only"
            and value.get("score_based_mode_selection") is False, "Mode must be decided by diagnosis, never query scores")
    if not include_reference_linear:
        require(value.get("cross_run_rawpred_exact") is True, "36-head strict cross-run comparison requires proven rawpred exactness")
    else:
        require(value.get("same_forward_all_four") is True and value.get("cross_run_rawpred_exact") in (True, False), "72-head shared-forward closure required")
    require(isinstance(value.get("explanation"), str) and value["explanation"].strip(), "Closure must explain the numerical diagnosis")
    evidence = value.get("evidence_files", [])
    require(evidence and all(Path(r["path"]).is_absolute() and sha(r["path"]) == r["sha256"] for r in evidence), "Missing/changed numerical closure evidence")
    return value


def score_input(path, reg, auditor):
    report = read(path)
    sealed(report, "report_sha256")
    require(report["schema"] == "cross_domain_frozen_head_scores_v1" and report["status"] == "complete"
            and report["completed_original_scenes"] == 50 and report["predictions_prevalidated"] == 50 * len(reg["models"])
            and report["registry_sha256"] == digest(reg) and report["protocol_sha256"] == reg["protocol_sha256"], "Score/registry/50-scene coverage differs")
    model_rows = index(reg["models"])
    scored = index(report["models"], set(model_rows))
    for k, row in scored.items():
        require(all(row.get(n) == v for n, v in model_rows[k].items()), "Scored model identity differs")
        computed = auditor.recompute_cm(row["confusion_25x26"])
        for name in ("metrics_percent", "error_counts", "per_class"):
            auditor.equal(row[name], computed[name], row["id"] + "." + name)
        require(computed["error_counts"]["valid_gt_points"] == report["valid_gt_points"], "CM support differs")
    require(report["selection"]["performed"] is False and report["selection"]["continuation_gate_0_3_applied"] is False,
            "Scoring performed selection")
    return report, scored


def metrics(row):
    cm = row["confusion_25x26"]
    support = [sum(r) for r in cm]
    require(all(s > 0 for s in support[7:]), "Recall needs nonempty novel classes")
    return dict(row["metrics_percent"], novel_macro_recall=100 * statistics.mean(cm[i][i] / support[i] for i in range(7, 25)),
                novel_micro_recall=100 * sum(cm[i][i] for i in range(7, 25)) / sum(support[7:]))


def stat(values):
    return dict(mean=statistics.mean(values), sample_std=statistics.stdev(values) if len(values) > 1 else None,
                min=min(values), max=max(values), values=values)


def strict_statistics(rows):
    indexed = index(rows, keys(CANDIDATES))
    pairs, summaries, per_trial = [], [], []
    for comparator in ("LF0", "LF01", "B2_ORTH"):
        for k, t in PAIRS:
            seed_rows = []
            for seed in SEEDS:
                a, b = indexed["LF1", k, t, seed], indexed[comparator, k, t, seed]
                require(all(a[f] == b[f] for f in ("cache_identity_sha256", "registration_sha256", "frozen_base_sha256")), "Pair cache/registration/source differs")
                require([sum(r) for r in a["confusion_25x26"]] == [sum(r) for r in b["confusion_25x26"]], "Pair GT support differs")
                x, y = metrics(a), metrics(b)
                diff = {m: x[m] - y[m] for m in METRICS}
                row = dict(method="LF1", comparator=comparator, shot=k, trial=t, seed=seed, delta_pp=diff,
                    error_count_delta={n: a["error_counts"][n] - b["error_counts"][n] for n in b["error_counts"]})
                pairs.append(row); seed_rows.append(row)
            per_trial.append(dict(method="LF1", comparator=comparator, shot=k, trial=t,
                delta_pp={m: statistics.mean(r["delta_pp"][m] for r in seed_rows) for m in METRICS},
                both_seeds_hm_positive=all(r["delta_pp"]["hm"] > 0 for r in seed_rows)))
        for shot in (1, 5):
            trials = [r for r in per_trial if r["comparator"] == comparator and r["shot"] == shot]
            require([r["trial"] for r in trials] == [1, 2, 3, 4, 5], "Missing trial in paired summary")
            summaries.append(dict(method="LF1", comparator=comparator, shot=shot, n_trials=5, paired_runs=10,
                delta_pp={m: stat([r["delta_pp"][m] for r in trials]) for m in METRICS},
                positive_hm_trials=sum(r["delta_pp"]["hm"] > 0 for r in trials),
                both_seeds_hm_positive_trials=sum(r["both_seeds_hm_positive"] for r in trials)))
    require(len(pairs) == 60 and len(per_trial) == 30 and len(summaries) == 6, "Not all 20 pairs per comparator")
    absolutes = []
    for candidate in CANDIDATES:
        for shot in (1, 5):
            values = [{m: statistics.mean(metrics(indexed[candidate, shot, t, s])[m] for s in SEEDS)
                       for m in METRICS} for t in range(1, 6)]
            absolutes.append(dict(candidate=candidate, shot=shot, trials=list(range(1, 6)),
                metrics={m: stat([v[m] for v in values]) for m in METRICS}))
    return dict(lf1_coverage=20, comparison_coverage={c: 20 for c in ("LF0", "LF01", "B2_ORTH")},
        absolute_summaries=absolutes, paired_runs=pairs, paired_trials=per_trial, paired_summaries=summaries,
        policy="先同trial/seed差值，再trial内双seed均值，再五trial均值和样本SD(n-1)；不把20次当独立query。",
        report_all_negative_differences=True, significance_claim=False, disclosure=DISCLOSURE)


def summarize(args):
    auditor = load(args.audit_code_root, "audit_final_score.py")
    original_reg, new_reg = registry(args.original_registry), registry(args.prediction_registry)
    auditor.registry_check(original_reg)  # Original 68 still required, unmodified.
    policy = new_reg["supplement"]
    include = policy["include_reference_linear"]
    require(type(include) is bool and policy["spec_sha256"] == digest(read(SPEC)), "Wrong supplement policy")
    expected = keys(CANDIDATES if include else ("B2_ORTH", "LF1"), MISSING)
    index(new_reg["models"], expected)
    closure = validate_closure(read(args.numerical_closure), include)
    original, old_rows = score_input(args.original_score, original_reg, auditor)
    fresh, new_rows = score_input(args.supplement_score, new_reg, auditor)
    proof = read(args.original_audit)
    sealed(proof, "audit_sha256")
    require(proof["passed"] is True and proof["inputs"]["score"]["file_sha256"] == sha(args.original_score)
            and proof["inputs"]["registry"]["file_sha256"] == sha(args.original_registry), "Original final audit mismatch")
    require(original["execution_variant"] == fresh["execution_variant"] == "shared_source_v1",
            "Supplement must use the same frozen shared-forward execution variant")
    for field in ("scene_counts", "raw_points", "valid_gt_points", "ignored_gt_points", "numerical_implementation", "source_private_policy", "gate", "sharedforward"):
        require(original[field] == fresh[field], "Fixed query/numerics differs: " + field)
    replay_controls = []
    original_registered, new_registered = index(original_reg["models"]), index(new_reg["models"])
    for k in sorted(keys(("B2_ORTH", "LF0", "LF01") if include else ("B2_ORTH",), MISSING)):
        compare_duplicates(original_registered[k], new_registered[k])
    for k in sorted(keys(("B2_ORTH",), MISSING)):
        compare_duplicates(old_rows[k], new_rows[k])
        same = old_rows[k]["confusion_25x26"] == new_rows[k]["confusion_25x26"]
        replay_controls.append(dict(id=new_rows[k]["id"], confusion_exact=same,
            hm_change_pp=new_rows[k]["metrics_percent"]["hm"] - old_rows[k]["metrics_percent"]["hm"]))
        if not include:
            require(same, "36-mode baseline score changed despite exact-replay closure")
    selected = []
    provenance = []
    for k in sorted(keys(CANDIDATES)):
        fresh_run = k[1:3] != (5, 1) and (include or k[0] in ("B2_ORTH", "LF1"))
        row = deepcopy(new_rows[k] if fresh_run else old_rows[k])
        selected.append(row)
        provenance.append(dict(id=row["id"], score_origin="supplement" if fresh_run else "original68",
                               same_forward_comparison=include or k[0] == "B2_ORTH" or k[1:3] == (5, 1)))
    result = strict_statistics(selected)
    result.update(schema="lf1_post_query_supplement_statistics_v1", status="complete",
        helper_sha256=sha(__file__), spec_sha256=digest(read(SPEC)), original_68_unchanged=True,
        include_reference_linear=include, numerical_closure_sha256=sha(args.numerical_closure),
        prediction_mode=closure["mode"], score_sources={"original": sha(args.original_score), "supplement": sha(args.supplement_score)},
        original_registry_sha256=sha(args.original_registry), prediction_registry_sha256=sha(args.prediction_registry),
        row_provenance=provenance, repeated_b2_score_controls=replay_controls)
    result["report_sha256"] = digest(result)
    output = new_dir(args.out, (Path(args.original_score).parent, Path(args.supplement_score).parent))
    write(output / "supplement_statistics.json", result)
    print(json.dumps(dict(status="complete", output=str(output), lf1_coverage=20, paired_comparisons=60, original_68_unchanged=True)))


def self_test(args):
    check_spec(args.trainer_code_root)
    auditor = load(args.audit_code_root, "audit_final_score.py")
    original = registry(args.original_registry)
    auditor.registry_check(original)
    report, original_rows = score_input(args.original_score, original, auditor)
    base = index(original["models"])
    trained_rows = []
    for k in sorted(keys(("B2_ORTH", "LF1"), MISSING)):
        row = deepcopy(base[k] if k[0] == "B2_ORTH" else base[("LF0",) + k[1:]])
        row.update(id="%s_k%d_trial%d_seed%d" % k, candidate=k[0], role="baseline" if k[0] == "B2_ORTH" else "ablation")
        trained_rows.append(row)
    trained = dict(original, models=trained_rows)
    p36, f40, dup = merge_rows(original, trained, False)
    p72, _, _ = merge_rows(original, trained, True)
    require((len(p36), len(p72), len(f40), len(dup)) == (36, 72, 40, 18), "Wrong minimal registry counts")
    pred = load(args.prediction_code_root, "run_frozen_head_predictions.py")
    from types import SimpleNamespace
    def require_sha(value, label):
        require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value), label)
        return value
    old_contract = SimpleNamespace(p=SimpleNamespace(SOURCE_SHA=original["source_checkpoint_sha256"], require_sha=require_sha))
    def native_test_registry(rows):
        copied = deepcopy(rows)
        for row in copied:
            # Synthetic validator input: remote POSIX paths are not Windows
            # absolute paths. Never alter actual registry/checkpoint bindings.
            row["checkpoint"] = str((HERE / (row["id"] + ".synthetic.pth")).resolve())
        return build_registry(original, copied, {}, [])
    for rows in (p36, p72, f40):
        pred.validate_registry(native_test_registry(rows), {"protocol_sha256": original["protocol_sha256"]}, old_contract)
    rejected = []
    def reject(name, action):
        try: action()
        except (ValueError, KeyError): rejected.append(name)
        else: raise AssertionError("Expected rejection: " + name)
    missing_baseline = native_test_registry([r for r in p36 if r["id"] != p36[0]["id"]])
    reject("prediction_missing_same_budget_baseline", lambda: pred.validate_registry(missing_baseline,
        {"protocol_sha256": original["protocol_sha256"]}, old_contract))
    changed = deepcopy(trained)
    changed["models"][0]["head_sha256"] = "0" * 64
    reject("different_repeated_B2_tensor", lambda: merge_rows(original, changed, False))
    reject("missing_new_LF1", lambda: merge_rows(original, dict(trained, models=trained_rows[:-1]), False))
    reject("unclosed_numerical_gate", lambda: validate_closure({"schema": "unclosed"}, False))
    synthetic = []
    for k in sorted(keys(CANDIDATES)):
        row = deepcopy(original_rows[k] if k in original_rows else original_rows[("LF0",) + k[1:]])
        row.update(candidate=k[0], shot=k[1], trial=k[2], seed=k[3])
        synthetic.append(row)
    result = strict_statistics(synthetic)
    require(len(result["paired_runs"]) == 60 and result["lf1_coverage"] == 20, "Strict coverage failed")
    reject("missing_seed", lambda: strict_statistics(synthetic[:-1]))
    reject("duplicate_tuple", lambda: strict_statistics(synthetic + synthetic[:1]))
    wrong = deepcopy(synthetic); wrong[-1]["cache_identity_sha256"] = "0" * 64
    reject("mismatched_pair_cache", lambda: strict_statistics(wrong))
    # Read actual locally archived LF1 checkpoint files if explicitly requested.
    checked_heads = 0
    if args.ablation_local_root:
        train_audit = load(args.audit_code_root, "audit_training_delivery.py")
        for seed in SEEDS:
            row = base["LF1", 5, 1, seed]
            validate_checkpoint(row, train_audit, Path(args.ablation_local_root) / Path(row["checkpoint"]).name)
            checked_heads += 1
    print(json.dumps(dict(passed=True, cpu_only=True, original_score_models=len(report["models"]),
        prediction_subset_counts=[36, 72], lf1_full=20, comparisons=60, rejection_checks=rejected,
        existing_lf1_checkpoints_checked=checked_heads, training_or_prediction_executed=False), ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check-spec")
    check.add_argument("--trainer-code-root", required=True)
    gate = sub.add_parser("check-closure")
    gate.add_argument("--numerical-closure", required=True)
    gate.add_argument("--include-reference-linear", action="store_true")
    m = sub.add_parser("merge")
    for name in ("code-root", "trainer-code-root", "audit-code-root", "prediction-code-root", "original-registry",
                 "main-training-root", "ablation-training-root", "training-root", "out"):
        m.add_argument("--" + name, required=True)
    m.add_argument("--include-reference-linear", action="store_true")
    s = sub.add_parser("summarize")
    for name in ("audit-code-root", "original-registry", "original-score", "original-audit", "prediction-registry",
                 "supplement-score", "numerical-closure", "out"):
        s.add_argument("--" + name, required=True)
    t = sub.add_parser("self-test")
    for name in ("trainer-code-root", "audit-code-root", "original-registry", "original-score"):
        t.add_argument("--" + name, required=True)
    t.add_argument("--prediction-code-root", default=str(HERE.parent))
    t.add_argument("--ablation-local-root")
    args = parser.parse_args(argv)
    if args.command == "check-spec": print(json.dumps(check_spec(args.trainer_code_root), ensure_ascii=False))
    elif args.command == "check-closure":
        value = validate_closure(read(args.numerical_closure), args.include_reference_linear)
        print(json.dumps(dict(status="closed", mode=value["mode"], evidence_files=len(value["evidence_files"]), prediction_launched=False)))
    elif args.command == "merge": merge(args)
    elif args.command == "summarize": summarize(args)
    else: self_test(args)


if __name__ == "__main__":
    main()
