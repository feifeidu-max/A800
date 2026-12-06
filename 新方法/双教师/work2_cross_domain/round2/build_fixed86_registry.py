"""Build the separate fixed-numerics 86-head registry; CPU checks only.

Original 68 rows are preserved verbatim. Remote paths are execution identities;
--path-map REMOTE=LOCAL changes only where evidence is read, never registry rows.
--validate-weights-only checks real 104 checkpoints/results but publishes nothing.
Production output additionally requires the actual passed numerical-validation
contract used by fixed_prediction. No imports from result directories, GT or GPU.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FROZEN_CODE = {
    "audit_final_score.py": "8a00127188f747e88bafa854f294f203ed5c5e9aeedb17835af05e02c9904817",
    "audit_training_delivery.py": "80630b5afa754a3258d76ae70d15bf6bcbab9b2d960c0971b8a6e320262c5e3c",
}
MAIN = ("B2_ORTH", "LF0", "LF01", "LF1")
EXTRA = ("B1", "A1", "LR0")
SEEDS, SHOTS, TRIALS = (20261106, 20261107), (1, 5), tuple(range(1, 6))
RUNTIME_VARIANT = "spconv_fixed_single_descriptor_v1"
PREDICTION_VARIANT = "shared_source_fixed_spconv_v1"
NUMERICAL_VALIDATOR_SHA = "570006fe71f55af018825d6176834234fb425757df872abf297ccf93fa711c43"
CONFIG_SHA = "d8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549"
SOURCE_STATE_SHA = "ebee5b2fbc12c0e09dff1ca5886b6858e4481406517b2a66057ed299f1b5ca4c"
BACKBONE_SHA = "7f1d265f1d96f313e04341c7b83a4c501239d524ebb5e29a15caed75043fd0b4"
CHECKS = ("two_fresh_processes", "same_source_binding", "same_runtime_identity", "first_three_scenes_complete",
    "all_fragments_covered", "source_features_repeat_exact", "source_features_cross_process_exact", "source_base_logits_exact",
    "same_features_direct_shared_exact", "raw_predictions_within_process_exact", "raw_predictions_cross_process_exact",
    "source_and_heads_frozen", "runtime_clean", "artifact_hashes_verified")
SOURCE_FIELDS = frozenset(("source_checkpoint_sha256", "source_config_sha256", "source_state_sha256", "source_backbone_sha256",
    "source_head_file_sha256", "frozen_base_sha256", "protocol_sha256", "protocol_file_sha256", "registration_sha256",
    "train_split_sha256", "val_split_sha256", "recipe_sha256", "feature_seed", "target_root", "live_gate_report_sha256",
    "live_source_sha256", "loaded_pointcept_modules_sha256", "scenes", "geometry_sha256"))
DISCLOSURE = "原68模型及固定50查询场景结果已见；主三方案B2_ORTH/LF0/LF01的预登记身份保留；LF1全20模型单列为后验机制补证，非独立query验证或预选winner。新数值版本统一重评，训练权重不变，旧68评分保留且不混合。"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_authored(name):
    path = HERE / name
    need(file_hash(path) == FROZEN_CODE[name], "冻结通用审计代码改变: " + name)
    spec = importlib.util.spec_from_file_location("fixed86_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A = load_authored("audit_final_score.py")
digest, read_input = A.canonical, A.read_input


def absolute(value):
    return isinstance(value, str) and (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute())


class PathMap:
    """Explicit longest-prefix mappings, including exact-file mappings."""
    def __init__(self, pairs=()):
        self.pairs = []
        for text in pairs:
            remote, separator, local = text.partition("=")
            need(separator and absolute(remote) and absolute(local), "路径映射必须为绝对REMOTE=LOCAL")
            remote = remote.replace("\\", "/").rstrip("/")
            need(remote and remote not in [p[0] for p in self.pairs], "重复/空映射前缀")
            self.pairs.append((remote, Path(local).resolve()))
        self.pairs.sort(key=lambda p: len(p[0]), reverse=True)

    def resolve(self, value):
        need(absolute(value), "证据身份必须为绝对路径: " + str(value))
        normalized = value.replace("\\", "/")
        need(".." not in PurePosixPath(normalized).parts, "路径不得包含父目录跳转")
        for remote, local in self.pairs:
            if normalized == remote or normalized.startswith(remote + "/"):
                relative = normalized[len(remote):].lstrip("/")
                target = (local / relative).resolve() if relative else local
                need(target == local or local in target.parents, "映射路径越界")
                need(target.is_file(), "映射实件不存在: " + str(target))
                return target
        target = Path(value)
        need(target.is_absolute() and target.is_file(), "实件不存在；请提供--path-map: " + value)
        return target.resolve()


def artifact(path):
    value, binding = read_input(path)
    return value, binding


def expected_keys():
    return {(c, k, t, s) for c in MAIN for k in SHOTS for t in TRIALS for s in SEEDS} | {
        (c, 5, 1, s) for c in EXTRA for s in SEEDS}


def supplement_keys(candidate=None):
    return {(c, k, t, s) for c in ((candidate,) if candidate else ("B2_ORTH", "LF1"))
            for k in SHOTS for t in TRIALS if (k, t) != (5, 1) for s in SEEDS}


def index(rows, expected=None):
    keyed = A.index_rows(rows, A.model_key, "models")
    A.index_rows(rows, lambda r: r["id"], "model ids")
    # Tuple coverage and canonical IDs prevent aliasing one family/head/trial twice.
    for key, row in keyed.items():
        need(row["id"] == "%s_k%d_trial%d_seed%d" % key, "非规范/重复head id: " + row["id"])
    need(expected is None or set(keyed) == expected, "模型组合不精确；缺失=%s；额外=%s" %
         (sorted((expected or set()) - set(keyed)), sorted(set(keyed) - (expected or set()))))
    return keyed


def validate_rows(registry):
    A.self_hash(registry, "manifest_sha256", "registry86")
    A.subset(registry, dict(schema="cross_domain_frozen_heads_v1", status="complete",
        protocol_sha256=A.PROTOCOL_SHA, source_checkpoint_sha256=A.SOURCE_SHA, feature_seed=20261106), "registry86")
    rows = index(registry["models"], expected_keys())
    for key, row in rows.items():
        c, k, t, s = key
        for field in ("shot", "trial", "seed", "steps"):
            A.integer(row[field], row["id"] + "." + field, 1)
        kind = "linear" if c in ("LF0", "LF01", "LF1", "LR0") else "prototype"
        role = "baseline" if c == "B2_ORTH" else "method" if c == "LF0" else "ablation"
        need(row["role"] == role and row["head_type"] == kind and row["steps"] == k * 180, "角色/头部/固定终点不符")
        if kind == "linear":
            need(row["feature_space"] == ("residual" if c == "LR0" else "full"), "线性特征空间不符")
        for field in ("checkpoint_sha256", "head_sha256", "frozen_base_sha256", "cache_identity_sha256",
                      "initial_head_sha256", "source_head_file_sha256", "result_sha256", "registration_sha256"):
            A.sha(row[field], row["id"] + "." + field)
        need(absolute(row["checkpoint"]) and row["frozen_base_sha256"] == registry["frozen_base_sha256"], "源头/路径不符")
        base = rows[("B2_ORTH", k, t, s)]
        if role != "baseline":
            need(row["baseline_id"] == base["id"], "baseline_id必须指向同trial/seed B2")
        for field in ("cache_identity_sha256", "registration_sha256", "source_head_file_sha256"):
            need(row[field] == base[field], "比较数据身份不同: " + field)
    return rows


def merge_rows(original, supplement, checks):
    A.registry_check(original)  # Existing 68 validator is used unchanged, never patched.
    old = index(original["models"], A.expected_keys())
    A.self_hash(supplement, "manifest_sha256", "supplement36")
    A.subset(supplement, {k: original[k] for k in ("schema", "status", "protocol_sha256", "source_checkpoint_sha256",
                                                "feature_seed", "frozen_base_sha256")}, "supplement36")
    new = index(supplement["models"], supplement_keys())
    A.subset(checks, dict(schema="lf1_supplement_merge_checks_v1", passed=True, prediction_models=72,
        lf1_complete=20, existing_lf1_reused=2, spec_sha256=supplement["spec_sha256"]), "merge_checks")
    duplicated = A.index_rows(checks["duplicate_b2_checks"], lambda r: r["id"], "merge_checks B2")
    need(set(duplicated) == {new[k]["id"] for k in supplement_keys("B2_ORTH")}, "merge_checks须精确18个B2")
    for key in supplement_keys("B2_ORTH"):
        a, b = old[key], new[key]
        A.equal({k: v for k, v in a.items() if k not in ("checkpoint", "checkpoint_sha256", "result_sha256")},
                {k: v for k, v in b.items() if k not in ("checkpoint", "checkpoint_sha256", "result_sha256")}, "重复B2身份")
        A.subset(duplicated[a["id"]], dict(id=a["id"], head_sha256=a["head_sha256"],
            old_checkpoint_sha256=a["checkpoint_sha256"], new_checkpoint_sha256=b["checkpoint_sha256"],
            tensor_equal=True, separate_spec_serialization=True), "merge_checks B2证明")
    result = deepcopy(original["models"]) + [deepcopy(r) for r in supplement["models"] if r["candidate"] == "LF1"]
    index(result, expected_keys())
    need(result[:68] == original["models"] and len(result) == 86, "原68行必须原样保留")
    return result


def sampling(result):
    identity, training = result["run_identity"], result["training"]
    return dict(shot=result["shot"], trial=result["trial"], seed=result["seed"], head_training=identity["training"],
        cache_sha256=identity["cache_sha256"], cache_identity_sha256=identity["cache_identity_sha256"],
        cache_manifest_sha256=identity["cache_manifest_sha256"], registration_sha256=identity["registration_sha256"],
        source_head_file_sha256=identity["source_head_file_sha256"], frozen_base_sha256=identity["source_tensor_sha256"],
        steps=training["steps"], exposure=training["exposure"], sampling_fingerprint=training["sampling_fingerprint"],
        point_totals={k: training["totals"][k] for k in ("positive_points", "unlabelled_points")},
        records=[{k: r[k] for k in ("step", "total_steps", "sampling_fingerprint", "positive_points", "unlabelled_points")}
                 for r in training["records"]])


def verify_checkpoint(row, mapper, ta, source=None):
    import torch
    path = mapper.resolve(row["checkpoint"])
    need(file_hash(path) == row["checkpoint_sha256"], "checkpoint字节改变: " + row["id"])
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    need(isinstance(payload, dict), "checkpoint必须是字典")
    kind = row["head_type"]
    A.subset(payload, dict(schema="cross_domain_linear_head_v1" if kind == "linear" else "cross_domain_head_v1",
        status="complete", arm=row["candidate"], step=row["steps"], num_internal_classes=30,
        protocol_sha256=A.PROTOCOL_SHA, source_checkpoint_sha256=A.SOURCE_SHA), "checkpoint")
    for field in ("candidate", "head_type", "seed", "shot", "trial", "head_sha256", "frozen_base_sha256",
                  "cache_identity_sha256", "initial_head_sha256", "registration_sha256", "source_head_file_sha256"):
        A.equal(payload[field], row[field], "checkpoint." + field)
    if kind == "linear":
        need(payload["feature_space"] == row["feature_space"], "checkpoint feature_space不同")
    need(not any("optimizer" in k or "backbone" in k for k in payload), "不接受骨干/优化器容器")
    state = payload["state_dict"]
    source = source if source is not None else {n: state[n] for n in ta.BASE_SHAPES}
    proof = ta.validate_state(state, source, kind, row["frozen_base_sha256"])
    need(proof["head_sha256"] == row["head_sha256"], "真实tensor hash不同")
    result_path = path.parent / ("result_" + row["id"] + ".json")
    result, rb = read_input(result_path)
    A.self_hash(result, "result_sha256", "training result")
    identity = result["run_identity"]
    need(digest(identity) == result["run_identity_sha256"] == payload["run_identity_sha256"], "run identity hash不同")
    A.subset(result, dict(schema="cross_domain_confirmation_run_v1", status="complete", model_id=row["id"],
        checkpoint=path.name, **{k: row[k] for k in ("candidate", "role", "head_type", "shot", "trial", "seed",
        "checkpoint_sha256", "head_sha256", "frozen_base_sha256", "initial_head_sha256", "result_sha256")}), "result")
    need(payload["candidate_config"] == identity["candidate"] and identity["candidate"]["role"] == row["role"], "candidate配置不符")
    for field in ("cache_identity_sha256", "registration_sha256", "source_head_file_sha256"):
        need(identity[field] == row[field], "result支持身份不同: " + field)
    need(identity["source_tensor_sha256"] == row["frozen_base_sha256"] and identity["expected_steps"] == row["steps"], "源/终点不同")
    binding = identity["binding"]
    need(binding["protocol_sha256"] == A.PROTOCOL_SHA and binding["source_checkpoint_sha256"] == A.SOURCE_SHA
        and binding["feature_seed"] == 20261106, "训练源绑定不符")
    for field in ("spec_sha256", "selected_from_development"):
        need(payload[field] == binding[field], "checkpoint训练绑定不同: " + field)
    need(payload["config"] == identity["training"] and payload["cache_sha256"] == payload["data_sha256"] == identity["cache_sha256"], "训练/缓存不同")
    training = result["training"]
    ta.all_checks(training["checks"], ta.TRAIN_CHECKS, "训练checks")
    need(training["steps"] == row["steps"] and training["entry_count"] == row["shot"] * 18
        and len(training["exposure"]) == training["entry_count"] and set(training["exposure"].values()) == {10}
        and training["final_head_sha256"] == row["head_sha256"] and training["frozen_base_sha256"] == row["frozen_base_sha256"]
        and training["cache_sha256"] == identity["cache_sha256"], "训练曝光/源/终点不符")
    A.sha(training["sampling_fingerprint"], "sampling fingerprint")
    need(training["records"] and training["records"][-1]["sampling_fingerprint"] == training["sampling_fingerprint"], "末步采样链不同")
    return payload, result, dict(id=row["id"], checkpoint=row["checkpoint"], verified_local_path=str(path),
        checkpoint_sha256=row["checkpoint_sha256"], result_file_sha256=rb["file_sha256"], result_sha256=row["result_sha256"],
        head_sha256=proof["head_sha256"], frozen_base_sha256=proof["frozen_base_sha256"], tensor_sha256=proof["tensors"],
        sampling_sha256=digest(sampling(result)))


def verify_weights(original, supplement, checks, training_audit, mapper):
    import torch
    ta = load_authored("audit_training_delivery.py")
    rows = merge_rows(original, supplement, checks)
    A.self_hash(training_audit, "audit_sha256", "旧训练审计")
    A.subset(training_audit, dict(schema="cross_domain_training_delivery_audit_v1", status="complete", passed=True,
        audited_models=74, frozen_base_sha256=original["frozen_base_sha256"]), "旧训练审计")
    need(all(v is True for v in training_audit["checks"].values()) and training_audit["coverage"]["unique"] == 68,
         "旧训练审计未完整通过")
    old_proofs = {(r["id"], r["checkpoint_sha256"]): r for bundle in training_audit["bundles"].values() for r in bundle["models"]}
    cache_proofs = {r["key"]: r for r in training_audit["cache_evidence"]}
    source, old_states, results, proofs = None, {}, {}, []
    summary_cache = {}
    for origin, registry in (("original68", original), ("supplement36", supplement)):
        for row in registry["models"]:
            payload, result, proof = verify_checkpoint(row, mapper, ta, source)
            state = payload["state_dict"]
            if source is None:
                source = {n: state[n].clone() for n in ta.BASE_SHAPES}
            if origin == "original68":
                prior = old_proofs[(row["id"], row["checkpoint_sha256"])]
                for k in ("head_sha256", "frozen_base_sha256", "tensor_sha256", "result_sha256", "result_file_sha256"):
                    A.equal(proof[k], prior[k], "旧训练审计实件." + k)
                need(prior["replayed_sampling_verified"] is True and prior["actual_tensor_hashes_verified"] is True, "旧证明未重放")
                A.equal(result["training"]["exposure"], prior["exposure"], "旧曝光证明")
                need(result["training"]["sampling_fingerprint"] == prior["sampling_fingerprint"], "旧采样证明不符")
                if row["candidate"] == "B2_ORTH":
                    old_states[row["id"]] = state
            elif row["candidate"] == "B2_ORTH":
                need(all(torch.equal(state[n], old_states[row["id"]][n]) for n in state), "重复B2真实tensor不一致")
                A.equal(sampling(result), sampling(results[("original68", row["id"])]), "重复B2采样不一致")
            elif row["candidate"] == "LF1":
                reference = results[("original68", "LF1_k5_trial1_seed%d" % row["seed"])]
                need(result["run_identity"]["candidate"] == reference["run_identity"]["candidate"]
                    and result["initialization"] == reference["initialization"], "补训LF1的固定配置/同seed初始化改变")
            cache = cache_proofs["k%d_trial%d" % (row["shot"], row["trial"])]
            need(result["training"]["sampling_fingerprint"] == cache["replay_fingerprint_by_seed"][str(row["seed"])], "采样指纹与已重放cache证明不符")
            for field in ("cache_identity_sha256", "source_head_file_sha256"):
                need(row[field] == cache[field], "cache证明身份不同")
            need(result["run_identity"]["cache_sha256"] == cache["cache_sha256"], "cache实件hash不同")
            path = Path(proof["verified_local_path"]).parent
            if path not in summary_cache:
                summary, sb = read_input(path / "training_summary.json")
                reg, regb = read_input(path / "models.json")
                A.self_hash(summary, "summary_sha256", "training summary")
                A.self_hash(reg, "manifest_sha256", "training registry")
                need(summary["schema"] == "cross_domain_confirmation_summary_v1" and summary["status"] == "complete"
                    and summary["completed"] == summary["total"] == len(reg["models"])
                    and summary["models_manifest_sha256"] == reg["manifest_sha256"] and summary["models_file_sha256"] == regb["file_sha256"]
                    and summary["query_gt_used"] is False and summary["support_scoring_used"] is False, "训练summary身份/完成状态不符")
                ta.all_checks(summary["checks"], ta.SUMMARY_CHECKS, "summary")
                summary_cache[path] = (summary, {r["id"]: r for r in summary["runs"]}, index(reg["models"]), sb)
            summary, runs, registered, sb = summary_cache[path]
            need(registered[A.model_key(row)] == row and result["run_identity"]["binding"] == summary["binding"], "训练summary/result/row不同")
            A.subset(runs[row["id"]], dict(result_sha256=row["result_sha256"], checkpoint_sha256=row["checkpoint_sha256"], steps=row["steps"]), "summary run")
            proof["origin"] = origin
            proofs.append(proof)
            results[(origin, row["id"])] = result
    # Every final comparator uses the same recorded samples and audited cached features.
    for row in rows:
        origin = "supplement36" if A.model_key(row) in supplement_keys("LF1") else "original68"
        base_id = "B2_ORTH_k%d_trial%d_seed%d" % (row["shot"], row["trial"], row["seed"])
        A.equal(sampling(results[(origin, row["id"])]), sampling(results[("original68", base_id)]), "最终模型与B2采样")
    return rows, dict(schema="fixed86_weight_verification_v1", passed=True, checkpoints_checked=104,
        final_models=86, original_rows_preserved=68, new_lf1=18, lf1_total=20,
        duplicate_b2_tensor_exact=18, duplicate_b2_sampling_exact=18, source4_tensor_exact=True,
        source4_reference="实际原B2四张量，与已通过旧训练审计的逐tensor SHA和冻结源hash核验；所有104头逐torch.equal",
        sampling_scope="比较真实训练result的指纹/曝光/中间采样记录及旧审计重放指纹；未重读support cache或GT",
        model_proofs=proofs, training_summaries=[b for _, _, _, b in summary_cache.values()],
        cpu_torch=str(torch.__version__), training_executed=False, inference_executed=False, query_gt_read=False)


def validate_numerical_runtime(binding, mapper):
    """Exact predcode04 binding; data-only validation, never imports CUDA/runtime."""
    A.subset(binding, dict(schema="fixed_spconv_prediction_binding_v1", execution_variant=RUNTIME_VARIANT), "numerical_runtime")
    paths = {}
    for name, hash_field in (("runtime_module", "sha256"), ("policy", "file_sha256"), ("validation", "file_sha256")):
        item = binding[name]
        paths[name] = mapper.resolve(item["path"])
        need(file_hash(paths[name]) == A.sha(item[hash_field], name), "数值实件字节改变: " + name)
    policy, _ = read_input(paths["policy"])
    validation, _ = read_input(paths["validation"])
    A.self_hash(policy, "policy_sha256", "policy")
    A.self_hash(validation, "report_sha256", "numerical validation")
    need(policy["schema"] == "spconv_fixed_algorithm_policy_v1" and policy["policy_sha256"] == binding["policy"]["canonical_sha256"], "policy身份不同")
    A.subset(validation, dict(schema="fixed_spconv_numerical_validation_v1", status="passed", passed=True, execution_variant=RUNTIME_VARIANT,
        validator_source_sha256=NUMERICAL_VALIDATOR_SHA,
        runtime_source_sha256=binding["runtime_module"]["sha256"], policy_sha256=policy["policy_sha256"],
        report_sha256=binding["validation"]["report_sha256"]), "numerical validation")
    need(set(validation.get("checks", {})) == set(CHECKS) and all(validation["checks"][k] is True for k in CHECKS),
         "必须完整14项真实数值验证通过")
    validate_source_binding(validation.get("source_binding"))
    source = validation["source_binding"]
    need(validation["scenes"] == source["scenes"], "验收场景顺序不同")
    identity = binding["runtime_identity"]
    A.equal(identity, validation["runtime_identity"], "runtime identity")
    need(digest(identity) == binding["runtime_identity_sha256"] == validation["runtime_identity_sha256"], "runtime静态hash不同")
    A.subset(identity, dict(execution_variant=RUNTIME_VARIANT, runtime_source_sha256=binding["runtime_module"]["sha256"],
        policy_sha256=policy["policy_sha256"], synthetic_cpu_backend=False), "runtime identity")
    need(binding["static_library_sha256"] == digest(identity["installed_library"]) == validation["static_library_sha256"], "稀疏库静态hash不同")
    modules = identity["installed_library"]["modules"]
    need(isinstance(modules, dict) and modules, "缺稀疏库源码身份")
    for item in modules.values():
        A.sha(item["sha256"], "installed library")
        need(absolute(item["path"]), "库路径不绝对")
    # CPU-local audit verifies their signed static identity. Production predictor
    # checks the actual installed module bytes on the execution host.
    evidence = validation.get("evidence_reports", [])
    need(isinstance(evidence, list) and len(evidence) == 2, "必须恰好两个fresh process证据")
    seen, reports = set(), []
    for item in evidence:
        need(set(item) == {"path", "file_sha256", "report_sha256", "process", "source_binding_sha256", "runtime_identity_sha256"}, "证据字段合同改变")
        path = mapper.resolve(item["path"])
        need(str(path) not in seen, "重复数值证据文件")
        seen.add(str(path))
        report, rb = read_input(path)
        need(rb["file_sha256"] == item["file_sha256"], "数值证据字节改变")
        A.self_hash(report, "report_sha256", "numerical evidence")
        A.subset(report, dict(schema="fixed_spconv_multiscene_probe_v1", status="complete", complete=True,
            query_gt_loaded=False, report_sha256=item["report_sha256"], source_binding=source,
            source_binding_sha256=digest(source), runtime_identity=identity, runtime_identity_sha256=binding["runtime_identity_sha256"],
            process=item["process"], validation_reference_registry=validation["validation_reference_registry"]), "probe")
        need(item["source_binding_sha256"] == digest(source) and item["runtime_identity_sha256"] == binding["runtime_identity_sha256"], "evidence source/runtime hash不同")
        need(report["scene_ids"] == source["scenes"] and len(report["scenes"]) == 3, "probe须三完整scene")
        reports.append(report)
    pa, pb = (r["process"] for r in reports)
    need(pa["pid"] != pb["pid"] and pa["uuid"] != pb["uuid"] and pa["started_unix"] != pb["started_unix"]
        and pa["host"] == pb["host"], "不是同机两独立fresh process")
    comparison = validation["scene_comparisons"]
    need(len(comparison) == 3, "三scene comparison缺失")
    for i, row in enumerate(comparison):
        need(row["scene"] == source["scenes"][i] and row["scene_index"] == i and row["geometry_sha256"] == source["geometry_sha256"][row["scene"]], "scene comparison身份不同")
        need(type(row["fragment_count"]) is int and row["fragment_count"] > 0 and len(row["fragment_comparisons"]) == row["fragment_count"], "fragment覆盖缺失")
        need(row["raw_mismatches_cross_process"] == 0 and all(row[k] is True for k in ("feature_sample_arrays_exact", "raw_predictions_within_process_exact", "raw_predictions_cross_process_exact")), "scene存在数值差异")
        for j, fragment in enumerate(row["fragment_comparisons"], 1):
            need(fragment["fragment"] == j and all(fragment[k] is True for k in ("source_repeat_exact", "source_cross_process_exact", "source_base_exact", "direct_shared_exact", "head_logits_cross_process_exact", "softmax_cross_process_exact")), "fragment存在数值差异/遗漏")
    pkeys = [digest(e["policy_key"]) for e in policy["entries"]]
    need(len(pkeys) == len(set(pkeys)) and set(pkeys) == {digest(k) for k in identity["policy_keys"]}
        and all(e["splitk"] == 1 and e["descriptor_repr"] for e in policy["entries"]), "policy key/descriptor不符")
    return validation


def validate_source_binding(source):
    need(isinstance(source, dict) and set(source) == SOURCE_FIELDS, "source_binding必须符合真实probe精确字段合同")
    A.subset(source, dict(source_checkpoint_sha256=A.SOURCE_SHA, source_config_sha256=CONFIG_SHA,
        source_state_sha256=SOURCE_STATE_SHA, source_backbone_sha256=BACKBONE_SHA,
        protocol_sha256=A.PROTOCOL_SHA, feature_seed=20261106), "source_binding")
    for key, value in source.items():
        if key.endswith("sha256") and isinstance(value, str):
            A.sha(value, "source_binding." + key)
    need(absolute(source["target_root"]), "target_root须为绝对定位路径")
    for key in ("live_source_sha256", "loaded_pointcept_modules_sha256"):
        need(isinstance(source[key], dict) and source[key], "缺源代码静态身份: " + key)
        for path, token in source[key].items():
            need(absolute(path), "源代码身份路径不绝对")
            A.sha(token, key + "." + path)
    scenes = source["scenes"]
    need(isinstance(scenes, list) and len(scenes) == len(set(scenes)) == 3
        and all(isinstance(s, str) and A.re.fullmatch(r"[0-9a-f]{10}", s) for s in scenes), "验收须固定前三scene")
    need(set(source["geometry_sha256"]) == set(scenes), "几何hash覆盖不同")
    for record in source["geometry_sha256"].values():
        need(set(record) == {"coord", "color", "normal"}, "geometry只能绑定三种geometry")
        for name, token in record.items():
            A.sha(token, "geometry." + name)
    return source


def validate_reference(validation, registry, original_binding):
    reference = validation["validation_reference_registry"]
    need(set(reference) == {"registry_sha256", "registry_file_sha256", "model_count", "target_model_id", "target_checkpoint_sha256", "target_head_sha256"}, "reference字段不符")
    A.subset(reference, dict(model_count=68, registry_sha256=original_binding["canonical_full_sha256"],
        registry_file_sha256=original_binding["file_sha256"], target_model_id="B2_ORTH_k5_trial1_seed20261106"), "validation reference")
    target = next((r for r in registry["models"] if r["id"] == reference["target_model_id"]), None)
    need(target is not None and target["candidate"] == "B2_ORTH" and target["checkpoint_sha256"] == reference["target_checkpoint_sha256"]
        and target["head_sha256"] == reference["target_head_sha256"], "86未保留验收参考B2权重")
    source = validation["source_binding"]
    need(source["frozen_base_sha256"] == registry["frozen_base_sha256"]
        and all(r["source_head_file_sha256"] == source["source_head_file_sha256"] for r in registry["models"]), "验收源头与86不同")


def make_numerical_binding(args, mapper):
    policy, pb = read_input(args.policy)
    validation, vb = read_input(args.numerical_validation)
    def execution(local, explicit):
        value = explicit or str(Path(local).resolve())
        need(absolute(value), "执行路径必须绝对")
        return value
    binding = dict(schema="fixed_spconv_prediction_binding_v1", execution_variant=RUNTIME_VARIANT,
        runtime_module=dict(path=execution(args.runtime_module, args.runtime_execution_path), sha256=file_hash(args.runtime_module)),
        policy=dict(path=execution(args.policy, args.policy_execution_path), file_sha256=pb["file_sha256"], canonical_sha256=policy["policy_sha256"]),
        validation=dict(path=execution(args.numerical_validation, args.validation_execution_path), file_sha256=vb["file_sha256"], report_sha256=validation["report_sha256"]),
        runtime_identity=validation["runtime_identity"], runtime_identity_sha256=validation["runtime_identity_sha256"],
        static_library_sha256=digest(validation["runtime_identity"]["installed_library"]))
    validate_numerical_runtime(binding, mapper)
    return binding


def build(args):
    mapper = PathMap(args.path_map)
    inputs = {}
    values = {}
    for name in ("original_registry", "supplement_registry", "merge_checks", "training_audit"):
        values[name], inputs[name] = read_input(getattr(args, name))
    rows, proof = verify_weights(values["original_registry"], values["supplement_registry"], values["merge_checks"], values["training_audit"], mapper)
    if args.validate_weights_only:
        report = dict(schema="fixed86_weights_only_result_v1", passed=True, production_registry_written=False,
            inputs=inputs, weight_verification=proof, builder_sha256=file_hash(__file__), reused_code_sha256=FROZEN_CODE,
            verification_sha256=digest(proof), numerical_runtime_verified=False,
            limitation="仅CPU验证已训练权重和采样记录；不是production86 registry，不代表新数值版本GPU验收通过。")
        report["audit_sha256"] = digest(report)
        if args.weights_audit_out:
            A.atomic_output(args.weights_audit_out, report)
        return dict(passed=True, production_registry_written=False, checkpoints_checked=104, final_models=86,
            duplicate_b2_tensor_exact=18, duplicate_b2_sampling_exact=18, source4_tensor_exact=True,
            verification_sha256=report["verification_sha256"], audit_sha256=report["audit_sha256"],
            output=None if not args.weights_audit_out else str(Path(args.weights_audit_out).resolve()))
    need(args.out and args.policy and args.runtime_module and args.numerical_validation, "正式build需--out/--policy/--runtime-module/--numerical-validation")
    binding = make_numerical_binding(args, mapper)
    original = values["original_registry"]
    result = {k: deepcopy(original[k]) for k in ("schema", "status", "protocol_sha256", "source_checkpoint_sha256", "feature_seed", "frozen_base_sha256")}
    result.update(models=rows, selection=DISCLOSURE, fixed86=dict(schema="fixed86_registry_provenance_v1",
        inputs=inputs, original68_query_seen=True, lf1_post_query=True, primary_preregistered_candidates=["B2_ORTH", "LF0", "LF01"],
        post_query_model_ids=[r["id"] for r in rows if r["candidate"] == "LF1"], numerical_runtime=binding,
        prediction_execution_variant=PREDICTION_VARIANT, source_binding=read_input(args.numerical_validation)[0]["source_binding"],
        training_weights_unchanged=True, original_rows_sha256=digest(original["models"]),
        weight_verification=proof, builder_sha256=file_hash(__file__), reused_code_sha256=FROZEN_CODE, disclosure=DISCLOSURE))
    result["manifest_sha256"] = digest(result)
    validate_rows(result)
    validate_reference(read_input(args.numerical_validation)[0], result, inputs["original_registry"])
    A.atomic_output(args.out, result)
    return dict(passed=True, models=86, checkpoint_files_verified=104, output=str(Path(args.out).resolve()),
        manifest_sha256=result["manifest_sha256"], numerical_runtime_sha256=digest(binding))


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder) / "artifact"
        p.write_bytes(b"test")
        mapping = PathMap(["/execution/root=" + folder])
        need(mapping.resolve("/execution/root/artifact") == p.resolve(), "mapping test")
        for path in ("/execution/root/../artifact", "/execution/root2/artifact", "/execution/root/missing"):
            try:
                mapping.resolve(path)
            except ValueError:
                pass
            else:
                raise AssertionError("bad mapping accepted")
    need(len(expected_keys()) == 86 and len(supplement_keys()) == 36 and len(supplement_keys("LF1")) == 18, "coverage test")
    for value in ({}, dict(schema="fixed_spconv_prediction_binding_v1", execution_variant=RUNTIME_VARIANT)):
        try:
            validate_numerical_runtime(value, PathMap())
        except (KeyError, ValueError, A.AuditError):
            pass
        else:
            raise AssertionError("missing real evidence accepted")
    source = {k: "a"*64 for k in SOURCE_FIELDS if k.endswith("sha256")}
    source.update(source_checkpoint_sha256=A.SOURCE_SHA, source_config_sha256=CONFIG_SHA,
        source_state_sha256=SOURCE_STATE_SHA, source_backbone_sha256=BACKBONE_SHA,
        protocol_sha256=A.PROTOCOL_SHA, feature_seed=20261106, target_root="/synthetic/geometry",
        live_source_sha256={"/synthetic/live.py": "a"*64}, loaded_pointcept_modules_sha256={"/synthetic/pt.py": "b"*64},
        scenes=["%010x" % i for i in range(3)], geometry_sha256={"%010x" % i: {k: "c"*64 for k in ("coord", "color", "normal")} for i in range(3)})
    validate_source_binding(source)
    for mutate in (lambda s: s.pop("source_state_sha256"), lambda s: s.__setitem__("source_checkpoint_sha256", "0"*64),
                   lambda s: s["scenes"].append("0000000000"), lambda s: s["geometry_sha256"]["0000000000"].__setitem__("segment", "d"*64)):
        changed = deepcopy(source)
        mutate(changed)
        try:
            validate_source_binding(changed)
        except (ValueError, A.AuditError):
            pass
        else:
            raise AssertionError("invalid source contract accepted")
    return dict(passed=True, checks=12, scope="CPU路径/精确组合/缺证据拒绝/source最终字段边界；不产生正式数值证据")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original-registry", "supplement-registry", "merge-checks", "training-audit", "policy", "runtime-module",
                 "numerical-validation", "policy-execution-path", "runtime-execution-path", "validation-execution-path", "out", "weights-audit-out"):
        parser.add_argument("--" + name)
    parser.add_argument("--path-map", action="append", default=[])
    parser.add_argument("--validate-weights-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            result = self_test()
        else:
            need(all(getattr(args, n) for n in ("original_registry", "supplement_registry", "merge_checks", "training_audit")), "缺必要输入")
            need(not args.validate_weights_only or args.out is None, "weights-only不得写正式registry")
            result = build(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps(dict(passed=False, error=type(exc).__name__ + ": " + str(exc)), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
