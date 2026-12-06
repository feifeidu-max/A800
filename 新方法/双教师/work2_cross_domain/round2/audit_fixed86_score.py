"""Audit only the separate fixed-numerics 86-model score and produce its tables.

Standard-library CPU arithmetic; never reads query GT, prediction NPZ, geometry
or checkpoint tensors. Reads manifest/scene JSON identities, the actual passed
numerical-validation evidence and registry provenance. Upstream predcode04 must
still prevalidate all 4300 predictions before any GT. Old68 validators unchanged.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = load_file(HERE / "build_fixed86_registry.py", "fixed86_builder_for_audit")
A, need, digest = B.A, B.need, B.digest
ANALYSIS_SHA = "bb44533a67c0e7037a41608b9068554c6e550ffa4622269fd5a729fa5da57726"
need(B.file_hash(HERE / "build_thesis_analysis.py") == ANALYSIS_SHA, "通用逐类/流动函数版本改变")
H = load_file(HERE / "build_thesis_analysis.py", "fixed86_analysis_functions")
COMPARISONS = (("LF0", "B2_ORTH"), ("LF01", "LF0"), ("LF01", "B2_ORTH"),
               ("LF1", "LF0"), ("LF1", "LF01"), ("LF1", "B2_ORTH"))
SCOPE = dict(
    numerical_version="仅shared_source_fixed_spconv_v1的新86完整评分；旧68评分文件保留且不混合，不能直接将跨版本差异解释为方法效果。",
    arithmetic="独立从每模型25×26整数CM重算TP/FP/FN/IoU/7类Base/18类Novel/25类All/HM与全部错误计数。",
    statistics="每个support trial先等权平均两个训练seed，再五trial均值与样本SD(n−1)；同时保留分seed表、全部trial和负差值。",
    registration=B.DISCLOSURE,
    undefined="union=0时IoU=0仍进宏平均；GT或预测分母=0时recall/precision/流动比例=null；任一未定义项使对应汇总未定义，不删项。",
    upstream="不读GT、几何或预测NPZ；4300预测字节/原点覆盖/GT隔离仍由predcode04全量预检。本工具复核score声明与50个scene JSON身份。",
    validation="核实际数值验证文件与两进程证据JSON、源/运行时静态hash。三scene验收不等于全部50scene确定性证明；库实件由执行主机的验证器核验。",
    single_trial="B1/A1/LR0仅k5 trial1双seed，不报告support-trial SD；不把两个seed或点当成独立query样本。",
    selection="不进行候选、checkpoint、阈值或trial选择，不做显著性声明。")


def read_bound(record, mapper):
    path = mapper.resolve(record["path"])
    value, actual = A.read_input(path)
    for field in ("file_sha256", "canonical_full_sha256", "bytes"):
        if field in record:
            A.equal(actual[field], record[field], "输入绑定." + field)
    return value


def registry_gate(registry, mapper):
    keyed = B.validate_rows(registry)
    fixed = registry.get("fixed86", {})
    A.subset(fixed, dict(schema="fixed86_registry_provenance_v1", original68_query_seen=True, lf1_post_query=True,
        training_weights_unchanged=True, prediction_execution_variant=B.PREDICTION_VARIANT,
        primary_preregistered_candidates=["B2_ORTH", "LF0", "LF01"], disclosure=B.DISCLOSURE), "fixed86 provenance")
    expected_post = [r["id"] for r in registry["models"] if r["candidate"] == "LF1"]
    need(fixed["post_query_model_ids"] == expected_post and len(expected_post) == 20, "LF1后验范围必须全20")
    inputs = fixed["inputs"]
    need(set(inputs) == {"original_registry", "supplement_registry", "merge_checks", "training_audit"}, "86来源文件缺失")
    values = {k: read_bound(v, mapper) for k, v in inputs.items()}
    expected_rows = B.merge_rows(values["original_registry"], values["supplement_registry"], values["merge_checks"])
    A.equal(registry["models"], expected_rows, "86原行保留/追加")
    need(fixed["original_rows_sha256"] == digest(expected_rows[:68]), "原68行hash不同")
    audit = values["training_audit"]
    A.self_hash(audit, "audit_sha256", "旧训练审计")
    need(audit["passed"] is True and audit["coverage"]["unique"] == 68, "旧权重审计未通过")
    proof = fixed["weight_verification"]
    A.subset(proof, dict(schema="fixed86_weight_verification_v1", passed=True, checkpoints_checked=104,
        final_models=86, original_rows_preserved=68, new_lf1=18, lf1_total=20, duplicate_b2_tensor_exact=18,
        duplicate_b2_sampling_exact=18, source4_tensor_exact=True, training_executed=False,
        inference_executed=False, query_gt_read=False), "104权重证明")
    expected_proofs = {(origin, r["id"]): r for origin, reg in (("original68", values["original_registry"]),
        ("supplement36", values["supplement_registry"])) for r in reg["models"]}
    proofs = A.index_rows(proof["model_proofs"], lambda r: (r["origin"], r["id"]), "104逐模型证明")
    need(set(proofs) == set(expected_proofs), "104证明覆盖不完整")
    base_tensors = None
    for key, row in expected_proofs.items():
        p = proofs[key]
        A.subset(p, {k: row[k] for k in ("id", "checkpoint", "checkpoint_sha256", "head_sha256", "frozen_base_sha256", "result_sha256")}, "权重证明身份")
        for k in ("sampling_sha256", "result_file_sha256"):
            A.sha(p[k], "权重证明." + k)
        base_names = {"base_proto", "classifier.0.weight", "classifier.2.weight", "classifier.4.weight"}
        novel_names = {"novel_classifier.weight", "novel_classifier.bias"} if row["head_type"] == "linear" else {
            "novel_proto", "classifier_n.0.weight", "classifier_n.2.weight", "classifier_n.4.weight"}
        need(set(p["tensor_sha256"]) == base_names | novel_names, "权重证明tensor范围不同")
        for token in p["tensor_sha256"].values():
            A.sha(token, "逐tensor证明")
        actual_base = {n: p["tensor_sha256"][n] for n in base_names}
        need(base_tensors is None or base_tensors == actual_base, "source4逐tensor证明不一致")
        base_tensors = actual_base
        if key[0] == "supplement36" and row["candidate"] == "B2_ORTH":
            prev = proofs[("original68", row["id"])]
            need(p["tensor_sha256"] == prev["tensor_sha256"] and p["sampling_sha256"] == prev["sampling_sha256"], "重复B2证明不一致")
    A.sha(fixed["builder_sha256"], "registry builder")
    need(fixed["reused_code_sha256"] == B.FROZEN_CODE, "registry通用审计版本不同")
    validation = B.validate_numerical_runtime(fixed["numerical_runtime"], mapper)
    A.equal(fixed["source_binding"], validation["source_binding"], "registry source binding")
    B.validate_reference(validation, registry, inputs["original_registry"])
    return keyed, validation


def runtime_state(state, binding, installed, require_calls=True):
    A.self_hash(state, "state_sha256", "runtime state")
    A.subset(state, dict(installed=installed, poisoned=False, failures=[], identity=binding["runtime_identity"],
        identity_sha256=binding["runtime_identity_sha256"]), "runtime state")
    calls = A.integer(state["calls"], "runtime.calls", 1 if require_calls else 0)
    keyed = A.index_rows(state["per_key"], lambda r: digest(r["policy_key"]), "runtime per_key")
    need(set(keyed) == {digest(k) for k in binding["runtime_identity"]["policy_keys"]}, "runtime key覆盖不同")
    for row in keyed.values():
        need(type(row["constructor_candidates"]) is int and row["constructor_candidates"] == 1, "不是单候选运行时")
        count = A.integer(row["calls"], "runtime.key.calls", 1 if require_calls else 0)
        need(count == A.integer(row["cache_verified_calls"], "cache_verified_calls") + A.integer(row["center_only_calls"], "center_only_calls"), "runtime调用计数不守恒")
    need(sum(r["calls"] for r in keyed.values()) == calls, "runtime总调用计数不符")


def manifest_gate(score, registry, registry_binding, manifest, path, validation):
    A.self_hash(manifest, "manifest_sha256", "prediction manifest")
    A.subset(manifest, dict(schema="cross_domain_frozen_predictions_v1", status="complete", query_gt_loaded=False,
        frozen_verified=True, identity_sha256=score["identity_sha256"]), "prediction manifest")
    # score_set binds exact manifest file bytes, not the manifest's canonical self-hash.
    need(B.file_hash(path) == A.sha(score["prediction_manifest_sha256"], "score.prediction_manifest_sha256"),
         "score引用的prediction manifest原文件SHA不同")
    identity = manifest["identity"]
    need(digest(identity) == manifest["identity_sha256"], "prediction identity自hash不同")
    A.equal(identity["registry"], registry, "manifest.registry")
    need(identity["registry_sha256"] == score["registry_sha256"] == digest(registry)
        and identity["registry_file_sha256"] == registry_binding["file_sha256"], "registry文件/canonical链不同")
    binding = registry["fixed86"]["numerical_runtime"]
    A.equal(score["numerical_runtime"], identity["numerical_runtime"], "score numerical_runtime不得猜测")
    A.equal(identity["numerical_runtime"], binding, "manifest numerical_runtime与86登记不同")
    need(score["execution_variant"] == identity["execution_variant"] == B.PREDICTION_VARIANT, "拒绝旧数值版本评分")
    A.equal(score["numerical_implementation"], identity["numerics"], "数值路径不同")
    need(identity["numerics"]["head_chunk_points"] == 4096 and identity["numerics"]["columns"] == 30, "4096/30列协议变动")
    A.equal(score["gate"], identity["gate"], "旧gate绑定不同")
    A.subset(identity["gate"], dict(source_geometry_verified=True, new_methods_verified_by_old_gate=False,
        fixed_numerical_runtime_verified_by_old_gate=False), "旧gate只证源与geometry")
    registration, source = identity["registration"], validation["source_binding"]
    A.self_hash(registration, "manifest_sha256", "registration")
    expected = dict(source_checkpoint_sha256=registry["source_checkpoint_sha256"], source_config_sha256=B.CONFIG_SHA,
        source_state_sha256=identity["source_state_sha256"], source_backbone_sha256=identity["source_backbone_sha256"],
        source_head_file_sha256=identity["head_binding"]["source_head_sha256"], frozen_base_sha256=registry["frozen_base_sha256"],
        protocol_sha256=registry["protocol_sha256"], protocol_file_sha256=identity["protocol_file_sha256"],
        registration_sha256=digest(registration), train_split_sha256=registration["train_split_sha256"],
        val_split_sha256=registration["val_split_sha256"], recipe_sha256=identity["recipe_sha256"],
        feature_seed=registry["feature_seed"], live_gate_report_sha256=identity["gate"]["report_sha256"], scenes=identity["scenes"][:3])
    A.subset(source, expected, "验收源与预测源")
    A.equal(score["sharedforward"], identity["sharedforward"], "sharedforward")
    scenes = identity["scenes"]
    need(len(scenes) == len(set(scenes)) == 50 and [r["scene"] for r in score["scene_counts"]] == scenes, "50scene覆盖/顺序不同")
    need(len(manifest["scenes"]) == 50, "manifest须50scene")
    model_ids = [r["id"] for r in registry["models"]]
    first = None
    marker_bindings = []
    root = Path(path).resolve().parent
    for i, record in enumerate(manifest["scenes"]):
        need(record["scene"] == scenes[i] and record["scene_index"] == i and record["file"] == "scenes/" + scenes[i] + ".complete.json", "scene marker身份不同")
        file = (root / record["file"]).resolve()
        need(root in file.parents, "marker目录越界")
        marker, mb = A.read_input(file)
        need(mb["file_sha256"] == record["sha256"], "scene marker字节改变")
        A.self_hash(marker, "marker_sha256", "scene marker")
        A.subset(marker, dict(schema="cross_domain_frozen_predictions_v1", complete=True, coverage_complete=True,
            query_gt_loaded=False, scene=scenes[i], scene_index=i, identity_sha256=manifest["identity_sha256"], model_ids=model_ids), "scene marker")
        need(set(marker["predictions"]) == set(model_ids) and marker["num_raw_points"] == score["scene_counts"][i]["raw_points"], "scene模型/原点计数不同")
        for mid, prediction in marker["predictions"].items():
            need(prediction["file"] == "predictions/" + scenes[i] + "/" + mid + ".rawint64.npz", "prediction相对路径改变")
            A.sha(prediction["sha256"], "prediction SHA声明")
        runtime_state(marker["numerical_runtime_state"], binding, True)
        if i < 3:
            A.equal(marker["geometry_sha256"], source["geometry_sha256"][scenes[i]], "前三scene geometry")
        current = marker["statistics"].get("shared_first_query_check")
        if current is not None and first is None:
            first = current
        marker_bindings.append(mb)
    need(isinstance(first, dict) and first["model_ids"] == model_ids and first["logits_exact"] == {mid: True for mid in model_ids}
        and first["device"] == "cuda:0" and type(first["points"]) is int and 0 < first["points"] <= 4096, "缺首真实query全86共享前向exact验证")
    receipt = manifest["numerical_runtime_final"]
    A.self_hash(receipt, "receipt_sha256", "runtime final receipt")
    A.subset(receipt, dict(schema="fixed_spconv_prediction_runtime_receipt_v1", numerical_runtime=binding,
        installed_in_this_process=True, execution_error=None, cleanup_error=None), "runtime cleanup")
    runtime_state(receipt["before"], binding, True, require_calls=False)
    runtime_state(receipt["after_forward"], binding, True)
    runtime_state(receipt["after_remove"], binding, False)
    need(receipt["before"]["calls"] == 0 and receipt["after_forward"]["calls"] == receipt["after_remove"]["calls"]
        and receipt["after_forward"]["per_key"] == receipt["after_remove"]["per_key"], "清理前后计数不同")
    return marker_bindings


def arithmetic(score, registry):
    """Independent of the scorer; reuse only the frozen independent CM auditor."""
    registered = B.validate_rows(registry)
    A.self_hash(score, "report_sha256", "score")
    A.subset(score, dict(schema="cross_domain_frozen_head_scores_v1", status="complete", protocol_sha256=A.PROTOCOL_SHA,
        registry_sha256=digest(registry), completed_original_scenes=50, predictions_prevalidated=4300), "score")
    for k in ("identity_sha256", "prediction_manifest_sha256"):
        A.sha(score[k], "score." + k)
    counts = {k: A.integer(score[k], "score." + k) for k in ("raw_points", "valid_gt_points", "ignored_gt_points")}
    need(counts["raw_points"] == counts["valid_gt_points"] + counts["ignored_gt_points"], "全局raw/valid/ignore不守恒")
    scene_counts = score["scene_counts"]
    need(isinstance(scene_counts, list) and len(scene_counts) == 50, "须50scene计数")
    names = set()
    for i, s in enumerate(scene_counts):
        need(type(s["scene_index"]) is int and s["scene_index"] == i and A.re.fullmatch(r"[0-9a-f]{10}", s["scene"])
            and s["scene"] not in names, "scene id/顺序重复")
        names.add(s["scene"])
        for k in counts:
            A.integer(s[k], "scene." + k)
        need(s["raw_points"] == s["valid_gt_points"] + s["ignored_gt_points"], "scene raw/valid/ignore不守恒")
    need(all(sum(s[k] for s in scene_counts) == v for k, v in counts.items()), "scene计数和不符")
    scored = A.index_rows(score["models"], lambda r: r["id"], "score.models")
    need(set(scored) == {r["id"] for r in registered.values()}, "score不完整86")
    calculated, support = [], None
    for row in registry["models"]:
        reported = scored[row["id"]]
        A.subset(reported, row, "score model identity")
        computed = A.recompute_cm(reported["confusion_25x26"])
        for field in ("metrics_percent", "per_class", "error_counts"):
            A.equal(reported[field], computed[field], row["id"] + "." + field)
        current = [c["gt_points"] for c in computed["per_class"]]
        need(sum(current) == counts["valid_gt_points"] and (support is None or support == current), "跨模型GT分母不同")
        support = current
        for field, value in counts.items():
            if field in reported:
                A.equal(reported[field], value, row["id"] + "." + field)
        calculated.append(dict(row, confusion_25x26=reported["confusion_25x26"], **computed))
    pairs, stability = A.score_pairs(calculated)
    summary_keys = ("candidate", "baseline_candidate", "role", "shot", "seed")
    A.compare_rows(score["trial_summaries"], A.score_trial_summaries(calculated, "metrics_percent"), summary_keys, "trial_summaries")
    A.compare_rows(score["paired_per_trial"], pairs, ("id",), "paired_per_trial")
    A.compare_rows(score["paired_trial_summaries"], A.score_trial_summaries(pairs, "gain_pp"), summary_keys, "paired_trial_summaries")
    A.compare_rows(score["two_training_seed_stability"], stability, ("candidate", "baseline_candidate", "role", "shot", "trial"), "two_seed_stability")
    A.subset(score["selection"], dict(performed=False, continuation_gate_0_3_applied=False), "selection")
    need(isinstance(score["query_history"], str) and score["query_history"], "缺query历史")
    return calculated, dict(models_checked=86, predictions_prevalidated_claim=4300, original_scenes=50,
        counts=counts, shared_class_gt_points=support, score_derived_tables_recomputed=True,
        float_absolute_tolerance=A.ABS_TOL, float_relative_tolerance=A.REL_TOL)


def ratio(a, b):
    return a / b * 100 if b else None


def phase(candidate):
    return "post_query" if candidate == "LF1" else "preregistered_primary" if candidate in B.MAIN else "original_single_trial_ablation"


def raw_model(row):
    raw = H.raw_model(row)
    raw.update(analysis_phase=phase(row["candidate"]), confusion_25x26=row["confusion_25x26"], error_counts=row["error_counts"])
    for c in raw["classes"]:
        c.update(recall_percent=ratio(c["TP"], c["gt_points"]), precision_percent=ratio(c["TP"], c["predicted_points"]))
    raw["group_recognition"] = {}
    for group in ("base", "novel"):
        selected = [c for c in raw["classes"] if c["group"] == group]
        raw["group_recognition"][group] = dict(
            macro_recall_percent=H.summary([c["recall_percent"] for c in selected])["mean"],
            micro_recall_percent=ratio(sum(c["TP"] for c in selected), sum(c["gt_points"] for c in selected)),
            micro_precision_percent=ratio(sum(c["TP"] for c in selected), sum(c["predicted_points"] for c in selected)))
    return raw


def aggregate(values, trials):
    need(set(values) == {(t, s) for t in trials for s in B.SEEDS}, "统计组trial/seed不完整")
    if tuple(trials) == B.TRIALS:
        return H.two_level(values)
    pair = [values[(trials[0], s)] for s in B.SEEDS]
    return dict(trials=[dict(trial=trials[0], seed_values={str(s): values[(trials[0], s)] for s in B.SEEDS}, seed_mean=H.summary(pair)["mean"])],
        across_trials=H.summary([H.summary(pair)["mean"]]), aggregation="single support trial; two-seed mean only; no support-trial SD")


def build_tables(rows, bindings, numerical_runtime):
    raw = [raw_model(r) for r in rows]
    lookup = {A.model_key(r): r for r in raw}
    need(set(lookup) == B.expected_keys(), "tables必须完整86")
    summaries, per_seed, classes, flows, recognition = [], [], [], [], []
    for candidate in B.MAIN + B.EXTRA:
        for shot in (B.SHOTS if candidate in B.MAIN else (5,)):
            trials = B.TRIALS if candidate in B.MAIN else (1,)
            selected = {(t, s): lookup[(candidate, shot, t, s)] for t in trials for s in B.SEEDS}
            base = dict(candidate=candidate, shot=shot, analysis_phase=phase(candidate), n_support_trials=len(trials))
            summaries.append(dict(base, metrics={m: aggregate({k: r["metrics_percent"][m] for k, r in selected.items()}, trials) for m in A.METRICS}))
            for seed in B.SEEDS:
                per_seed.append(dict(base, seed=seed, trials=list(trials), metrics={m: H.summary([
                    selected[(t, seed)]["metrics_percent"][m] for t in trials]) for m in A.METRICS}))
            if candidate not in B.MAIN:
                continue
            for i in range(25):
                classes.append(dict(base, evaluation_id=i, name=A.CLASSES[i], name_zh=H.CLASS_ZH[i],
                    **{m: aggregate({k: r["classes"][i][m] for k, r in selected.items()}, trials)
                       for m in ("iou_percent", "recall_percent", "precision_percent")}))
            for group in ("base", "novel"):
                flows.append(dict(base, gt_group=group,
                    denominator_gt_points=aggregate({k: r["flows"][group]["denominator_gt_points"] for k, r in selected.items()}, trials),
                    **{metric: {part: aggregate({k: r["flows"][group][metric][part] for k, r in selected.items()}, trials)
                       for part in H.FLOW_KEYS} for metric in ("counts", "percent")}))
                recognition.append(dict(base, gt_group=group, **{m: aggregate({k: r["group_recognition"][group][m]
                    for k, r in selected.items()}, trials) for m in ("macro_recall_percent", "micro_recall_percent", "micro_precision_percent")}))
    comparisons, class_deltas = [], []
    for method, baseline in COMPARISONS:
        for shot in B.SHOTS:
            selected = {(t, s): (lookup[(method, shot, t, s)], lookup[(baseline, shot, t, s)]) for t in B.TRIALS for s in B.SEEDS}
            need(all(a["cache_identity_sha256"] == b["cache_identity_sha256"] for a, b in selected.values()), "固定比较cache不同")
            fields = dict(method=method, baseline=baseline, shot=shot,
                analysis_phase="post_query" if method == "LF1" else "preregistered_primary")
            deltas = {m: {k: a["metrics_percent"][m] - b["metrics_percent"][m] for k, (a, b) in selected.items()} for m in A.METRICS}
            comparisons.append(dict(fields, gain_pp={m: H.two_level(v) for m, v in deltas.items()},
                per_seed=[dict(seed=s, metrics={m: H.summary([deltas[m][(t, s)] for t in B.TRIALS]) for m in A.METRICS}) for s in B.SEEDS],
                positive_HM_trial_means=sum(sum(deltas["hm"][(t, s)] for s in B.SEEDS) > 0 for t in B.TRIALS),
                positive_HM_seed_pairs=sum(v > 0 for v in deltas["hm"].values())))
            for i in range(25):
                class_deltas.append(dict(fields, evaluation_id=i, name_zh=H.CLASS_ZH[i],
                    iou_delta_pp=H.two_level({k: a["classes"][i]["iou_percent"] - b["classes"][i]["iou_percent"] for k, (a, b) in selected.items()})))
    tables = dict(schema="fixed86_score_tables_v1", status="complete", inputs=bindings, numerical_runtime=numerical_runtime,
        prediction_execution_variant=B.PREDICTION_VARIANT, scope=SCOPE, class_order=list(A.CLASSES),
        raw_models=raw, primary_preregistered=[s for s in summaries if s["analysis_phase"] == "preregistered_primary"],
        lf1_post_query=[s for s in summaries if s["analysis_phase"] == "post_query"],
        single_trial_extras=[s for s in summaries if s["analysis_phase"] == "original_single_trial_ablation"],
        per_seed=per_seed, comparisons=comparisons, per_class=classes, class_deltas=class_deltas,
        gt_group_flows=flows, group_recognition=recognition, candidate_selection_performed=False, negative_trials_retained=True)
    tables["tables_sha256"] = digest(tables)
    return tables


def verify_tables(tables, rows):
    """Second arithmetic route: statistics.stdev and direct paired trial means."""
    import statistics
    A.self_hash(tables, "tables_sha256", "tables")
    lookup = {A.model_key(r): r for r in rows}
    need(len(tables["raw_models"]) == 86 and len(tables["primary_preregistered"]) == 6 and len(tables["lf1_post_query"]) == 2
        and len(tables["single_trial_extras"]) == 3 and len(tables["per_seed"]) == 22
        and len(tables["per_class"]) == 200 and len(tables["class_deltas"]) == 300 and len(tables["gt_group_flows"]) == 16,
        "table覆盖不完整")
    need({(r["method"], r["baseline"], r["shot"]) for r in tables["comparisons"]} == {(m, b, k) for m, b in COMPARISONS for k in B.SHOTS}
        and len(tables["comparisons"]) == 12, "固定6×2比较不完整")
    for row in tables["primary_preregistered"] + tables["lf1_post_query"] + tables["single_trial_extras"]:
        trials = B.TRIALS if row["candidate"] in B.MAIN else (1,)
        need(row["analysis_phase"] == phase(row["candidate"]), "后验身份混入主表")
        for metric in A.METRICS:
            values = [sum(lookup[(row["candidate"], row["shot"], t, s)]["metrics_percent"][metric] for s in B.SEEDS)/2 for t in trials]
            reported = row["metrics"][metric]["across_trials"]
            A.equal(reported["values"], values, "table逐trial均值")
            A.equal(reported["mean"], statistics.mean(values), "table均值")
            A.equal(reported["sample_std"], statistics.stdev(values) if len(values)>1 else None, "table样本SD")
    for row in tables["comparisons"]:
        need(row["analysis_phase"] == ("post_query" if row["method"] == "LF1" else "preregistered_primary"), "比较后验身份不符")
        for metric in A.METRICS:
            v = [sum(lookup[(row["method"], row["shot"], t, s)]["metrics_percent"][metric] -
                lookup[(row["baseline"], row["shot"], t, s)]["metrics_percent"][metric] for s in B.SEEDS)/2 for t in B.TRIALS]
            stat = row["gain_pp"][metric]["across_trials"]
            A.equal(stat["values"], v, "comparison全部trial")
            A.equal(stat["mean"], statistics.mean(v), "comparison均值")
            A.equal(stat["sample_std"], statistics.stdev(v), "comparison样本SD")
    return dict(table_coverage_checked=True, trial_seed_aggregation_independently_rechecked=True,
                fixed_comparisons=12, preregistered_primary_rows=6, post_query_lf1_rows=2)


def fmt(value):
    return "未定义" if value is None else "%.4f" % value


def stat(value):
    return fmt(value["mean"]) + (" ± " + fmt(value["sample_std"]) if value["sample_std"] is not None else "（单trial）")


def markdown(tables):
    lines = ["# 固定数值版本86模型统一重评", "", B.DISCLOSURE, "", "仅本次新数值版本；所有指标单位为%，差值为百分点。", "",
        "评分原文件SHA256：`" + tables["inputs"]["score"]["file_sha256"] + "`", "",
        "固定策略canonical SHA256：`" + tables["numerical_runtime"]["policy"]["canonical_sha256"] + "`", ""]
    for title, key in (("主三方案（预登记身份保留）", "primary_preregistered"), ("LF1后验机制补证", "lf1_post_query"), ("原单trial消融", "single_trial_extras")):
        lines += ["## " + title, "", "| 方案 | shot | Base | Novel | All | HM |", "|---|---:|---:|---:|---:|---:|"]
        for r in tables[key]:
            lines.append("| %s | %d | %s |" % (r["candidate"], r["shot"], " | ".join(stat(r["metrics"][m]["across_trials"]) for m in A.METRICS)))
        lines.append("")
    lines += ["## 固定六组配对比较", "", "每trial先求两个seed的配对差均值，再按五trial汇总；所有负值保留。LF1比较均为后验。", "",
        "| 比较 | shot | 身份 | ΔBase | ΔNovel | ΔAll | ΔHM | 五trial ΔHM |", "|---|---:|---|---:|---:|---:|---:|---|"]
    for r in tables["comparisons"]:
        lines.append("| %s − %s | %d | %s | %s | %s |" % (r["method"], r["baseline"], r["shot"],
            "后验" if r["analysis_phase"] == "post_query" else "原预登记", " | ".join(stat(r["gain_pp"][m]["across_trials"]) for m in A.METRICS),
            "、".join(fmt(v) for v in r["gain_pp"]["hm"]["across_trials"]["values"])))
    lines += ["", "## 固定训练seed分别汇总", "", "每个seed独立按五support trial统计，额外三方案只有一个trial。", "",
        "| 方案 | shot | seed | Base | Novel | All | HM |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in tables["per_seed"]:
        lines.append("| %s | %d | %d | %s |" % (r["candidate"], r["shot"], r["seed"], " | ".join(stat(r["metrics"][m]) for m in A.METRICS)))
    lines += ["", "## 逐类IoU与召回", "", "各项均为先seed后trial的均值±样本SD；未定义分母保持null。", "",
        "| 方案 | shot | 类别 | IoU | 召回 | 精确率 |", "|---|---:|---|---:|---:|---:|"]
    for r in tables["per_class"]:
        lines.append("| %s | %d | %s | %s |" % (r["candidate"], r["shot"], r["name_zh"], " | ".join(stat(r[m]["across_trials"]) for m in ("iou_percent", "recall_percent", "precision_percent"))))
    lines += ["", "## GT组流动比例", "", "分母为对应真实base/novel点数，四项互斥且计数守恒。原始整数计数在tables.json逐模型完整保存。", "",
        "| 方案 | shot | GT组 | 正确 | 同组错 | 跨组错 | 源私有 |", "|---|---:|---|---:|---:|---:|---:|"]
    for r in tables["gt_group_flows"]:
        lines.append("| %s | %d | %s | %s |" % (r["candidate"], r["shot"], "共同基类" if r["gt_group"] == "base" else "新类",
            " | ".join(stat(r["percent"][m]["across_trials"]) for m in H.FLOW_KEYS)))
    lines += ["", "## 口径与边界", ""] + ["- " + value for value in SCOPE.values()]
    return "\n".join(lines) + "\n"


def audit_files(args):
    values, bindings = {}, {}
    for name in ("score", "registry", "prediction_manifest"):
        values[name], bindings[name] = A.read_input(getattr(args, name))
    mapper = B.PathMap(args.path_map)
    _, validation = registry_gate(values["registry"], mapper)
    markers = manifest_gate(values["score"], values["registry"], bindings["registry"], values["prediction_manifest"], args.prediction_manifest, validation)
    rows, checks = arithmetic(values["score"], values["registry"])
    tables = build_tables(rows, bindings, values["score"]["numerical_runtime"])
    checks.update(verify_tables(tables, rows))
    checks.update(numerical_runtime_actual_pass_verified=True, prediction_manifest_verified=True)
    report = dict(schema="fixed86_score_audit_v1", passed=True, status="complete", inputs=bindings, scope=SCOPE,
        checks=checks, numerical_runtime=values["score"]["numerical_runtime"], marker_files=markers,
        tools_sha256={"audit_fixed86_score.py": B.file_hash(__file__), "build_fixed86_registry.py": B.file_hash(B.__file__),
            "audit_final_score.py": B.FROZEN_CODE["audit_final_score.py"], "build_thesis_analysis.py": ANALYSIS_SHA})
    return report, tables


def publish(args):
    output = Path(args.out).resolve()
    need(not output.exists(), "输出目录必须新建，拒绝覆盖旧score/tables")
    inputs = [Path(p).resolve() for p in (args.score, args.registry, args.prediction_manifest)]
    need(all(output != p and output not in p.parents for p in inputs), "输出不得覆盖输入")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".fixed86-audit-", dir=str(output.parent)))
    try:
        try:
            report, tables = audit_files(args)
            for name, data in (("tables.json", json.dumps(tables, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                               ("固定86统一重评统计.md", markdown(tables))):
                with (staging / name).open("w", encoding="utf-8", newline="\n") as handle:
                    handle.write(data)
            report["outputs"] = {name: dict(file=name, file_sha256=B.file_hash(staging / name)) for name in ("tables.json", "固定86统一重评统计.md")}
            report["outputs"]["tables.json"]["tables_sha256"] = tables["tables_sha256"]
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
            report = dict(schema="fixed86_score_audit_v1", passed=False, status="failed", scope=SCOPE,
                error=type(exc).__name__ + ": " + str(exc), tables_published=False, audit_source_sha256=B.file_hash(__file__))
            for p in staging.iterdir():
                p.unlink()
        report["audit_sha256"] = digest(report)
        (staging / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        need(not output.exists(), "输出在审计期间已存在")
        staging.rename(output)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def self_test():
    """In-memory synthetic arithmetic only; never emits production registry/evidence."""
    checked = 0
    zero = [[0] * 26 for _ in range(25)]
    need(A.recompute_cm(zero)["metrics_percent"] == {k: 0.0 for k in A.METRICS}, "零CM")
    need(H.group_flow(zero, "novel")["percent"]["correct"] is None, "GT零分母")
    need(H.two_level({(t, s): None if (t, s) == (1, B.SEEDS[0]) else 1.0 for t in B.TRIALS for s in B.SEEDS})["across_trials"]["mean"] is None, "不能丢未定义seed")
    checked += 3
    for bad in ([[0] * 25 for _ in range(25)], [[True] * 26 for _ in range(25)], [[-1] * 26 for _ in range(25)]):
        try:
            A.recompute_cm(bad)
        except (ValueError, A.AuditError):
            checked += 1
        else:
            raise AssertionError("非法CM被接受")
    rows = []
    for candidate, shot, trial, seed in sorted(B.expected_keys()):
        cm = [[0] * 26 for _ in range(25)]
        shift = B.MAIN.index(candidate) if candidate in B.MAIN else 4
        for i in range(25):
            cm[i][i] = 30 + trial + (seed % 2) - shift
            cm[i][(i+1) % 25] = 100 - cm[i][i] - 7
            cm[i][25] = 7
        identity = dict(id="%s_k%d_trial%d_seed%d" % (candidate, shot, trial, seed), candidate=candidate, shot=shot, trial=trial,
            seed=seed, role="baseline" if candidate == "B2_ORTH" else "method" if candidate == "LF0" else "ablation",
            head_sha256="a"*64, cache_identity_sha256="b"*64)
        rows.append(dict(identity, confusion_25x26=cm, **A.recompute_cm(cm)))
    tables = build_tables(rows, {}, {})
    verify_tables(tables, rows)
    need(all(r["gain_pp"]["hm"]["across_trials"]["mean"] < 0 for r in tables["comparisons"]), "负trial必须保留")
    need(len(tables["per_class"]) == 200 and len(tables["class_deltas"]) == 300, "逐类覆盖")
    checked += 3
    changed = deepcopy(tables)
    changed["lf1_post_query"][0]["metrics"]["hm"]["across_trials"]["sample_std"] = 0.0
    changed["tables_sha256"] = digest({k: v for k, v in changed.items() if k != "tables_sha256"})
    try:
        verify_tables(changed, rows)
    except (ValueError, A.AuditError):
        checked += 1
    else:
        raise AssertionError("SD损坏未检出")
    try:
        build_tables(rows[:-1], {}, {})
    except ValueError:
        checked += 1
    else:
        raise AssertionError("部分表未拒绝")
    # Complete synthetic86 score contract, entirely in memory. These fixtures do
    # not satisfy the production provenance/numerical gate and are never saved.
    model_rows = []
    for row in rows:
        c, k, t, s = A.model_key(row)
        linear = c in ("LF0", "LF01", "LF1", "LR0")
        model = {n: row[n] for n in ("id", "candidate", "shot", "trial", "seed", "role", "head_sha256", "cache_identity_sha256")}
        model.update(head_type="linear" if linear else "prototype", steps=k*180, checkpoint="/synthetic/" + row["id"] + ".pth",
            checkpoint_sha256="1"*64, frozen_base_sha256="2"*64, initial_head_sha256="3"*64,
            source_head_file_sha256="4"*64, result_sha256="5"*64, registration_sha256="6"*64)
        if linear:
            model["feature_space"] = "residual" if c == "LR0" else "full"
        if c != "B2_ORTH":
            model["baseline_id"] = "B2_ORTH_k%d_trial%d_seed%d" % (k, t, s)
        model_rows.append(model)
    registry = dict(schema="cross_domain_frozen_heads_v1", status="complete", protocol_sha256=A.PROTOCOL_SHA,
        source_checkpoint_sha256=A.SOURCE_SHA, feature_seed=20261106, frozen_base_sha256="2"*64, models=model_rows)
    registry["manifest_sha256"] = digest(registry)
    scored = [dict(m, **{n: r[n] for n in ("confusion_25x26", "metrics_percent", "per_class", "error_counts")}) for m, r in zip(model_rows, rows)]
    pairs, stability = A.score_pairs(scored)
    score = dict(schema="cross_domain_frozen_head_scores_v1", status="complete", protocol_sha256=A.PROTOCOL_SHA,
        registry_sha256=digest(registry), identity_sha256="7"*64, prediction_manifest_sha256="8"*64,
        completed_original_scenes=50, predictions_prevalidated=4300, raw_points=3000, valid_gt_points=2500, ignored_gt_points=500,
        models=scored, scene_counts=[dict(scene="%010x" % i, scene_index=i, raw_points=60, valid_gt_points=50, ignored_gt_points=10) for i in range(50)],
        query_history="synthetic only", selection=dict(performed=False, continuation_gate_0_3_applied=False),
        trial_summaries=A.score_trial_summaries(scored, "metrics_percent"), paired_per_trial=pairs,
        paired_trial_summaries=A.score_trial_summaries(pairs, "gain_pp"), two_training_seed_stability=stability)
    score["report_sha256"] = digest(score)
    arithmetic(score, registry)
    checked += 1
    mutations = (
        lambda s: s["models"][0]["confusion_25x26"][0].__setitem__(25, 8),
        lambda s: s["models"][0]["confusion_25x26"][0].__setitem__(0, True),
        lambda s: s["models"][0]["metrics_percent"].__setitem__("hm", 100.),
        lambda s: s["models"][0]["per_class"][0].__setitem__("false_negative", 0),
        lambda s: s["models"][0]["error_counts"].__setitem__("source_private_predictions_on_valid_gt", 0),
        lambda s: s["models"].pop(),
        lambda s: s.__setitem__("predictions_prevalidated", 3400),
        lambda s: s["scene_counts"][0].__setitem__("ignored_gt_points", 9),
        lambda s: s["trial_summaries"].pop(),
        lambda s: s["paired_per_trial"][0]["gain_pp"].__setitem__("hm", 999.),
        lambda s: s["selection"].__setitem__("performed", True))
    for mutate in mutations:
        altered = deepcopy(score)
        mutate(altered)
        altered["report_sha256"] = digest({k: v for k, v in altered.items() if k != "report_sha256"})
        try:
            arithmetic(altered, registry)
        except (ValueError, KeyError, A.AuditError):
            checked += 1
        else:
            raise AssertionError("CM/score mutation被接受")
    # Production registry gate must reject this synthetic arithmetic fixture.
    try:
        registry_gate(registry, B.PathMap())
    except (ValueError, KeyError, A.AuditError):
        checked += 1
    else:
        raise AssertionError("缺真实provenance数值证据被接受")
    return dict(passed=True, synthetic_only=True, checks=checked, production_evidence_emitted=False)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "registry", "prediction-manifest", "out"):
        parser.add_argument("--" + name)
    parser.add_argument("--path-map", action="append", default=[])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            result = self_test()
        else:
            need(all(getattr(args, k) for k in ("score", "registry", "prediction_manifest", "out")), "缺必要输入")
            result = publish(args)
        print(json.dumps({k: v for k, v in result.items() if k in ("passed", "status", "error", "checks", "synthetic_only", "production_evidence_emitted")}, ensure_ascii=False))
        return 0 if result["passed"] else 1
    except Exception as exc:
        print(json.dumps(dict(passed=False, error=type(exc).__name__ + ": " + str(exc)), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
