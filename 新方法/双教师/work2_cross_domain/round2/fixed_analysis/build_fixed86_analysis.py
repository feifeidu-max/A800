"""固定数值86模型分析。仅CPU，读取独立审计绑定的JSON，不读取GT/预测/权重。

主入口：--score --registry --audit --tables --out
可选：--old-score --old-audit；--plots --font D:/WINDOWS/Fonts/simhei.ttf
所有输出必须进入全新目录；不修改旧68入口、表或图。图表始终待真实数据视觉验收。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROUND2 = HERE.parent
FROZEN = {
    "build_thesis_analysis.py": "bb44533a67c0e7037a41608b9068554c6e550ffa4622269fd5a729fa5da57726",
    "audit_final_score.py": "8a00127188f747e88bafa854f294f203ed5c5e9aeedb17835af05e02c9904817",
    "audit_fixed86_score.py": "9c17ee413ca69a662b1ec16b7e10e76112af81326ecbd3938ad825a238d5de47",
    "build_fixed86_registry.py": "9ca8d69db4bad0632fbdf5a337a25a89fae248aaeb0dbfacec5607f8fac8c53e",
}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_frozen(name):
    import hashlib
    path = ROUND2 / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FROZEN[name]:
        raise ValueError("冻结旧68代码身份改变，拒绝复用：" + name)
    return load_module(path, "fixed_analysis_" + path.stem)


H = load_frozen("build_thesis_analysis.py")
A = load_frozen("audit_final_score.py")
need, canonical, file_sha = H.need, H.canonical, H.file_sha
MAIN = ("B2_ORTH", "LF0", "LF01", "LF1")
EXTRA = ("B1", "A1", "LR0")
SHOTS, TRIALS, SEEDS, METRICS = H.SHOTS, H.TRIALS, H.SEEDS, H.METRICS
PAIRS = (("LF0", "B2_ORTH"), ("LF01", "LF0"), ("LF01", "B2_ORTH"),
         ("LF1", "LF0"), ("LF1", "LF01"), ("LF1", "B2_ORTH"))
VARIANT = "shared_source_fixed_spconv_v1"
RUNTIME_VARIANT = "spconv_fixed_single_descriptor_v1"
FONT = "D:/WINDOWS/Fonts/simhei.ttf"
CLASS_NUMBERS = ("TP", "FP", "FN", "union", "gt_points", "predicted_points", "source_private_errors",
                 "iou_percent", "precision_percent", "recall_percent")
RECOGNITION = ("macro_recall_percent", "micro_recall_percent", "micro_precision_percent")
SCOPE = {
    "输入": "独立audit86实际PASS、完整86模型/50场景/4300预测声明；绑定score、registry、tables原始字节。分析不是第二次独立统计审计。",
    "统计": "指标来自每模型CM，先每support trial等权平均两个训练seed，再五trial均值与样本SD(n−1)。不合并CM重算汇总IoU。",
    "候选身份": "B2_ORTH/LF0/LF01保留原预登记身份；LF0保留support OOF预选身份。LF1在看过旧query后固定anchor=1，仅有限后验机制补证，不能称为原选型优胜者。",
    "后验范围": "LF1全部20模型及全部LF1比较均为后验；固定50场景已见，多个support trial共享query，不是独立query验证。",
    "覆盖": "四候选×两shot×五trial×两seed=80，加B1/A1/LR0的k5/trial1×两seed=6；六固定pairs、全部trial和负值保留。",
    "流动": "按真实base或novel组作分母，正确/同组错/跨组错/源私有互斥且和为分母。base跨组错即base→novel；novel跨组错即novel→base（不含源私有）。",
    "微平均": "novel microprecision=新类对角TP之和/所有有效GT预测成任一新类的点数；microrecall=新类对角TP之和/新类GT点数。新类内部错分类仍计FP和FN，不是仅判断是否进入新类组。",
    "零分母": "类union=0沿协议IoU=0；precision/recall/GT流动分母为0则null。任一seed/trial未定义会向汇总传播，不丢项、不补零。",
    "消融": "B1/A1/LR0只有k5/trial1双seed，不报告support-trial SD。",
    "数值版本": "旧68与新同权重68仅用于数值版本变化对照，逐项保留正负差值；不能将跨数值版本差异解释为方法收益。",
    "边界": "仅读取JSON与本工具源码/显式字体，不访问服务器/GPU，不读取query GT、预测NPZ、几何或checkpoint。4300预测预检由上游执行，实际数值PASS由独立audit86核实。",
    "视觉": "旧布局仅作实现参考；新图须主任务在真实结果生成后统一重新视觉验收。代码测试通过不代表视觉通过。",
}


def expected_keys():
    return {(c, k, t, s) for c in MAIN for k in SHOTS for t in TRIALS for s in SEEDS} | {
        (c, 5, 1, s) for c in EXTRA for s in SEEDS}


def phase(candidate):
    return "post_query" if candidate == "LF1" else "preregistered_primary" if candidate in MAIN else "original_single_trial_ablation"


def phase_zh(candidate):
    return "后验固定anchor=1" if candidate == "LF1" else "support OOF预选" if candidate == "LF0" else "原预登记" if candidate in MAIN else "原单trial消融"


def exact(a, b, label):
    need(canonical(a) == canonical(b), "身份或覆盖不符：" + label)


def binding_equal(record, actual, label):
    need(isinstance(record, dict), "缺文件绑定：" + label)
    for field in ("file_sha256", "canonical_full_sha256", "bytes"):
        exact(record.get(field), actual.get(field), label + "." + field)
    A.sha(record["file_sha256"], label)
    A.sha(record["canonical_full_sha256"], label)
    A.integer(record["bytes"], label + ".bytes", 1)


def indexed(rows, expected, fields, label):
    def getkey(row):
        for field in fields:
            if field in ("shot", "trial", "seed", "evaluation_id"):
                A.integer(row.get(field), label + "." + field)
        return tuple(row[f] for f in fields)
    result = A.index_rows(rows, getkey, label)
    need(set(result) == expected, "组合覆盖不完整：" + label)
    return result


def models_index(rows, keys, label):
    result = indexed(rows, keys, ("candidate", "shot", "trial", "seed"), label)
    A.index_rows(rows, lambda r: r["id"], label + ".id")
    return result


def runtime_gate(binding):
    need(isinstance(binding, dict), "缺实际数值运行时绑定")
    need(binding.get("schema") == "fixed_spconv_prediction_binding_v1" and
         binding.get("execution_variant") == RUNTIME_VARIANT, "错误数值运行时版本")
    for name, hashes in (("runtime_module", ("sha256",)), ("policy", ("file_sha256", "canonical_sha256")),
                         ("validation", ("file_sha256", "report_sha256"))):
        record = binding.get(name, {})
        need(isinstance(record.get("path"), str) and bool(record["path"]), "缺实际数值证据路径：" + name)
        for field in hashes:
            A.sha(record.get(field), name + "." + field)
    identity = binding.get("runtime_identity", {})
    need(identity.get("synthetic_cpu_backend") is False and identity.get("execution_variant") == RUNTIME_VARIANT,
         "拒绝合成或未知runtime身份")
    exact(canonical(identity), binding.get("runtime_identity_sha256"), "runtime identity hash")
    exact(identity.get("runtime_source_sha256"), binding["runtime_module"]["sha256"], "runtime源码")
    exact(identity.get("policy_sha256"), binding["policy"]["canonical_sha256"], "runtime策略")
    library = identity.get("installed_library", {})
    need(bool(library.get("modules")), "缺库静态身份")
    exact(canonical(library), binding.get("static_library_sha256"), "库静态hash")


def check_two_level(value, trials, label):
    need(isinstance(value, dict), "缺统计对象：" + label)
    indexed(value.get("trials"), {(t,) for t in trials}, ("trial",), label)
    need([r["trial"] for r in value["trials"]] == list(trials), "trial顺序改变：" + label)
    means = []
    for row in value["trials"]:
        need(set(row["seed_values"]) == {str(s) for s in SEEDS}, "seed覆盖不完整：" + label)
        mean = H.summary([row["seed_values"][str(s)] for s in SEEDS])["mean"]
        A.equal(row["seed_mean"], mean, label + ".seed_mean")
        means.append(mean)
    A.equal(value["across_trials"], H.summary(means), label + ".across_trials")


def check_nested_statistics(value, trials, label):
    if isinstance(value, dict):
        if "across_trials" in value:
            check_two_level(value, trials, label)
        else:
            for name, child in value.items():
                check_nested_statistics(child, trials, label + "." + name)


def ratio(a, b):
    return a / b * 100 if b else None


def enriched_model(row):
    """复用旧逐模型定义；与audit表相同代码路径，不声称独立第二次审计。"""
    computed = A.recompute_cm(row["confusion_25x26"])
    for field in ("metrics_percent", "per_class", "error_counts"):
        A.equal(row[field], computed[field], row["id"] + "." + field)
    raw = H.raw_model(row)
    raw.update(analysis_phase=phase(row["candidate"]), confusion_25x26=row["confusion_25x26"], error_counts=row["error_counts"])
    for c in raw["classes"]:
        c.update(precision_percent=ratio(c["TP"], c["predicted_points"]), recall_percent=ratio(c["TP"], c["gt_points"]))
    raw["group_recognition"] = {}
    for group in ("base", "novel"):
        chosen = [c for c in raw["classes"] if c["group"] == group]
        raw["group_recognition"][group] = dict(
            macro_recall_percent=H.summary([c["recall_percent"] for c in chosen])["mean"],
            micro_recall_percent=ratio(sum(c["TP"] for c in chosen), sum(c["gt_points"] for c in chosen)),
            micro_precision_percent=ratio(sum(c["TP"] for c in chosen), sum(c["predicted_points"] for c in chosen)))
    return raw


def table_gate(tables, score):
    raw = models_index(tables.get("raw_models"), expected_keys(), "tables.raw_models")
    for row in score["models"]:
        A.equal(raw[H.key(row)], enriched_model(row), "tables原模型." + row["id"])
    specs = {
        "primary_preregistered": ({(c, k) for c in MAIN[:3] for k in SHOTS}, ("candidate", "shot")),
        "lf1_post_query": ({("LF1", k) for k in SHOTS}, ("candidate", "shot")),
        "single_trial_extras": ({(c, 5) for c in EXTRA}, ("candidate", "shot")),
        "per_seed": ({(c, k, s) for c in MAIN + EXTRA for k in (SHOTS if c in MAIN else (5,)) for s in SEEDS}, ("candidate", "shot", "seed")),
        "comparisons": ({(a, b, k) for a, b in PAIRS for k in SHOTS}, ("method", "baseline", "shot")),
        "per_class": ({(c, k, i) for c in MAIN for k in SHOTS for i in range(25)}, ("candidate", "shot", "evaluation_id")),
        "class_deltas": ({(a, b, k, i) for a, b in PAIRS for k in SHOTS for i in range(25)}, ("method", "baseline", "shot", "evaluation_id")),
        "gt_group_flows": ({(c, k, g) for c in MAIN for k in SHOTS for g in ("base", "novel")}, ("candidate", "shot", "gt_group")),
        "group_recognition": ({(c, k, g) for c in MAIN for k in SHOTS for g in ("base", "novel")}, ("candidate", "shot", "gt_group")),
    }
    for name, (keys, fields) in specs.items():
        rows = indexed(tables.get(name), keys, fields, "tables." + name)
        for row in rows.values():
            candidate = row.get("candidate", row.get("method"))
            need(row.get("analysis_phase") == phase(candidate), "后验身份错位：" + name)
            trials = TRIALS if candidate in MAIN else (1,)
            if "candidate" in row:
                exact(row.get("n_support_trials"), len(trials), name + ".n_support_trials")
            check_nested_statistics(row, trials, name)
            if name == "per_seed":
                exact(row["trials"], list(trials), "分seed trial覆盖")
                for metric in METRICS:
                    expected = H.summary([raw[(candidate, row["shot"], t, row["seed"])]["metrics_percent"][metric] for t in trials])
                    A.equal(row["metrics"][metric], expected, "分seed指标")
    for method, baseline in PAIRS:
        for shot in SHOTS:
            for trial in TRIALS:
                for seed in SEEDS:
                    need(raw[(method, shot, trial, seed)]["cache_identity_sha256"] == raw[(baseline, shot, trial, seed)]["cache_identity_sha256"], "配对支持缓存不同")
    need(tables.get("candidate_selection_performed") is False and tables.get("negative_trials_retained") is True, "表选择声明错误")
    exact(tables.get("class_order"), list(H.CLASS_EN), "类别顺序")


def load_verified(score_path, registry_path, audit_path, tables_path):
    values, bindings = {}, {}
    for name, path in (("score", score_path), ("registry", registry_path), ("audit", audit_path), ("tables", tables_path)):
        values[name], bindings[name] = H.read_json(path)
    score, registry, audit, tables = (values[n] for n in ("score", "registry", "audit", "tables"))
    for value, field in ((score, "report_sha256"), (registry, "manifest_sha256"), (audit, "audit_sha256"), (tables, "tables_sha256")):
        H.self_hash(value, field)
    need(audit.get("schema") == "fixed86_score_audit_v1" and audit.get("passed") is True and audit.get("status") == "complete", "必须完整独立audit86 PASS")
    for name in ("score", "registry"):
        binding_equal(audit.get("inputs", {}).get(name), bindings[name], "audit." + name)
        binding_equal(tables.get("inputs", {}).get(name), bindings[name], "tables." + name)
    binding_equal(tables.get("inputs", {}).get("prediction_manifest"), audit.get("inputs", {}).get("prediction_manifest", {}), "prediction_manifest")
    output_binding = audit.get("outputs", {}).get("tables.json", {})
    need(output_binding.get("file") == "tables.json" and output_binding.get("file_sha256") == bindings["tables"]["file_sha256"]
         and output_binding.get("tables_sha256") == tables["tables_sha256"], "审计未绑定当前tables原文件")
    checks = audit.get("checks", {})
    for name, wanted in dict(models_checked=86, predictions_prevalidated_claim=4300, original_scenes=50,
            score_derived_tables_recomputed=True, numerical_runtime_actual_pass_verified=True, prediction_manifest_verified=True,
            table_coverage_checked=True, trial_seed_aggregation_independently_rechecked=True,
            fixed_comparisons=12, preregistered_primary_rows=6, post_query_lf1_rows=2).items():
        exact(checks.get(name), wanted, "audit.checks." + name)
    tools = audit.get("tools_sha256", {})
    for name, frozen_sha in FROZEN.items():
        exact(tools.get(name), frozen_sha, "独立审计冻结源码." + name)
        exact(file_sha(ROUND2 / name), frozen_sha, "本地冻结依赖." + name)
    need(score.get("schema") == "cross_domain_frozen_head_scores_v1" and score.get("status") == "complete" and
         score.get("completed_original_scenes") == 50 and score.get("predictions_prevalidated") == 4300, "score非完整86评分")
    need(registry.get("schema") == "cross_domain_frozen_heads_v1" and registry.get("status") == "complete" and
         registry.get("source_checkpoint_sha256") == H.SOURCE_SHA and
         registry.get("protocol_sha256") == score.get("protocol_sha256") == H.PROTOCOL_SHA and
         score.get("registry_sha256") == canonical(registry), "registry/协议身份不同")
    need(score.get("selection", {}).get("performed") is False, "拒绝query选型评分")
    need(tables.get("schema") == "fixed86_score_tables_v1" and tables.get("status") == "complete" and
         tables.get("prediction_execution_variant") == score.get("execution_variant") == VARIANT, "必须固定新数值版本")
    fixed = registry.get("fixed86", {})
    need(fixed.get("schema") == "fixed86_registry_provenance_v1" and fixed.get("original68_query_seen") is True and
         fixed.get("lf1_post_query") is True and fixed.get("training_weights_unchanged") is True and
         fixed.get("prediction_execution_variant") == VARIANT, "缺后验/同权重身份")
    exact(fixed.get("primary_preregistered_candidates"), list(MAIN[:3]), "原预登记三方案")
    registered = models_index(registry.get("models"), expected_keys(), "registry.models")
    scored = models_index(score.get("models"), expected_keys(), "score.models")
    for key, row in registered.items():
        need(row["id"] == "%s_k%d_trial%d_seed%d" % key, "非规范86模型ID")
        for name, value in row.items():
            exact(scored[key].get(name), value, row["id"] + "." + name)
    original_rows = registry["models"][:68]
    models_index(original_rows, H.expected_keys(), "原68行")
    exact(fixed.get("original_rows_sha256"), canonical(original_rows), "原68行身份")
    exact(fixed.get("post_query_model_ids"), [r["id"] for r in registry["models"] if r["candidate"] == "LF1"], "LF1全20后验身份")
    runtime_gate(score.get("numerical_runtime"))
    for name, binding in (("audit", audit.get("numerical_runtime")), ("registry", fixed.get("numerical_runtime")), ("tables", tables.get("numerical_runtime"))):
        exact(binding, score["numerical_runtime"], name + ".numerical_runtime")
    exact(checks.get("counts"), {k: score.get(k) for k in ("raw_points", "valid_gt_points", "ignored_gt_points")}, "审计点数")
    need(isinstance(audit.get("marker_files"), list) and len(audit["marker_files"]) == 50, "审计须50个scene实件绑定")
    need(len({r["path"] for r in audit["marker_files"]}) == 50, "重复scene实件绑定")
    validate_scenes(score)
    table_gate(tables, score)
    gt = [c["gt_points"] for c in tables["raw_models"][0]["classes"]]
    exact(checks.get("shared_class_gt_points"), gt, "共享逐类GT")
    need(sum(gt) == score["valid_gt_points"] and all([c["gt_points"] for c in r["classes"]] == gt for r in tables["raw_models"]), "跨模型GT分母不同")
    return values, bindings


def validate_scenes(score):
    counts = {k: A.integer(score.get(k), k) for k in ("raw_points", "valid_gt_points", "ignored_gt_points")}
    need(counts["raw_points"] == counts["valid_gt_points"] + counts["ignored_gt_points"], "全局点数不守恒")
    scenes = score.get("scene_counts")
    need(isinstance(scenes, list) and len(scenes) == 50, "须完整50场景")
    seen = set()
    for i, row in enumerate(scenes):
        exact(row.get("scene_index"), i, "scene索引")
        name = row.get("scene", "")
        need(A.re.fullmatch(r"[0-9a-f]{10}", name) and name not in seen, "scene身份重复/非法")
        seen.add(name)
        for k in counts:
            A.integer(row.get(k), "scene." + k)
        need(row["raw_points"] == row["valid_gt_points"] + row["ignored_gt_points"], "scene点数不守恒")
    need(all(sum(r[k] for r in scenes) == v for k, v in counts.items()), "scene点数汇总不同")


def load_old(old_score_path, old_audit_path, registry, new_score):
    score, sb = H.read_json(old_score_path)
    audit, ab = H.read_json(old_audit_path)
    H.self_hash(score, "report_sha256")
    H.self_hash(audit, "audit_sha256")
    need(audit.get("schema") == "cross_domain_final_score_audit_v1" and audit.get("passed") is True, "旧68必须独立audit PASS")
    binding_equal(audit.get("inputs", {}).get("score"), sb, "旧score")
    original_binding = registry["fixed86"]["inputs"]["original_registry"]
    binding_equal(audit.get("inputs", {}).get("registry"), original_binding, "原68registry")
    exact(audit.get("audit_source_sha256"), file_sha(ROUND2 / "audit_final_score.py"), "旧审计代码身份")
    checks = audit.get("checks", {})
    for name, value in dict(models_checked=68, original_scenes_claimed_by_score=50,
            upstream_predictions_prevalidated_claim=3400, score_derived_summaries_checked=True).items():
        exact(checks.get(name), value, "旧审计覆盖." + name)
    need(score.get("schema") == "cross_domain_frozen_head_scores_v1" and score.get("status") == "complete" and
         score.get("predictions_prevalidated") == 3400 and score.get("completed_original_scenes") == 50 and
         score.get("protocol_sha256") == H.PROTOCOL_SHA and score.get("registry_sha256") == original_binding["canonical_full_sha256"] and
         score.get("execution_variant") != VARIANT and score.get("selection", {}).get("performed") is False, "旧68版本/登记身份错误")
    validate_scenes(score)
    exact(score["scene_counts"], new_score["scene_counts"], "新旧query场景与点数")
    rows = models_index(score.get("models"), H.expected_keys(), "旧68score")
    for row in registry["models"][:68]:
        for name, value in row.items():
            exact(rows[H.key(row)].get(name), value, "同权重68." + row["id"] + "." + name)
    for name, target in (("valid_gt_per_model", "valid_gt_points"), ("raw_points", "raw_points"), ("ignored_gt_points", "ignored_gt_points")):
        exact(checks.get(name), score[target], "旧审计计数")
    raw = [enriched_model(r) for r in score["models"]]
    exact(checks.get("shared_class_gt_points"), [c["gt_points"] for c in raw[0]["classes"]], "旧GT审计")
    return raw, dict(old_score=sb, old_audit=ab)


def subtract(new, old):
    return None if new is None or old is None else new - old


def aggregate(values, trials):
    if tuple(trials) == TRIALS:
        return H.two_level(values)
    need(set(values) == {(1, s) for s in SEEDS}, "单trial必须完整双seed")
    pair = {str(s): values[(1, s)] for s in SEEDS}
    mean = H.summary(list(pair.values()))["mean"]
    return dict(trials=[dict(trial=1, seed_values=pair, seed_mean=mean)], across_trials=H.summary([mean]),
                aggregation="single support trial; two-seed mean; support-trial SD undefined")


def lf1_details(raw_models):
    lookup = {H.key(r): r for r in raw_models}
    classes, recognition = [], []
    for method, baseline in PAIRS[3:]:
        for shot in SHOTS:
            selected = {(t, s): (lookup[(method, shot, t, s)], lookup[(baseline, shot, t, s)]) for t in TRIALS for s in SEEDS}
            fields = dict(method=method, baseline=baseline, shot=shot, analysis_phase="post_query")
            recognition.append(dict(fields, gt_group="novel", delta_pp={m: H.two_level({k: subtract(a["group_recognition"]["novel"][m], b["group_recognition"]["novel"][m]) for k, (a, b) in selected.items()}) for m in RECOGNITION}))
            for i in range(25):
                classes.append(dict(fields, evaluation_id=i, name_zh=H.CLASS_ZH[i], group="base" if i < 7 else "novel",
                    delta={m: H.two_level({k: subtract(a["classes"][i][m], b["classes"][i][m]) for k, (a, b) in selected.items()}) for m in CLASS_NUMBERS}))
    return dict(novel_recognition_comparisons=recognition, class_gains_losses=classes,
                direction="全部为LF1减基线。IoU/precision/recall正值为提高；FP/FN正值为错误增加。计数汇总是均值，原始整数见raw_models。")


def numeric_projection(raw):
    return dict(metrics_percent=raw["metrics_percent"], error_counts=raw["error_counts"],
        classes=[{m: c[m] for m in CLASS_NUMBERS} for c in raw["classes"]],
        flows={g: {m: raw["flows"][g][m] for m in ("denominator_gt_points", "counts", "percent")} for g in ("base", "novel")},
        group_recognition=raw["group_recognition"], confusion_25x26=raw["confusion_25x26"])


def tree_delta(new, old):
    if isinstance(new, dict):
        need(isinstance(old, dict) and set(new) == set(old), "差值字段不一致")
        return {k: tree_delta(v, old[k]) for k, v in new.items()}
    if isinstance(new, list):
        need(isinstance(old, list) and len(new) == len(old), "差值数组不一致")
        return [tree_delta(a, b) for a, b in zip(new, old)]
    need(all(v is None or type(v) in (int, float) for v in (new, old)), "非数值差值")
    return subtract(new, old)


def leaves(value, path=()):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, path + (k,))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from leaves(v, path + (i,))
    else:
        yield path, value


def update_extreme(result, value, location):
    if value is None:
        result["undefined_count"] += 1
        return
    result["defined_count"] += 1
    result["signed_min"] = value if result["signed_min"] is None else min(result["signed_min"], value)
    result["signed_max"] = value if result["signed_max"] is None else max(result["signed_max"], value)
    if result["max_abs"] is None or abs(value) > result["max_abs"]:
        result.update(max_abs=abs(value), first_max_abs_at=location, max_abs_tie_count=1)
    elif abs(value) == result["max_abs"]:
        result["max_abs_tie_count"] += 1


def empty_extreme():
    return dict(defined_count=0, undefined_count=0, signed_min=None, signed_max=None,
                max_abs=None, first_max_abs_at=None, max_abs_tie_count=0)


def oldnew_diff(new_models, old_models, registry):
    new = models_index(new_models, expected_keys(), "新86对照")
    old = models_index(old_models, H.expected_keys(), "旧68对照")
    records, maxima = [], {}
    for identity in registry["models"][:68]:
        key = H.key(identity)
        a, b = new[key], old[key]
        exact(a["id"], b["id"], "同权重ID")
        for c, d in zip(a["classes"], b["classes"]):
            exact(c["gt_points"], d["gt_points"], "新旧逐类GT分母")
        new_values, old_values = numeric_projection(a), numeric_projection(b)
        delta = tree_delta(new_values, old_values)
        for path, value in leaves(delta):
            label = ".".join(str(p) for p in path if not isinstance(p, int))
            update_extreme(maxima.setdefault(label, empty_extreme()), value, dict(id=a["id"], field=list(path)))
        class_abs = max(abs(c["iou_percent"]) for c in delta["classes"])
        cm_abs = max(abs(x) for r in delta["confusion_25x26"] for x in r)
        records.append(dict(identity=identity, old=old_values, new=new_values, delta=delta,
            max_abs_class_iou_delta_pp=class_abs, max_abs_confusion_cell_delta=cm_abs,
            changed_confusion_cells=sum(v != 0 for r in delta["confusion_25x26"] for v in r)))
    by_key = {H.key(r["identity"]): r for r in records}
    summaries = []
    for candidate in H.MAIN + H.EXTRA:
        for shot in (SHOTS if candidate in H.MAIN else (5,)):
            trials = TRIALS if candidate in H.MAIN else (1,)
            summaries.append(dict(candidate=candidate, shot=shot, n_support_trials=len(trials),
                metrics={version: {m: aggregate({(t, s): by_key[(candidate, shot, t, s)][version]["metrics_percent"][m]
                    for t in trials for s in SEEDS}, trials) for m in METRICS} for version in ("old", "new", "delta")}))
    return dict(available=True, comparison="new fixed numerics minus old68; identical registered weights and query",
        models_checked=68, model_rows=records, summaries=summaries, max_changes=maxima,
        maximum_definition="max_abs覆盖全部模型/shot/trial/seed；逐类和CM类别同时全纳入。并列仅列首定位及并列数，全部条目在model_rows。null保持未定义。",
        selection_performed=False)


def build_report(values, bindings, old_models=None):
    tables = values["tables"]
    report = dict(schema="fixed86_analysis_v1", status="complete", inputs=bindings, scope=SCOPE,
        statistics_source="独立audit86绑定的tables；复用相同旧68逐模型函数校验，不构成独立第二次统计审计",
        numerical_runtime=values["score"]["numerical_runtime"], prediction_execution_variant=VARIANT,
        audited_tables=deepcopy(tables), lf1_supplement=lf1_details(tables["raw_models"]),
        oldnew68=dict(available=False, reason="未同时提供--old-score和--old-audit，未推断跨版本结果"),
        coverage=dict(models=86, original_scenes=50, prediction_prevalidation_claim=4300, fixed_pairs=6,
            pair_shot_rows=12, class_rows=200, class_delta_rows=300, flow_rows=16),
        original_lf0_selection="support OOF预选身份保留", lf1_interpretation="固定anchor=1的有限后验机制补证",
        candidate_selection_performed=False, negative_trials_retained=True, independent_second_statistical_audit=False,
        tools_sha256={name: file_sha(ROUND2 / name) for name in FROZEN})
    report["tools_sha256"]["build_fixed86_analysis.py"] = file_sha(__file__)
    report["tools_sha256"]["fixed86_plots.py"] = file_sha(HERE / "fixed86_plots.py")
    if old_models is not None:
        report["oldnew68"] = oldnew_diff(tables["raw_models"], old_models, values["registry"])
    return report


def table(lines, headings, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", "<br>")
    lines.extend(["| " + " | ".join(cell(h) for h in headings) + " |", "| " + " | ".join("---" for _ in headings) + " |"])
    lines.extend("| " + " | ".join(cell(x) for x in row) + " |" for row in rows)
    lines.append("")


def number(value):
    return str(value) if type(value) is int else H.fmt(value)


def stat(value):
    s = value["across_trials"]
    if s["mean"] is None:
        return "未定义（缺项保留）"
    return H.fmt(s["mean"]) + (" ± " + H.fmt(s["sample_std"]) if s["sample_std"] is not None else "（单trial）")


def markdown(report):
    t = report["audited_tables"]
    lines = ["# 新86固定数值版本分析", "", "本报告消费已通过独立审计的完整新86评分与统计表。LF0保留support OOF预选身份；LF1为看过旧query后固定anchor=1的有限后验补证。", ""]
    lines += ["- **%s**：%s" % item for item in SCOPE.items()]
    for title, key in (("原预登记三方案", "primary_preregistered"), ("LF1后验补证（不能称为原选型优胜者）", "lf1_post_query"), ("原单trial消融", "single_trial_extras")):
        lines.extend(["", "## " + title, "", "单位%；每trial双seed均值→五trial均值±样本SD。", ""])
        table(lines, ["候选", "shot", "身份", "Base", "Novel", "All", "HM"],
            [[r["candidate"], r["shot"], phase_zh(r["candidate"])] + [stat(r["metrics"][m]) for m in METRICS] for r in t[key]])
    lines.extend(["## 六固定配对与全部trial", "", "差值为方法减基线，单位百分点；负值不筛除。", ""])
    table(lines, ["比较", "shot", "身份", "ΔBase", "ΔNovel", "ΔAll", "ΔHM", "trial1", "trial2", "trial3", "trial4", "trial5"],
        [[r["method"] + " - " + r["baseline"], r["shot"], "后验" if r["method"] == "LF1" else "原预登记"] +
         [stat(r["gain_pp"][m]) for m in METRICS] + [H.fmt(v) for v in r["gain_pp"]["hm"]["across_trials"]["values"]] for r in t["comparisons"]])
    lines.extend(["## 分seed完整总指标", "", "每个seed独立列全trial；不把十个seed记录当十个support trial。", ""])
    table(lines, ["候选", "shot", "seed", "Base", "Novel", "All", "HM"],
        [[r["candidate"], r["shot"], r["seed"]] + [H.fmt(r["metrics"][m]["mean"]) + "（trial值 " + ", ".join(H.fmt(v) for v in r["metrics"][m]["values"]) + "）" for m in METRICS] for r in t["per_seed"]])
    lines.extend(["## 逐类IoU、精确率与召回", "", "按协议类别顺序。完整原始TP/FP/FN、CM及两级统计原值均在analysis.json。", ""])
    table(lines, ["候选", "shot", "类别", "IoU", "precision", "recall"],
        [[r["candidate"], r["shot"], r["name_zh"]] + [stat(r[m]) for m in ("iou_percent", "precision_percent", "recall_percent")] for r in t["per_class"]])
    for shot in SHOTS:
        rows = {(r["method"], r["baseline"], r["evaluation_id"]): r for r in t["class_deltas"] if r["shot"] == shot}
        lines.extend(["## %d-shot全部逐类配对差" % shot, "", "单位百分点；含全部类别与负值。后三组均为LF1后验比较。", ""])
        table(lines, ["类别"] + [a + " - " + b for a, b in PAIRS],
            [[H.CLASS_ZH[i]] + [stat(rows[(a, b, i)]["iou_delta_pp"]) for a, b in PAIRS] for i in range(25)])
    for unit, field in (("比例（%）", "percent"), ("计数（均值非原始整数）", "counts")):
        lines.extend(["## 误判流动" + unit, "", "base跨组错=base→novel；novel跨组错=novel→base，不含源私有。", ""])
        table(lines, ["候选", "shot", "GT组", "GT分母", *H.FLOW_ZH],
            [[r["candidate"], r["shot"], "基类" if r["gt_group"] == "base" else "新类", stat(r["denominator_gt_points"])] +
             [stat(r[field][p]) for p in H.FLOW_KEYS] for r in t["gt_group_flows"]])
    lines.extend(["## 新类微平均精确率和召回", "", SCOPE["微平均"], ""])
    table(lines, ["候选", "shot", "microprecision", "microrecall", "宏平均recall"],
        [[r["candidate"], r["shot"]] + [stat(r[m]) for m in ("micro_precision_percent", "micro_recall_percent", "macro_recall_percent")] for r in t["group_recognition"] if r["gt_group"] == "novel"])
    lines.extend(["## LF1后验新类识别差值", ""])
    table(lines, ["比较", "shot", "Δmicroprecision", "Δmicrorecall", "Δ宏平均recall"],
        [[r["method"] + " - " + r["baseline"], r["shot"]] + [stat(r["delta_pp"][m]) for m in ("micro_precision_percent", "micro_recall_percent", "macro_recall_percent")] for r in report["lf1_supplement"]["novel_recognition_comparisons"]])
    lines.extend(["## LF1后验每类得失", "", report["lf1_supplement"]["direction"], ""])
    table(lines, ["比较", "shot", "类别", "ΔIoU", "Δprecision", "Δrecall", "ΔTP", "ΔFP", "ΔFN"],
        [[r["method"] + " - " + r["baseline"], r["shot"], r["name_zh"]] + [stat(r["delta"][m]) for m in ("iou_percent", "precision_percent", "recall_percent", "TP", "FP", "FN")] for r in report["lf1_supplement"]["class_gains_losses"]])
    diff = report["oldnew68"]
    lines.extend(["## 旧68与新同权重68的数值版本变化", ""])
    if not diff["available"]:
        lines.extend([diff["reason"], ""])
    else:
        lines.extend(["全68模型，差值统一为新减旧；不解释为方法收益。JSON逐项列出旧/新/差值，含全部CM、逐类计数、precision/recall和误判流动。", ""])
        table(lines, ["模型"] + [m + v for m in ("Base", "Novel", "All", "HM") for v in ("旧", "新", "差")] + ["最大|逐类IoU差|", "最大|CM格差|", "改变CM格数"],
            [[r["identity"]["id"]] + [H.fmt(r[v]["metrics_percent"][m]) for m in METRICS for v in ("old", "new", "delta")] +
             [H.fmt(r["max_abs_class_iou_delta_pp"]), r["max_abs_confusion_cell_delta"], r["changed_confusion_cells"]] for r in diff["model_rows"]])
        lines.extend(["### 所有数值字段的最大变化", "", diff["maximum_definition"], ""])
        table(lines, ["字段", "有符号最小差", "有符号最大差", "最大绝对变化", "并列数", "未定义数", "首个最大变化定位"],
            [[name, number(v["signed_min"]), number(v["signed_max"]), number(v["max_abs"]), v["max_abs_tie_count"], v["undefined_count"], json.dumps(v["first_max_abs_at"], ensure_ascii=False)] for name, v in diff["max_changes"].items()])
    lines.extend(["## 输入证据与图件", ""])
    lines += ["- %s 文件SHA256：`%s`" % (name, binding["file_sha256"]) for name, binding in report["inputs"].items()]
    plots = report.get("plots", {})
    lines.extend(["", "图件状态：" + ("已生成，待真实数据统一视觉验收。" if plots.get("generated") else "未生成；待真实结果运行与统一视觉验收。"), ""])
    if plots.get("generated"):
        lines.append("字体：`%s`，SHA256：`%s`。" % (plots["font"]["path"], plots["font"]["sha256"]))
        lines.extend("- " + r["file"] for r in plots["files"])
    return "\n".join(lines) + "\n"


def generate(score_path, registry_path, audit_path, tables_path, out, *, old_score_path=None, old_audit_path=None, plots=False, font_path=None):
    output = Path(out).resolve()
    need(not output.exists(), "输出目录必须全新，拒绝覆盖")
    need(bool(old_score_path) == bool(old_audit_path), "--old-score与--old-audit必须同时提供")
    need(plots or font_path is None, "--font仅与--plots一起使用")
    if plots:
        need(font_path is not None and Path(font_path).resolve() == Path(FONT).resolve(), "本项目绘图必须显式--font " + FONT)
    values, bindings = load_verified(score_path, registry_path, audit_path, tables_path)
    old = None
    if old_score_path:
        old, extra_bindings = load_old(old_score_path, old_audit_path, values["registry"], values["score"])
        bindings.update(extra_bindings)
    report = build_report(values, bindings, old)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".fixed86-analysis-", dir=str(output.parent)))
    try:
        if plots:
            renderer = load_module(HERE / "fixed86_plots.py", "fixed_analysis_plots")
            report["plots"] = renderer.render_plots(report, staging, font_path)
        else:
            report["plots"] = dict(generated=False, visual_acceptance="pending_real_data_review")
        for name, binding in bindings.items():
            need(file_sha(binding["path"]) == binding["file_sha256"], "生成期间输入改变：" + name)
        for name, sha in report["tools_sha256"].items():
            path = HERE / name if name in ("build_fixed86_analysis.py", "fixed86_plots.py") else ROUND2 / name
            need(file_sha(path) == sha, "生成期间工具源码改变：" + name)
        text = markdown(report)
        report["analysis_sha256"] = canonical(report)
        (staging / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (staging / "新86固定数值分析.md").write_text(text, encoding="utf-8")
        need(not output.exists(), "输出目录在生成期间已存在")
        os.rename(str(staging), str(output))
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "registry", "audit", "tables", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--old-score", help="可选旧68完整score；须同时给--old-audit")
    parser.add_argument("--old-audit", help="旧68独立PASS审计；不需要另传旧registry")
    parser.add_argument("--plots", action="store_true", help="输出5张固定布局图，各PDF/SVG/PNG；仍待视觉验收")
    parser.add_argument("--font", help="绘图必须显式指定 " + FONT)
    args = parser.parse_args(argv)
    try:
        report = generate(args.score, args.registry, args.audit, args.tables, args.out,
            old_score_path=args.old_score, old_audit_path=args.old_audit, plots=args.plots, font_path=args.font)
        print(json.dumps(dict(status="complete", out=str(Path(args.out).resolve()), coverage=report["coverage"],
            oldnew68=report["oldnew68"]["available"], plots=report["plots"]["generated"],
            visual_acceptance="pending_real_data_review", analysis_sha256=report["analysis_sha256"]), ensure_ascii=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        print(json.dumps(dict(status="failed", error=type(exc).__name__ + ": " + str(exc)), ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
