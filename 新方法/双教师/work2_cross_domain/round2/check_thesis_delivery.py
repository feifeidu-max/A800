"""毕业论文章节交付的独立静态检查器（仅标准库，Python >= 3.8）。

仅消费已有JSON、文稿、图件和验收记录，不导入产物目录代码，不调用网络、
SSH、GPU、旧审计器或测试，不读取权重、预测载荷、支持缓存或查询GT。
必需参数：--workspace --score --registry --audit --tables --analysis --costs --out。
所有相对输入路径按workspace解析；out必须为新的JSON文件，拒绝覆盖。

新图只消费analysis同目录的visual_review.json，绝不执行第二次视觉验收。
旧方法图只核已有export_report.json/visual_review.json的文件绑定。
科学正确性不由关键词推断。最终只读复核者另写
thesis/final_manual_review_v1.json，绑定六输入、三文稿和统一新图review；
五项mustfix必须提供实际行号、完整行文本和评语。即使该记录通过，脚本
也只确认其绑定，最终交付判断仍须由复核者明确给出。

人工记录合同：schema=thesis_final_manual_review_v1,status=complete,passed=true,
reviewer/reviewed_at为非空字符串，read_mode=final_readonly_text_review；
inputs为六输入binding；documents键为chapter/evidence_index/reproduction；
visual_review为统一图件review的binding。binding必需file_sha256/bytes，
JSON还须canonical_full_sha256（path允许保留原归档身份）。
mustfix/science_checks均为按下列常量ID索引的字典；每项包含passed=true、
assessment及paragraphs=[{document,line_start,line_end,text}]。text必须与
最终文稿对应完整行逐字相同（换行统一LF），不接受只提交关键词。
根字段review_sha256为排除自身后的canonical JSON SHA256。

退出码：1=静态失败或无效人工记录；2=静态通过但尚缺最终人工记录；
0=静态通过且最终人工记录绑定有效。无自动科学PASS或重跑实验的含义。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

INPUTS = ("score", "registry", "audit", "tables", "analysis", "costs")
SCHEMAS = {
    "score": ("cross_domain_frozen_head_scores_v1", "report_sha256"),
    "registry": ("cross_domain_frozen_heads_v1", "manifest_sha256"),
    "audit": ("fixed86_score_audit_v1", "audit_sha256"),
    "tables": ("fixed86_score_tables_v1", "tables_sha256"),
    "analysis": ("fixed86_analysis_v1", "analysis_sha256"),
    "costs": ("fixed86_cost_summary_v1", "report_sha256"),
}
DOCS = {"chapter": "thesis/章节初稿.md", "evidence_index": "thesis/实验图表与证据清单.md",
        "reproduction": "thesis/复现说明.md"}
MUSTFIX = {
    "support_runtime_boundary": ("旧支持缓存冻结、新运行时仅查询；没有重提支持或重训全链", ("reproduction",)),
    "current_state": ("三场景147片段两进程核验与86模型评分实际状态；不外推50场景确定性", tuple(DOCS)),
    "lf1_version_scope": ("LF1新增18头、复用2头、全20后验；86新数值版本与旧68分开", tuple(DOCS)),
    "oof_denominators": ("正点正确率/CE按类平均；代理接管率按有选中点条目等权且分子为30类预测新类点数", ("chapter",)),
    "b2_matrix_order": ("原型逐行归一化，18×30矩阵列为新18后源12，严格上三角选中元素作均值分母", ("chapter",)),
}
SCIENCE = {
    "version_and_statistics": "正文数字与新表一致；先逐模型指标、trial内双seed、再五trial样本SD；不混旧新版本",
    "selection_and_failure_boundaries": "LF0仍为OOF预选、LF1为后验；已见query与代理限制、负结果和非墙地板类得失均披露",
    "cost_scope": "缓存/训练/共享评估/独立单模型/预检/研究额外开销分列，失败与重复成本不消失；GPU7存在其他实时负载，仅当前机器负载下前三scene实测，不称独占GPU或把微小速度差归因算法",
    "conclusion_strength": "结论受实际收益、类别差异与复现范围约束；不声称原始支持至训练全链逐位或独立未见query验证",
}
MAIN = ("B2_ORTH", "LF0", "LF01", "LF1")
EXTRA = ("B1", "A1", "LR0")
SEEDS = (20261106, 20261107)
PAIRS = (("LF0", "B2_ORTH"), ("LF01", "LF0"), ("LF01", "B2_ORTH"),
         ("LF1", "LF0"), ("LF1", "LF01"), ("LF1", "B2_ORTH"))
VARIANT = "shared_source_fixed_spconv_v1"
PROTOCOL = "9383535441dc3d979a4ca721d9914943bbb9c60cc043f1c5b19e175debcec1e0"
SOURCE = "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d"
PLOTS = ("main_hm_support_trial_sd", "paired_hm_each_trial", "class_iou_delta_k1",
         "class_iou_delta_k5", "gt_group_flow_percent")
READABLE = {".json", ".md", ".py", ".log", ".txt", ".png", ".pdf", ".svg", ".drawio",
            ".ttf", ".otf", ".ttc", ".yaml", ".yml"}
FIGURE_SUFFIXES = {".png", ".svg", ".pdf", ".drawio"}
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class CheckError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise CheckError(message)


def same(actual, expected, label):
    need(type(actual) is type(expected) and actual == expected, label + "不匹配")


def canonical(value):
    # Producers explicitly use UTF-8/ensure_ascii=False: protocol.digest_json
    # (score/manifest), audit_final_score.canonical (registry/audit/tables),
    # build_thesis_analysis.canonical (analysis), summarize_fixed86_costs.digest.
    # Root self hashes omit their own field; input canonical_full hashes do not.
    # score.prediction_manifest_sha256 is FILE BYTES, not either canonical hash.
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and SHA_PATTERN.fullmatch(value) is not None


def self_hash(value, field):
    need(valid_sha(value.get(field)), "缺有效自哈希：" + field)
    same(value[field], canonical({k: v for k, v in value.items() if k != field}), field)


def pairs_no_duplicates(items):
    result = {}
    for key, value in items:
        need(key not in result, "JSON重复键：" + key)
        result[key] = value
    return result


def bad_constant(value):
    raise CheckError("JSON非有限常量：" + value)


def parse_json(raw):
    value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs_no_duplicates,
                       parse_constant=bad_constant)
    need(isinstance(value, dict), "JSON根须为对象")
    canonical(value)  # Reject overflowing JSON floats too.
    return value


def binding_matches(record, actual, label, json_required=True):
    need(isinstance(record, dict), label + "缺binding")
    fields = ("file_sha256", "bytes", "canonical_full_sha256") if json_required else ("file_sha256", "bytes")
    for field in fields:
        same(record.get(field), actual.get(field), label + "." + field)


def expected_keys():
    return {(c, k, t, s) for c in MAIN for k in (1, 5) for t in range(1, 6) for s in SEEDS} | {
        (c, 5, 1, s) for c in EXTRA for s in SEEDS}


def model_index(rows, label):
    need(isinstance(rows, list) and len(rows) == 86, label + "须86行")
    result, ids = {}, set()
    for row in rows:
        need(isinstance(row, dict), label + "模型行非法")
        key = tuple(row.get(k) for k in ("candidate", "shot", "trial", "seed"))
        need(isinstance(key[0], str) and all(type(x) is int for x in key[1:]), label + "身份类型非法")
        mid = "%s_k%d_trial%d_seed%d" % key
        need(row.get("id") == mid and key not in result and mid not in ids, label + "模型ID重复或不规范")
        ids.add(mid)
        result[key] = row
    need(set(result) == expected_keys(), label + "不覆盖正式86组合")
    return result


class Delivery:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        need(self.workspace.is_dir(), "workspace不存在")
        self.values, self.bindings, self.paths = {}, {}, {}
        self.tracked, self.documents, self.document_bindings = {}, {}, {}
        self.checks, self.errors, self.links = [], [], []
        self.figure_files = set()
        self.visual_binding = None
        self.manual_valid = False
        self.manual_records = None

    def local(self, value, base=None):
        need(isinstance(value, (str, Path)), "本地路径类型非法")
        text = str(value)
        need(bool(text) and not text.startswith(("//", "\\\\")), "拒绝空路径或网络路径")
        path = Path(text)
        path = path if path.is_absolute() else (base or self.workspace) / path
        resolved = path.resolve()
        need(resolved == self.workspace or self.workspace in resolved.parents, "文件须在workspace内：" + text)
        return resolved

    def raw(self, path, external_font=False):
        need(not str(path).startswith(("//", "\\\\")), "拒绝读取网络路径")
        path = Path(path).resolve()
        if external_font:
            need(path.suffix.lower() in {".ttf", ".otf", ".ttc"}, "外部文件只允许显式字体")
        else:
            path = self.local(path)
        need(path.is_file(), "缺少文件：" + str(path))
        need(path.suffix.lower() in READABLE, "拒绝读取载荷或未知文件类型：" + str(path))
        raw = path.read_bytes()
        need(bool(raw), "文件为空：" + str(path))
        binding = dict(path=str(path), file_sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        previous = self.tracked.get(str(path))
        if previous is not None:
            binding_matches(binding, previous, "读取期间文件改变", json_required=False)
        self.tracked[str(path)] = binding
        return raw, binding

    def read_json(self, path):
        need(Path(path).suffix.lower() == ".json", "JSON输入后缀非法")
        raw, binding = self.raw(path)
        value = parse_json(raw)
        binding["canonical_full_sha256"] = canonical(value)
        return value, binding

    def run_check(self, name, function):
        try:
            detail = function()
            self.checks.append(dict(id=name, passed=True, detail=detail))
        except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
            error = type(exc).__name__ + ": " + str(exc)
            self.errors.append(dict(id=name, error=error))
            self.checks.append(dict(id=name, passed=False, error=error))

    def load_input(self, name, value):
        path = self.local(value)
        document, binding = self.read_json(path)
        schema, field = SCHEMAS[name]
        same(document.get("schema"), schema, name + ".schema")
        same(document.get("status"), "complete", name + ".status")
        self_hash(document, field)
        self.values[name], self.bindings[name], self.paths[name] = document, binding, path
        return dict(binding=binding, schema=schema, self_hash_field=field)

    def production(self):
        score, registry = self.values["score"], self.values["registry"]
        same(score.get("completed_original_scenes"), 50, "score.scene")
        same(score.get("predictions_prevalidated"), 4300, "score.predictions")
        same(score.get("execution_variant"), VARIANT, "score.execution_variant")
        same(score.get("protocol_sha256"), PROTOCOL, "score.protocol")
        same(registry.get("protocol_sha256"), PROTOCOL, "registry.protocol")
        same(registry.get("source_checkpoint_sha256"), SOURCE, "registry.source")
        same(score.get("registry_sha256"), canonical(registry), "score.registry")
        need(score.get("selection", {}).get("performed") is False, "score不得query选型")
        reg, scored = model_index(registry["models"], "registry"), model_index(score["models"], "score")
        for key, row in reg.items():
            for field, value in row.items():
                same(scored[key].get(field), value, row["id"] + "." + field)
        scenes = score.get("scene_counts")
        need(isinstance(scenes, list) and len(scenes) == 50, "缺50场景记录")
        scene_ids = [r.get("scene") for r in scenes]
        need(all(isinstance(s, str) and re.fullmatch(r"[0-9a-f]{10}", s) for s in scene_ids)
             and len(set(scene_ids)) == 50, "场景标识非法/重复")
        for i, scene in enumerate(scenes):
            same(scene.get("scene_index"), i, "scene_index")
        fixed = registry["fixed86"]
        for field in ("original68_query_seen", "lf1_post_query", "training_weights_unchanged"):
            need(fixed.get(field) is True, "fixed86缺边界声明：" + field)
        same(fixed.get("schema"), "fixed86_registry_provenance_v1", "fixed86.schema")
        same(fixed.get("prediction_execution_variant"), VARIANT, "registry.variant")
        same(fixed.get("primary_preregistered_candidates"), list(MAIN[:3]), "预登记候选")
        same(fixed.get("post_query_model_ids"), [r["id"] for r in registry["models"] if r["candidate"] == "LF1"], "LF1全20后验")
        same(score.get("numerical_runtime"), fixed.get("numerical_runtime"), "score.runtime")
        runtime = score["numerical_runtime"]
        need(isinstance(runtime, dict) and runtime.get("schema") == "fixed_spconv_prediction_binding_v1", "缺固定数值运行时")
        same(runtime.get("runtime_identity_sha256"), canonical(runtime["runtime_identity"]), "runtime.identity")
        return dict(models=86, scenes=50, prediction_claim=4300, payloads_reread=False)

    def upstream_audit(self):
        audit, tables, score = (self.values[k] for k in ("audit", "tables", "score"))
        need(audit.get("passed") is True, "正式独立audit未通过")
        for name in ("score", "registry"):
            binding_matches(audit["inputs"].get(name), self.bindings[name], "audit." + name)
            binding_matches(tables["inputs"].get(name), self.bindings[name], "tables." + name)
        binding_matches(tables["inputs"].get("prediction_manifest"), audit["inputs"]["prediction_manifest"], "tables.manifest")
        same(score.get("prediction_manifest_sha256"), audit["inputs"]["prediction_manifest"]["file_sha256"], "score.manifest_file")
        output = audit["outputs"]["tables.json"]
        same(output.get("file_sha256"), self.bindings["tables"]["file_sha256"], "audit.tables.file")
        same(output.get("tables_sha256"), tables["tables_sha256"], "audit.tables.self")
        wanted = dict(models_checked=86, predictions_prevalidated_claim=4300, original_scenes=50,
            score_derived_tables_recomputed=True, numerical_runtime_actual_pass_verified=True,
            prediction_manifest_verified=True, table_coverage_checked=True,
            trial_seed_aggregation_independently_rechecked=True, fixed_comparisons=12,
            preregistered_primary_rows=6, post_query_lf1_rows=2)
        for key, value in wanted.items():
            same(audit.get("checks", {}).get(key), value, "audit.checks." + key)
        for name in ("audit", "tables"):
            same(self.values[name].get("numerical_runtime"), score["numerical_runtime"], name + ".runtime")
        tools = audit.get("tools_sha256", {})
        required = {"audit_fixed86_score.py", "build_fixed86_registry.py", "audit_final_score.py", "build_thesis_analysis.py"}
        need(set(tools) == required, "audit源码身份清单缺失/未知")
        for name, token in tools.items():
            self.artifact_file(dict(file=name, sha256=token), self.workspace / "round2")
        return dict(reused_passed_audit=True, repeated_arithmetic=False, checks=wanted)

    def table_analysis(self):
        table, analysis = self.values["tables"], self.values["analysis"]
        model_index(table["raw_models"], "tables.raw_models")
        for name in ("score", "registry", "audit", "tables"):
            binding_matches(analysis.get("inputs", {}).get(name), self.bindings[name], "analysis." + name)
        same(analysis.get("audited_tables"), table, "analysis.audited_tables")
        same(analysis.get("numerical_runtime"), self.values["score"]["numerical_runtime"], "analysis.runtime")
        for name in ("tables", "analysis"):
            same(self.values[name].get("prediction_execution_variant"), VARIANT, name + ".variant")
            need(self.values[name].get("candidate_selection_performed") is False
                 and self.values[name].get("negative_trials_retained") is True, name + "缺固定结果边界")
        groups = {"primary_preregistered": (set(MAIN[:3]), 6, "preregistered_primary"),
                  "lf1_post_query": ({"LF1"}, 2, "post_query"),
                  "single_trial_extras": (set(EXTRA), 3, "original_single_trial_ablation")}
        for name, (candidates, count, phase) in groups.items():
            rows = table[name]
            need(len(rows) == count and {r["candidate"] for r in rows} == candidates
                 and all(r.get("analysis_phase") == phase for r in rows), "table分组覆盖/身份错误：" + name)
        expected_pairs = {(a, b, k) for a, b in PAIRS for k in (1, 5)}
        actual_pairs = {(r["method"], r["baseline"], r["shot"]) for r in table["comparisons"]}
        need(len(table["comparisons"]) == 12 and actual_pairs == expected_pairs, "缺六组×两shot固定配对")
        for name, count in (("per_seed", 22), ("per_class", 200), ("class_deltas", 300), ("gt_group_flows", 16), ("group_recognition", 16)):
            same(len(table[name]), count, "tables." + name)
        for name, count in dict(models=86, original_scenes=50, prediction_prevalidation_claim=4300,
                                fixed_pairs=6, pair_shot_rows=12, class_rows=200, class_delta_rows=300, flow_rows=16).items():
            same(analysis.get("coverage", {}).get(name), count, "analysis.coverage." + name)
        need(analysis.get("independent_second_statistical_audit") is False, "不能把analysis误称第二独立审计")
        return dict(complete_tables=True, analysis_bound=True, statistics_recomputed=False)

    def artifact_file(self, record, base, path_key="file", sha_key="sha256"):
        need(isinstance(record, dict), "文件记录必须为对象")
        path = self.local(record[path_key], base)
        _, binding = self.raw(path)
        need(valid_sha(record.get(sha_key)), "文件记录缺hash：" + str(path))
        same(binding["file_sha256"], record[sha_key], "实件hash：" + str(path))
        if "bytes" in record:
            same(binding["bytes"], record["bytes"], "实件长度：" + str(path))
        return path

    def new_figures(self):
        analysis = self.values["analysis"]
        base = self.paths["analysis"].parent
        plots = analysis.get("plots", {})
        need(plots.get("generated") is True, "新分析图未生成")
        files = plots.get("files")
        expected = {stem + "." + ext for stem in PLOTS for ext in ("png", "pdf", "svg")}
        need(isinstance(files, list) and len(files) == 15 and {r["file"] for r in files} == expected, "须五新图各三格式")
        by_name = {}
        for record in files:
            path = self.artifact_file(record, base)
            self.figure_files.add(path)
            by_name[record["file"]] = record
        font = plots.get("font", {})
        need(font.get("coverage_checked") is True and valid_sha(font.get("sha256")), "字体覆盖或hash证据缺失")
        font_path = Path(font["path"])
        need(font_path.is_absolute(), "字体路径须绝对")
        _, fb = self.raw(font_path, external_font=True)
        same(fb["file_sha256"], font["sha256"], "字体实件hash")
        review, rb = self.read_json(base / "visual_review.json")
        same(review.get("analysis_sha256"), analysis["analysis_sha256"], "visual_review.analysis")
        self.require_review_pass(review, "新图统一review")
        rows = review.get("figures")
        need(isinstance(rows, list) and len(rows) == 5 and {r["file"] for r in rows} == {s + ".png" for s in PLOTS}, "统一review未覆盖五PNG")
        for row in rows:
            self.require_review_pass(row, row["file"])
            need(isinstance(row.get("evidence"), str) and row["evidence"].strip(), "图review缺实际观察说明")
            same(row.get("sha256"), by_name[row["file"]]["sha256"], "图review.sha256")
        self.visual_binding = rb
        return dict(figures=5, files=15, font=fb, existing_single_visual_gate=rb, new_visual_review_performed=False)

    @staticmethod
    def require_review_pass(value, label):
        fields = [value[k] for k in ("pass", "passed") if k in value]
        need(fields and all(v is True for v in fields), label + "未通过或状态矛盾")

    def old_method_figure(self):
        base = self.workspace / "thesis/figures/method_v2"
        export, eb = self.read_json(base / "export_report.json")
        review, rb = self.read_json(base / "visual_review.json")
        same(export.get("schema"), "cross_domain_method_figure_export_v1", "method.export.schema")
        same(review.get("schema"), "scientific_method_figure_visual_review_v1", "method.review.schema")
        self.require_review_pass(review, "既有方法图review")
        need(export.get("renderer", {}).get("glyph_coverage") is True, "既有方法图字体覆盖未通过")
        font = Path(export["renderer"]["font"])
        need(font.is_absolute(), "方法图字体路径须绝对")
        self.raw(font, external_font=True)
        files = export.get("files", {})
        need(set(files) == {"方法结构" + ext for ext in (".drawio", ".pdf", ".png", ".svg")}, "方法图四格式缺失")
        for file, token in files.items():
            self.figure_files.add(self.artifact_file(dict(file=file, sha256=token), base))
        reviewed_path = self.local(review["figure"])
        same(reviewed_path, base / "方法结构.png", "方法图review.file")
        same(review.get("file_sha256"), files["方法结构.png"], "方法图review.sha256")
        return dict(export=eb, existing_visual_review=rb, new_visual_review_performed=False)

    def cost_summary(self):
        costs, score, audit = (self.values[k] for k in ("costs", "score", "audit"))
        need(costs.get("passed") is True, "正式成本汇总未通过")
        binding = costs["bindings"]
        need(valid_sha(binding.get("manifest_sha256")), "costs缺manifest内容自hash")
        same(binding.get("identity_sha256"), score["identity_sha256"], "costs.identity")
        same(binding.get("manifest_file_sha256"), score["prediction_manifest_sha256"], "costs.manifest.file_vs_score")
        same(binding.get("manifest_file_sha256"), audit["inputs"]["prediction_manifest"]["file_sha256"], "costs.manifest.file_vs_audit")
        same(binding.get("registry_sha256"), score["registry_sha256"], "costs.registry")
        same(binding.get("numerical_runtime"), score["numerical_runtime"], "costs.runtime")
        same(binding.get("source_binding"), self.values["registry"]["fixed86"]["source_binding"], "costs.source")
        checks = costs.get("checks")
        required_checks = {"complete86_metadata_verified", "all50_scene_hashes_verified", "artifact_records4300_verified",
            "actual_numerical_validation_pass_verified", "source_runtime_code_manifest_bound", "three_predeclared_models",
            "three_fresh_processes", "raw_exact_all_three_scenes_per_model", "complete4300_preflight_per_process_verified",
            "runtime_cleanup_files_verified", "actual110_training_runs63000_steps", "all24_repeated_training_runs_charged",
            "timing_arithmetic_verified", "no_gt_or_prediction_npz_read", "no_gpu_or_ssh"}
        need(isinstance(checks, dict) and set(checks) == required_checks and all(v is True for v in checks.values()), "成本检查有缺项/失败")
        stages = costs["costs"]
        wanted = {"offline_cache", "head_training", "shared_evaluation", "single_model", "deployment_preflight", "research_overhead"}
        need(isinstance(stages, dict) and set(stages) == wanted and all(stages[k] for k in wanted), "成本六部分不完整")
        training = stages["head_training"]
        for key, value in dict(actual_runs=110, actual_optimizer_steps=63000, unique_final_heads=86,
                               repeated_runs=24, repeated_optimizer_steps=14400, duplicates_deducted=False).items():
            same(training.get(key), value, "costs.training." + key)
        singles = stages["single_model"]
        expected_models = {c + "_k5_trial1_seed20261106" for c in MAIN[:3]}
        need(isinstance(singles, list) and len(singles) == 3 and {r["model_id"] for r in singles} == expected_models, "缺三个固定单模型成本")
        pids, uuids = set(), set()
        for row in singles:
            need(row.get("source_and_runtime_verified") is True and row.get("raw_exact_three_scenes") is True, "单模型声明未通过")
            same(row.get("scene_count"), 3, "costs.single.scene_count")
            same(row.get("scene_indices"), [0, 1, 2], "costs.single.scene_indices")
            process = row["process"]
            need(type(process.get("pid")) is int and process["pid"] > 0 and isinstance(process.get("uuid"), str)
                 and process["uuid"] and process.get("single_model") is True, "单模型进程身份缺失")
            pids.add(process["pid"])
            uuids.add(process["uuid"])
            need(len(row["scene_rows"]) == 3, "成本场景记录缺失")
            for i, scene in enumerate(row["scene_rows"]):
                same(scene.get("scene"), score["scene_counts"][i]["scene"], "costs.single.scene")
                same(scene.get("scene_index"), i, "costs.single.scene_index")
                need(scene.get("predictions_exact") is True, "成本raw exact声明失败")
        need(len(pids) == len(uuids) == 3, "成本须三个不同fresh进程")
        preflight = stages["deployment_preflight"]
        same(preflight.get("verification_passes"), 3, "costs.preflight.passes")
        same(preflight.get("per_run_predictions"), 4300, "costs.preflight.predictions")
        need(preflight.get("charged_to_single_model_warm_latency") is False, "预检混入单模型暖延时")
        runs = preflight.get("runs")
        need(isinstance(runs, list) and len(runs) == 3 and {r["model_id"] for r in runs} == expected_models, "成本预检须三次分列")
        for row in runs:
            for key, value in dict(models=86, scenes=50, predictions=4300, excluded_from_warm_latency=True).items():
                same(row.get(key), value, "costs.preflight." + key)
        ledger = costs.get("inputs")
        need(isinstance(ledger, list) and ledger, "成本输入hash索引缺失")
        seen, manifest = set(), None
        for record in ledger:
            path = self.local(record["path"])
            need(str(path) not in seen, "成本输入索引重复")
            seen.add(str(path))
            if path.suffix.lower() == ".json":
                value, actual = self.read_json(path)
                binding_matches(record, actual, "costs.input", json_required="canonical_full_sha256" in record)
                if actual["file_sha256"] == binding["manifest_file_sha256"]:
                    manifest = value
            else:
                _, actual = self.raw(path)
                binding_matches(record, actual, "costs.input", False)
        need(manifest is not None, "成本输入未包含绑定manifest实件")
        # Metadata only: verify content selfhash separately from the file SHA.
        self_hash(manifest, "manifest_sha256")
        same(binding["manifest_sha256"], manifest["manifest_sha256"], "costs.manifest.self")
        same(binding.get("code_sha256"), manifest["identity"]["code_sha256"], "costs.code")
        self.artifact_file(dict(file="summarize_fixed86_costs.py", sha256=costs["generator_sha256"]), self.workspace / "round2")
        need(costs.get("limitations"), "成本范围限制缺失")
        return dict(schema="fixed86_cost_summary_v1", training_runs=110, optimizer_steps=63000,
                    single_model_reports=3, preflights=3, input_files=len(ledger), stages=sorted(wanted),
                    accounting_and_deployment_interpretation="manual_required")

    def load_documents(self):
        for name, relative in DOCS.items():
            raw, binding = self.raw(self.workspace / relative)
            text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            need(text.strip(), "文稿为空：" + name)
            self.documents[name] = text
            self.document_bindings[name] = binding
        return self.document_bindings

    def historical_figure_link(self, path):
        """Bind explicitly retained historical PNGs to their existing review only."""
        base = self.workspace / "thesis/analysis_v2"
        need(path.parent == base and path.suffix.lower() == ".png", "图链接不属于当前图或已有历史PNG：" + str(path))
        review, _ = self.read_json(base / "visual_review.json")
        same(review.get("schema"), "cross_domain_statistics_visual_review_v1", "historical.visual.schema")
        self.require_review_pass(review, "既有历史图review")
        rows = [r for r in review["figures"] if r["file"] == path.name]
        need(len(rows) == 1, "历史图不在既有review中")
        self.require_review_pass(rows[0], "既有历史PNG")
        self.figure_files.add(self.artifact_file(rows[0], base))

    def document_links(self):
        need(set(self.documents) == set(DOCS), "三份文稿未齐")
        local_count, external_count = 0, 0
        for name, text in self.documents.items():
            base = (self.workspace / DOCS[name]).parent
            # This is an inline/reference Markdown link check, not a Markdown renderer.
            visible, fenced = [], False
            for line in text.splitlines():
                if re.match(r"^\s*(`{3,}|~{3,})", line):
                    fenced = not fenced
                    continue
                if not fenced:
                    visible.append(re.sub(r"`[^`]*`", "", line))
            content = "\n".join(visible)
            definitions = dict(re.findall(r"(?m)^\s*\[([^\]]+)\]:\s*(.+)$", content))
            targets = [m.group(1) for m in re.finditer(r"!?\[[^\]\n]*\]\(([^\n)]*)\)", content)]
            for match in re.finditer(r"!?\[([^\]\n]+)\]\[([^\]\n]*)\]", content):
                label = match.group(2) or match.group(1)
                need(label in definitions, "Markdown引用链接无定义：" + label)
                targets.append(definitions[label])
            for target in targets:
                target = target.strip()
                if target.startswith("<"):
                    need(">" in target, "链接尖括号未闭合")
                    target = target[1:target.index(">")]
                else:
                    target = re.split(r"\s+[\"']", target, maxsplit=1)[0].strip()
                need(target, "空Markdown链接：" + name)
                url = urlsplit(target)
                if url.scheme in ("https", "http", "mailto"):
                    external_count += 1
                    continue  # Never fetch remote links or mistake them for verified citations.
                need(not url.scheme or (len(url.scheme) == 1 and len(target) > 2 and target[1] == ":"), "不支持链接协议：" + target)
                if target.startswith("#"):
                    path = self.workspace / DOCS[name]
                else:
                    path = self.local(unquote(target.split("#", 1)[0].split("?", 1)[0]), base)
                need(path.exists(), "断开的本地链接：" + name + " -> " + target)
                if path.suffix.lower() in FIGURE_SUFFIXES:
                    if path not in self.figure_files:
                        need(any(target in line and ("历史" in line or "旧" in line) for line in content.splitlines()),
                             "历史图链接须在同段明确标为历史/旧版本：" + target)
                        self.historical_figure_link(path)
                    need(path in self.figure_files, "文稿图件缺少当前或既有验收绑定：" + target)
                if url.fragment and re.fullmatch(r"L\d+", url.fragment) and path.suffix.lower() == ".md":
                    raw, _ = self.raw(path)
                    need(1 <= int(url.fragment[1:]) <= len(raw.decode("utf-8-sig").splitlines()), "链接行号越界：" + target)
                self.links.append(dict(document=name, target=target, resolved=str(path)))
                local_count += 1
        return dict(local_links_existing=local_count, external_links_not_fetched=external_count,
                    coverage="Markdown显式内联/引用链接及L行锚；裸代码路径、网页内容和其他锚语义由人工核对")

    def manual_review(self):
        path = self.workspace / "thesis/final_manual_review_v1.json"
        if not path.exists():
            return dict(status="pending", file=str(path), automatic_scientific_verdict=False)
        review, rb = self.read_json(path)
        same(review.get("schema"), "thesis_final_manual_review_v1", "manual.schema")
        same(review.get("status"), "complete", "manual.status")
        need(review.get("passed") is True, "人工复核记录未通过")
        same(review.get("read_mode"), "final_readonly_text_review", "manual.read_mode")
        for field in ("reviewer", "reviewed_at"):
            need(isinstance(review.get(field), str) and review[field].strip(), "人工复核缺" + field)
        self_hash(review, "review_sha256")
        need(set(review.get("inputs", {})) == set(INPUTS), "人工复核未绑定六输入")
        for name in INPUTS:
            binding_matches(review["inputs"][name], self.bindings[name], "manual.inputs." + name)
        need(set(review.get("documents", {})) == set(DOCS), "人工复核未绑定三文稿")
        for name in DOCS:
            binding_matches(review["documents"][name], self.document_bindings[name], "manual.document." + name, False)
        need(self.visual_binding is not None, "新图review尚未核同")
        binding_matches(review.get("visual_review"), self.visual_binding, "manual.visual_review")
        excerpts = {}
        for group, requirements in (("mustfix", MUSTFIX), ("science_checks", SCIENCE)):
            entries = review.get(group, {})
            need(set(entries) == set(requirements), "人工复核项缺失/未知：" + group)
            for key, item in entries.items():
                need(isinstance(item, dict) and item.get("passed") is True, "人工项未通过：" + key)
                need(isinstance(item.get("assessment"), str) and item["assessment"].strip(), "人工项缺实读评语：" + key)
                paragraphs = item.get("paragraphs")
                need(isinstance(paragraphs, list) and paragraphs, "人工项缺真实段落：" + key)
                seen = set()
                for paragraph in paragraphs:
                    doc = paragraph["document"]
                    need(doc in self.documents, "段落未指向三份最终文稿")
                    lines = self.documents[doc].splitlines()
                    start, end = paragraph["line_start"], paragraph["line_end"]
                    need(type(start) is int and type(end) is int and 1 <= start <= end <= len(lines), "段落行号非法：" + key)
                    actual = "\n".join(lines[start-1:end])
                    need(actual.strip() and actual == paragraph.get("text"), "段落与实际文稿不一致：" + key)
                    seen.add(doc)
                if group == "mustfix":
                    need(set(MUSTFIX[key][1]).issubset(seen), "mustfix未覆盖指定文稿：" + key)
                excerpts[key] = dict(assessment=item["assessment"], paragraphs=paragraphs, status="recorded_pass_bound_to_actual_text")
        self.manual_valid, self.manual_records = True, excerpts
        return dict(status="bound", binding=rb, reviewer=review["reviewer"], excerpts=excerpts,
                    scope="只核实人工记录与当前实件；没有机器推断科学正确")

    def stable_inputs(self):
        for path, binding in list(self.tracked.items()):
            raw = Path(path).read_bytes()
            same(hashlib.sha256(raw).hexdigest(), binding["file_sha256"], "核验期间文件改变：" + path)
            same(len(raw), binding["bytes"], "核验期间文件长度改变：" + path)
        return dict(files_checked=len(self.tracked), mutations_detected=False)


def check(args):
    delivery = Delivery(args.workspace)
    output = delivery.local(args.out)
    need(output.suffix.lower() == ".json" and not output.exists(), "out必须是不存在的新JSON文件")
    need(output.parent.is_dir(), "out父目录不存在，请指定已有目录下的新JSON")
    for name in INPUTS:
        need(output != delivery.local(getattr(args, name)), "out不得覆盖输入路径")
        delivery.run_check("input_" + name, lambda name=name: delivery.load_input(name, getattr(args, name)))
    if set(delivery.values) == set(INPUTS):
        for name, function in (("formal_86_50_4300", delivery.production), ("passed_upstream_audit", delivery.upstream_audit),
                              ("tables_analysis_binding", delivery.table_analysis), ("costs", delivery.cost_summary)):
            delivery.run_check(name, function)
    else:
        delivery.errors.append(dict(id="required_inputs", error="六份正式JSON未齐或schema/hash未通过；不推测待生成结果"))
    if "analysis" in delivery.values:
        delivery.run_check("new_figures_single_gate", delivery.new_figures)
    delivery.run_check("existing_method_figure_binding", delivery.old_method_figure)
    delivery.run_check("final_documents", delivery.load_documents)
    delivery.run_check("document_links", delivery.document_links)
    static_errors = list(delivery.errors)
    if not static_errors:
        delivery.run_check("final_manual_review_record", delivery.manual_review)
    delivery.run_check("unchanged_inputs", delivery.stable_inputs)
    pending = [dict(id=key, requirement=value[0], required_documents=list(value[1]), status="pending_final_readonly_review")
               for key, value in MUSTFIX.items()]
    science = [dict(id=key, requirement=value, status="pending_final_readonly_review") for key, value in SCIENCE.items()]
    errors = delivery.errors
    status = "blocked_static_or_record_invalid" if errors else "static_complete_manual_record_bound" if delivery.manual_valid else "awaiting_final_manual_review"
    report = dict(schema="thesis_delivery_static_check_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        status=status, workspace=str(delivery.workspace), static_artifacts_passed=not static_errors and
        not any(e["id"] == "unchanged_inputs" for e in errors), manual_review_record_valid=delivery.manual_valid and not errors,
        automatic_scientific_verdict=False, final_delivery_verdict="由最终只读复核者另行给出，不由脚本推断",
        inputs=delivery.bindings, documents=delivery.document_bindings, checks=delivery.checks, errors=errors,
        manual_checks=delivery.manual_records if delivery.manual_valid else dict(mustfix=pending, science=science),
        local_links=delivery.links, inspected_files=list(delivery.tracked.values()),
        scope=dict(network_used=False, ssh_used=False, gpu_used=False, query_gt_read=False, weights_read=False,
            prediction_payloads_read=False, old_tests_rerun=False, arithmetic_audits_rerun=False,
            second_visual_review=False, scientific_correctness_by_keywords=False),
        checker_file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    report["report_sha256"] = canonical(report)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print(json.dumps(dict(status=status, static_artifacts_passed=report["static_artifacts_passed"],
        manual_review_record_valid=report["manual_review_record_valid"], automatic_scientific_verdict=False,
        errors=len(errors), output=str(output)), ensure_ascii=False))
    return 1 if errors else 0 if delivery.manual_valid else 2


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("workspace",) + INPUTS + ("out",):
        parser.add_argument("--" + name, required=True)
    try:
        return check(parser.parse_args(argv))
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        print(json.dumps(dict(status="checker_failed", error=type(exc).__name__ + ": " + str(exc),
            automatic_scientific_verdict=False), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
