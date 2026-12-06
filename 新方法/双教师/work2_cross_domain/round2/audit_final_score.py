"""Independent final-score/table arithmetic audit, Python 3.8 standard library only.

Reads ONLY --score JSON, --registry JSON, and --tables JSON (or its directory).
Recomputes existing 25x26 CMs; never opens predictions, checkpoints, geometry or
query GT. Upstream prediction hashes/prevalidation remain the original scorer's
responsibility. A generic partial table is valid intermediate work, but only the
complete preregistered 68-model matrix can pass this FINAL-delivery audit.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import tempfile

PROTOCOL_SHA = "9383535441dc3d979a4ca721d9914943bbb9c60cc043f1c5b19e175debcec1e0"
SOURCE_SHA = "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d"
SEEDS, SHOTS, TRIALS = (20261106, 20261107), (1, 5), tuple(range(1, 6))
MAIN, EXTRA = ("B2_ORTH", "LF0", "LF01"), ("B1", "A1", "LR0", "LF1")
METRICS = ("base", "novel", "all", "hm")
CLASSES = ("table", "window", "cabinet", "door", "chair", "floor", "wall", "monitor", "whiteboard",
           "office chair", "bottle", "doorframe", "keyboard", "window frame", "mouse", "paper", "blinds",
           "trash can", "telephone", "book", "shelf", "sink", "windowsill", "bag", "smoke detector")
COMPARISONS = (("LF0", "B2_ORTH", "完整特征线性头对原型适配基线"),
               ("LF01", "LF0", "固定概率质量保护的净作用"), ("LF01", "B2_ORTH", "保护线性头对原型适配基线"))
ABS_TOL, REL_TOL = 1e-9, 1e-12
SCOPE = {
    "说明": "仅对已生成混淆矩阵和统计结果独立复算；未重读预测或query GT，不替代完整评分。",
    "上游职责": "全部预测文件哈希、原点覆盖及先预测后GT预检由原score工具执行；本审计仅核对其声明和身份引用。",
    "报告器边界": "build_thesis_tables允许中间部分结果；其不验证完整68模型、自哈希或CM。本审计对最终交付缺项硬失败，不修改报告器。",
    "忽略点边界": "CM只含有效GT；跨模型核对有效GT总数和每类行和，ignore只能核对score全局/scene_counts及可选逐模型计数。",
    "零分母": "每类union=0时IoU=0，继续进入7/18/25类宏平均；Base+Novel=0时HM=0。",
    "汇总": "先逐模型按总CM评分，再trial内两个seed等权平均，最后五trial均值和样本SD(n-1)；保留全部负trial。",
    "查询集合": "此前已查看的固定50场景；trial间变化是支持采样变化，不能当作独立query数据集或点级显著性。",
    "阈值": "不作方法选择，不应用首轮0.3门槛。",
}


class AuditError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise AuditError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(value, label):
    need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, label + ": 非法/缺失SHA256")
    return value


def self_hash(value, field, label):
    need(sha(value.get(field), label + "." + field) == canonical({k: v for k, v in value.items() if k != field}),
         label + ": canonical自哈希不符（仅排除根级" + field + "）")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "JSON重复键: " + key)
        result[key] = value
    return result


def read_input(path):
    raw = Path(path).read_bytes()
    def bad_constant(value):
        raise AuditError("JSON含非有限常量: " + value)
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=bad_constant)
    need(isinstance(value, dict), "输入JSON必须是对象: " + str(path))
    return value, dict(path=str(Path(path).resolve()), file_sha256=hashlib.sha256(raw).hexdigest(),
                       canonical_full_sha256=canonical(value), bytes=len(raw))


def integer(value, label, minimum=0):
    need(type(value) is int and minimum <= value <= 2**63 - 1, label + ": 必须为范围内整数，拒绝bool/float")
    return value


def equal(actual, expected, path):
    """Integers/bools exact; unrounded float metrics permit only stated arithmetic tolerance."""
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), path + ": 字段集合不符")
        for key in expected:
            equal(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, list):
        need(isinstance(actual, list) and len(actual) == len(expected), path + ": 数量不符")
        for index, value in enumerate(expected):
            equal(actual[index], value, "%s[%d]" % (path, index))
    elif type(expected) is float:
        need(type(actual) in (float, int) and math.isfinite(actual)
             and math.isclose(actual, expected, abs_tol=ABS_TOL, rel_tol=REL_TOL),
             "%s: 已报=%r，独立复算=%r" % (path, actual, expected))
    else:
        need(type(actual) is type(expected) and actual == expected, "%s: 已报=%r，期望=%r" % (path, actual, expected))


def subset(actual, expected, path):
    need(isinstance(actual, dict) and set(expected).issubset(actual), path + ": 必需字段缺失")
    equal({k: actual[k] for k in expected}, expected, path)


def recompute_cm(cm):
    need(isinstance(cm, list) and len(cm) == 25 and all(isinstance(r, list) and len(r) == 26 for r in cm),
         "CM必须为25x26整数矩阵")
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            integer(value, "CM[%d][%d]" % (i, j))
    support = [sum(row) for row in cm]
    total = integer(sum(support), "CM有效GT总数")
    predicted = [sum(cm[r][c] for r in range(25)) for c in range(25)]
    intersection = [cm[c][c] for c in range(25)]
    union = [support[c] + predicted[c] - intersection[c] for c in range(25)]
    iou = [intersection[c] / union[c] if union[c] else 0.0 for c in range(25)]
    base, novel = math.fsum(iou[:7]) / 7, math.fsum(iou[7:]) / 18
    metric = dict(base=base * 100, novel=novel * 100, all=math.fsum(iou) / 25 * 100,
                  hm=(2 * base * novel / (base + novel) if base + novel else 0.0) * 100)
    block = lambda rows, cols: sum(cm[r][c] for r in rows for c in cols)
    private_b, private_n = block(range(7), [25]), block(range(7, 25), [25])
    counts = dict(valid_gt_points=total, correct_points=sum(intersection), errors_on_valid_gt=total-sum(intersection),
        source_private_predictions_on_valid_gt=private_b+private_n,
        base_to_novel=block(range(7), range(7, 25)), novel_to_base=block(range(7, 25), range(7)),
        novel_to_source_base_including_private=block(range(7, 25), range(7))+private_n,
        base_to_source_private=private_b, novel_to_source_private=private_n,
        within_base_wrong=block(range(7), range(7))-sum(intersection[:7]),
        within_novel_wrong=block(range(7, 25), range(7, 25))-sum(intersection[7:]))
    per_class = [dict(evaluation_id=c, name=CLASSES[c], group="base" if c < 7 else "novel", iou_percent=iou[c]*100,
        intersection=intersection[c], union=union[c], gt_points=support[c], predicted_points=predicted[c],
        false_negative=support[c]-intersection[c], false_positive=predicted[c]-intersection[c],
        source_private_errors=cm[c][25], errors=support[c]-intersection[c], zero_union=union[c] == 0) for c in range(25)]
    return dict(metrics_percent=metric, per_class=per_class, error_counts=counts)


def expected_keys():
    return {(c, k, t, s) for c in MAIN for k in SHOTS for t in TRIALS for s in SEEDS} | {
        (c, 5, 1, s) for c in EXTRA for s in SEEDS}


def model_key(row):
    return tuple(row[k] for k in ("candidate", "shot", "trial", "seed"))


def index_rows(rows, key, label):
    need(isinstance(rows, list), label + ": 必须是列表")
    result = {}
    for row in rows:
        need(isinstance(row, dict), label + ": 行必须是对象")
        identity = key(row)
        need(identity not in result, label + ": 重复行 " + str(identity))
        result[identity] = row
    return result


def registry_check(registry):
    self_hash(registry, "manifest_sha256", "registry")
    subset(registry, dict(schema="cross_domain_frozen_heads_v1", status="complete", protocol_sha256=PROTOCOL_SHA,
        source_checkpoint_sha256=SOURCE_SHA, feature_seed=20261106), "registry")
    rows = registry["models"]
    keyed = index_rows(rows, model_key, "registry.models")
    need(set(keyed) == expected_keys(), "最终登记覆盖必须为完整68模型；缺失=%s；额外=%s" %
         (sorted(expected_keys()-set(keyed)), sorted(set(keyed)-expected_keys())))
    by_id = index_rows(rows, lambda r: r["id"], "registry.ids")
    base_hashes = set()
    for row in rows:
        need(isinstance(row["id"], str) and bool(row["id"]), "空model id")
        for key in ("shot", "trial", "seed", "steps"):
            integer(row.get(key), row["id"] + "." + key, 1)
        need(row["steps"] == 18 * row["shot"] * 10, "不是预声明训练终点: " + row["id"])
        role = "baseline" if row["candidate"] == "B2_ORTH" else "method" if row["candidate"] == "LF0" else "ablation"
        need(row.get("role") == role, "预登记角色不符: " + row["id"])
        linear = row["candidate"] in ("LF0", "LF01", "LR0", "LF1")
        need(row.get("head_type", "prototype") == ("linear" if linear else "prototype"), "头部类型不符")
        if linear:
            need(row.get("feature_space") == ("residual" if row["candidate"] == "LR0" else "full"), "线性特征空间不符")
        for key in ("checkpoint_sha256", "head_sha256", "frozen_base_sha256", "cache_identity_sha256", "initial_head_sha256",
                    "source_head_file_sha256", "result_sha256", "registration_sha256"):
            sha(row.get(key), row["id"] + "." + key)
        path = row.get("checkpoint")
        need(isinstance(path, str) and (PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()), "checkpoint必须绝对路径（本工具不打开）")
        base_hashes.add(row["frozen_base_sha256"])
        if role != "baseline":
            baseline = by_id.get(row.get("baseline_id"), {})
            need(baseline.get("candidate") == "B2_ORTH" and all(baseline.get(k) == row[k]
                 for k in ("shot", "trial", "seed", "cache_identity_sha256", "registration_sha256")), "显式基线身份/支持缓存不符")
    need(base_hashes == {sha(registry.get("frozen_base_sha256"), "registry.frozen_base_sha256")}, "冻结源头跨模型不一致")
    return keyed, by_id


def stats(values):
    need(len(values) > 0, "禁止对空组补零")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((v-mean)**2 for v in values) / (len(values)-1) if len(values) > 1 else None
    return dict(mean=mean, sample_std=None if variance is None else math.sqrt(variance),
                min=min(values), max=max(values), values=values)


def score_trial_summaries(rows, value_key):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["candidate"], row.get("baseline_candidate"), row["role"], row["shot"], row["seed"])].append(row)
    output = []
    for (candidate, baseline, role, shot, seed), group in groups.items():
        group.sort(key=lambda r: r["trial"])
        trials = [r["trial"] for r in group]
        summary = {}
        for name in METRICS:
            result = stats([r[value_key][name] for r in group])
            summary[name] = {k: v for k, v in result.items() if k != "values"}
        output.append(dict(candidate=candidate, baseline_candidate=baseline, role=role, shot=shot, seed=seed,
            trials=trials, n_trials=len(trials), all_five_trials=trials == list(TRIALS),
            missing_trials=sorted(set(TRIALS)-set(trials)), unit="support trial, fixed query and training seed", metrics=summary))
    return output


def score_pairs(rows):
    lookup = {r["id"]: r for r in rows}
    pairs, grouped = [], defaultdict(list)
    for row in rows:
        if row["role"] == "baseline":
            continue
        b = lookup[row["baseline_id"]]
        pair = dict(id=row["id"], baseline_id=b["id"], candidate=row["candidate"], baseline_candidate=b["candidate"],
            role=row["role"], shot=row["shot"], trial=row["trial"], seed=row["seed"],
            gain_pp={k: row["metrics_percent"][k]-b["metrics_percent"][k] for k in METRICS},
            error_count_delta={k: row["error_counts"][k]-b["error_counts"][k] for k in b["error_counts"]},
            per_class=[dict(evaluation_id=i, name=CLASSES[i], iou_delta_pp=a["iou_percent"]-z["iou_percent"],
                union_baseline=z["union"], union_candidate=a["union"], union_delta=a["union"]-z["union"],
                error_delta=a["errors"]-z["errors"], source_private_error_delta=a["source_private_errors"]-z["source_private_errors"])
                for i, (a, z) in enumerate(zip(row["per_class"], b["per_class"]))])
        pairs.append(pair)
        grouped[(pair["candidate"], pair["baseline_candidate"], pair["role"], pair["shot"], pair["trial"])].append(pair)
    stability = []
    for (candidate, baseline, role, shot, trial), group in grouped.items():
        group.sort(key=lambda r: r["seed"])
        signs = [(r["gain_pp"]["hm"] > 0)-(r["gain_pp"]["hm"] < 0) for r in group]
        need([r["seed"] for r in group] == list(SEEDS), "配对组缺训练seed")
        stability.append(dict(candidate=candidate, baseline_candidate=baseline, role=role, shot=shot, trial=trial,
            training_seeds=list(SEEDS), both_training_seeds_present=True,
            hm_gain_pp_by_seed={str(r["seed"]): r["gain_pp"]["hm"] for r in group},
            same_HM_direction=len(set(signs)) == 1, both_HM_positive=all(s > 0 for s in signs),
            statement="descriptive stability only; no success threshold or selection decision"))
    return pairs, stability


def compare_rows(actual, expected, keys, label):
    key = lambda row: tuple(row[k] for k in keys)
    a, e = index_rows(actual, key, label), index_rows(expected, key, "recomputed." + label)
    need(set(a) == set(e), label + ": 缺失/额外汇总行")
    for identity, expected_row in e.items():
        equal(a[identity], expected_row, label + str(identity))


def expected_tables(rows, score_file_sha256, query_history):
    lookup = {model_key(r): r for r in rows}
    trial_rows = []
    for candidate in sorted(set(r["candidate"] for r in rows)):
        for shot in SHOTS:
            trials = TRIALS if candidate in MAIN else (1,) if shot == 5 else ()
            for trial in trials:
                pair = [lookup[(candidate, shot, trial, seed)] for seed in SEEDS]
                trial_rows.append(dict(candidate=candidate, shot=shot, trial=trial,
                    **{k: math.fsum(r["metrics_percent"][k] for r in pair)/2 for k in METRICS}))
    groups = defaultdict(list)
    for row in trial_rows:
        groups[(row["candidate"], row["shot"])].append(row)
    summaries = [dict(candidate=c, shot=k, trials=[r["trial"] for r in group], all_five_trials=len(group) == 5,
                      **{m: stats([r[m] for r in group]) for m in METRICS}) for (c, k), group in sorted(groups.items())]
    comparisons = []
    for method, baseline, label in COMPARISONS:
        for shot in SHOTS:
            trials = []
            for trial in TRIALS:
                seed_rows = []
                for seed in SEEDS:
                    a, b = lookup[(method, shot, trial, seed)], lookup[(baseline, shot, trial, seed)]
                    need(a["cache_identity_sha256"] == b["cache_identity_sha256"], "预声明比较支持缓存不一致")
                    seed_rows.append(dict(seed=seed, **{k: a["metrics_percent"][k]-b["metrics_percent"][k] for k in METRICS}))
                trials.append(dict(trial=trial, seeds=seed_rows, **{k: math.fsum(r[k] for r in seed_rows)/2 for k in METRICS}))
            comparisons.append(dict(method=method, baseline=baseline, label=label, shot=shot, trials=trials, all_five_trials=True,
                trial_mean_HM_positive=sum(r["hm"] > 0 for r in trials),
                both_seeds_HM_positive=sum(all(s["hm"] > 0 for s in r["seeds"]) for r in trials),
                **{k: stats([r[k] for r in trials]) for k in METRICS}))
    return dict(schema="thesis_fixed_confirmation_tables_v1", score_sha256=score_file_sha256,
        policy="Average two training seeds within each support trial, then mean and sample SD across trials; query shared.",
        summaries=summaries, predeclared_comparisons=comparisons, trial_rows=trial_rows,
        query_history=query_history, no_significance_claim=True)


def audit(score, registry, tables, score_file_sha256):
    registry_keyed, registered = registry_check(registry)
    self_hash(score, "report_sha256", "score")
    subset(score, dict(schema="cross_domain_frozen_head_scores_v1", status="complete", protocol_sha256=PROTOCOL_SHA,
        registry_sha256=canonical(registry), completed_original_scenes=50, predictions_prevalidated=50*68), "score")
    sha(score.get("identity_sha256"), "score.identity_sha256")
    sha(score.get("prediction_manifest_sha256"), "score.prediction_manifest_sha256")
    global_counts = {k: integer(score.get(k), "score." + k) for k in ("raw_points", "valid_gt_points", "ignored_gt_points")}
    need(global_counts["raw_points"] == global_counts["valid_gt_points"]+global_counts["ignored_gt_points"], "全局raw/valid/ignore不守恒")
    scenes = score.get("scene_counts")
    need(isinstance(scenes, list) and len(scenes) == 50, "必须有50场景计数")
    seen = set()
    for index, scene in enumerate(scenes):
        need(scene.get("scene_index") == index and type(scene.get("scene_index")) is int and
             re.fullmatch(r"[0-9a-f]{10}", scene.get("scene", "")) is not None and scene["scene"] not in seen, "场景索引/身份重复或非法")
        seen.add(scene["scene"])
        count = {k: integer(scene.get(k), "scene." + k) for k in global_counts}
        need(count["raw_points"] == count["valid_gt_points"]+count["ignored_gt_points"], "场景raw/valid/ignore不守恒")
    need(all(sum(s[k] for s in scenes) == value for k, value in global_counts.items()), "场景计数之和不等于全局")
    models = index_rows(score.get("models"), lambda r: r["id"], "score.models")
    need(set(models) == set(registered), "score与registry模型集合不一致")
    calculated, support_reference, zero_union = [], None, {}
    for row in registry["models"]:
        model = models[row["id"]]
        subset(model, row, "score.model.identity." + row["id"])
        result = recompute_cm(model.get("confusion_25x26"))
        equal(model.get("metrics_percent"), result["metrics_percent"], row["id"] + ".metrics")
        equal(model.get("per_class"), result["per_class"], row["id"] + ".per_class")
        equal(model.get("error_counts"), result["error_counts"], row["id"] + ".error_counts")
        need(result["error_counts"]["valid_gt_points"] == global_counts["valid_gt_points"], "跨模型有效GT总数不一致")
        support = [c["gt_points"] for c in result["per_class"]]
        need(support_reference is None or support == support_reference, "跨模型逐类GT行和不一致")
        support_reference = support
        for key, value in global_counts.items():
            if key in model:
                equal(model[key], value, row["id"] + "." + key)
        zero_union[row["id"]] = [c["evaluation_id"] for c in result["per_class"] if c["zero_union"]]
        calculated.append(dict(row, **result))
    pairs, stability = score_pairs(calculated)
    summary_keys = ("candidate", "baseline_candidate", "role", "shot", "seed")
    compare_rows(score.get("trial_summaries"), score_trial_summaries(calculated, "metrics_percent"), summary_keys, "score.trial_summaries")
    compare_rows(score.get("paired_per_trial"), pairs, ("id",), "score.paired_per_trial")
    compare_rows(score.get("paired_trial_summaries"), score_trial_summaries(pairs, "gain_pp"), summary_keys, "score.paired_trial_summaries")
    compare_rows(score.get("two_training_seed_stability"), stability,
                 ("candidate", "baseline_candidate", "role", "shot", "trial"), "score.two_seed_stability")
    subset(score.get("selection"), dict(performed=False, continuation_gate_0_3_applied=False), "score.selection")
    need(isinstance(score.get("query_history"), str) and score["query_history"], "缺查询历史说明")
    expected = expected_tables(calculated, score_file_sha256, score["query_history"])
    # tables.json has NO self-hash in its actual schema; score_sha256 is a FILE hash.
    equal(tables, expected, "tables")
    return dict(models_checked=68, original_scenes_claimed_by_score=50, upstream_predictions_prevalidated_claim=3400,
        registered_key_coverage="main 3 candidates x 2 shots x 5 trials x 2 seeds + 4 ablations x k5/trial1 x 2 seeds",
        valid_gt_per_model=global_counts["valid_gt_points"], shared_class_gt_points=support_reference,
        raw_points=global_counts["raw_points"], ignored_gt_points=global_counts["ignored_gt_points"],
        zero_union_evaluation_ids_by_model=zero_union, score_derived_summaries_checked=True,
        tables_trial_rows=len(expected["trial_rows"]), tables_summary_rows=len(expected["summaries"]),
        predeclared_comparisons_checked=expected["predeclared_comparisons"], float_absolute_tolerance=ABS_TOL,
        float_relative_tolerance=REL_TOL, integers_and_booleans_exact=True,
        hash_relations=dict(score_report="canonical(score without root report_sha256)",
            registry_manifest="canonical(registry without root manifest_sha256)",
            score_registry="canonical(full registry including manifest_sha256)",
            tables_score="SHA256 of exact input score file bytes; NOT score.report_sha256",
            tables_self_hash="absent by actual tables schema; audit records file and full canonical hashes"))


def atomic_output(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need(not path.exists(), "拒绝覆盖已有审计文件")
    fd, name = tempfile.mkstemp(prefix="." + path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write((json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def audit_files(score_path, registry_path, tables_path):
    result = dict(schema="cross_domain_final_score_audit_v1", passed=False, scope=SCOPE, inputs={})
    try:
        values = {}
        for name, path in (("score", score_path), ("registry", registry_path), ("tables", tables_path)):
            values[name], result["inputs"][name] = read_input(path)
        result["checks"] = audit(values["score"], values["registry"], values["tables"], result["inputs"]["score"]["file_sha256"])
        result["passed"] = True
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
    result["audit_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["audit_sha256"] = canonical(result)
    return result


def synthetic_fixture():
    """Tiny but complete 68-model fixture; no dataset/model/prediction files."""
    models = []
    for candidate, shot, trial, seed in sorted(expected_keys()):
        mid, cache = "%s_k%d_t%d_s%d" % (candidate, shot, trial, seed), canonical([shot, trial])
        linear = candidate in ("LF0", "LF01", "LR0", "LF1")
        row = dict(id=mid, candidate=candidate, shot=shot, trial=trial, seed=seed,
            role="baseline" if candidate == "B2_ORTH" else "method" if candidate == "LF0" else "ablation",
            head_type="linear" if linear else "prototype", checkpoint="/synthetic/"+mid+".pth", steps=18*shot*10,
            checkpoint_sha256="1"*64, head_sha256=canonical(mid), frozen_base_sha256="2"*64,
            cache_identity_sha256=cache, initial_head_sha256="3"*64, source_head_file_sha256="4"*64,
            result_sha256="5"*64, registration_sha256=cache)
        if linear:
            row["feature_space"] = "residual" if candidate == "LR0" else "full"
        if row["role"] != "baseline":
            row["baseline_id"] = "B2_ORTH_k%d_t%d_s%d" % (shot, trial, seed)
        models.append(row)
    registry = dict(schema="cross_domain_frozen_heads_v1", status="complete", protocol_sha256=PROTOCOL_SHA,
        source_checkpoint_sha256=SOURCE_SHA, feature_seed=20261106, frozen_base_sha256="2"*64, models=models)
    registry["manifest_sha256"] = canonical(registry)
    scored = []
    for row in models:
        cm = [[0]*26 for _ in range(25)]
        gain = {"B2_ORTH": 0, "LF0": (-3 if row["trial"] == 1 else 2), "LF01": -1}.get(row["candidate"], 1)
        for c in range(25):
            correct = 30 + row["trial"]*2 + (row["seed"]-SEEDS[0])*3 + c%7 + gain
            cm[c][c], cm[c][(c+1)%25], cm[c][25] = correct, 10, 100-correct-10
        scored.append(dict(row, **recompute_cm(cm), confusion_25x26=cm, protocol_metrics_crosscheck=True))
    pairs, stability = score_pairs(scored)
    score = dict(schema="cross_domain_frozen_head_scores_v1", status="complete", protocol_sha256=PROTOCOL_SHA,
        registry_sha256=canonical(registry), identity_sha256="6"*64, prediction_manifest_sha256="7"*64,
        completed_original_scenes=50, predictions_prevalidated=3400, raw_points=3000, valid_gt_points=2500, ignored_gt_points=500,
        models=scored, query_history="synthetic previously seen fixed validation set",
        scene_counts=[dict(scene="%010x" % i, scene_index=i, raw_points=60, valid_gt_points=50, ignored_gt_points=10) for i in range(50)],
        trial_summaries=score_trial_summaries(scored, "metrics_percent"), paired_per_trial=pairs,
        paired_trial_summaries=score_trial_summaries(pairs, "gain_pp"), two_training_seed_stability=stability,
        selection=dict(performed=False, continuation_gate_0_3_applied=False))
    score["report_sha256"] = canonical(score)
    raw = (json.dumps(score, ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    return score, registry, expected_tables(scored, hashlib.sha256(raw).hexdigest(), score["query_history"]), raw


def self_test():
    from copy import deepcopy
    score, registry, tables, raw = synthetic_fixture()
    file_hash, tests = hashlib.sha256(raw).hexdigest(), []
    def rejects(name, callback):
        try:
            callback()
        except (AuditError, KeyError, TypeError, ValueError):
            tests.append(dict(test=name, passed=True))
        else:
            raise AssertionError("Expected rejection: " + name)
    audit(score, registry, tables, file_hash)
    tests.append(dict(test="完整68模型与三对六组表通过", passed=True))
    toy = [[0]*26 for _ in range(25)]
    toy[0][0], toy[0][25], toy[7][7] = 2, 1, 3
    result = recompute_cm(toy)
    equal(result["per_class"][0]["iou_percent"], 200/3, "toy.iou")
    equal(result["error_counts"]["source_private_predictions_on_valid_gt"], 1, "toy.private")
    equal(result["metrics_percent"]["base"], (2/3)/7*100, "toy.base")
    equal(result["metrics_percent"]["novel"], 100/18, "toy.novel")
    need(result["per_class"][1]["zero_union"] and result["per_class"][1]["iou_percent"] == 0., "zero_union policy")
    equal(recompute_cm([[0]*26 for _ in range(25)])["metrics_percent"], {k: 0.0 for k in METRICS}, "zero.metrics")
    tests.append(dict(test="源私有FN、零union纳入宏均值、HM零分母", passed=True))
    for value in (True, 1.0, -1, 2**63):
        bad = deepcopy(toy)
        bad[0][0] = value
        rejects("非法CM元素%r" % value, lambda bad=bad: recompute_cm(bad))
    rejects("非法CM维度", lambda: recompute_cm(toy[:24]))
    large = [[0]*26 for _ in range(25)]
    large[0][0], large[0][25] = 2**53+1, 7
    need(recompute_cm(large)["error_counts"]["valid_gt_points"] == 2**53+8, "integer precision loss")
    tests.append(dict(test="大于2^53整数计数无浮点截断", passed=True))
    bad_registry = deepcopy(registry)
    bad_registry["models"] = [r for r in bad_registry["models"] if not (r["candidate"] == "LF0" and r["shot"] == 1 and r["trial"] == 5)]
    bad_registry.pop("manifest_sha256")
    bad_registry["manifest_sha256"] = canonical(bad_registry)
    rejects("两个seed全缺的整trial必须失败", lambda: audit(score, bad_registry, tables, file_hash))
    bad_score = deepcopy(score)
    bad_score["models"][0]["metrics_percent"]["hm"] += 1
    rejects("未重签评分自哈希失败", lambda: audit(bad_score, registry, tables, file_hash))
    bad_score.pop("report_sha256")
    bad_score["report_sha256"] = canonical(bad_score)
    rejects("重签也不能掩盖错误HM", lambda: audit(bad_score, registry, tables, file_hash))
    bad_score = deepcopy(score)
    bad_score["models"][0]["confusion_25x26"][0][25] += 1
    model = bad_score["models"][0]
    model.update(recompute_cm(model["confusion_25x26"]))
    bad_score.pop("report_sha256")
    bad_score["report_sha256"] = canonical(bad_score)
    rejects("CM和指标同步改动仍因跨模型GT不同失败", lambda: audit(bad_score, registry, tables, file_hash))
    bad_score = deepcopy(score)
    bad_score["scene_counts"][0]["ignored_gt_points"] += 1
    bad_score.pop("report_sha256")
    bad_score["report_sha256"] = canonical(bad_score)
    rejects("场景ignore计数不守恒", lambda: audit(bad_score, registry, tables, file_hash))
    bad_tables = deepcopy(tables)
    bad_tables["score_sha256"] = score["report_sha256"]
    need(file_hash != score["report_sha256"], "Fixture must separate bytes and self hash")
    rejects("文件SHA不能替换为评分自哈希", lambda: audit(score, registry, bad_tables, file_hash))
    rejects("空白变化只改变文件SHA也必须重新绑定表格", lambda: audit(score, registry, tables, hashlib.sha256(raw+b" ").hexdigest()))
    bad_tables = deepcopy(tables)
    bad_tables["summaries"][0]["hm"]["sample_std"] = 0.0
    rejects("不能把样本标准差填零", lambda: audit(score, registry, bad_tables, file_hash))
    bad_tables = deepcopy(tables)
    comparison = bad_tables["predeclared_comparisons"][0]
    need(comparison["trials"][0]["hm"] < 0, "Fixture needs a negative trial")
    comparison["trials"] = [r for r in comparison["trials"] if r["hm"] >= 0]
    rejects("不能过滤负收益trial", lambda: audit(score, registry, bad_tables, file_hash))
    need(stats([1., 3.])["sample_std"] == math.sqrt(2.) and stats([3.])["sample_std"] is None, "Sample SD convention")
    tests.append(dict(test="样本SD分母n−1且单trial为null", passed=True))
    with tempfile.TemporaryDirectory(prefix="final_score_audit_synthetic_") as tmp:
        root = Path(tmp)
        paths = [root/n for n in ("score.json", "registry.json", "tables.json")]
        paths[0].write_bytes(raw)
        for path, value in zip(paths[1:], (registry, tables)):
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        result = audit_files(*paths)
        need(result["passed"], "File audit failed: " + result.get("error", ""))
        self_hash(result, "audit_sha256", "audit")
        atomic_output(root/"audit.json", result)
        rejects("拒绝覆盖审计输出", lambda: atomic_output(root/"audit.json", result))
        paths[0].write_text('{"x":1,"x":2}', encoding="utf-8")
        rejects("拒绝JSON重复键", lambda: read_input(paths[0]))
        paths[0].write_text('{"x":NaN}', encoding="utf-8")
        rejects("拒绝JSON NaN", lambda: read_input(paths[0]))
    return dict(passed=True, tests=len(tests), results=tests, scope="本地合成边界；不是最终真实评分审计")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "registry", "tables", "out"):
        parser.add_argument("--"+name)
    parser.add_argument("--self-test", action="store_true", help="Synthetic CPU tests; no actual artifacts or query GT")
    args = parser.parse_args()
    if args.self_test:
        need(not any(getattr(args, k) for k in ("score", "registry", "tables", "out")), "self-test不与真实输入混用")
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
        return 0
    for name in ("score", "registry", "tables", "out"):
        if not getattr(args, name):
            parser.error("required: --"+name)
    tables_path = Path(args.tables)/"tables.json" if Path(args.tables).is_dir() else Path(args.tables)
    output = Path(args.out)
    need(output.resolve() not in {Path(args.score).resolve(), Path(args.registry).resolve(), tables_path.resolve()}, "审计输出不能覆盖输入")
    need(not output.exists(), "拒绝覆盖已有审计文件")
    result = audit_files(args.score, args.registry, tables_path)
    atomic_output(output, result)
    print(json.dumps(dict(passed=result["passed"], out=str(output.resolve()), error=result.get("error"), scope=SCOPE["说明"]), ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AuditError, OSError, KeyError, TypeError, OverflowError) as exc:
        print("审计失败：" + str(exc), file=sys.stderr)
        raise SystemExit(1)
