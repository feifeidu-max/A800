"""Thesis class/flow/ablation tables from an independently audited final score.

Python 3.8; numerical tables use only the standard library. Reads score, registry
and audit JSON, never prediction/geometry/checkpoint/query-GT arrays. Plotting is
optional and requires explicitly supplied Chinese font coverage and matplotlib.
No candidate selection, favorable-trial filtering, or significance claims.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

MAIN = ("B2_ORTH", "LF0", "LF01")
ABLATIONS = ("B1", "B2_ORTH", "LF0", "LF01", "LR0", "LF1", "A1")
EXTRA = ("B1", "A1", "LR0", "LF1")
SHOTS, TRIALS, SEEDS = (1, 5), (1, 2, 3, 4, 5), (20261106, 20261107)
METRICS = ("base", "novel", "all", "hm")
MAIN_PAIRS = (("LF0", "B2_ORTH"), ("LF01", "LF0"), ("LF01", "B2_ORTH"))
ABLATION_PAIRS = (("B2_ORTH", "B1"), ("LF0", "B2_ORTH"), ("LF01", "LF0"),
                  ("LR0", "LF0"), ("LF1", "LF01"), ("A1", "B1"))
CLASS_EN = ("table", "window", "cabinet", "door", "chair", "floor", "wall", "monitor", "whiteboard",
    "office chair", "bottle", "doorframe", "keyboard", "window frame", "mouse", "paper", "blinds",
    "trash can", "telephone", "book", "shelf", "sink", "windowsill", "bag", "smoke detector")
CLASS_ZH = ("桌", "窗", "柜", "门", "椅", "地板", "墙", "显示器", "白板", "办公椅", "瓶子", "门框", "键盘",
    "窗框", "鼠标", "纸", "百叶窗", "垃圾桶", "电话", "书", "搁板", "水槽", "窗台", "包", "烟雾探测器")
FLOW_KEYS = ("correct", "within_group_wrong", "cross_group_wrong", "source_private")
FLOW_ZH = ("正确", "同组错", "跨组错", "源私有")
PROTOCOL_SHA = "9383535441dc3d979a4ca721d9914943bbb9c60cc043f1c5b19e175debcec1e0"
SOURCE_SHA = "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d"
SCOPE = dict(
    input_gate="必须独立审计PASS，自哈希有效并绑定score/registry原文件SHA256，完整68模型。",
    class_statistics="先每模型IoU，再每trial双seed等权平均，再五trial均值及样本SD(n-1)；绝不从平均CM重算IoU。",
    raw_counts="68模型每类TP/FP/FN/union及组流动原整数计数完整保留；汇总count均值不能当作原始计数。",
    flow="每模型按base或novel GT组分母，分正确/同组错/跨组错/源私有，四项互斥且合计分母。比例单位%。",
    zero_denominator="类union=0沿原协议IoU=0；GT组分母=0时比例为null。任何未定义seed/trial使该汇总未定义，禁止删项或补零。",
    ablation="仅k5/trial1七候选两个seed及六固定对照；双seed差值均值不代表五trial统计，support-trial SD不适用。",
    query_history="已见过的固定50场景；支持trial共享query，非独立query数据集。不能把点或训练seed当独立支持trial。",
    selection="固定候选、协议类别顺序、所有trial和负值均保留；本工具不选方法/阈值/checkpoint、不作显著性判断。",
    limits="只处理已生成CM/评分和审计JSON，不读query GT、不再次验证全部预测文件；上游预测hash预检仍由原score负责。",
    visual_review="图形为待视觉验收产物；真实数据生成后统一验收，不因脚本运行通过就声称已验收。")


class AnalysisError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise AnalysisError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def self_hash(value, field):
    need(value.get(field) == canonical({k: v for k, v in value.items() if k != field}), "自哈希不符: " + field)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            need(key not in result, "JSON重复键: " + key)
            result[key] = value
        return result
    def invalid(value):
        raise AnalysisError("JSON非有限数值: " + value)
    raw = Path(path).read_bytes()
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
    need(isinstance(value, dict), "JSON必须为对象")
    return value, dict(path=str(Path(path).resolve()), file_sha256=hashlib.sha256(raw).hexdigest(),
                       canonical_full_sha256=canonical(value), bytes=len(raw))


def expected_keys():
    return {(c, k, t, s) for c in MAIN for k in SHOTS for t in TRIALS for s in SEEDS} | {
        (c, 5, 1, s) for c in EXTRA for s in SEEDS}


def key(row):
    return tuple(row[k] for k in ("candidate", "shot", "trial", "seed"))


def close(actual, expected, label):
    need(type(actual) in (int, float) and math.isfinite(actual) and
         math.isclose(actual, expected, abs_tol=1e-9, rel_tol=1e-12), "数值不符: " + label)


def load_verified(score_path, registry_path, audit_path):
    data, bindings = {}, {}
    for name, path in (("score", score_path), ("registry", registry_path), ("audit", audit_path)):
        data[name], bindings[name] = read_json(path)
    score, registry, audit = data["score"], data["registry"], data["audit"]
    self_hash(audit, "audit_sha256")
    need(audit.get("schema") == "cross_domain_final_score_audit_v1" and audit.get("passed") is True,
         "必须提供audit_final_score通过的审计")
    for name in ("score", "registry"):
        bound = audit.get("inputs", {}).get(name, {})
        need(all(bound.get(k) == bindings[name][k] for k in ("file_sha256", "canonical_full_sha256", "bytes")),
             "审计未绑定当前原文件: " + name)
    checks = audit.get("checks", {})
    need(checks.get("models_checked") == 68 and checks.get("original_scenes_claimed_by_score") == 50
         and checks.get("upstream_predictions_prevalidated_claim") == 3400
         and checks.get("score_derived_summaries_checked") is True, "审计覆盖不完整")
    self_hash(score, "report_sha256")
    self_hash(registry, "manifest_sha256")
    need(score.get("schema") == "cross_domain_frozen_head_scores_v1" and score.get("status") == "complete"
         and score.get("completed_original_scenes") == 50 and score.get("predictions_prevalidated") == 3400,
         "非完整最终评分")
    need(registry.get("schema") == "cross_domain_frozen_heads_v1" and registry.get("status") == "complete"
         and registry.get("protocol_sha256") == score.get("protocol_sha256") == PROTOCOL_SHA
         and registry.get("source_checkpoint_sha256") == SOURCE_SHA
         and score.get("registry_sha256") == canonical(registry), "协议/注册表身份不符")
    for collection in (registry.get("models"), score.get("models")):
        need(isinstance(collection, list) and len(collection) == 68 and {key(r) for r in collection} == expected_keys()
             and len({r["id"] for r in collection}) == 68, "必须完整68模型，不得丢trial或seed")
        need(all(type(r[n]) is int for r in collection for n in ("shot", "trial", "seed")), "shot/trial/seed必须整数")
    registered, scored = {r["id"]: r for r in registry["models"]}, {r["id"]: r for r in score["models"]}
    need(set(registered) == set(scored), "score与registry模型ID不同")
    for mid, row in registered.items():
        need(all(scored[mid].get(k) == v for k, v in row.items()), "score中模型登记身份不符: " + mid)
    for name, target in (("valid_gt_per_model", "valid_gt_points"), ("raw_points", "raw_points"), ("ignored_gt_points", "ignored_gt_points")):
        need(checks.get(name) == score.get(target), "审计/评分点计数不符: " + name)
    need(score.get("selection", {}).get("performed") is False, "输入声明进行了query选择，拒绝正式分析")
    return score, registry, bindings


def summary(values):
    need(bool(values) and all(v is None or (type(v) in (int, float) and math.isfinite(v)) for v in values), "非法汇总值")
    missing = sum(v is None for v in values)
    result = dict(n=len(values), undefined_count=missing, values=list(values), mean=None, sample_std=None, min=None, max=None)
    if not missing:
        mean = math.fsum(values)/len(values)
        result.update(mean=mean, sample_std=math.sqrt(math.fsum((v-mean)**2 for v in values)/(len(values)-1)) if len(values)>1 else None,
                      min=min(values), max=max(values))
    return result


def two_level(values):
    need(set(values) == {(t, s) for t in TRIALS for s in SEEDS}, "两级统计必须完整5trial×2seed")
    rows = []
    for trial in TRIALS:
        pair = [values[(trial, seed)] for seed in SEEDS]
        rows.append(dict(trial=trial, seed_values={str(s): values[(trial, s)] for s in SEEDS}, seed_mean=summary(pair)["mean"]))
    return dict(trials=rows, across_trials=summary([r["seed_mean"] for r in rows]),
                aggregation="two-seed mean within trial, then five-support-trial mean/sample SD")


def group_flow(cm, group):
    need(group in ("base", "novel"), "非法GT组")
    rows, other = (range(7), range(7, 25)) if group == "base" else (range(7, 25), range(7))
    denominator = sum(sum(cm[r]) for r in rows)
    correct = sum(cm[r][r] for r in rows)
    counts = dict(correct=correct, within_group_wrong=sum(cm[r][c] for r in rows for c in rows)-correct,
        cross_group_wrong=sum(cm[r][c] for r in rows for c in other), source_private=sum(cm[r][25] for r in rows))
    need(sum(counts.values()) == denominator, "四类流动计数不守恒")
    return dict(gt_group=group, denominator_gt_points=denominator, counts=counts,
        percent={k: counts[k]/denominator*100 if denominator else None for k in FLOW_KEYS})


def raw_model(row):
    cm = row.get("confusion_25x26")
    need(isinstance(cm, list) and len(cm) == 25 and all(isinstance(r, list) and len(r) == 26 for r in cm)
         and all(type(v) is int and 0 <= v <= 2**63-1 for r in cm for v in r), "非法25×26整数CM")
    classes = []
    need(len(row.get("per_class", [])) == 25, "逐类结果必须25类")
    for i, expected_name in enumerate(CLASS_EN):
        reported = row["per_class"][i]
        tp, gt, pred = cm[i][i], sum(cm[i]), sum(r[i] for r in cm)
        fp, fn = pred-tp, gt-tp
        union = tp+fp+fn
        iou = tp/union*100 if union else 0.0
        need(reported.get("evaluation_id") == i and reported.get("name") == expected_name, "类别顺序不符")
        for name, value in dict(intersection=tp, false_positive=fp, false_negative=fn, union=union,
                                gt_points=gt, predicted_points=pred, source_private_errors=cm[i][25]).items():
            need(type(reported.get(name)) is int and reported[name] == value, "原始计数不符: " + name)
        close(reported.get("iou_percent"), iou, "per_class.iou")
        classes.append(dict(evaluation_id=i, name=expected_name, name_zh=CLASS_ZH[i], group="base" if i<7 else "novel",
            TP=tp, FP=fp, FN=fn, union=union, gt_points=gt, predicted_points=pred,
            source_private_errors=cm[i][25], zero_union=union == 0, iou_percent=reported["iou_percent"]))
    metrics = row["metrics_percent"]
    need(set(metrics) == set(METRICS) and all(type(v) in (int, float) and math.isfinite(v) for v in metrics.values()), "非法模型指标")
    base, novel = math.fsum(c["iou_percent"] for c in classes[:7])/7, math.fsum(c["iou_percent"] for c in classes[7:])/18
    for name, value in dict(base=base, novel=novel, all=math.fsum(c["iou_percent"] for c in classes)/25,
                           hm=2*base*novel/(base+novel) if base+novel else 0.).items():
        close(metrics[name], value, "model."+name)
    return dict({k: row[k] for k in ("id", "candidate", "role", "shot", "trial", "seed", "head_sha256", "cache_identity_sha256")},
                metrics_percent=metrics, classes=classes, flows={g: group_flow(cm, g) for g in ("base", "novel")})


def build_analysis(score, bindings):
    models = [raw_model(r) for r in score["models"]]
    lookup = {key(r): r for r in models}
    need(len(models) == 68 and set(lookup) == expected_keys(), "分析模型覆盖不完整")
    gt_reference = [c["gt_points"] for c in models[0]["classes"]]
    need(all([c["gt_points"] for c in r["classes"]] == gt_reference for r in models), "模型间GT分母不同")
    main_metrics, class_rows, flows = [], [], []
    for candidate in MAIN:
        for shot in SHOTS:
            selected = {(t, s): lookup[(candidate, shot, t, s)] for t in TRIALS for s in SEEDS}
            main_metrics.append(dict(candidate=candidate, shot=shot, metrics={m: two_level({k: r["metrics_percent"][m] for k, r in selected.items()}) for m in METRICS}))
            for i in range(25):
                class_rows.append(dict(candidate=candidate, shot=shot, evaluation_id=i, name=CLASS_EN[i], name_zh=CLASS_ZH[i],
                    iou_percent=two_level({k: r["classes"][i]["iou_percent"] for k, r in selected.items()})))
            for group in ("base", "novel"):
                chosen = {k: r["flows"][group] for k, r in selected.items()}
                flows.append(dict(candidate=candidate, shot=shot, gt_group=group,
                    denominator_gt_points=two_level({k: f["denominator_gt_points"] for k, f in chosen.items()}),
                    counts={part: two_level({k: f["counts"][part] for k, f in chosen.items()}) for part in FLOW_KEYS},
                    percent={part: two_level({k: f["percent"][part] for k, f in chosen.items()}) for part in FLOW_KEYS}))
    pairs, class_deltas = [], []
    for method, baseline in MAIN_PAIRS:
        for shot in SHOTS:
            pair = {(t, s): (lookup[(method, shot, t, s)], lookup[(baseline, shot, t, s)]) for t in TRIALS for s in SEEDS}
            need(all(a["cache_identity_sha256"] == b["cache_identity_sha256"] for a, b in pair.values()), "固定配对支持缓存不同")
            pairs.append(dict(method=method, baseline=baseline, shot=shot,
                gain_pp={m: two_level({k: a["metrics_percent"][m]-b["metrics_percent"][m] for k, (a, b) in pair.items()}) for m in METRICS}))
            for i in range(25):
                class_deltas.append(dict(method=method, baseline=baseline, shot=shot, evaluation_id=i, name_zh=CLASS_ZH[i],
                    iou_delta_pp=two_level({k: a["classes"][i]["iou_percent"]-b["classes"][i]["iou_percent"] for k, (a, b) in pair.items()})))
    ablation_rows, ablation_pairs = [], []
    for candidate in ABLATIONS:
        group = [lookup[(candidate, 5, 1, seed)] for seed in SEEDS]
        ablation_rows.append(dict(candidate=candidate, shot=5, trial=1,
            seed_rows=[dict(id=r["id"], seed=r["seed"], metrics_percent=r["metrics_percent"], flows=r["flows"]) for r in group],
            metrics_seed_mean={m: math.fsum(r["metrics_percent"][m] for r in group)/2 for m in METRICS},
            support_trial_sample_std=None, n_support_trials=1))
    for method, baseline in ABLATION_PAIRS:
        seed_rows = []
        for seed in SEEDS:
            a, b = lookup[(method, 5, 1, seed)], lookup[(baseline, 5, 1, seed)]
            need(a["cache_identity_sha256"] == b["cache_identity_sha256"], "消融配对支持缓存不同")
            seed_rows.append(dict(seed=seed, model_id=a["id"], baseline_id=b["id"],
                gain_pp={m: a["metrics_percent"][m]-b["metrics_percent"][m] for m in METRICS},
                class_iou_delta_pp=[x["iou_percent"]-y["iou_percent"] for x, y in zip(a["classes"], b["classes"])],
                flow_count_delta={g: {part: a["flows"][g]["counts"][part]-b["flows"][g]["counts"][part] for part in FLOW_KEYS} for g in ("base", "novel")}))
        ablation_pairs.append(dict(method=method, baseline=baseline, shot=5, trial=1, seed_rows=seed_rows,
            gain_seed_mean_pp={m: math.fsum(r["gain_pp"][m] for r in seed_rows)/2 for m in METRICS},
            support_trial_sample_std=None, n_support_trials=1))
    return dict(schema="thesis_class_flow_ablation_analysis_v1", status="complete", inputs=bindings, scope=SCOPE,
        metrics_unit="percent", difference_unit="percentage points", class_order=list(CLASS_EN),
        raw_models=models, main_metrics=main_metrics, main_class_iou=class_rows, main_gt_group_flows=flows,
        main_paired_gains=pairs, main_class_deltas=class_deltas, ablation_k5_trial1=ablation_rows,
        ablation_fixed_contrasts=ablation_pairs, candidate_selection_performed=False, negative_trials_retained=True,
        tool_sha256=file_sha(__file__))


def fmt(value):
    return "未定义" if value is None else "%.4f" % value


def fmt_stat(two):
    s = two["across_trials"]
    return ("未定义（不丢弃缺项）" if s["mean"] is None else "%s ± %s" % (fmt(s["mean"]), fmt(s["sample_std"])))


def markdown(report):
    lines = ["# 逐类、误判流动与固定消融分析", "", "输入通过独立最终评分审计，完整68模型。数值来自已见固定50场景的评分；本工具未读query GT，也未重新验证预测NPZ。", ""]
    lines += ["- **%s**：%s" % (k, v) for k, v in SCOPE.items()]
    lines += ["", "## 主候选总指标", "", "均值 ± 支持trial样本SD；先每trial平均两训练seed。", "",
              "| 候选 | shot | Base | Novel | All | HM |", "|---|---:|---:|---:|---:|---:|"]
    for r in report["main_metrics"]:
        lines.append("| %s | %d | %s |" % (r["candidate"], r["shot"], " | ".join(fmt_stat(r["metrics"][m]) for m in METRICS)))
    classes = {(r["candidate"], r["shot"], r["evaluation_id"]): r for r in report["main_class_iou"]}
    for shot in SHOTS:
        lines += ["", "## %d-shot逐类IoU（%%）" % shot, "", "协议原顺序；没有按增益排序。原始TP/FP/FN保存在analysis.json的raw_models，不对平均CM重新评分。", "",
            "| 类别 | B2_ORTH | LF0 | LF01 |", "|---|---:|---:|---:|"]
        for i in range(25):
            lines.append("| %s | %s |" % (CLASS_ZH[i], " | ".join(fmt_stat(classes[(c, shot, i)]["iou_percent"]) for c in MAIN)))
    for shot in SHOTS:
        rows = {(r["method"], r["baseline"], r["evaluation_id"]): r for r in report["main_class_deltas"] if r["shot"] == shot}
        lines += ["", "## %d-shot逐类配对差（百分点）" % shot, "", "| 类别 | LF0 - B2_ORTH | LF01 - LF0 | LF01 - B2_ORTH |", "|---|---:|---:|---:|"]
        for i in range(25):
            lines.append("| %s | %s |" % (CLASS_ZH[i], " | ".join(fmt_stat(rows[(a, b, i)]["iou_delta_pp"]) for a, b in MAIN_PAIRS)))
    lines += ["", "## 每trial配对HM差（百分点）", "", "负trial全部保留，双seed原差值见JSON。", "",
              "| 比较 | shot | trial1 | trial2 | trial3 | trial4 | trial5 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in report["main_paired_gains"]:
        lines.append("| %s - %s | %d | %s |" % (r["method"], r["baseline"], r["shot"], " | ".join(fmt(t["seed_mean"]) for t in r["gain_pp"]["hm"]["trials"])))
    for unit, key_name in (("比例（%）", "percent"), ("计数（均值非原始整数）", "counts")):
        lines += ["", "## GT组内流动" + unit, "", "base组与novel组分别作分母；每模型先算比例后两级平均。", "",
            "| 候选 | shot | GT组 | GT分母均值 | 正确 | 同组错 | 跨组错 | 源私有 |", "|---|---:|---|---:|---:|---:|---:|---:|"]
        for r in report["main_gt_group_flows"]:
            lines.append("| %s | %d | %s | %s | %s |" % (r["candidate"], r["shot"], "基类" if r["gt_group"] == "base" else "新类",
                fmt(r["denominator_gt_points"]["across_trials"]["mean"]), " | ".join(fmt_stat(r[key_name][k]) for k in FLOW_KEYS)))
    lines += ["", "## k5/trial1七候选逐seed消融", "", "仅一个支持trial；不把两个seed当作跨trial样本，不报支持trial SD。", "",
        "| 候选 | seed | Base | Novel | All | HM |", "|---|---:|---:|---:|---:|---:|"]
    for r in report["ablation_k5_trial1"]:
        for s in r["seed_rows"]:
            lines.append("| %s | %d | %s |" % (r["candidate"], s["seed"], " | ".join(fmt(s["metrics_percent"][m]) for m in METRICS)))
        lines.append("| %s | 双seed均值 | %s |" % (r["candidate"], " | ".join(fmt(r["metrics_seed_mean"][m]) for m in METRICS)))
    lines += ["", "## 六组固定消融差值（百分点）", "", "| 比较 | seed | Base差 | Novel差 | All差 | HM差 |", "|---|---|---:|---:|---:|---:|"]
    for r in report["ablation_fixed_contrasts"]:
        label = r["method"] + " - " + r["baseline"]
        for s in r["seed_rows"]:
            lines.append("| %s | %d | %s |" % (label, s["seed"], " | ".join(fmt(s["gain_pp"][m]) for m in METRICS)))
        lines.append("| %s | 双seed均值 | %s |" % (label, " | ".join(fmt(r["gain_seed_mean_pp"][m]) for m in METRICS)))
    lines += ["", "## 原始计数、证据与图件", "", "analysis.json 的 raw_models 保存全部68模型每类原始整数TP/FP/FN/union、GT/预测点数、源私有错误，以及两个GT组原始计数和比例。所有主表也保存逐trial和逐seed输入值。", ""]
    for name in ("score", "registry", "audit"):
        lines.append("- %s 文件SHA256：`%s`" % (name, report["inputs"][name]["file_sha256"]))
    lines.append("- 本工具源码SHA256：`%s`" % report["tool_sha256"])
    plots = report.get("plots", {})
    lines += ["", "图件状态：" + ("已生成，待真实数据视觉验收。" if plots.get("generated") else "未请求；数值表不依赖字体或matplotlib。")]
    if plots.get("generated"):
        lines.append("显式字体：`%s`；字体SHA256：`%s`。" % (plots["font"]["path"], plots["font"]["sha256"]))
        lines += ["- " + r["file"] for r in plots["files"]]
    return "\n".join(lines)+"\n"


PLOT_TEXT = "主候选支持均值样本标准差每个先平均两个训练种子误差线为五样本配对差百分点类别新基正确同组跨错源私有比例计数无有效未定义固定已见验证集逐项详表待视觉验收与内流动" + "".join(CLASS_ZH)


def require_glyphs(text, cmap):
    missing = sorted(c for c in set(text) if not c.isspace() and ord(c) not in cmap)
    need(not missing, "显式字体缺所需字符，拒绝乱码图: " + "".join(missing))


def plot_font(font_path):
    need(font_path is not None, "绘图必须显式提供--font字体文件；不自动寻找或下载")
    path = Path(font_path).resolve()
    need(path.is_file(), "字体文件不存在")
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        from matplotlib import font_manager, ft2font
    except ImportError as exc:
        raise AnalysisError("绘图需要已安装matplotlib；数值模式无需此依赖") from exc
    cmap = ft2font.FT2Font(str(path)).get_charmap()
    require_glyphs(PLOT_TEXT + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-+%():,±（）：；，、", cmap)
    return font_manager.FontProperties(fname=str(path)), dict(path=str(path), sha256=file_sha(path),
        family=font_manager.FontProperties(fname=str(path)).get_name(), coverage_checked=True)


def render_plots(report, output, font, font_info):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    from matplotlib import ft2font
    import warnings
    cmap = ft2font.FT2Font(font_info["path"]).get_charmap()
    colors = ("#0072B2", "#D55E00", "#009E73")
    files = []
    def save(fig, stem):
        for text in fig.findobj(match=Text):
            require_glyphs(text.get_text(), cmap)
            size = text.get_fontsize()
            text.set_fontproperties(font)
            text.set_fontsize(size)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"Glyph .* missing from.*")
            for extension in ("pdf", "svg", "png"):
                path = output/(stem+"."+extension)
                fig.savefig(path, dpi=200, bbox_inches="tight", metadata={"Creator": "build_thesis_analysis.py"})
                files.append(dict(file=path.name, sha256=file_sha(path), bytes=path.stat().st_size))
        plt.close(fig)
    with matplotlib.rc_context({"axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "path", "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
        for ax, shot in zip(axes, SHOTS):
            rows = [next(r for r in report["main_metrics"] if r["candidate"] == c and r["shot"] == shot) for c in MAIN]
            values = [r["metrics"]["hm"]["across_trials"] for r in rows]
            ax.bar(range(3), [v["mean"] for v in values], yerr=[v["sample_std"] for v in values], capsize=4, color=colors)
            for i, r in enumerate(rows):
                ax.scatter([i+(t-2)*.045 for t in range(5)], [t["seed_mean"] for t in r["metrics"]["hm"]["trials"]], s=18, color="#333333", zorder=3)
            ax.set_xticks(range(3)); ax.set_xticklabels(MAIN); ax.set_ylabel("HM（%）"); ax.set_title("%d-shot" % shot)
            ax.axhline(0, color="#555555", linewidth=.6)
        fig.suptitle("主候选 HM：均值与支持试验样本标准差")
        save(fig, "main_hm_support_trial_sd")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
        for ax, shot in zip(axes, SHOTS):
            for color, (a, b) in zip(colors, MAIN_PAIRS):
                row = next(r for r in report["main_paired_gains"] if (r["method"], r["baseline"], r["shot"]) == (a, b, shot))
                ax.plot(TRIALS, [t["seed_mean"] for t in row["gain_pp"]["hm"]["trials"]], marker="o", color=color, label=a+" - "+b)
            ax.axhline(0, color="#555555", linestyle="--", linewidth=.8); ax.set_xticks(TRIALS)
            ax.set_xlabel("支持试验"); ax.set_ylabel("配对HM差（百分点）"); ax.set_title("%d-shot" % shot); ax.legend(fontsize=8)
        fig.suptitle("每次支持试验的配对HM差：先平均两个训练种子")
        save(fig, "paired_hm_each_trial")
        for shot in SHOTS:
            fig, axes = plt.subplots(1, 3, figsize=(15, 11), sharey=True, constrained_layout=True)
            for ax, color, (a, b) in zip(axes, colors, MAIN_PAIRS):
                rows = sorted([r for r in report["main_class_deltas"] if (r["method"], r["baseline"], r["shot"]) == (a, b, shot)], key=lambda r: r["evaluation_id"])
                values = [r["iou_delta_pp"]["across_trials"] for r in rows]
                ax.barh(range(25), [v["mean"] for v in values], xerr=[v["sample_std"] for v in values], color=color, capsize=2)
                ax.axvline(0, color="#555555", linewidth=.8); ax.axhline(6.5, color="#999999", linestyle=":", linewidth=.7)
                ax.set_yticks(range(25)); ax.set_yticklabels(CLASS_ZH); ax.set_title(a+" - "+b); ax.set_xlabel("IoU差（百分点）")
            axes[0].invert_yaxis(); fig.suptitle("%d-shot类别差：均值与支持试验样本标准差" % shot)
            save(fig, "class_iou_delta_k%d" % shot)
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        flow_colors = ("#009E73", "#999999", "#E69F00", "#CC79A7")
        for rindex, shot in enumerate(SHOTS):
            for cindex, group in enumerate(("base", "novel")):
                ax = axes[rindex, cindex]
                rows = [next(r for r in report["main_gt_group_flows"] if (r["candidate"], r["shot"], r["gt_group"]) == (c, shot, group)) for c in MAIN]
                if any(r["percent"][k]["across_trials"]["mean"] is None for r in rows for k in FLOW_KEYS):
                    ax.text(.5, .5, "无有效GT，比例未定义", ha="center", va="center", transform=ax.transAxes)
                else:
                    bottom = [0., 0., 0.]
                    for part, label, color in zip(FLOW_KEYS, FLOW_ZH, flow_colors):
                        heights = [r["percent"][part]["across_trials"]["mean"] for r in rows]
                        ax.bar(range(3), heights, bottom=bottom, color=color, label=label)
                        bottom = [a+b for a, b in zip(bottom, heights)]
                ax.set_xticks(range(3)); ax.set_xticklabels(MAIN); ax.set_ylim(0, 100); ax.set_ylabel("GT组内比例（%）")
                ax.set_title("%d-shot %sGT" % (shot, "基类" if group == "base" else "新类"))
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
        fig.suptitle("真实类别组内的预测比例；各项支持试验样本标准差见详表")
        save(fig, "gt_group_flow_percent")
    return dict(generated=True, font=font_info, files=files, visual_acceptance="pending_real_data_review",
                error_bars="sample SD across 5 support trials after averaging 2 training seeds")


def generate(score_path, registry_path, audit_path, out, *, plots=False, font_path=None):
    output = Path(out).resolve()
    need(not output.exists(), "输出目录必须全新，拒绝覆盖")
    need(plots or font_path is None, "--font只与--plots一起使用")
    score, _, bindings = load_verified(score_path, registry_path, audit_path)
    report = build_analysis(score, bindings)
    font, font_info = plot_font(font_path) if plots else (None, None)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="."+output.name+".", dir=str(output.parent)))
    try:
        report["plots"] = render_plots(report, staging, font, font_info) if plots else dict(generated=False, reason="not requested")
        if plots:
            need(file_sha(font_info["path"]) == font_info["sha256"], "生成期间字体文件变化")
        for name, path in (("score", score_path), ("registry", registry_path), ("audit", audit_path)):
            need(file_sha(path) == bindings[name]["file_sha256"], "生成期间输入文件变化: " + name)
        text = markdown(report)
        report["analysis_sha256"] = canonical(report)
        (staging/"analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        (staging/"逐类误判流动与消融分析.md").write_text(text, encoding="utf-8")
        need(not output.exists(), "输出目录在生成期间被创建")
        os.rename(str(staging), str(output))
    finally:
        if staging.exists(): shutil.rmtree(staging)
    return report


def self_test():
    """All figures stay ungenerated; synthetic numeric outputs live only in temp."""
    from copy import deepcopy
    import importlib.util
    from unittest.mock import patch
    audit_path = Path(__file__).with_name("audit_final_score.py")
    need(audit_path.is_file(), "self-test需要同目录已冻结audit_final_score.py，仅测试依赖")
    spec = importlib.util.spec_from_file_location("_analysis_test_auditor", audit_path)
    auditor = importlib.util.module_from_spec(spec); spec.loader.exec_module(auditor)
    tests = []
    def reject(name, fn):
        try: fn()
        except (AnalysisError, ValueError, KeyError): tests.append(name)
        else: raise AssertionError("Expected failure: " + name)
    values = {(t, s): float(t + (s-SEEDS[0])*10) for t in TRIALS for s in SEEDS}
    s = two_level(values)["across_trials"]
    need(s["values"] == [6., 7., 8., 9., 10.] and s["mean"] == 8. and math.isclose(s["sample_std"], math.sqrt(2.5)), "two-level SD failed")
    tests.append("双seed先平均后五trial样本SD，不把十个seed记录当十trial")
    values[(1, SEEDS[0])] = None
    need(two_level(values)["across_trials"]["mean"] is None and two_level(values)["across_trials"]["undefined_count"] == 1, "undefined silently dropped")
    tests.append("未定义比例传播，不补零不筛trial")
    reject("缺trial或seed拒绝", lambda: two_level({k: v for k, v in values.items() if k != (5, SEEDS[1])}))
    require_glyphs("中文0", {ord(c): i for i, c in enumerate("中文0")})
    tests.append("显式字体字符覆盖完整时通过")
    reject("字体缺中文字符必须失败", lambda: require_glyphs("中文0", {ord("0"): 1}))
    cm = [[0]*26 for _ in range(25)]
    cm[0][0], cm[0][1], cm[0][7], cm[0][25] = 4, 2, 3, 1
    base, novel = group_flow(cm, "base"), group_flow(cm, "novel")
    need(list(base["counts"].values()) == [4, 2, 3, 1] and list(base["percent"].values()) == [40., 20., 30., 10.], "flow partition wrong")
    need(novel["denominator_gt_points"] == 0 and all(v is None for v in novel["percent"].values()), "zero denominator wrong")
    tests.append("GT分母分组、四项计数守恒与零分母null")
    score, registry, tables, raw = auditor.synthetic_fixture()
    with tempfile.TemporaryDirectory(prefix="thesis_analysis_synthetic_") as tmp:
        root = Path(tmp)
        sp, rp, tp, ap = [root/n for n in ("score.json", "registry.json", "tables.json", "audit.json")]
        sp.write_bytes(raw)
        for path, value in ((rp, registry), (tp, tables)):
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        audit = auditor.audit_files(sp, rp, tp)
        need(audit["passed"], "synthetic audit failed")
        ap.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        # Numerical generation must never import matplotlib or require a font.
        import builtins
        original_import = builtins.__import__
        def without_plot(name, *args, **kwargs):
            if name.split(".")[0] == "matplotlib": raise AssertionError("Numeric tables imported matplotlib")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=without_plot):
            report = generate(sp, rp, ap, root/"numeric")
        need(len(report["raw_models"]) == 68 and len(report["main_class_iou"]) == 150 and len(report["main_class_deltas"]) == 150
             and len(report["main_gt_group_flows"]) == 12 and len(report["ablation_k5_trial1"]) == 7
             and [(r["method"], r["baseline"]) for r in report["ablation_fixed_contrasts"]] == list(ABLATION_PAIRS), "output coverage wrong")
        first = report["main_paired_gains"][0]["gain_pp"]["hm"]["trials"][0]["seed_mean"]
        need(first < 0, "negative trial was removed")
        out = read_json(root/"numeric/analysis.json")[0]; self_hash(out, "analysis_sha256")
        need({p.suffix for p in (root/"numeric").iterdir()} == {".json", ".md"}, "Unexpected numerical artifacts")
        tests += ["68模型、150类表、150差值、12流动组、七消融与六固定对照完整", "负trial完整保留", "数值JSON及中文Markdown不导入matplotlib"]
        reject("输出目录存在拒绝覆盖", lambda: generate(sp, rp, ap, root/"numeric"))
        reject("审计PASS但score原文件空白变化仍拒绝", lambda: _changed_score(sp, rp, ap, raw))
        sp.write_bytes(raw)
        for mutation in ("failed", "hash", "coverage"):
            changed = deepcopy(audit)
            if mutation == "failed": changed["passed"] = False
            elif mutation == "hash": changed["inputs"]["registry"]["file_sha256"] = "0"*64
            else: changed["checks"]["models_checked"] = 66
            changed.pop("audit_sha256"); changed["audit_sha256"] = canonical(changed)
            ap.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
            reject("拒绝审计"+mutation, lambda: load_verified(sp, rp, ap))
        ap.write_text(json.dumps(audit, ensure_ascii=False), encoding="utf-8")
        reject("绘图未给字体失败且不发布输出目录", lambda: generate(sp, rp, ap, root/"badplot", plots=True))
        need(not (root/"badplot").exists(), "Failed plot published output")
        reject("不存在字体拒绝", lambda: plot_font(root/"absent.ttf"))
        altered = deepcopy(score)
        altered["models"].pop()
        reject("缺模型不能生成表", lambda: build_analysis(altered, {}))
    # A mean of per-model IoU must differ from IoU of averaged counts in this toy.
    ratio_values = {(t, s): (100. if s == SEEDS[0] else 1.) for t in TRIALS for s in SEEDS}
    need(two_level(ratio_values)["across_trials"]["mean"] == 50.5 and not math.isclose(50.5, 2/101*100), "IoU averaging policy")
    tests.append("逐模型IoU两级均值，不从平均CM重算")
    return dict(passed=True, tests=len(tests), results=tests,
                scope="仅合成数值/拒绝边界；未生成图形、未处理真实最终产物、未完成视觉验收")


def _changed_score(sp, rp, ap, raw):
    sp.write_bytes(raw+b" ")
    return load_verified(sp, rp, ap)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"): stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "registry", "audit", "out"): ap.add_argument("--"+name)
    ap.add_argument("--plots", action="store_true", help="Create fixed PDF/SVG/PNG figures; explicit --font required")
    ap.add_argument("--font", help="Explicit installed Chinese .ttf/.otf/.ttc path; no fallback or download")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        need(not any(getattr(args, k) for k in ("score", "registry", "audit", "out", "font", "plots")), "self-test不与正式产物参数混用")
        print(json.dumps(self_test(), ensure_ascii=False, indent=2)); return 0
    for name in ("score", "registry", "audit", "out"):
        if not getattr(args, name): ap.error("required: --"+name)
    report = generate(args.score, args.registry, args.audit, args.out, plots=args.plots, font_path=args.font)
    print(json.dumps(dict(status=report["status"], models=68, plots=report["plots"]["generated"],
                         out=str(Path(args.out).resolve()), analysis_sha256=report["analysis_sha256"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try: raise SystemExit(main())
    except (AnalysisError, OSError, ImportError, KeyError, TypeError, OverflowError) as exc:
        print("分析生成失败："+str(exc), file=sys.stderr)
        raise SystemExit(1)
