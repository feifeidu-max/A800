"""Independent CPU scorer: validate all 50 x 7 saved predictions before any query GT.

Only this separate tool opens evaluation annotations. Confusions are 25 x 26;
the last column is source-private error. Metrics use the total confusion over
all original scenes, never averages of scene HM. Failure of the predeclared
paired A1/B1 gate means stop; this tool cannot train, select checkpoints, or
expand trials. JSON is machine-readable and Markdown is a Chinese report.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from protocol import digest_json, metrics as reference_metrics
from run_query_predictions import (ARMS, SEEDS, PredictionError, atomic_json, atomic_write,
    process_peak_memory, read_json, read_prediction, read_splits, require, require_sha,
    safe_child, self_digest, sha256_file, validate_complete_predictions, validate_protocol, validate_spec)


ERROR_KEYS = ("errors_on_valid_gt", "source_private_predictions_on_valid_gt", "base_to_novel",
              "novel_to_base", "novel_to_source_base_including_private", "base_to_source_private",
              "novel_to_source_private", "within_base_wrong", "within_novel_wrong")


def vector_confusion(pred_internal, gt_raw, protocol):
    """Validate every prediction (even on ignored GT), then one vectorized bincount."""
    pred, raw = np.asarray(pred_internal), np.asarray(gt_raw)
    require(pred.ndim == raw.ndim == 1 and pred.shape == raw.shape, "Prediction/GT original-point shape mismatch")
    require(np.issubdtype(pred.dtype, np.integer) and pred.dtype != np.bool_
            and bool(np.all((pred >= 0) & (pred < 30))), "Invalid internal prediction (expected 0..29)")
    require(np.issubdtype(raw.dtype, np.integer) and raw.dtype != np.bool_, "Raw GT must be an integer vector")
    mapping = protocol["target_raw_to_eval"]
    require(all(int(k) >= 0 for k in mapping), "Negative declared raw class ID")
    lookup = np.full(max(int(k) for k in mapping) + 1, -1, dtype=np.int64)
    for key, value in mapping.items():
        lookup[int(key)] = value
    gt = np.full(raw.shape, -1, dtype=np.int64)
    inside = (raw >= 0) & (raw < len(lookup))
    gt[inside] = lookup[raw[inside].astype(np.int64)]
    valid = gt >= 0
    prediction_map = np.asarray(protocol["internal_to_eval"], dtype=np.int64)
    mapped = prediction_map[pred[valid].astype(np.int64)]
    mapped[mapped < 0] = 25
    cm = np.bincount(gt[valid] * 26 + mapped, minlength=25 * 26).reshape(25, 26).astype(np.int64)
    return cm, dict(raw_points=int(len(raw)), valid_gt_points=int(valid.sum()), ignored_gt_points=int((~valid).sum()))


def summarize_confusion(cm, protocol):
    cm = np.asarray(cm)
    require(cm.shape == (25, 26) and np.issubdtype(cm.dtype, np.integer) and bool(np.all(cm >= 0)),
            "Expected nonnegative integer 25x26 confusion")
    support = cm.sum(axis=1)
    predicted = cm[:, :25].sum(axis=0)
    intersection = np.diag(cm[:, :25])
    union = support + predicted - intersection
    iou = np.divide(intersection, union, out=np.zeros(25, dtype=np.float64), where=union != 0)
    base, novel, overall = float(iou[:7].mean()), float(iou[7:].mean()), float(iou.mean())
    hm = 2 * base * novel / (base + novel) if base + novel else 0.
    calculated = dict(base=base, novel=novel, all=overall, hm=hm)
    reference = reference_metrics(cm.tolist(), 7)
    require(all(abs(reference[key] - value) <= 1e-12 for key, value in calculated.items())
            and np.allclose(iou, reference["iou"], rtol=0, atol=1e-12), "Vector score differs from protocol.metrics")
    counts = dict(valid_gt_points=int(cm.sum()), correct_points=int(intersection.sum()),
        errors_on_valid_gt=int(cm.sum() - intersection.sum()),
        source_private_predictions_on_valid_gt=int(cm[:, 25].sum()),
        base_to_novel=int(cm[:7, 7:25].sum()), novel_to_base=int(cm[7:, :7].sum()),
        novel_to_source_base_including_private=int(cm[7:, :7].sum() + cm[7:, 25].sum()),
        base_to_source_private=int(cm[:7, 25].sum()), novel_to_source_private=int(cm[7:, 25].sum()),
        within_base_wrong=int(cm[:7, :7].sum() - intersection[:7].sum()),
        within_novel_wrong=int(cm[7:, 7:25].sum() - intersection[7:].sum()))
    require(counts["source_private_predictions_on_valid_gt"] == reference["source_private_predictions_on_valid_gt"],
            "Source-private error count differs from reference")
    per_class = [dict(evaluation_id=i, name=name, group="base" if i < 7 else "novel",
        iou_percent=float(iou[i] * 100), intersection=int(intersection[i]), union=int(union[i]),
        gt_points=int(support[i]), predicted_points=int(predicted[i]), false_negative=int(support[i] - intersection[i]),
        false_positive=int(predicted[i] - intersection[i]), source_private_errors=int(cm[i, 25]),
        errors=int(support[i] - intersection[i]), zero_union=bool(union[i] == 0))
        for i, name in enumerate(protocol["evaluation_class_names"])]
    return dict(metrics_percent={k: v * 100 for k, v in calculated.items()}, per_class=per_class,
                error_counts=counts, confusion_25x26=cm.tolist(), protocol_metrics_crosscheck=True)


def paired_gate(arms, spec, *, complete_scenes):
    policy = spec["early_continuation_gate"]
    pairs = []
    for seed in SEEDS:
        b, a = arms["B1_%d" % seed], arms["A1_%d" % seed]
        gains = {key: a["metrics_percent"][key] - b["metrics_percent"][key] for key in ("base", "novel", "all", "hm")}
        delta_classes = []
        for left, right in zip(b["per_class"], a["per_class"]):
            require(left["evaluation_id"] == right["evaluation_id"], "Paired class order changed")
            delta_classes.append(dict(evaluation_id=left["evaluation_id"], name=left["name"],
                iou_B1_percent=left["iou_percent"], iou_A1_percent=right["iou_percent"],
                iou_delta_pp=right["iou_percent"] - left["iou_percent"],
                union_B1=left["union"], union_A1=right["union"], union_delta=right["union"] - left["union"],
                errors_B1=left["errors"], errors_A1=right["errors"], errors_delta=right["errors"] - left["errors"],
                source_private_errors_delta=right["source_private_errors"] - left["source_private_errors"]))
        passed = (gains["hm"] >= policy["HM_gain_over_B1_percentage_points"]
                  and gains["base"] >= policy["Base_change_min_percentage_points"])
        pairs.append(dict(seed=seed, gain_percentage_points=gains, threshold_pass=bool(passed),
            error_count_delta={k: a["error_counts"][k] - b["error_counts"][k] for k in ERROR_KEYS},
            per_class=delta_classes))
    same_direction = all(p["gain_percentage_points"]["hm"] > 0 for p in pairs)
    passed = complete_scenes == 50 and same_direction and all(p["threshold_pass"] for p in pairs)
    return dict(passed=bool(passed), decision="continue_requires_separately_declared_experiment" if passed else "stop_no_trial_expansion",
        thresholds=dict(HM_gain_min_pp=policy["HM_gain_over_B1_percentage_points"],
            Base_change_min_pp=policy["Base_change_min_percentage_points"], required_original_scenes=50),
        completed_original_scenes=complete_scenes, both_seeds_HM_positive=same_direction,
        aggregation="each seed independently passes both thresholds on its total 50-scene confusion",
        paired_results=pairs, checkpoint_selection="predeclared final steps only; no validation-based selection")


def score_prediction_set(directory, protocol, spec, *, scenes, gt_loader, geometry_root=None):
    """Injectable CPU seam; gt_loader is not invoked until ALL predictions pass."""
    started = time.perf_counter()
    validate_protocol(protocol)
    manifest, markers = validate_complete_predictions(directory, expected_scenes=scenes, geometry_root=geometry_root)
    require(manifest["identity"]["protocol_sha256"] == protocol["protocol_sha256"], "Prediction/scoring protocol mismatch")
    preflight_seconds = time.perf_counter() - started
    totals = {arm: np.zeros((25, 26), dtype=np.int64) for arm in ARMS}
    raw_points = valid_points = ignored_points = 0
    scene_results = []
    scoring_started = time.perf_counter()
    for index, marker in enumerate(markers):
        scene_started = time.perf_counter()
        scene = marker["scene"]
        # All 350 predictions and marker hashes have already been checked above.
        raw = np.asarray(gt_loader(scene))
        require(raw.ndim == 1 and len(raw) == marker["num_raw_points"] and np.issubdtype(raw.dtype, np.integer),
                "GT length does not match the saved original-point coverage")
        scene_counts = None
        errors = {}
        for arm in ARMS:
            meta = marker["predictions"][arm]
            pred = read_prediction(safe_child(directory, meta["file"]), meta, marker["num_raw_points"])
            cm, counts = vector_confusion(pred, raw, protocol)
            totals[arm] += cm
            if scene_counts is None:
                scene_counts = counts
            require(scene_counts == counts, "Arms have different GT coverage")
            errors[arm] = dict(valid_errors=int(cm.sum() - np.trace(cm[:, :25])), source_private=int(cm[:, -1].sum()))
            del pred, cm
        raw_points += scene_counts["raw_points"]
        valid_points += scene_counts["valid_gt_points"]
        ignored_points += scene_counts["ignored_gt_points"]
        scene_results.append(dict(scene=scene, scene_index=index, **scene_counts, errors_by_arm=errors,
            scoring_seconds=time.perf_counter() - scene_started))
        print("[score] %d/50 %s valid=%d ignored=%d" % (index + 1, scene, scene_counts["valid_gt_points"],
                                                       scene_counts["ignored_gt_points"]), flush=True)
        del raw
    arms = {arm: summarize_confusion(cm, protocol) for arm, cm in totals.items()}
    require(all(v["error_counts"]["valid_gt_points"] == valid_points for v in arms.values()), "Total coverage mismatch")
    require(arms["S0"]["metrics_percent"]["novel"] == 0 and arms["S0"]["metrics_percent"]["hm"] == 0,
            "S0 unexpectedly predicted novel classes")
    costs = dict(training=manifest["identity"].get("training", {}).get("training_costs", []),
        inference_by_scene=[dict(scene=m["scene"], statistics=m["statistics"], peak_memory=m["peak_memory"]) for m in markers],
        prediction_sessions=manifest.get("sessions", []), preflight_seconds=preflight_seconds,
        scoring_seconds=time.perf_counter() - scoring_started, total_scorer_seconds=time.perf_counter() - started,
        scorer_memory=process_peak_memory())
    return dict(schema="cross_domain_scoring_v1", status="complete", units="B/N/All/HM and IoU: percent; deltas: percentage points",
        aggregation="metrics from total confusion across all 50 scenes; no scene-HM averaging",
        evaluation_classes=25, internal_prediction_classes=30, confusion_shape=[25, 26],
        source_private_policy="internal 0..4 count as errors on every valid GT, last prediction column",
        ignored_gt_policy="only raw IDs mapped to the 25 evaluation classes count; all other GT is ignored",
        novel_to_base_policy="common seven base classes; inclusive source12 count is also reported separately",
        zero_union_policy="IoU=0, included in class means, identical to protocol.metrics",
        protocol_sha256=protocol["protocol_sha256"], run_identity_sha256=manifest["run_identity_sha256"],
        prediction_manifest_sha256=sha256_file(Path(directory) / "manifest.json"),
        gate_verified=manifest["gate_verified"], completed_original_scenes=50, predictions_prevalidated=350,
        raw_points=raw_points, valid_gt_points=valid_points, ignored_gt_points=ignored_points,
        s0_note="S0 has only source12 outputs; its 18 novel probabilities are zero, so Novel/HM=0 structurally.",
        arms=arms, continuation=paired_gate(arms, spec, complete_scenes=50), scene_counts=scene_results,
        timings_and_peaks=costs)


CLASS_ZH = ("桌", "窗", "柜", "门", "椅", "地板", "墙", "显示器", "白板", "办公椅", "瓶子", "门框", "键盘",
            "窗框", "鼠标", "纸", "百叶帘", "垃圾桶", "电话", "书", "架子", "水槽", "窗台", "包", "烟雾探测器")


def chinese_report(report):
    c = report["continuation"]
    decision = "通过预声明继续线；后续确认实验须另行声明，当前工具不扩展 trial。" if c["passed"] else "未通过预声明继续线：停止 A1 方法扩展，不扩大 trial，不根据验证集挑选 checkpoint。"
    lines = ["# 跨域完整预测评分", "", decision, "",
        "已在读取任何查询真值之前验证完整 50 个原始验证场景、7 个实验臂、350 份预测、原点顺序、完成标记与 SHA256。",
        "指标来自全部场景的总混淆矩阵；基类、新类、全部类、HM 和 IoU 使用百分制，差值使用百分点。",
        "内部 30 类完整取最大值。源私有类 0–4 的预测在有效真值上计错；25 类评价集之外的真值忽略。",
        "S0 只有源 12 类输出，新增 18 类概率补零，因此其新类得分与 HM 为零具有结构性原因。", "",
        "有效点 %d；忽略点 %d；原始点 %d。" % (report["valid_gt_points"], report["ignored_gt_points"], report["raw_points"]), "",
        "| 实验臂 | 基类 | 新类 | 全部类 | HM | 总错误 | 源私有错误 | 基类→新类 | 新类→共同基类 | 新类→源12类 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        a, m = report["arms"][arm], report["arms"][arm]["metrics_percent"]
        e = a["error_counts"]
        lines.append("| %s | %.4f | %.4f | %.4f | %.4f | %d | %d | %d | %d | %d |" % (arm,
            m["base"], m["novel"], m["all"], m["hm"], e["errors_on_valid_gt"], e["source_private_predictions_on_valid_gt"],
            e["base_to_novel"], e["novel_to_base"], e["novel_to_source_base_including_private"]))
    lines += ["", "## 配对收益与继续线", "",
        "每个种子分别要求 A1 相对 B1 的 HM ≥ +0.3 个百分点、基类变化 ≥ −0.3 个百分点；两个种子 HM 均向正方向变化，且全部 50 场景完整。", "",
        "| 种子 | 基类差值 | 新类差值 | 全部类差值 | HM 差值 | 门槛 |", "|---|---:|---:|---:|---:|---|"]
    for pair in c["paired_results"]:
        g = pair["gain_percentage_points"]
        lines.append("| %d | %+.4f | %+.4f | %+.4f | %+.4f | %s |" % (pair["seed"], g["base"], g["novel"],
            g["all"], g["hm"], "通过" if pair["threshold_pass"] else "未通过"))
    lines += ["", "## 每类 IoU、并集与错误", "", "并集为 0 时按协议记 IoU=0，并保留在类均值中。源私有预测仍计入对应真实类别的假负例。"]
    for arm in ARMS:
        lines += ["", "### " + arm, "", "| 类别 | IoU（%） | 交集 | 并集 | 假正例 | 假负例 | 源私有错误 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in report["arms"][arm]["per_class"]:
            lines.append("| %s | %.4f | %d | %d | %d | %d | %d |" % (CLASS_ZH[row["evaluation_id"]], row["iou_percent"],
                row["intersection"], row["union"], row["false_positive"], row["false_negative"], row["source_private_errors"]))
    for pair in c["paired_results"]:
        lines += ["", "### 种子 %d 的 A1−B1 每类差值" % pair["seed"], "",
            "| 类别 | IoU 差值（百分点） | B1 并集 | A1 并集 | 并集差值 | 错误数差值 | 源私有错误差值 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        for row in pair["per_class"]:
            lines.append("| %s | %+.4f | %d | %d | %+d | %+d | %+d |" % (CLASS_ZH[row["evaluation_id"]],
                row["iou_delta_pp"], row["union_B1"], row["union_A1"], row["union_delta"], row["errors_delta"],
                row["source_private_errors_delta"]))
    cost = report["timings_and_peaks"]
    lines += ["", "## 耗时与峰值", "", "完整预测预检 %.3f 秒；评分 %.3f 秒；评分进程总计 %.3f 秒。" % (
        cost["preflight_seconds"], cost["scoring_seconds"], cost["total_scorer_seconds"]),
        "内存均以字节记录；进程峰值 RSS 是进程累计峰值，CUDA 峰值按预测场景重置。", "",
        "| 训练臂 | 种子 | 步数 | 秒 | CUDA 分配峰值 | CUDA 保留峰值 |", "|---|---:|---:|---:|---:|---:|"]
    for row in cost["training"]:
        p = row["peak_memory"]
        lines.append("| %s | %d | %d | %.3f | %s | %s |" % (row["arm"], row["seed"], row["steps"], row["elapsed_seconds"],
            p.get("cuda_allocated_bytes"), p.get("cuda_reserved_bytes")))
    lines += ["", "| 原场景 | 骨干前向数 | 场景总秒 | 骨干秒 | 7 臂头与累加秒 | CUDA 分配峰值 | CUDA 保留峰值 | CPU RSS 峰值 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in cost["inference_by_scene"]:
        s, p = row["statistics"], row["peak_memory"]
        lines.append("| %s | %d | %.3f | %.3f | %.3f | %s | %s | %s |" % (row["scene"], s["backbone_forwards"],
            s["total_seconds"], s["source_forward_seconds"], sum(s["head_softmax_accumulation_seconds"].values()),
            p.get("cuda_allocated_bytes"), p.get("cuda_reserved_bytes"), p.get("process_peak_rss_bytes")))
    lines += ["", "## 验证与适用范围", "",
        "已与 protocol.metrics 对照总混淆矩阵指标。官方预处理验证只覆盖验证报告所记的一个真实场景与种子；不因此宣称所有场景都逐点完成过官方差分验证。",
        "旧适配器的正式评估锁与元数据保持原状；外部通过记录单独保存。当前报告来自单个预声明 trial，不代表跨 trial 一致性。", "",
        "运行身份 SHA256：`%s`。" % report["run_identity_sha256"],
        "预测清单 SHA256：`%s`。" % report["prediction_manifest_sha256"], ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--target-root", required=True)
    ap.add_argument("--execution-spec", default=str(HERE / "execution_spec_gpu.json"))
    ap.add_argument("--protocol", default=str(HERE / "evidence/protocol_7plus18_candidate.json"))
    ap.add_argument("--registration", "--registration-manifest", default=str(HERE / "evidence/target_k5_trial1_manifest.json"))
    ap.add_argument("--train-split")
    ap.add_argument("--val-split")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()
    require(Path(args.out_json).resolve() != Path(args.out_md).resolve(), "JSON/Markdown paths must differ")
    require(not Path(args.out_json).exists() and not Path(args.out_md).exists(), "Refuse to overwrite a scoring record")
    spec, protocol, registration = [read_json(p) for p in (args.execution_spec, args.protocol, args.registration)]
    validate_protocol(protocol)
    validate_spec(spec, protocol)
    self_digest(registration, "manifest_sha256")
    train, scenes = read_splits(args.target_root, registration, args.train_split, args.val_split)
    manifest = read_json(Path(args.predictions) / "manifest.json")
    identity = manifest["identity"]
    expected = dict(protocol_sha256=protocol["protocol_sha256"], protocol_file_sha256=sha256_file(args.protocol),
        registration_sha256=registration["manifest_sha256"], registration_file_sha256=sha256_file(args.registration),
        execution_spec_sha256=sha256_file(args.execution_spec), execution_spec_canonical_sha256=digest_json(spec),
        val_split_sha256=registration["val_split_sha256"], target_root=str(Path(args.target_root).resolve()))
    require(all(identity.get(k) == v for k, v in expected.items()), "Scoring configuration differs from saved predictions")
    for name in ("protocol.py", "target_data.py", "run_query_predictions.py", "score_predictions.py"):
        require(identity["implementation_sha256"].get(name) == sha256_file(HERE / name), "Scoring source changed since prediction")
    # Constructing this boundary reads no arrays; its label reader remains a callback
    # until score_prediction_set has prevalidated all 350 files and 50 scene markers.
    from target_data import TargetDataBoundary
    boundary = TargetDataBoundary(args.target_root, protocol, registration, train, scenes)
    report = score_prediction_set(args.predictions, protocol, spec, scenes=scenes,
        gt_loader=lambda scene: boundary.load_evaluation_gt("val/" + scene), geometry_root=args.target_root)
    report["report_sha256"] = digest_json(report)
    text = chinese_report(report).encode("utf-8")
    atomic_json(args.out_json, report)
    atomic_write(args.out_md, lambda stream: stream.write(text))
    print("评分完成：%s；继续线=%s" % (args.out_json, "通过" if report["continuation"]["passed"] else "未通过，停止扩展"), flush=True)
    return 0 if report["continuation"]["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
