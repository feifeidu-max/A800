"""CPU-only registry scorer. Prevalidate every 50 x N prediction before opening GT.
No training, checkpoint ranking, fixed 0.3 gate, or model selection. Trial means
and sample SD describe support-trial variation on the SAME previously seen query
set; training seeds and 1/5-shot settings remain separate rows.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from run_frozen_head_predictions import old_code, require, validate_complete

METRICS = ("base", "novel", "all", "hm")
ROLE_ZH = dict(baseline="基线", method="方法", ablation="消融")


def trial_statistics(rows, value_key):
    groups = defaultdict(list)
    for row in rows:
        key = (row["candidate"], row.get("baseline_candidate"), row["role"], row["shot"], row["seed"])
        groups[key].append(row)
    result = []
    for (candidate, baseline, role, shot, seed), values in sorted(groups.items(), key=lambda item: str(item[0])):
        values.sort(key=lambda r: r["trial"])
        trials = [r["trial"] for r in values]
        require(len(trials) == len(set(trials)), "Repeated support trial within a summary row")
        record = dict(candidate=candidate, baseline_candidate=baseline, role=role, shot=shot, seed=seed,
            trials=trials, n_trials=len(trials), all_five_trials=trials == [1, 2, 3, 4, 5],
            missing_trials=sorted(set(range(1, 6)) - set(trials)), unit="support trial, fixed query and training seed", metrics={})
        for name in METRICS:
            array = np.asarray([r[value_key][name] for r in values], dtype=np.float64)
            record["metrics"][name] = dict(mean=float(array.mean()),
                sample_std=float(array.std(ddof=1)) if len(array) > 1 else None,
                min=float(array.min()), max=float(array.max()))
        result.append(record)
    return result


def comparisons(model_rows):
    lookup = {row["id"]: row for row in model_rows}
    pairs = []
    for row in model_rows:
        if row["role"] == "baseline":
            continue
        base = lookup[row["baseline_id"]]
        gains = {name: row["metrics_percent"][name] - base["metrics_percent"][name] for name in METRICS}
        pairs.append(dict(id=row["id"], baseline_id=base["id"], candidate=row["candidate"],
            baseline_candidate=base["candidate"], role=row["role"], shot=row["shot"], trial=row["trial"], seed=row["seed"],
            gain_pp=gains, error_count_delta={key: row["error_counts"][key] - base["error_counts"][key]
                                            for key in base["error_counts"]},
            per_class=[dict(evaluation_id=a["evaluation_id"], name=a["name"], iou_delta_pp=a["iou_percent"] - b["iou_percent"],
                union_baseline=b["union"], union_candidate=a["union"], union_delta=a["union"] - b["union"],
                error_delta=a["errors"] - b["errors"], source_private_error_delta=a["source_private_errors"] - b["source_private_errors"])
                for a, b in zip(row["per_class"], base["per_class"]) ]))
    per_trial = defaultdict(list)
    for row in pairs:
        per_trial[(row["candidate"], row["baseline_candidate"], row["role"], row["shot"], row["trial"])].append(row)
    stability = []
    for (candidate, baseline, role, shot, trial), values in sorted(per_trial.items()):
        values.sort(key=lambda r: r["seed"])
        seeds = [r["seed"] for r in values]
        complete = seeds == [20261106, 20261107]
        signs = [int(np.sign(r["gain_pp"]["hm"])) for r in values]
        stability.append(dict(candidate=candidate, baseline_candidate=baseline, role=role, shot=shot, trial=trial,
            training_seeds=seeds, both_training_seeds_present=complete,
            hm_gain_pp_by_seed={str(r["seed"]): r["gain_pp"]["hm"] for r in values},
            same_HM_direction=(len(set(signs)) == 1) if complete else None,
            both_HM_positive=all(s > 0 for s in signs) if complete else None,
            statement="descriptive stability only; no success threshold or selection decision"))
    return pairs, stability


def score_set(directory, protocol, old, *, scenes, gt_loader, geometry_root=None):
    started = time.perf_counter()
    old.p.validate_protocol(protocol)
    manifest, markers = validate_complete(directory, protocol, old, expected_scenes=scenes, geometry_root=geometry_root)
    preflight_seconds = time.perf_counter() - started
    rows = manifest["identity"]["registry"]["models"]
    totals = {row["id"]: np.zeros((25, 26), dtype=np.int64) for row in rows}
    point_counts = dict(raw_points=0, valid_gt_points=0, ignored_gt_points=0)
    scene_counts = []
    for index, marker in enumerate(markers):
        scene = marker["scene"]
        raw = np.asarray(gt_loader(scene))  # ALL 50 x N files/IDs/hashes were checked above.
        require(raw.ndim == 1 and len(raw) == marker["num_raw_points"] and np.issubdtype(raw.dtype, np.integer), "GT/raw-point coverage mismatch")
        counts = None
        for row in rows:
            record = marker["predictions"][row["id"]]
            pred = old.p.read_prediction(old.p.safe_child(directory, record["file"]), record, marker["num_raw_points"])
            cm, current = old.score.vector_confusion(pred, raw, protocol)
            require(counts is None or current == counts, "Model GT coverage differs")
            counts = current
            totals[row["id"]] += cm
            del pred, cm
        for key, value in counts.items():
            point_counts[key] += value
        scene_counts.append(dict(scene=scene, scene_index=index, **counts))
        print("[score-registry] %d/50 %s models=%d valid=%d" % (index + 1, scene, len(rows), counts["valid_gt_points"]), flush=True)
        del raw
    scored = [dict(row, **old.score.summarize_confusion(totals[row["id"]], protocol)) for row in rows]
    pairs, stability = comparisons(scored)
    return dict(schema="cross_domain_frozen_head_scores_v1", status="complete", models=scored,
        protocol_sha256=protocol["protocol_sha256"], registry_sha256=manifest["identity"]["registry_sha256"],
        identity_sha256=manifest["identity_sha256"], prediction_manifest_sha256=old.p.sha256_file(Path(directory) / "manifest.json"),
        completed_original_scenes=50, predictions_prevalidated=50 * len(rows), **point_counts,
        metric_units="B/N/All/HM and IoU percent; paired gains percentage points",
        aggregation="total 50-scene confusion per model, then equal-weight support-trial summaries; not scene-HM means",
        query_history="previously seen fixed 50-scene validation set; support trials are not independent query datasets",
        source_private_policy="internal IDs 0..4 are wrong on valid GT; other GT outside mapped25 is ignored",
        gate=manifest["identity"]["gate"], numerical_implementation=manifest["identity"]["numerics"],
        execution_variant=manifest["identity"]["execution_variant"], sharedforward=manifest["identity"]["sharedforward"],
        numerical_runtime=manifest["identity"]["numerical_runtime"],
        trial_summaries=trial_statistics(scored, "metrics_percent"), paired_per_trial=pairs,
        paired_trial_summaries=trial_statistics(pairs, "gain_pp"), two_training_seed_stability=stability,
        selection=dict(performed=False, criteria="not applied; future criteria must be separately preregistered",
                       continuation_gate_0_3_applied=False, checkpoint_selection="registered fixed final heads only"),
        scene_counts=scene_counts, timings=dict(preflight_seconds=preflight_seconds,
            scorer_total_seconds=time.perf_counter() - started, scorer_memory=old.p.process_peak_memory(),
            prediction_sessions=manifest.get("sessions", []), inference_by_scene=[{
                "scene": m["scene"], "statistics": m["statistics"], "peak_memory": m["peak_memory"]} for m in markers]))


def fmt_summary(value):
    std = "不适用（仅一个 trial）" if value["sample_std"] is None else "%.4f" % value["sample_std"]
    return "%.4f ± %s" % (value["mean"], std)


def chinese_report(report, old):
    lines = ["# 固定头跨域确认结果", "", "完整 50 个原验证场景、%d 个模型的全部预测已在读取任何查询真值前通过身份、原点覆盖和文件哈希预检。" % len(report["models"]),
        "该查询集合首轮已经查看；这是既有固定验证集上的确认，不是未见测试集。不同支持 trial 共享同一查询集，不能把点或 trial 视为独立查询数据集。",
        "各模型指标来自全 50 场景的总混淆矩阵；指标为百分制，差值为百分点。内部 30 类完整取最大值，源私有预测计错，25 类之外的真值忽略。",
        "本工具不按查询分数选方法或 checkpoint，也不套用首轮 +0.3 门槛。", "",
        "| 模型 | 候选 | 角色 | shot | trial | 训练种子 | 基类 | 新类 | 全部类 | HM | 源私有错误 | 基→新 | 新→基 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["models"]:
        m, e = row["metrics_percent"], row["error_counts"]
        lines.append("| %s | %s | %s | %d | %d | %d | %.4f | %.4f | %.4f | %.4f | %d | %d | %d |" %
            (row["id"], row["candidate"], ROLE_ZH[row["role"]], row["shot"], row["trial"], row["seed"],
             m["base"], m["novel"], m["all"], m["hm"], e["source_private_predictions_on_valid_gt"], e["base_to_novel"], e["novel_to_base"]))
    lines += ["", "## 显式配对差值", "", "基线由注册表 baseline_id 指定，同 shot、trial、seed、支持缓存进行配对。", "",
        "| 模型 | 配对基线 | shot | trial | 训练种子 | 基类差值 | 新类差值 | 全部类差值 | HM 差值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["paired_per_trial"]:
        g = row["gain_pp"]
        lines.append("| %s | %s | %d | %d | %d | %+.4f | %+.4f | %+.4f | %+.4f |" % (row["id"], row["baseline_id"],
            row["shot"], row["trial"], row["seed"], g["base"], g["novel"], g["all"], g["hm"]))
    for title, key in (("各模型跨支持 trial 均值与样本标准差", "trial_summaries"), ("配对收益跨支持 trial 均值与样本标准差", "paired_trial_summaries")):
        lines += ["", "## " + title, "", "1-shot、5-shot 和不同训练 seed 分开；每个 trial 等权。样本标准差分母为 n−1，单 trial 不报告假定的零方差。", "",
            "| 候选 | 配对基线 | shot | 训练种子 | trials | 基类 | 新类 | 全部类 | HM |", "|---|---|---:|---:|---|---|---|---|---|"]
        for row in report[key]:
            m = row["metrics"]
            lines.append("| %s | %s | %d | %d | %s | %s | %s | %s | %s |" % (row["candidate"], row["baseline_candidate"] or "—",
                row["shot"], row["seed"], ",".join(map(str, row["trials"])), *(fmt_summary(m[n]) for n in METRICS)))
    lines += ["", "## 两训练种子的描述性稳定性", "", "此处只报告方向，不产生方法通过或停止结论。", "",
        "| 候选 | 基线 | shot | trial | 两种子齐全 | HM 同向 | HM 均为正 |", "|---|---|---:|---:|---|---|---|"]
    word = lambda value: "不适用" if value is None else ("是" if value else "否")
    for row in report["two_training_seed_stability"]:
        lines.append("| %s | %s | %d | %d | %s | %s | %s |" % (row["candidate"], row["baseline_candidate"], row["shot"], row["trial"],
            word(row["both_training_seeds_present"]), word(row["same_HM_direction"]), word(row["both_HM_positive"])))
    lines += ["", "## 逐类结果", "", "并集为零时 IoU 记零并保留于均值，与原 protocol.metrics 一致。"]
    for row in report["models"]:
        lines += ["", "### " + row["id"], "", "| 类别 | IoU（%） | 交集 | 并集 | 假正例 | 假负例 | 源私有错误 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for c in row["per_class"]:
            lines.append("| %s | %.4f | %d | %d | %d | %d | %d |" % (old.score.CLASS_ZH[c["evaluation_id"]],
                c["iou_percent"], c["intersection"], c["union"], c["false_positive"], c["false_negative"], c["source_private_errors"]))
    lines += ["", "## 成本和证据范围", "", "完整预检 %.3f 秒；评分进程总计 %.3f 秒。逐场景骨干前向数、各头耗时、CUDA 峰值与进程峰值内存见 JSON。" %
        (report["timings"]["preflight_seconds"], report["timings"]["scorer_total_seconds"]),
        "旧 live gate 仅用于源模型、官方几何与原数值路径身份验证；新方法头独立校验注册表及张量哈希（原型头八张量、线性头六张量），线性源码身份另行绑定，不能声称旧 gate 证明了新方法有效。",
        "本次采用新的固定spconv数值版本；runtime源码、固定policy、静态库身份与独立多进程完整场景验证均由 numerical_runtime 绑定。旧live gate不证明新数值运行时的可重复性。",
        "执行shared头前向：每个4096点块共享一次基类计算，并在首个实际查询片段逐头复核。共享前向耗时单记shared_head_seconds；head_seconds仅含各头CPU校验、softmax及累加。每场景另保存首fragment特征哈希。",
        "GPU 头部计算保留原 4096 点分块；每片段每头一次传回 CPU，仍在 CPU 按原分块做 float32 softmax 和索引累加。未启用 GPU 概率累加。",
        "逐类配对差值、错误流动、完整混淆矩阵、原始点/忽略点计数及详细耗时保存在 JSON。", "",
        "注册表 SHA256：`%s`。" % report["registry_sha256"], "运行身份 SHA256：`%s`。" % report["identity_sha256"], ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("code-root", "predictions", "target-root", "out-json", "out-md"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--protocol")
    args = ap.parse_args()
    old = old_code(args.code_root)
    protocol_path = Path(args.protocol or old.root / "evidence/protocol_7plus18_candidate.json")
    protocol = old.p.read_json(protocol_path)
    manifest = old.p.read_json(Path(args.predictions) / "manifest.json")
    identity = manifest["identity"]
    require(identity["target_root"] == str(Path(args.target_root).resolve()) and
            identity["protocol_file_sha256"] == old.p.sha256_file(protocol_path), "Scoring target/protocol identity mismatch")
    registration = identity["registration"]
    old.p.self_digest(registration, "manifest_sha256")
    train, scenes = old.p.read_splits(args.target_root, registration)
    boundary = old.data.TargetDataBoundary(args.target_root, protocol, registration, train, scenes)
    outputs = [Path(args.out_json), Path(args.out_md)]
    require(outputs[0].resolve() != outputs[1].resolve() and all(not p.exists() for p in outputs), "Output exists or JSON/Markdown paths collide")
    report = score_set(args.predictions, protocol, old, scenes=scenes, geometry_root=args.target_root,
                       gt_loader=lambda scene: boundary.load_evaluation_gt("val/" + scene))
    report["report_sha256"] = old.p.digest_json(report)
    text = chinese_report(report, old).encode("utf-8")
    old.p.atomic_json(outputs[0], report)
    old.p.atomic_write(outputs[1], lambda stream: stream.write(text))
    print("评分完成：全部 %d 个模型；仅报告，不按查询分数选方法。" % len(report["models"]), flush=True)


if __name__ == "__main__":
    main()
