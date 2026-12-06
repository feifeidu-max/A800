"""Read-only, CPU-only audit of saved sparse-scene artifacts; no labels are read."""
import os
import time

START_WALL = time.perf_counter()
START_CPU = time.process_time()
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent.parent
SCENE_DIR = ROOT / "scene_attempt1"
EVAL_DIR = ROOT / "evaluate_attempt1"
PRACTICAL = ROOT.parent / "20261107_practical_adaptation"
BASELINE_DIR = PRACTICAL / "val_attempt1"
OUT = ROOT / "sparse_scene_saved_audit.json"
BRANCHES = [u + "__" + s for u in ("source", "CE42_half", "CE43_half")
            for s in ("no_graph", "l1_t1", "l1_t10", "l2_t1", "l2_t10")]
BASELINE_BRANCHES = ["source", "CE42_half", "CE42_full", "CE43_half", "CE43_full"]
FIELDS = {"scene", "point_id", "pred", "branches"}
METRIC_FIELDS = ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy",
                 "present_target_base_iou", "present_target_novel_iou", "present_target_mean_iou")
INT_FIELDS = ("intersection", "target", "union", "present_target_classes", "zero_union_classes",
              "evaluated_points", "correct_points")
TOL = 1e-10
issues = []


def check(condition, label, details=None):
    if not bool(condition):
        issues.append({"check": label, "details": details})


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            part = stream.read(1024 * 1024)
            if not part:
                break
            h.update(part)
    return h.hexdigest()


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def file_records(directory, seal):
    records = []
    for name, expected in seal["files"].items():
        path = directory / name
        if not path.is_file():
            records.append({"file": name, "status": "not_local", "expected_sha256": expected})
            continue
        actual = sha(path)
        ok = actual == expected
        records.append({"file": name, "status": "match" if ok else "mismatch",
                        "expected_sha256": expected, "actual_sha256": actual})
        check(ok, "seal_member_sha256", str(path))
    return records


def link_record(name, path, expected):
    if not path.is_file():
        return {"name": name, "path": str(path), "status": "not_local", "expected_sha256": expected}
    actual = sha(path)
    ok = actual == expected
    check(ok, "input_identity_sha256", name)
    return {"name": name, "path": str(path), "status": "match" if ok else "mismatch",
            "expected_sha256": expected, "actual_sha256": actual}


def independent_metrics(matrix):
    intersection = np.diag(matrix)
    target = np.sum(matrix, axis=1, dtype=np.int64)
    predicted = np.sum(matrix, axis=0, dtype=np.int64)
    union = target + predicted - intersection
    iou = np.divide(intersection, union, out=np.zeros(57, dtype=np.float64), where=union != 0)
    base, novel = float(np.mean(iou[:12])), float(np.mean(iou[12:]))
    present = target > 0
    def present_mean(start, end):
        selected = iou[start:end][present[start:end]]
        return float(100.0 * np.mean(selected)) if len(selected) else None
    total, correct = int(target.sum()), int(intersection.sum())
    return {"base_iou": 100.0 * base, "novel_iou": 100.0 * novel,
            "hm": 100.0 * (2.0 * base * novel / (base + novel) if base + novel else 0.0),
            "mean_iou": float(100.0 * np.mean(iou)),
            "accuracy": 100.0 * correct / total if total else None,
            "present_target_base_iou": present_mean(0, 12),
            "present_target_novel_iou": present_mean(12, 57),
            "present_target_mean_iou": present_mean(0, 57),
            "present_target_classes": np.flatnonzero(present).tolist(),
            "zero_union_classes": np.flatnonzero(union == 0).tolist(),
            "intersection": intersection.tolist(), "target": target.tolist(),
            "union": union.tolist(), "iou": (100.0 * iou).tolist(),
            "evaluated_points": total, "correct_points": correct}


def compare_metrics(stored, computed, label, max_errors, counters):
    for key in METRIC_FIELDS:
        a, b = stored.get(key), computed[key]
        counters["scalar_metric_comparisons"] += 1
        if a is None or b is None:
            check(a is None and b is None, "null_metric", [label, key, a, b])
            continue
        error = abs(float(a) - float(b))
        max_errors[key] = max(max_errors.get(key, 0.0), error)
        check(np.isfinite(error) and error <= TOL, "metric_difference", [label, key, error])
    for key in INT_FIELDS:
        counters["integer_or_index_field_comparisons"] += 1
        check(stored.get(key) == computed[key], "metric_field_difference", [label, key])
    a, b = np.asarray(stored.get("iou")), np.asarray(computed["iou"])
    counters["per_class_iou_comparisons"] += 57
    if a.shape != (57,):
        check(False, "iou_shape", [label, list(a.shape)])
    else:
        error = float(np.max(np.abs(a - b)))
        max_errors["per_class_iou"] = max(max_errors.get("per_class_iou", 0.0), error)
        check(np.isfinite(error) and error <= TOL, "per_class_iou_difference", [label, error])


def main():
    replace = len(sys.argv) == 2 and sys.argv[1] == "--replace-own-report"
    if len(sys.argv) > 1 and not replace:
        raise ValueError("Only --replace-own-report is accepted")
    if OUT.exists():
        previous = load_json(OUT)
        if not replace or previous.get("audit_producer") != "sparse_scene_saved_audit.py":
            raise FileExistsError(str(OUT))
    elif replace:
        raise FileNotFoundError(str(OUT))
    prediction_seal = load_json(SCENE_DIR / "prediction_seal.json")
    evaluation_seal = load_json(EVAL_DIR / "evaluation_seal.json")
    baseline_seal = load_json(BASELINE_DIR / "prediction_seal.json")
    evaluation = load_json(EVAL_DIR / "evaluation.json")
    plan_path = PRACTICAL / "plans_v1" / "scene_plan_val.json"
    plan = load_json(plan_path)
    records = {
        "scene_prediction_seal": file_records(SCENE_DIR, prediction_seal),
        "evaluation_seal": file_records(EVAL_DIR, evaluation_seal),
        "baseline_prediction_seal": file_records(BASELINE_DIR, baseline_seal),
    }
    pred_sha = sha(SCENE_DIR / "prediction_seal.json")
    eval_sha = sha(EVAL_DIR / "evaluation_seal.json")
    baseline_sha = sha(BASELINE_DIR / "prediction_seal.json")
    check(pred_sha == evaluation_seal["prediction_seal_sha256"] == evaluation["prediction_seal_sha256"], "prediction_seal_cross_reference")
    check(pred_sha == load_json(SCENE_DIR / "summary.json")["prediction_seal_sha256"], "scene_summary_seal")
    check(eval_sha == load_json(EVAL_DIR / "summary.json")["evaluation_seal_sha256"], "evaluation_summary_seal")
    check(baseline_sha == prediction_seal["inputs"]["baseline_predictions"], "baseline_seal_cross_reference")
    input_refs = prediction_seal["inputs"]
    links = [
        link_record("scene_plan", plan_path, input_refs["scene_plan"]),
        link_record("dev_prediction_seal", PRACTICAL / "dev_attempt1" / "prediction_seal.json", input_refs["dev_predictions"]),
        link_record("cache_seal", PRACTICAL / "cache_attempt1" / "cache_seal.json", input_refs["cache"]),
        link_record("operators", WORK / "sparse_probability" / "operators.py", input_refs["operators"]),
        link_record("reference_operators", WORK / "nullspace_residual" / "operators.py", input_refs["reference_operators"]),
        link_record("scene_worker", WORK / "sparse_probability" / "run_scene.py", input_refs["worker"]),
        link_record("sparse_evaluator", WORK / "sparse_probability" / "evaluate.py", evaluation_seal["evaluator_sha256"]),
        link_record("reference_evaluator", WORK / "practical_adaptation" / "evaluate_val.py", evaluation_seal["reference_evaluator_sha256"]),
        link_record("extractor", WORK / "joint_inference" / "feature_io.py", evaluation_seal["extractor_sha256"]),
        link_record("protocol", WORK / "sparse_probability" / "protocol_v1.md", input_refs["protocol"]),
    ]
    check(evaluation_seal["scene_plan_sha256"] == input_refs["scene_plan"] == evaluation["scene_plan_sha256"], "plan_identity_cross_reference")
    check(evaluation_seal["protocol_sha256"] == input_refs["protocol"] == evaluation["protocol_sha256"], "protocol_identity_cross_reference")
    check(plan["num_classes"] == 57 and plan["num_base"] == 12, "class_partition")
    check(len(evaluation["class_names"]) == len(set(evaluation["class_names"])) == 57, "class_names")
    check(len(evaluation["raw_class_ids"]) == len(set(evaluation["raw_class_ids"])) == 57, "raw_class_ids")
    check(evaluation["zero_union_policy"] == "zero_iou_in_all_class_macro", "zero_union_policy")
    scenes = [x["scene"] for x in plan["scenes"]]
    pred_recs = prediction_seal["scene_predictions"]
    baseline_recs = {x["scene"]: x for x in baseline_seal["scene_predictions"]}
    check(len(scenes) == len(set(scenes)) == 12, "scene_count_and_unique")
    check([x["scene"] for x in pred_recs] == scenes == evaluation["scenes"], "scene_list_order")
    check(set(baseline_recs) == set(scenes), "baseline_scene_set")
    check(prediction_seal["branches"] == BRANCHES == evaluation["branches"], "expected_branch_list")
    check(baseline_seal["branches"] == BASELINE_BRANCHES, "baseline_branch_list")
    for r in pred_recs:
        check(r["sha256"] == prediction_seal["files"].get(r["path"]), "prediction_seal_duplicate_hash", r["scene"])
    for scene, r in baseline_recs.items():
        check(r["sha256"] == baseline_seal["files"].get(r["path"]), "baseline_seal_duplicate_hash", scene)

    with np.load(EVAL_DIR / "confusion.npz", allow_pickle=False) as z:
        check(set(z.files) == {"scene_confusion", "confusion", "scenes", "branches"}, "confusion_fields", z.files)
        scene_cm, total_cm = z["scene_confusion"], z["confusion"]
        matrix_scenes, matrix_branches = z["scenes"].tolist(), z["branches"].tolist()
    check(matrix_scenes == scenes, "confusion_scene_order")
    check(matrix_branches == BRANCHES, "confusion_branch_order")
    check(scene_cm.shape == (12, 15, 57, 57) and scene_cm.dtype.kind in "iu", "scene_confusion_shape_dtype")
    check(total_cm.shape == (15, 57, 57) and total_cm.dtype.kind in "iu", "total_confusion_shape_dtype")
    check(np.all(scene_cm >= 0) and np.all(total_cm >= 0), "nonnegative_confusion")
    aggregate_diff = int(np.max(np.abs(np.sum(scene_cm, axis=0, dtype=np.int64) - total_cm)))
    check(aggregate_diff == 0, "scene_confusion_sum", aggregate_diff)
    check(set(evaluation["per_scene"]) == set(scenes), "per_scene_keys")
    check(set(evaluation["aggregate"]) == set(BRANCHES), "aggregate_keys")

    mismatch = {u: 0 for u in ("source", "CE42_half", "CE43_half")}
    point_total = 0
    point_comparisons = 0
    class_bound_violations = 0
    sample_mismatches = 0
    sample_max_row_error = 0.0
    scene_checks = []
    for si, rec in enumerate(pred_recs):
        scene = rec["scene"]
        expected_n = rec["n_points"]
        with np.load(SCENE_DIR / rec["path"], allow_pickle=False) as z:
            check(set(z.files) == FIELDS and z.files == ["scene", "point_id", "pred", "branches"], "prediction_fields_and_order", [scene, z.files])
            name, ids, pred, branches = str(z["scene"]), z["point_id"], z["pred"], z["branches"].tolist()
        base_rec = baseline_recs[scene]
        with np.load(BASELINE_DIR / base_rec["path"], allow_pickle=False) as z:
            check(set(z.files) == FIELDS and z.files == ["scene", "point_id", "pred", "branches"], "baseline_fields_and_order", [scene, z.files])
            base_name, base_ids, base_pred, base_branches = str(z["scene"]), z["point_id"], z["pred"], z["branches"].tolist()
        n = len(ids)
        point_total += n
        check(name == base_name == scene, "prediction_scene_identity", scene)
        check(n == expected_n == base_rec["n_points"] == evaluation["per_scene"][scene]["n_points"], "scene_point_count", scene)
        check(ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64)), "point_id_raw_order", scene)
        check(base_ids.dtype == np.int64 and np.array_equal(ids, base_ids), "point_id_baseline_alignment", scene)
        check(branches == BRANCHES and base_branches == BASELINE_BRANCHES, "prediction_branch_order", scene)
        check(pred.shape == (15, n) and pred.dtype == np.uint8, "prediction_shape_dtype", scene)
        check(base_pred.shape == (5, n) and base_pred.dtype == np.uint8, "baseline_shape_dtype", scene)
        check(np.all(pred < 57) and np.all(base_pred < 57), "prediction_class_range", scene)
        local_mismatch = {}
        for u, i, j in (("source", 0, 0), ("CE42_half", 5, 1), ("CE43_half", 10, 3)):
            count = int(np.count_nonzero(pred[i] != base_pred[j]))
            mismatch[u] += count
            local_mismatch[u] = count
            point_comparisons += n
            check(count == 0, "no_graph_baseline_mismatch", [scene, u, count])
        check(set(evaluation["per_scene"][scene]["branches"]) == set(BRANCHES), "per_scene_branch_keys", scene)
        expected_target_counts = scene_cm[si, 0].sum(axis=1, dtype=np.int64)
        for bi, branch in enumerate(BRANCHES):
            matrix = scene_cm[si, bi]
            check(np.array_equal(matrix.sum(axis=1, dtype=np.int64), expected_target_counts), "per_scene_target_consistency", [scene, branch])
            observed = np.bincount(pred[bi].astype(np.int64), minlength=57)
            violations = int(np.count_nonzero(matrix.sum(axis=0, dtype=np.int64) > observed))
            class_bound_violations += violations
            check(violations == 0, "confusion_prediction_count_bound", [scene, branch, violations])
        check(int(expected_target_counts.sum()) <= n, "evaluated_points_not_above_scene_points", scene)
        with np.load(SCENE_DIR / ("sample_" + scene + ".npz"), allow_pickle=False) as z:
            sample_fields = set(z.files)
            check(sample_fields == {"point_id", "coord", "feat", "source_prob", "branches", "prob"}, "sample_fields", scene)
            sample_ids, sample_p = z["point_id"], z["prob"]
            src, sample_branches = z["source_prob"], z["branches"].tolist()
            check(z["coord"].shape == (16, 3) and z["feat"].shape == (16, 256), "sample_geometry_feature_shape", scene)
        check(sample_ids.dtype == np.int64 and np.array_equal(sample_ids, ids[:16]), "sample_point_id", scene)
        check(sample_branches == BRANCHES and sample_p.shape == (15, 16, 57) and src.shape == (16, 57), "sample_shape_order", scene)
        check(np.isfinite(sample_p).all() and np.all((sample_p >= 0) & (sample_p <= 1)), "sample_finite_range", scene)
        row_error = float(np.max(np.abs(sample_p.sum(axis=2) - 1.0)))
        sample_max_row_error = max(sample_max_row_error, row_error)
        check(row_error <= 1e-5, "sample_probability_row_sum", [scene, row_error])
        check(np.array_equal(sample_p[0], src.astype(np.float64)), "sample_source_promotion", scene)
        sm = int(np.count_nonzero(np.argmax(sample_p, axis=2) != pred[:, :16]))
        sample_mismatches += sm
        check(sm == 0, "sample_argmax_prediction", [scene, sm])
        scene_checks.append({"scene": scene, "points": n, "no_graph_mismatches": local_mismatch,
                             "sample_argmax_mismatches": sm})

    errors = {}
    counters = {"aggregate_records": 0, "per_scene_records": 0, "scalar_metric_comparisons": 0,
                "integer_or_index_field_comparisons": 0, "per_class_iou_comparisons": 0,
                "zero_union_class_entries": 0, "comparison_delta_checks": 0}
    def verify_comparisons(records, matrices, label):
        local = [independent_metrics(matrix) for matrix in matrices]
        metric_names = ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy")
        for bi, branch in enumerate(BRANCHES):
            unary_index = (bi // 5) * 5
            for comparison_name, ref_idx in (("versus_source", 0), ("versus_unary_no_graph", unary_index)):
                comparison = records[branch]["comparisons"][comparison_name]
                check(comparison["reference_branch"] == BRANCHES[ref_idx], "comparison_reference", [label, branch, comparison_name])
                for key in metric_names:
                    counters["comparison_delta_checks"] += 1
                    a, b = local[bi][key], local[ref_idx][key]
                    stored = comparison["delta_pp"][key]
                    if a is None or b is None:
                        check(stored is None, "comparison_null", [label, branch, comparison_name, key])
                    else:
                        error = abs(float(stored) - (a - b))
                        errors["comparison_delta"] = max(errors.get("comparison_delta", 0.0), error)
                        check(np.isfinite(error) and error <= TOL, "comparison_delta", [label, branch, comparison_name, key, error])
    verify_comparisons(evaluation["aggregate"], total_cm, "aggregate")
    for si, scene in enumerate(scenes):
        verify_comparisons(evaluation["per_scene"][scene]["branches"], scene_cm[si], scene)
    for bi, branch in enumerate(BRANCHES):
        m = independent_metrics(total_cm[bi])
        compare_metrics(evaluation["aggregate"][branch]["metrics"], m, "aggregate/" + branch, errors, counters)
        counters["aggregate_records"] += 1
        counters["zero_union_class_entries"] += len(m["zero_union_classes"])
    for si, scene in enumerate(scenes):
        for bi, branch in enumerate(BRANCHES):
            m = independent_metrics(scene_cm[si, bi])
            compare_metrics(evaluation["per_scene"][scene]["branches"][branch]["metrics"], m,
                            scene + "/" + branch, errors, counters)
            counters["per_scene_records"] += 1
            counters["zero_union_class_entries"] += len(m["zero_union_classes"])
    counters["no_graph_point_comparisons"] = point_comparisons
    counters["sample_argmax_comparisons"] = len(scenes) * 15 * 16
    counters["confusion_prediction_bound_checks"] = len(scenes) * 15 * 57
    members = {name: {"total": len(items), "matched": sum(x["status"] == "match" for x in items),
                       "missing": sum(x["status"] == "not_local" for x in items),
                       "mismatched": sum(x["status"] == "mismatch" for x in items), "files": items}
               for name, items in records.items()}
    result = {
        "audit_scope": "仅独立复核已保存产物；不读取真值、不使用 GPU、不执行源模型前向、不训练、不访问远端、不运行既有评价代码。",
        "audit_producer": "sparse_scene_saved_audit.py",
        "status": "checks_passed_with_unchecked_items" if not issues else "issues_found",
        "script_sha256": sha(Path(__file__).resolve()),
        "sealed_list_sha256": {"scene_prediction": pred_sha, "evaluation": eval_sha, "baseline_prediction": baseline_sha},
        "seal_members": members,
        "input_references": links,
        "prediction": {"scenes": len(scenes), "branches": len(BRANCHES), "total_points": point_total,
                       "no_graph_mismatches": mismatch, "scenes_detail": scene_checks},
        "confusion_and_metrics": {"counts": counters, "scene_sum_max_abs_count_difference": aggregate_diff,
                                  "prediction_column_bound_violations": class_bound_violations,
                                  "maximum_absolute_metric_difference_percentage_points": errors,
                                  "zero_union_iou_rule": "并集为零时 IoU 置零，计入 12 类和 45 类宏平均",
                                  "comparison_tolerance_percentage_points": TOL},
        "small_sample": {"scenes": len(scenes), "points_per_scene": 16, "argmax_mismatches": sample_mismatches,
                         "maximum_probability_row_sum_error": sample_max_row_error,
                         "message_lift": "未核：保存的小样本缺少原点到节点的映射、节点消息和孤立节点标志；图文件不在本地"},
        "limitations": ["未读取真值，无法独立重建混淆矩阵条目，也无法依据标签核验预测准确率。",
                        "未读取真值，无法独立复算逐点分支转移字段。",
                        "图传播和小样本消息回投未核；未下载图或查询文件。",
                        "场景与评价封存清单中本地缺失的成员逐一标记为 not_local，未核其 SHA。",
                        "开发集和缓存输入只核对封存清单身份，不核其各个成员。",
                        "协议文档在所查本地路径不存在；引用身份一致，但文档本身 SHA 未核。",
                        "本复核不能证明研究或方法成功。"],
        "issues": issues,
        "timing_seconds": {"wall": time.perf_counter() - START_WALL, "process_cpu": time.process_time() - START_CPU},
    }
    with OUT.open("w" if replace else "x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "issues": len(issues), "members": {k: {x: v[x] for x in ("total", "matched", "missing", "mismatched")} for k, v in members.items()},
                      "counters": counters, "errors": errors, "sample_max_row_error": sample_max_row_error,
                      "no_graph_mismatches": mismatch, "timing_seconds": result["timing_seconds"], "output": str(OUT)}, ensure_ascii=False))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
