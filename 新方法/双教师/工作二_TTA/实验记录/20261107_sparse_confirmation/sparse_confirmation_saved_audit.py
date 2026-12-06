"""Independent, local-only NumPy audit of the saved 24-scene confirmation."""
import os
import time

WALL_START = time.perf_counter()
CPU_START = time.process_time()
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SCENE_DIR = ROOT / "scene_attempt1"
EVAL_DIR = ROOT / "evaluate_attempt1"
OUTPUT = ROOT / "sparse_confirmation_saved_audit.json"
BRANCHES = ["source", "source__l2_t1", "source__l2_t10"]
SCALAR_METRICS = ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy",
                  "present_target_base_iou", "present_target_novel_iou", "present_target_mean_iou")
EXACT_METRICS = ("intersection", "target", "union", "present_target_classes", "zero_union_classes",
                 "evaluated_points", "correct_points")
issues = []


def check(ok, name, context=None):
    if not bool(ok):
        issues.append({"check": name, "context": context})


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_members(directory, seal):
    result = []
    for name, expected in seal["files"].items():
        path = directory / name
        if not path.is_file():
            result.append({"file": name, "status": "not_local", "expected_sha256": expected})
            continue
        actual = digest(path)
        ok = actual == expected
        result.append({"file": name, "status": "match" if ok else "mismatch",
                       "expected_sha256": expected, "actual_sha256": actual})
        check(ok, "seal_member_sha256", name)
    return {"total": len(result), "matched": sum(r["status"] == "match" for r in result),
            "missing": sum(r["status"] == "not_local" for r in result),
            "mismatched": sum(r["status"] == "mismatch" for r in result), "files": result}


def calculate_metrics(cm):
    diag = np.diag(cm)
    target = np.sum(cm, axis=1, dtype=np.int64)
    output = np.sum(cm, axis=0, dtype=np.int64)
    union = target + output - diag
    per_class = np.divide(diag, union, out=np.zeros(57, dtype=np.float64), where=union != 0)
    base = float(np.mean(per_class[:12]))
    novel = float(np.mean(per_class[12:]))
    present = target > 0
    def present_mean(start, end):
        selected = per_class[start:end][present[start:end]]
        return float(100.0 * np.mean(selected)) if len(selected) else None
    count = int(target.sum())
    correct = int(diag.sum())
    return {"base_iou": 100.0 * base, "novel_iou": 100.0 * novel,
            "hm": 100.0 * (2.0 * base * novel / (base + novel) if base + novel else 0.0),
            "mean_iou": float(100.0 * np.mean(per_class)),
            "accuracy": 100.0 * correct / count if count else None,
            "present_target_base_iou": present_mean(0, 12),
            "present_target_novel_iou": present_mean(12, 57),
            "present_target_mean_iou": present_mean(0, 57),
            "present_target_classes": np.flatnonzero(present).tolist(),
            "zero_union_classes": np.flatnonzero(union == 0).tolist(),
            "intersection": diag.tolist(), "target": target.tolist(), "union": union.tolist(),
            "iou": (100.0 * per_class).tolist(), "evaluated_points": count, "correct_points": correct}


def compare_metrics(saved, calculated, label, counters, errors):
    for key in SCALAR_METRICS:
        counters["scalar_metric_comparisons"] += 1
        old, new = saved.get(key), calculated[key]
        if old is None or new is None:
            check(old is None and new is None, "null_metric", [label, key])
        else:
            err = abs(float(old) - float(new))
            errors[key] = max(errors.get(key, 0.0), err)
            check(np.isfinite(err) and err <= 1e-10, "scalar_metric", [label, key, err])
    for key in EXACT_METRICS:
        counters["exact_metric_field_comparisons"] += 1
        check(saved.get(key) == calculated[key], "exact_metric", [label, key])
    saved_iou = np.asarray(saved.get("iou"))
    check(saved_iou.shape == (57,), "iou_shape", label)
    if saved_iou.shape == (57,):
        err = float(np.max(np.abs(saved_iou - np.asarray(calculated["iou"]))))
        errors["per_class_iou"] = max(errors.get("per_class_iou", 0.0), err)
        check(np.isfinite(err) and err <= 1e-10, "per_class_iou", [label, err])
        counters["per_class_iou_comparisons"] += 57
    counters["zero_union_class_entries"] += len(calculated["zero_union_classes"])


def main():
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite " + str(OUTPUT))
    pred_seal_path = SCENE_DIR / "prediction_seal.json"
    eval_seal_path = EVAL_DIR / "evaluation_seal.json"
    plan_path = ROOT / "scene_plan.json"
    pred_seal = read_json(pred_seal_path)
    eval_seal = read_json(eval_seal_path)
    plan = read_json(plan_path)
    evaluation = read_json(EVAL_DIR / "evaluation.json")
    pred_summary = read_json(SCENE_DIR / "summary.json")
    eval_summary = read_json(EVAL_DIR / "summary.json")
    members = {"scene": verify_members(SCENE_DIR, pred_seal),
               "evaluation": verify_members(EVAL_DIR, eval_seal)}
    pred_sha, eval_sha = digest(pred_seal_path), digest(eval_seal_path)
    plan_sha, summary_sha = digest(plan_path), digest(SCENE_DIR / "summary.json")
    check(pred_sha == pred_summary["prediction_seal_sha256"] == eval_seal["prediction_seal_sha256"]
          == evaluation["prediction_seal_sha256"], "prediction_seal_cross_reference")
    check(eval_sha == eval_summary["evaluation_seal_sha256"], "evaluation_seal_cross_reference")
    check(plan_sha == pred_seal["inputs"]["scene_plan"] == eval_seal["scene_plan_sha256"]
          == evaluation["scene_plan_sha256"], "scene_plan_sha256")
    check(summary_sha == eval_seal["prediction_summary_sha256"]
          == evaluation["prediction_summary_sha256"], "prediction_summary_sha256")
    check(pred_seal["inputs"]["protocol"] == eval_seal["protocol_sha256"]
          == evaluation["protocol_sha256"], "protocol_reference_agreement")
    check(plan["num_classes"] == 57 and plan["num_base"] == 12, "class_partition")
    check(evaluation["zero_union_policy"] == "zero_iou_in_all_class_macro", "zero_union_policy")
    check(len(evaluation["class_names"]) == len(set(evaluation["class_names"])) == 57, "class_names")
    check(len(evaluation["raw_class_ids"]) == len(set(evaluation["raw_class_ids"])) == 57, "class_ids")
    scenes = [item["scene"] for item in plan["scenes"]]
    recs = pred_seal["scene_predictions"]
    check(len(scenes) == len(set(scenes)) == 24, "scene_count_and_uniqueness")
    check([item["scene"] for item in recs] == scenes == evaluation["scenes"], "scene_order")
    check(pred_seal["branches"] == evaluation["branches"] == BRANCHES, "branch_order")
    check(set(evaluation["aggregate"]) == set(BRANCHES), "aggregate_branch_set")
    check(set(evaluation["per_scene"]) == set(scenes), "per_scene_set")
    for rec in recs:
        check(rec["path"] == "predictions_" + rec["scene"] + ".npz", "prediction_path", rec["scene"])
        check(rec["sha256"] == pred_seal["files"].get(rec["path"]), "prediction_duplicate_sha", rec["scene"])
        check("sample_" + rec["scene"] + ".npz" in pred_seal["files"], "sample_in_seal", rec["scene"])
        check("checks_" + rec["scene"] + ".json" in pred_seal["files"], "checks_in_seal", rec["scene"])
    check("cost.json" in pred_seal["files"], "cost_in_seal")
    with np.load(EVAL_DIR / "confusion.npz", allow_pickle=False) as z:
        check(z.files == ["scene_confusion", "confusion", "scenes", "branches"], "confusion_fields_order", z.files)
        scene_cm, total_cm = z["scene_confusion"], z["confusion"]
        check(z["scenes"].tolist() == scenes and z["branches"].tolist() == BRANCHES, "confusion_axes")
    check(scene_cm.shape == (24, 3, 57, 57) and scene_cm.dtype.kind in "iu", "scene_matrix_schema")
    check(total_cm.shape == (3, 57, 57) and total_cm.dtype.kind in "iu", "aggregate_matrix_schema")
    check(np.all(scene_cm >= 0) and np.all(total_cm >= 0), "nonnegative_confusions")
    matrix_error = int(np.max(np.abs(scene_cm.sum(axis=0, dtype=np.int64) - total_cm)))
    check(matrix_error == 0, "aggregate_scene_matrix_sum", matrix_error)
    counters = {"prediction_files": 0, "prediction_branch_arrays": 0, "total_scene_points": 0,
                "prediction_labels": 0, "sample_scenes": 0, "sample_raw_argmax_points": 0,
                "sample_message_lift_probabilities": 0, "sample_isolated_points": 0,
                "sample_probability_argmax_points": 0, "confusion_prediction_bound_checks": 0,
                "aggregate_metric_records": 0, "per_scene_metric_records": 0,
                "scalar_metric_comparisons": 0, "exact_metric_field_comparisons": 0,
                "per_class_iou_comparisons": 0, "zero_union_class_entries": 0,
                "metric_delta_comparisons": 0}
    sample_errors = {"raw_argmax_mismatches": 0, "sample_pred_mismatches": 0,
                     "sample_argmax_mismatches": 0, "isolated_exact_mismatches": 0,
                     "max_lift_abs_error": [0.0, 0.0], "max_row_sum_error": 0.0}
    scene_details = []
    for si, rec in enumerate(recs):
        scene, count = rec["scene"], rec["n_points"]
        with np.load(SCENE_DIR / rec["path"], allow_pickle=False) as z:
            check(z.files == ["scene", "point_id", "pred", "branches"], "prediction_fields_order", scene)
            name, ids, pred, branches = str(z["scene"]), z["point_id"], z["pred"], z["branches"].tolist()
        check(name == scene and branches == BRANCHES, "prediction_identity", scene)
        check(ids.dtype == np.int64 and ids.shape == (count,)
              and np.array_equal(ids, np.arange(count, dtype=np.int64)), "raw_point_order", scene)
        check(pred.dtype == np.uint8 and pred.shape == (3, count), "prediction_schema", scene)
        check(np.all(pred < 57), "prediction_class_range", scene)
        check(evaluation["per_scene"][scene]["n_points"] == count, "per_scene_point_count", scene)
        check(set(evaluation["per_scene"][scene]["branches"]) == set(BRANCHES), "per_scene_branch_set", scene)
        target_counts = scene_cm[si, 0].sum(axis=1, dtype=np.int64)
        check(int(target_counts.sum()) <= count, "evaluated_point_upper_bound", scene)
        for bi, branch in enumerate(BRANCHES):
            cm = scene_cm[si, bi]
            check(np.array_equal(cm.sum(axis=1, dtype=np.int64), target_counts), "target_count_consistency", [scene, branch])
            hist = np.bincount(pred[bi].astype(np.int64), minlength=57)
            check(np.all(cm.sum(axis=0, dtype=np.int64) <= hist), "prediction_count_upper_bound", [scene, branch])
            counters["confusion_prediction_bound_checks"] += 57
        sample_path = SCENE_DIR / ("sample_" + scene + ".npz")
        with np.load(sample_path, allow_pickle=False) as z:
            fields = ["point_id", "coord", "feat", "source_prob", "inverse", "isolated", "branches", "pred", "prob", "message"]
            check(z.files == fields, "sample_fields_order", scene)
            sid, q, inv, isolated = z["point_id"], z["source_prob"], z["inverse"], z["isolated"]
            names, saved_pred, probs, messages = z["branches"].tolist(), z["pred"], z["prob"], z["message"]
            check(z["coord"].shape == (16, 3) and z["feat"].shape == (16, 256), "sample_geometry_feature_shape", scene)
        check(sid.dtype == np.int64 and np.array_equal(sid, ids[:16]), "sample_point_id", scene)
        check(names == BRANCHES and saved_pred.shape == (3, 16) and saved_pred.dtype == np.uint8, "sample_prediction_schema", scene)
        check(q.shape == (16, 57) and q.dtype == np.float32, "source_sample_schema", scene)
        check(inv.shape == (16,) and inv.dtype == np.int64 and np.all(inv >= 0), "sample_inverse_schema", scene)
        check(isolated.shape == (16,) and isolated.dtype == np.bool_, "sample_isolated_schema", scene)
        check(probs.shape == (3, 16, 57) and probs.dtype == np.float64, "sample_probability_schema", scene)
        check(messages.shape == (2, 16, 57) and messages.dtype == np.float64, "sample_message_schema", scene)
        check(np.isfinite(probs).all() and np.all((probs >= 0) & (probs <= 1)) and np.isfinite(messages).all(), "sample_finite_range", scene)
        row_error = float(np.max(np.abs(probs.sum(axis=2) - 1.0)))
        sample_errors["max_row_sum_error"] = max(sample_errors["max_row_sum_error"], row_error)
        check(row_error <= 1e-5, "sample_probability_sum", [scene, row_error])
        q64 = q.astype(np.float64)
        check(np.array_equal(probs[0], q64), "source_probability_float_promotion", scene)
        raw_mismatch = int(np.count_nonzero(q.argmax(axis=1) != pred[0, :16]))
        sample_mismatch = int(np.count_nonzero(saved_pred != pred[:, :16]))
        argmax_mismatch = int(np.count_nonzero(probs.argmax(axis=2) != pred[:, :16]))
        sample_errors["raw_argmax_mismatches"] += raw_mismatch
        sample_errors["sample_pred_mismatches"] += sample_mismatch
        sample_errors["sample_argmax_mismatches"] += argmax_mismatch
        check(raw_mismatch == sample_mismatch == argmax_mismatch == 0, "sample_prediction_alignment", scene)
        logits = 2.0 * messages
        weights = q64[None, :, :] * np.exp(logits - logits.max(axis=2, keepdims=True))
        normalizer = weights.sum(axis=2, keepdims=True)
        check(np.all(normalizer > 0), "sample_lift_normalizer", scene)
        reconstructed = weights / normalizer
        reconstructed[:, isolated, :] = q64[isolated]
        lift_errors = np.max(np.abs(reconstructed - probs[1:]), axis=(1, 2))
        for bi in range(2):
            err = float(lift_errors[bi])
            sample_errors["max_lift_abs_error"][bi] = max(sample_errors["max_lift_abs_error"][bi], err)
            check(np.isfinite(err) and err <= 1e-12, "sample_message_lift", [scene, BRANCHES[bi + 1], err])
        if np.any(isolated):
            isolated_mismatch = int(np.count_nonzero(probs[1:, isolated, :] != q64[None, isolated, :]))
            sample_errors["isolated_exact_mismatches"] += isolated_mismatch
            check(isolated_mismatch == 0, "isolated_original_values", [scene, isolated_mismatch])
        for i in range(16):
            for j in range(i):
                if inv[i] == inv[j]:
                    check(isolated[i] == isolated[j] and np.array_equal(messages[:, i, :], messages[:, j, :]),
                          "same_node_message_consistency", [scene, i, j])
        counters["prediction_files"] += 1
        counters["prediction_branch_arrays"] += 3
        counters["total_scene_points"] += count
        counters["prediction_labels"] += 3 * count
        counters["sample_scenes"] += 1
        counters["sample_raw_argmax_points"] += 16
        counters["sample_probability_argmax_points"] += 3 * 16
        counters["sample_message_lift_probabilities"] += 2 * 16 * 57
        counters["sample_isolated_points"] += int(isolated.sum())
        scene_details.append({"scene": scene, "points": count, "isolated_sample_points": int(isolated.sum()),
                              "max_lift_abs_error": lift_errors.tolist(), "raw_argmax_mismatches": raw_mismatch})
    metric_errors = {}
    def verify_record_group(records, matrices, name, aggregate):
        computed = [calculate_metrics(matrix) for matrix in matrices]
        for bi, branch in enumerate(BRANCHES):
            record = records[branch]
            compare_metrics(record["metrics"], computed[bi], name + "/" + branch, counters, metric_errors)
            counters["aggregate_metric_records" if aggregate else "per_scene_metric_records"] += 1
            comparison = record["comparisons"]["versus_source"]
            check(comparison["reference_branch"] == "source", "comparison_reference", [name, branch])
            for key in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
                a, b, stored = computed[bi][key], computed[0][key], comparison["delta_pp"][key]
                counters["metric_delta_comparisons"] += 1
                if a is None or b is None:
                    check(stored is None, "delta_null", [name, branch, key])
                else:
                    err = abs(float(stored) - (a - b))
                    metric_errors["comparison_delta"] = max(metric_errors.get("comparison_delta", 0.0), err)
                    check(np.isfinite(err) and err <= 1e-10, "comparison_delta", [name, branch, key, err])
    verify_record_group(evaluation["aggregate"], total_cm, "aggregate", True)
    for si, scene in enumerate(scenes):
        verify_record_group(evaluation["per_scene"][scene]["branches"], scene_cm[si], scene, False)
    result = {
        "audit_scope": "仅复核本地24场景确认实验保存产物；不读取真值、不使用GPU、不执行源模型前向、不访问远端。",
        "status": "checks_passed_with_unchecked_items" if not issues else "issues_found",
        "script_sha256": digest(Path(__file__).resolve()),
        "seal_sha256": {"prediction": pred_sha, "evaluation": eval_sha, "scene_plan": plan_sha,
                        "prediction_summary": summary_sha},
        "seal_members": members, "counts": counters,
        "confusion": {"aggregate_minus_scene_sum_max_abs_count": matrix_error,
                      "max_absolute_metric_error_percentage_points": metric_errors,
                      "zero_union_iou_rule": "并集为零时IoU置零，并计入12类和45类宏平均",
                      "metric_tolerance_percentage_points": 1e-10},
        "sample": {**sample_errors, "message_lift_tolerance": 1e-12, "scenes": scene_details},
        "limitations": ["完整源概率未保存，source无图分支只对24份样本各16点核对原始概率argmax，不能声称全量逐点一致。",
                        "图传播及保存消息的正确性未独立重算；仅在已保存消息条件下重建样本回投。",
                        "未读取真值，无法独立重建混淆矩阵或核验逐点转移字段。",
                        "完整图、查询、缓存数据和协议文件不在本次复核范围；仅核对已有封存与计划的身份引用。",
                        "本复核不能证明研究或方法成功。"],
        "issues": issues,
        "timing_seconds": {"wall": time.perf_counter() - WALL_START, "process_cpu": time.process_time() - CPU_START},
    }
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "issues": len(issues),
                      "members": {k: {x: v[x] for x in ("total", "matched", "missing", "mismatched")} for k, v in members.items()},
                      "counts": counters, "matrix_error": matrix_error, "metric_errors": metric_errors,
                      "sample_errors": sample_errors, "timing_seconds": result["timing_seconds"],
                      "output": str(OUTPUT)}, ensure_ascii=False))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
