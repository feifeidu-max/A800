"""Offline, CPU-bounded audit of the two saved RGB experiment groups."""

import os
import time

CPU_START = time.process_time()
WALL_START = time.perf_counter()
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "rgb_saved_audit.json"
BRANCHES = ["source", "ungated_l2_t10", "rgb_gate_l2_t10"]
CASES = (
    ("rgb12", "scene_attempt1", "evaluate_attempt1", "20261107_sparse_probability", 12, 4,
     ("source__no_graph", "source__l2_t10")),
    ("rgb24", "expand_attempt1", "evaluate_expand_attempt1", "20261107_sparse_confirmation", 24, 2,
     ("source", "source__l2_t10")),
)
METRIC_TOL = 1e-10
PROB_TOL = 1e-12
REPORT = {
    "status": "running",
    "scope": {
        "offline_saved_data_only": True,
        "ground_truth_raw_probabilities_graph_and_model_read": False,
        "cpu_budget_seconds": 30,
        "metric_tolerance_pp": METRIC_TOL,
        "sample_probability_tolerance": PROB_TOL,
    },
    "errors": [],
    "groups": {},
    "not_verified": [
        "Raw ground truth, graph construction, messages and model/source full probabilities are not read or recomputed.",
        "Sample probability reconstruction covers only saved points and cannot establish correctness for the complete probability arrays.",
        "If isolated sample count is zero, the isolated-point branch is not exercised by these saved samples.",
        "The old comparison prediction files are read only for label and axis comparisons; their own seals are outside this audit scope.",
        "SHA-256 consistency of existing unkeyed seals does not authenticate their provenance.",
    ],
}


def budget():
    if time.process_time() - CPU_START >= 28.0:
        raise TimeoutError("CPU budget nearly exhausted")


def check(ok, message):
    if not bool(ok):
        REPORT["errors"].append(message)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
            budget()
    return h.hexdigest()


def sha_files(directory, entries, results, group):
    for relative, expected in entries.items():
        part = Path(relative)
        if part.is_absolute() or ".." in part.parts:
            raise ValueError("unsafe path in seal: " + relative)
        path = directory / part
        actual = sha256(path) if path.is_file() else None
        results[relative] = {"expected": expected, "actual": actual}
        check(actual == expected, group + ": SHA mismatch or missing " + relative)


def require_shape(array, shape, label):
    if array.shape != shape:
        raise ValueError(f"{label}: expected {shape}, got {array.shape}")


def compute_metrics(matrix):
    target = matrix.sum(axis=1, dtype=np.int64)
    pred = matrix.sum(axis=0, dtype=np.int64)
    intersection = np.diag(matrix).astype(np.int64)
    union = target + pred - intersection
    iou = 100 * np.divide(intersection.astype(np.float64), union,
                          out=np.zeros(57, dtype=np.float64), where=union != 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    present = target > 0

    def present_mean(start, end):
        values = iou[start:end][present[start:end]]
        return float(values.mean()) if values.size else 0.0

    count, correct = int(matrix.sum(dtype=np.int64)), int(intersection.sum(dtype=np.int64))
    return {
        "base_iou": base, "novel_iou": novel,
        "hm": 2 * base * novel / (base + novel) if base + novel else 0.0,
        "mean_iou": float(iou.mean()), "accuracy": 100 * correct / count if count else 0.0,
        "present_target_base_iou": present_mean(0, 12),
        "present_target_novel_iou": present_mean(12, 57),
        "present_target_mean_iou": present_mean(0, 57),
        "present_target_classes": np.flatnonzero(present).tolist(),
        "zero_union_classes": np.flatnonzero(union == 0).tolist(),
        "intersection": intersection.tolist(), "target": target.tolist(), "union": union.tolist(),
        "iou": iou.tolist(), "evaluated_points": count, "correct_points": correct,
    }


def audit_case(name, pred_dir_name, eval_dir_name, old_name, count, old_ungated, old_branch_names):
    pred_dir = ROOT / pred_dir_name
    eval_dir = ROOT / eval_dir_name
    old_dir = ROOT.parent / old_name / "scene_attempt1"
    pred_seal = load_json(pred_dir / "prediction_seal.json")
    eval_seal = load_json(eval_dir / "evaluation_seal.json")
    pred_seal_hash = sha256(pred_dir / "prediction_seal.json")
    eval_seal_hash = sha256(eval_dir / "evaluation_seal.json")
    result = REPORT["groups"][name] = {
        "seal_sha256": {"prediction": pred_seal_hash, "evaluation": eval_seal_hash},
        "file_sha256": {"prediction": {}, "evaluation": {}},
        "scene_details": {},
        "point_count": 0,
        "source_mismatch_count": 0,
        "ungated_mismatch_count": 0,
        "sample": {"points": 0, "isolated": {"ungated": 0, "gated": 0},
                   "probability_max_abs_error": 0.0, "argmax_mismatches": 0},
    }
    check(pred_seal["status"] == "sealed" and eval_seal["status"] == "sealed", name + ": seal status")
    check(pred_seal["branches"] == BRANCHES, name + ": prediction branch order")
    check(eval_seal["prediction_seal_sha256"] == pred_seal_hash, name + ": eval to pred seal identity")
    check(sha256(pred_dir / "summary.json") == eval_seal["prediction_summary_sha256"],
          name + ": eval to prediction summary identity")
    check(load_json(eval_dir / "summary.json")["evaluation_seal_sha256"] == eval_seal_hash,
          name + ": eval summary seal identity")
    sha_files(pred_dir, pred_seal["files"], result["file_sha256"]["prediction"], name + "/prediction")
    sha_files(eval_dir, eval_seal["files"], result["file_sha256"]["evaluation"], name + "/evaluation")
    records = pred_seal["scene_predictions"]
    scenes = [record["scene"] for record in records]
    check(len(scenes) == count and len(set(scenes)) == count, name + ": scene count or duplicates")
    expected_files = ({"cost.json", "input_identity.json"}
                      | {f"{kind}_{scene}.{ext}" for scene in scenes
                         for kind, ext in (("checks", "json"), ("predictions", "npz"), ("sample", "npz"))})
    check(set(pred_seal["files"]) == expected_files, name + ": prediction seal file set")
    check(set(eval_seal["files"]) == {"evaluation.json", "confusion.npz"}, name + ": evaluation file set")
    evaluation = load_json(eval_dir / "evaluation.json")
    check(evaluation["scenes"] == scenes and evaluation["branches"] == BRANCHES,
          name + ": evaluation scene or branch order")
    check(evaluation["prediction_seal_sha256"] == pred_seal_hash, name + ": evaluation pred seal")
    check(evaluation["zero_union_policy"] == "zero_iou_in_all_class_macro", name + ": zero union policy")

    for record in records:
        budget()
        scene = record["scene"]
        n = int(record["n_points"])
        filename = f"predictions_{scene}.npz"
        check(record["path"] == filename and record["sha256"] == pred_seal["files"][filename],
              name + "/" + scene + ": scene record")
        with np.load(pred_dir / filename, allow_pickle=False) as current, \
             np.load(old_dir / filename, allow_pickle=False) as old, \
             np.load(pred_dir / f"sample_{scene}.npz", allow_pickle=False) as sample:
            check(set(current.files) == {"scene", "point_id", "pred", "branches"}, name + "/" + scene + ": fields")
            check(str(current["scene"].item()) == scene and str(old["scene"].item()) == scene,
                  name + "/" + scene + ": scene")
            check(current["branches"].tolist() == BRANCHES, name + "/" + scene + ": branches")
            old_branches = old["branches"].tolist()
            check((old_branches[0], old_branches[old_ungated]) == old_branch_names,
                  name + "/" + scene + ": old comparison branch identities")
            point_id, old_point_id = current["point_id"], old["point_id"]
            pred, old_pred = current["pred"], old["pred"]
            require_shape(point_id, (n,), name + "/" + scene + " point_id")
            require_shape(old_point_id, (n,), name + "/" + scene + " old point_id")
            require_shape(pred, (3, n), name + "/" + scene + " pred")
            require_shape(old_pred, (len(old_branches), n), name + "/" + scene + " old pred")
            check(np.issubdtype(point_id.dtype, np.integer) and np.issubdtype(old_point_id.dtype, np.integer),
                  name + "/" + scene + ": point id dtype")
            check(np.issubdtype(pred.dtype, np.integer) and np.all(pred >= 0) and np.all(pred < 57),
                  name + "/" + scene + ": predicted classes")
            point_axis_ok = np.array_equal(point_id, np.arange(n, dtype=point_id.dtype))
            old_axis_ok = np.array_equal(point_id, old_point_id)
            check(point_axis_ok and old_axis_ok, name + "/" + scene + ": point axis")
            source_diff = int(np.count_nonzero(pred[0] != old_pred[0]))
            ungated_diff = int(np.count_nonzero(pred[1] != old_pred[old_ungated]))
            check(source_diff == 0 and ungated_diff == 0, name + "/" + scene + ": old labels")
            result["point_count"] += n
            result["source_mismatch_count"] += source_diff
            result["ungated_mismatch_count"] += ungated_diff
            result["scene_details"][scene] = {
                "point_count": n, "prediction_shape": list(pred.shape),
                "original_point_axis": bool(point_axis_ok), "old_axis_equal": bool(old_axis_ok),
                "source_mismatches": source_diff, "ungated_mismatches": ungated_diff,
            }

            sample_id = sample["point_id"]
            require_shape(sample_id, (16,), name + "/" + scene + " sample ids")
            valid_ids = (np.issubdtype(sample_id.dtype, np.integer) and np.all(sample_id >= 0)
                         and np.all(sample_id < n) and len(np.unique(sample_id)) == 16)
            check(valid_ids, name + "/" + scene + ": sample ids")
            q = sample["source_prob"]
            require_shape(q, (16, 57), name + "/" + scene + " source probability")
            check(q.dtype == np.float32 and np.isfinite(q).all() and np.all(q >= 0),
                  name + "/" + scene + ": source probability")
            q64 = q.astype(np.float64)
            source_argmax_diff = int(np.count_nonzero(q64.argmax(axis=1) != pred[0, sample_id]))
            check(source_argmax_diff == 0, name + "/" + scene + ": source sample argmax")
            result["sample"]["argmax_mismatches"] += source_argmax_diff
            result["sample"]["points"] += len(sample_id)
            sample_details = {}
            for branch_index, arm in ((1, "ungated"), (2, "gated")):
                msg = sample[arm + "_message"]
                saved = sample[arm + "_prob"]
                isolated = sample[arm + "_isolated"]
                require_shape(msg, (16, 57), name + "/" + scene + " message")
                require_shape(saved, (16, 57), name + "/" + scene + " sample probability")
                require_shape(isolated, (16,), name + "/" + scene + " isolated")
                check(msg.dtype == np.float64 and saved.dtype == np.float64 and isolated.dtype == np.bool_,
                      name + "/" + scene + ": sample dtypes")
                check(np.isfinite(msg).all() and np.isfinite(saved).all(), name + "/" + scene + ": sample finite")
                # A row-wise shift leaves normalized q*exp(2*message) unchanged.
                shifted = 2.0 * msg
                unnormalized = q64 * np.exp(shifted - shifted.max(axis=1, keepdims=True))
                total = unnormalized.sum(axis=1, keepdims=True)
                check(np.all(total > 0), name + "/" + scene + ": sample normalization")
                reconstructed = unnormalized / total
                reconstructed[isolated] = q64[isolated]
                error = float(np.max(np.abs(reconstructed - saved)))
                diff = int(np.count_nonzero(reconstructed.argmax(axis=1) != pred[branch_index, sample_id]))
                check(error <= PROB_TOL, name + "/" + scene + "/" + arm + ": sample probability")
                check(diff == 0, name + "/" + scene + "/" + arm + ": sample argmax")
                isolated_count = int(np.count_nonzero(isolated))
                result["sample"]["isolated"][arm] += isolated_count
                result["sample"]["probability_max_abs_error"] = max(result["sample"]["probability_max_abs_error"], error)
                result["sample"]["argmax_mismatches"] += diff
                sample_details[arm] = {"isolated_count": isolated_count, "probability_max_abs_error": error,
                                       "argmax_mismatches": diff}
            result["scene_details"][scene]["sample"] = sample_details

    max_errors = {"scalar_pp": 0.0, "class_iou_pp": 0.0, "delta_pp": 0.0}
    metric_matrix_count = 0

    def compare_metrics(calculated, recorded, label):
        nonlocal metric_matrix_count
        metric_matrix_count += 1
        for key, value in calculated.items():
            expected = recorded[key]
            if key == "iou":
                error = float(np.max(np.abs(np.asarray(value) - np.asarray(expected))))
                max_errors["class_iou_pp"] = max(max_errors["class_iou_pp"], error)
                check(error <= METRIC_TOL, label + ": class iou")
            elif isinstance(value, float):
                error = abs(value - float(expected))
                max_errors["scalar_pp"] = max(max_errors["scalar_pp"], error)
                check(error <= METRIC_TOL, label + ": " + key)
            else:
                check(value == expected, label + ": " + key)

    def compare_deltas(calculated, stored, label):
        for branch in BRANCHES:
            for comparison in stored[branch]["comparisons"].values():
                reference = comparison["reference_branch"]
                for metric, expected in comparison["delta_pp"].items():
                    actual = calculated[branch][metric] - calculated[reference][metric]
                    error = abs(actual - float(expected))
                    max_errors["delta_pp"] = max(max_errors["delta_pp"], error)
                    check(error <= METRIC_TOL, label + ": delta " + branch + "/" + metric)

    with np.load(eval_dir / "confusion.npz", allow_pickle=False) as z:
        check(set(z.files) == {"scene_confusion", "confusion", "scenes", "branches"}, name + ": confusion fields")
        check(z["scenes"].tolist() == scenes and z["branches"].tolist() == BRANCHES,
              name + ": confusion scene or branch order")
        by_scene, aggregate = z["scene_confusion"], z["confusion"]
        require_shape(by_scene, (count, 3, 57, 57), name + " scene confusion")
        require_shape(aggregate, (3, 57, 57), name + " aggregate confusion")
        check(np.issubdtype(by_scene.dtype, np.integer) and np.issubdtype(aggregate.dtype, np.integer)
              and np.all(by_scene >= 0) and np.all(aggregate >= 0), name + ": confusion entries")
        summed = by_scene.sum(axis=0, dtype=np.int64)
        cm_error = int(np.max(np.abs(summed - aggregate)))
        check(cm_error == 0, name + ": sum of scene confusion matrices")
        for i, scene in enumerate(scenes):
            budget()
            stored = evaluation["per_scene"][scene]
            check(stored["n_points"] == int(records[i]["n_points"]), name + "/" + scene + ": point count")
            current_metrics = {}
            for j, branch in enumerate(BRANCHES):
                current_metrics[branch] = compute_metrics(by_scene[i, j])
                compare_metrics(current_metrics[branch], stored["branches"][branch]["metrics"], name + "/" + scene + "/" + branch)
            compare_deltas(current_metrics, stored["branches"], name + "/" + scene)
        aggregate_metrics = {}
        for j, branch in enumerate(BRANCHES):
            aggregate_metrics[branch] = compute_metrics(summed[j])
            compare_metrics(aggregate_metrics[branch], evaluation["aggregate"][branch]["metrics"], name + "/aggregate/" + branch)
        compare_deltas(aggregate_metrics, evaluation["aggregate"], name + "/aggregate")
        main = ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy")
        result["metrics"] = {
            "confusion_shape": list(by_scene.shape), "confusion_sum_max_integer_error": cm_error,
            "matrix_count": metric_matrix_count, "maximum_absolute_errors_pp": max_errors,
            "aggregate_percent": {branch: {key: aggregate_metrics[branch][key] for key in main} for branch in BRANCHES},
            "gated_minus_source_pp": {key: aggregate_metrics[BRANCHES[2]][key] - aggregate_metrics[BRANCHES[0]][key] for key in main},
            "gated_minus_ungated_pp": {key: aggregate_metrics[BRANCHES[2]][key] - aggregate_metrics[BRANCHES[1]][key] for key in main},
        }
    result["files_checked"] = {group: len(files) for group, files in result["file_sha256"].items()}
    result["scene_count"] = count


try:
    for case in CASES:
        audit_case(*case)
    REPORT["status"] = "pass_with_documented_limitations" if not REPORT["errors"] else "fail"
except Exception as exc:
    REPORT["status"] = "error"
    REPORT["errors"].append(type(exc).__name__ + ": " + str(exc))

REPORT["script_sha256"] = sha256(Path(__file__).resolve()) if time.process_time() - CPU_START < 28 else None
REPORT["timing"] = {
    "process_cpu_seconds_before_report_write": time.process_time() - CPU_START,
    "wall_seconds_before_report_write": time.perf_counter() - WALL_START,
}
if REPORT["timing"]["process_cpu_seconds_before_report_write"] > 30:
    REPORT["status"] = "error"
    REPORT["errors"].append("CPU budget exceeded")
with OUT.open("x", encoding="utf-8", newline="\n") as file:
    json.dump(REPORT, file, ensure_ascii=False, indent=2, allow_nan=False)
    file.write("\n")
print(json.dumps({"status": REPORT["status"], "errors": REPORT["errors"], "timing": REPORT["timing"],
                  "output": str(OUT)}, ensure_ascii=False))
sys.exit(0 if REPORT["status"] == "pass_with_documented_limitations" else 1)
