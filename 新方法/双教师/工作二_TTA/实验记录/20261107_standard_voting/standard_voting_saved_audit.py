"""Bounded, offline audit of already-saved standard-voting outputs.

Run with: python -I -B standard_voting_saved_audit.py
Only the JSON report is written; no original evaluation code or raw labels are used.
"""

import os
import time

START_CPU = time.process_time()
START_WALL = time.perf_counter()
for variable in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VOTE = ROOT / "vote_attempt1"
EVAL = ROOT / "evaluate_attempt1"
CACHE = ROOT / "cache_attempt2"
OLD = ROOT.parent / "20261107_practical_adaptation" / "val_attempt1"
OUTPUT = ROOT / "standard_voting_saved_audit.json"
BRANCHES = ["source", "repeat0", "rotate90", "two0_vote", "rotate_vote"]
SCENES = [
    "scene0011_00", "scene0015_00", "scene0019_00", "scene0025_00",
    "scene0030_00", "scene0046_00", "scene0050_00", "scene0063_00",
    "scene0064_00", "scene0077_00", "scene0081_00", "scene0084_00",
]
METRIC_TOL = 1e-10
CPU_BUDGET = 30.0

report = {
    "scope": {
        "mode": "local_offline_saved_data_only",
        "raw_ground_truth_read": False,
        "gpu_model_remote_or_original_evaluator_used": False,
        "cpu_budget_seconds": CPU_BUDGET,
        "metric_abs_tolerance_percentage_points": METRIC_TOL,
    },
    "status": "running",
    "errors": [],
    "sha256": {},
    "seals": {},
    "prediction": {"scenes": {}},
    "sample": {"scenes": {}},
    "metrics": {},
    "not_verified": [
        "The complete original source0 probability arrays are unavailable locally; the full source argmax is verified only as saved labels against the older saved source labels, not recomputed from full probabilities.",
        "The full per-view probability cache files are not read or downloaded; only the available runtime and 12 commit files are checked against their seal.",
        "Saved confusion matrices are label-derived aggregates; their construction from raw ground truth, raw point coordinates and the actual model forwards are not independently verified.",
        "Sample arithmetic covers only 16 saved points per scene and does not establish full-array probability correctness or independence of the underlying views.",
        "Unkeyed SHA-256 seal consistency is not independent authentication of provenance.",
    ],
}


def check(condition, message):
    if not bool(condition):
        report["errors"].append(message)


def budget():
    if time.process_time() - START_CPU > CPU_BUDGET - 2:
        raise TimeoutError("CPU budget nearly exhausted; audit stopped")


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
            budget()
    return hasher.hexdigest()


def verify_file(group, directory, relative, expected):
    part = Path(relative)
    if part.is_absolute() or ".." in part.parts:
        raise ValueError("Unsafe sealed path: " + relative)
    path = directory / part
    actual = digest(path) if path.is_file() else None
    ok = actual == expected
    report["sha256"].setdefault(group, {})[relative] = {
        "expected": expected, "actual": actual, "match": ok,
    }
    check(ok, group + ": missing file or SHA-256 mismatch: " + relative)
    return actual


def require_shape(array, shape, name):
    if array.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")


def calculate_metrics(matrix):
    """Rows are target classes and columns are predicted classes."""
    diagonal = np.diag(matrix).astype(np.int64)
    target = matrix.sum(axis=1, dtype=np.int64)
    predicted = matrix.sum(axis=0, dtype=np.int64)
    union = target + predicted - diagonal
    iou = np.divide(
        diagonal.astype(np.float64), union,
        out=np.zeros(57, dtype=np.float64), where=union != 0,
    ) * 100.0
    base = float(iou[:12].mean())
    novel = float(iou[12:].mean())
    present = target > 0

    def present_mean(start, stop):
        selected = iou[start:stop][present[start:stop]]
        return float(selected.mean()) if selected.size else 0.0

    total = int(matrix.sum(dtype=np.int64))
    correct = int(diagonal.sum(dtype=np.int64))
    return {
        "base_iou": base,
        "novel_iou": novel,
        "hm": 2.0 * base * novel / (base + novel) if base + novel else 0.0,
        "mean_iou": float(iou.mean()),
        "accuracy": 100.0 * correct / total if total else 0.0,
        "present_target_base_iou": present_mean(0, 12),
        "present_target_novel_iou": present_mean(12, 57),
        "present_target_mean_iou": present_mean(0, 57),
        "present_target_classes": np.flatnonzero(present).tolist(),
        "zero_union_classes": np.flatnonzero(union == 0).tolist(),
        "intersection": diagonal.tolist(),
        "target": target.tolist(),
        "union": union.tolist(),
        "iou": iou.tolist(),
        "evaluated_points": total,
        "correct_points": correct,
    }


def audit():
    vote_seal = read_json(VOTE / "prediction_seal.json")
    eval_seal = read_json(EVAL / "evaluation_seal.json")
    cache_seal = read_json(CACHE / "cache_seal.json")
    old_seal = read_json(OLD / "prediction_seal.json")
    evaluation = read_json(EVAL / "evaluation.json")
    seal_hashes = {
        "vote": digest(VOTE / "prediction_seal.json"),
        "evaluation": digest(EVAL / "evaluation_seal.json"),
        "cache": digest(CACHE / "cache_seal.json"),
        "old_val": digest(OLD / "prediction_seal.json"),
        "audit_script": digest(Path(__file__).resolve()),
    }
    report["seals"]["sha256"] = seal_hashes
    for name, sealed in (("vote", vote_seal), ("evaluation", eval_seal),
                         ("cache", cache_seal), ("old_val", old_seal)):
        check(sealed.get("status") == "sealed", name + ": seal status")
    check(eval_seal["prediction_seal_sha256"] == seal_hashes["vote"],
          "evaluation seal does not bind vote seal")
    check(evaluation["prediction_seal_sha256"] == seal_hashes["vote"],
          "evaluation JSON does not bind vote seal")
    check(vote_seal["inputs"]["view_cache"] == seal_hashes["cache"],
          "vote seal does not bind cache seal")
    check(vote_seal["inputs"]["baseline_predictions"] == seal_hashes["old_val"],
          "vote seal does not bind old val seal")
    for path, key, actual in (
        (VOTE / "summary.json", "prediction_seal_sha256", seal_hashes["vote"]),
        (EVAL / "summary.json", "evaluation_seal_sha256", seal_hashes["evaluation"]),
        (CACHE / "summary.json", "cache_seal_sha256", seal_hashes["cache"]),
    ):
        check(read_json(path)[key] == actual, str(path) + ": seal identity mismatch")

    expected_vote_files = (
        {"cost.json", "input_identity.json"}
        | {f"{kind}_{scene}.{ext}" for scene in SCENES
           for kind, ext in (("checks", "json"), ("predictions", "npz"), ("sample", "npz"))}
    )
    check(set(vote_seal["files"]) == expected_vote_files, "vote seal file set differs")
    check(set(eval_seal["files"]) == {"confusion.npz", "evaluation.json"},
          "evaluation seal file set differs")
    check(vote_seal["branches"] == BRANCHES, "vote seal branch order differs")
    check(evaluation["scenes"] == SCENES and evaluation["branches"] == BRANCHES,
          "evaluation scene/branch order differs")
    for name, seal in (("vote", vote_seal), ("evaluation", eval_seal)):
        directory = VOTE if name == "vote" else EVAL
        for relative, expected in seal["files"].items():
            verify_file(name, directory, relative, expected)

    cache_files = cache_seal["files"]
    cache_expected = ({"runtime.json"} | {f"commits/{scene}.json" for scene in SCENES}
                      | {f"views_{scene}.npz" for scene in SCENES})
    check(set(cache_files) == cache_expected, "cache seal file set differs")
    cache_records = {record["scene"]: record for record in cache_seal["scene_records"]}
    check(cache_seal["scene_count"] == 12 and set(cache_records) == set(SCENES),
          "cache scene records differ")
    verify_file("cache_available", CACHE, "runtime.json", cache_files["runtime.json"])
    missing_views = []
    unchecked_present_views = []
    for scene in SCENES:
        record = cache_records[scene]
        commit_name = f"commits/{scene}.json"
        view_name = f"views_{scene}.npz"
        check(record["commit_path"] == commit_name and record["path"] == view_name,
              scene + ": cache path mismatch")
        check(record["commit_sha256"] == cache_files[commit_name], scene + ": commit seal mismatch")
        check(record["sha256"] == cache_files[view_name], scene + ": view seal mismatch")
        verify_file("cache_available", CACHE, commit_name, cache_files[commit_name])
        commit = read_json(CACHE / commit_name)
        check(commit["status"] == "committed" and commit["scene"] == scene,
              scene + ": cache commit identity mismatch")
        check(commit["sha256"] == record["sha256"] and commit["n_points"] == record["n_points"],
              scene + ": cache commit content mismatch")
        (unchecked_present_views if (CACHE / view_name).is_file() else missing_views).append(view_name)
    report["seals"]["cache_full_view_missing"] = missing_views
    report["seals"]["cache_full_view_present_but_not_read"] = unchecked_present_views

    vote_records = {record["scene"]: record for record in vote_seal["scene_predictions"]}
    check(len(vote_seal["scene_predictions"]) == 12 and set(vote_records) == set(SCENES),
          "vote scene records differ")
    check(old_seal["branches"].count("source") == 1, "old source branch missing or duplicated")
    old_source = old_seal["branches"].index("source")
    total_points = source_mismatches = sample_argmax_mismatches = 0
    sample_probability_mismatches = 0
    sample_max_abs = 0.0
    sample_max_row_sum_error = 0.0
    for scene in SCENES:
        budget()
        name = f"predictions_{scene}.npz"
        verify_file("old_val_predictions", OLD, name, old_seal["files"][name])
        vote_record = vote_records[scene]
        n = int(vote_record["n_points"])
        check(vote_record["path"] == name and vote_record["sha256"] == vote_seal["files"][name],
              scene + ": vote record mismatch")
        check(cache_records[scene]["n_points"] == n, scene + ": cache point count mismatch")
        with np.load(VOTE / name, allow_pickle=False) as pred_file, \
             np.load(OLD / name, allow_pickle=False) as old_file, \
             np.load(VOTE / f"sample_{scene}.npz", allow_pickle=False) as sample_file:
            check(set(pred_file.files) == {"scene", "point_id", "pred", "branches"}, scene + ": vote fields")
            check(set(old_file.files) == {"scene", "point_id", "pred", "branches"}, scene + ": old fields")
            check(set(sample_file.files) == {"scene", "point_id", "source0", "new0", "new90", "prob", "branches"},
                  scene + ": sample fields")
            check(str(pred_file["scene"].item()) == scene and str(old_file["scene"].item()) == scene
                  and str(sample_file["scene"].item()) == scene, scene + ": stored scene identity")
            check(pred_file["branches"].tolist() == BRANCHES and sample_file["branches"].tolist() == BRANCHES,
                  scene + ": vote/sample branch order")
            check(old_file["branches"].tolist() == old_seal["branches"], scene + ": old branch order")
            ids, old_ids = pred_file["point_id"], old_file["point_id"]
            pred, old_pred = pred_file["pred"], old_file["pred"]
            require_shape(ids, (n,), scene + " point_id")
            require_shape(old_ids, (n,), scene + " old point_id")
            require_shape(pred, (5, n), scene + " pred")
            require_shape(old_pred, (len(old_seal["branches"]), n), scene + " old pred")
            check(np.issubdtype(ids.dtype, np.integer) and np.issubdtype(old_ids.dtype, np.integer),
                  scene + ": noninteger point id")
            check(np.issubdtype(pred.dtype, np.integer) and np.issubdtype(old_pred.dtype, np.integer),
                  scene + ": noninteger predictions")
            original_axis = np.array_equal(ids, np.arange(n, dtype=ids.dtype))
            old_axis_equal = np.array_equal(ids, old_ids)
            check(original_axis and old_axis_equal, scene + ": saved point axes differ")
            check(np.all(pred < 57) and np.all(pred >= 0), scene + ": prediction class outside 0..56")
            mismatch = int(np.count_nonzero(pred[0] != old_pred[old_source]))
            check(mismatch == 0, scene + ": saved source labels differ from old val")
            report["prediction"]["scenes"][scene] = {
                "point_count": n, "pred_shape": list(pred.shape),
                "point_id_is_0_to_n_minus_1": bool(original_axis),
                "old_point_id_equal": bool(old_axis_equal), "source_label_mismatches": mismatch,
            }
            total_points += n
            source_mismatches += mismatch

            sample_ids = sample_file["point_id"]
            require_shape(sample_ids, (16,), scene + " sample point_id")
            check(np.issubdtype(sample_ids.dtype, np.integer), scene + ": noninteger sample ids")
            check(np.all(sample_ids >= 0) and np.all(sample_ids < n)
                  and len(np.unique(sample_ids)) == 16, scene + ": invalid sample ids")
            inputs = [sample_file[key] for key in ("source0", "new0", "new90")]
            for key, values in zip(("source0", "new0", "new90"), inputs):
                require_shape(values, (16, 57), scene + " " + key)
                check(values.dtype == np.float32, scene + ": " + key + " not float32")
                check(np.isfinite(values).all() and np.all(values >= 0) and np.all(values <= 1),
                      scene + ": " + key + " invalid probability")
            a, b, c = [values.astype(np.float64) for values in inputs]
            row_error = max(float(np.max(np.abs(values.sum(axis=1) - 1.0))) for values in (a, b, c))
            check(row_error <= 1e-5, scene + ": view sample row sum")
            rebuilt = np.stack((a, b, c, (a + b) * 0.5, (a + c) * 0.5))
            saved_prob = sample_file["prob"]
            require_shape(saved_prob, (5, 16, 57), scene + " sample prob")
            check(saved_prob.dtype == np.float64 and np.isfinite(saved_prob).all(),
                  scene + ": saved sample prob dtype/finiteness")
            prob_mismatch = int(np.count_nonzero(rebuilt != saved_prob))
            max_abs = float(np.max(np.abs(rebuilt - saved_prob)))
            argmax_mismatch = int(np.count_nonzero(np.argmax(rebuilt, axis=2) != pred[:, sample_ids]))
            check(prob_mismatch == 0, scene + ": reconstructed sample probabilities not exact")
            check(argmax_mismatch == 0, scene + ": sample argmax differs from saved prediction")
            report["sample"]["scenes"][scene] = {
                "point_ids": sample_ids.tolist(), "probability_scalar_mismatches": prob_mismatch,
                "max_abs_probability_error": max_abs, "argmax_mismatches": argmax_mismatch,
                "max_input_row_sum_error": row_error,
            }
            sample_probability_mismatches += prob_mismatch
            sample_argmax_mismatches += argmax_mismatch
            sample_max_abs = max(sample_max_abs, max_abs)
            sample_max_row_sum_error = max(sample_max_row_sum_error, row_error)
    report["prediction"].update({
        "scene_count": len(SCENES), "branch_count": len(BRANCHES),
        "total_points": total_points, "source_label_mismatches": source_mismatches,
    })
    report["sample"].update({
        "scene_count": len(SCENES), "points_per_scene": 16,
        "probability_scalar_mismatches": sample_probability_mismatches,
        "argmax_mismatches": sample_argmax_mismatches,
        "max_abs_probability_error": sample_max_abs,
        "max_input_row_sum_error": sample_max_row_sum_error,
    })

    with np.load(EVAL / "confusion.npz", allow_pickle=False) as archive:
        check(set(archive.files) == {"scene_confusion", "confusion", "scenes", "branches"},
              "confusion archive fields differ")
        check(archive["scenes"].tolist() == SCENES and archive["branches"].tolist() == BRANCHES,
              "confusion archive scene/branch order")
        by_scene = archive["scene_confusion"]
        aggregate = archive["confusion"]
        require_shape(by_scene, (12, 5, 57, 57), "scene_confusion")
        require_shape(aggregate, (5, 57, 57), "confusion")
        check(np.issubdtype(by_scene.dtype, np.integer) and np.issubdtype(aggregate.dtype, np.integer),
              "confusion values must be integers")
        check(np.all(by_scene >= 0) and np.all(aggregate >= 0), "negative confusion values")
        summed = by_scene.sum(axis=0, dtype=np.int64)
        sum_difference = int(np.max(np.abs(summed - aggregate)))
        check(np.array_equal(summed, aggregate), "12-scene confusion sum differs from aggregate")
        max_errors = {"scalar_pp": 0.0, "class_iou_pp": 0.0, "delta_pp": 0.0}
        matrix_checks = 0
        computed_aggregate = {}

        def compare_metrics(calculated, recorded, label):
            nonlocal matrix_checks
            matrix_checks += 1
            for key, actual in calculated.items():
                expected = recorded[key]
                if key == "iou":
                    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
                    max_errors["class_iou_pp"] = max(max_errors["class_iou_pp"], error)
                    check(error <= METRIC_TOL, label + ": class iou differs")
                elif isinstance(actual, float):
                    error = abs(actual - float(expected))
                    max_errors["scalar_pp"] = max(max_errors["scalar_pp"], error)
                    check(error <= METRIC_TOL, label + ": " + key + " differs")
                else:
                    check(actual == expected, label + ": " + key + " differs")

        def compare_deltas(all_metrics, saved_branches, label):
            for branch in BRANCHES:
                for comparison in saved_branches[branch]["comparisons"].values():
                    ref = comparison["reference_branch"]
                    for metric, expected in comparison["delta_pp"].items():
                        actual = all_metrics[branch][metric] - all_metrics[ref][metric]
                        error = abs(actual - float(expected))
                        max_errors["delta_pp"] = max(max_errors["delta_pp"], error)
                        check(error <= METRIC_TOL, label + ": " + branch + " delta " + metric)

        for scene_index, scene in enumerate(SCENES):
            budget()
            recorded_scene = evaluation["per_scene"][scene]
            check(recorded_scene["n_points"] == vote_records[scene]["n_points"], scene + ": evaluation point count")
            scene_metrics = {}
            target_counts = None
            for branch_index, branch in enumerate(BRANCHES):
                matrix = by_scene[scene_index, branch_index]
                calculated = calculate_metrics(matrix)
                compare_metrics(calculated, recorded_scene["branches"][branch]["metrics"], scene + "/" + branch)
                check(calculated["evaluated_points"] <= recorded_scene["n_points"],
                      scene + ": evaluated count exceeds saved points")
                if target_counts is None:
                    target_counts = calculated["target"]
                else:
                    check(target_counts == calculated["target"], scene + ": branch target totals differ")
                scene_metrics[branch] = calculated
            compare_deltas(scene_metrics, recorded_scene["branches"], scene)
        for branch_index, branch in enumerate(BRANCHES):
            computed_aggregate[branch] = calculate_metrics(summed[branch_index])
            compare_metrics(computed_aggregate[branch], evaluation["aggregate"][branch]["metrics"],
                            "aggregate/" + branch)
        compare_deltas(computed_aggregate, evaluation["aggregate"], "aggregate")
        principal = ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy")
        principal_metrics = {branch: {key: metrics[key] for key in principal}
                             for branch, metrics in computed_aggregate.items()}
        rotate = computed_aggregate["rotate_vote"]
        source = computed_aggregate["source"]
        delta = {key: rotate[key] - source[key] for key in principal}
        report["metrics"] = {
            "confusion_scene_shape": list(by_scene.shape),
            "confusion_sum_max_integer_error": sum_difference,
            "metric_matrices_checked": matrix_checks,
            "max_absolute_errors_pp": max_errors,
            "zero_union_policy": "zero_iou_in_57_class_macro",
            "aggregate_percent": principal_metrics,
            "rotate_vote_minus_source_pp": delta,
            "formal_thresholds": {"minimum_hm_gain_pp": 0.5, "minimum_base_delta_pp": -0.3},
            "development_delta_meets_both_numeric_thresholds": delta["hm"] >= 0.5 and delta["base_iou"] >= -0.3,
            "formal_dual_seed_or_full_scene_result": False,
        }
    report["seals"]["files_checked"] = {key: len(value) for key, value in report["sha256"].items()}
    budget()


try:
    audit()
    report["status"] = "pass_with_documented_limitations" if not report["errors"] else "fail"
except Exception as exc:
    report["status"] = "error"
    report["errors"].append(type(exc).__name__ + ": " + str(exc))

report["timing"] = {
    "process_cpu_seconds_before_report_write": time.process_time() - START_CPU,
    "wall_seconds_before_report_write": time.perf_counter() - START_WALL,
}
if report["timing"]["process_cpu_seconds_before_report_write"] > CPU_BUDGET:
    report["status"] = "error"
    report["errors"].append("CPU budget exceeded")
with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
    json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write("\n")
print(json.dumps({
    "status": report["status"], "errors": report["errors"],
    "timing": report["timing"], "report": str(OUTPUT),
}, ensure_ascii=False))
sys.exit(0 if report["status"] == "pass_with_documented_limitations" else 1)
