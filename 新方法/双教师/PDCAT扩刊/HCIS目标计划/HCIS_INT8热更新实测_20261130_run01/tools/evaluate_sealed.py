#!/usr/bin/env python3
"""Evaluate fully sealed HCIS SGCA INT8 predictions using NumPy on CPU only."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import numpy as np


GT_ROOT = Path("/chencen005/server_management/datasets/public/ScanNet200/val")
SEED = 20261106
BRANCHES = ("source", "fp64", "fp16", "int8")
FP64 = BRANCHES.index("fp64")
CLASSES, BASE = 57, 12
SCENE_COUNT, TOTAL_POINTS, VALID_POINTS, IGNORE_POINTS = 312, 49540568, 39214245, 10326323
SCENE_NAME = re.compile(r"scene[0-9]{4}_[0-9]{2}")
# SHA-256 of the compact JSON [[scene, points], ...] projection of the historical score_full plan.
SCENE_AXES_SHA256 = "aa86384010a4e679c3a796a2dfad43f9fa08b0277a3c418ea9d545b04e39a112"
PREDICTION_SCHEMA = "hcis_sgca_int8_prediction_seal_v1"
EVAL_SCHEMA = "hcis_sgca_int8_evaluation_v1"
SEAL_SCHEMA = "hcis_sgca_int8_evaluation_seal_v1"
PARITY_FLAGS = ("source_labels_exact", "fp64_labels_exact", "source_probs_exact", "fp64_probs_exact")

# norm_entropy/evaluate.py: these are contiguous segment200 indices, not NYU IDs.
RAW_CLASS_IDS = (23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41,
                 5, 22, 11, 80, 61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31,
                 42, 81, 25, 36, 85, 34, 32, 39, 53, 103, 47, 20, 51, 54, 173, 117, 101, 71, 65)
CLASS_NAMES = ("refrigerator", "desk", "curtain", "bookshelf", "bed", "table", "window", "cabinet",
               "door", "chair", "floor", "wall", "trash can", "ceiling", "doorframe", "object", "shelf",
               "sink", "picture", "backpack", "couch", "box", "pillow", "radiator", "mirror", "whiteboard",
               "lamp", "toilet", "book", "monitor", "towel", "tv", "clothes", "coffee table", "office chair",
               "nightstand", "bag", "dresser", "toilet paper", "recycling bin", "kitchen cabinet", "bathtub",
               "telephone", "plant", "stool", "keyboard", "shoe", "jacket", "shower curtain", "armchair",
               "microwave", "computer tower", "bathroom vanity", "kitchen counter", "shower wall",
               "paper towel dispenser", "file cabinet")
LUT = np.full(201, -1, dtype=np.int16)  # Index -1 is reserved for the raw ignore sentinel.
LUT[list(RAW_CLASS_IDS)] = np.arange(CLASSES, dtype=np.int16)
METRICS = ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy")
# 20261108_score_full/evaluate_attempt1_fetch1/artifacts/evaluation.json; seed 20261106.
BASELINES = {
    "source": (69.26773922969738, 35.10185034848813, 46.59261047678078, 42.29466906032166, 81.9314511856597),
    "fp64": (69.40461494031665, 35.81053159196881, 47.24445553446975, 42.882970191620984, 81.27130587366912),
}
BASELINE_ATOL_PP = 1e-5
FLIP_SCOPES = ("all_points", "valid_gt_points", "legal_feature_points", "valid_gt_and_legal_feature_points")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def read_document(path):
    need(not path.is_symlink() and path.is_file(), f"missing or non-regular JSON: {path}")
    payload = path.read_bytes()
    value = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    need(isinstance(value, dict), f"expected JSON object: {path}")
    return value, sha256(payload)


def verify_predictions(inputs_dir, prediction_dir, audit):
    inputs, inputs_sha = read_document(inputs_dir / "experiment_inputs.json")
    seal, seal_sha = read_document(prediction_dir / "prediction_seal.json")
    audit.update(inputs_sha256=inputs_sha, prediction_seal_sha256=seal_sha)
    need(seal.get("schema") == PREDICTION_SCHEMA and seal.get("status") == "sealed"
         and type(seal.get("seed")) is int and seal["seed"] == SEED and seal.get("branches") == list(BRANCHES)
         and seal.get("query_labels_read") is False and seal.get("evaluation_performed") is False,
         "prediction seal identity mismatch")
    need(seal.get("inputs_sha256") == inputs_sha, "experiment_inputs.json SHA-256 mismatch")
    need(is_digest(inputs.get("pack_report_sha256")), "invalid pack_report_sha256")
    audit["pack_report_sha256"] = inputs["pack_report_sha256"]
    scenes, rows = inputs.get("scenes"), seal.get("rows")
    for label, collection in (("experiment inputs", scenes), ("prediction seal", rows)):
        need(isinstance(collection, list) and len(collection) == SCENE_COUNT
             and all(isinstance(row, dict) for row in collection), f"{label}: expected {SCENE_COUNT} rows")
    axes, names = [], set()
    for plan_row, row in zip(scenes, rows):
        scene, n = plan_row.get("scene"), plan_row.get("points")
        need(isinstance(scene, str) and SCENE_NAME.fullmatch(scene) and scene not in names,
             f"invalid or repeated scene name: {scene!r}")
        need(type(n) is int and 0 < n <= TOTAL_POINTS and isinstance(plan_row.get("geometry"), dict),
             f"invalid inputs scene metadata: {scene}")
        need(row.get("scene") == scene and type(row.get("points")) is int and row["points"] == n,
             f"prediction seal order or point count mismatch: {scene}")
        need(is_digest(row.get("prediction_sha256")) and all(row.get(key) is True for key in PARITY_FLAGS),
             f"prediction digest or historical parity evidence invalid: {scene}")
        axes.append([scene, n])
        names.add(scene)
    need(sum(n for _, n in axes) == TOTAL_POINTS, f"expected exactly {TOTAL_POINTS} raw points")
    axes_bytes = json.dumps(axes, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    need(sha256(axes_bytes) == SCENE_AXES_SHA256, "scene order or size differs from the fixed validation plan")

    bin_dir = prediction_dir / "predictions"
    need(not bin_dir.is_symlink() and bin_dir.is_dir(), "missing or linked predictions directory")
    need({path.name for path in bin_dir.iterdir()} == {f"{scene}.bin" for scene in names},
         "prediction file inventory mismatch")
    snapshots = []
    for (scene, n), row in zip(axes, rows):
        audit["scene"] = scene
        count, indices = row.get("pathological_rows"), row.get("pathological_indices")
        need(type(count) is int and 0 <= count <= n and isinstance(indices, list) and len(indices) == count
             and all(type(i) is int and 0 <= i < n for i in indices)
             and all(a < b for a, b in zip(indices, indices[1:])), f"invalid pathological row evidence: {scene}")
        path = bin_dir / f"{scene}.bin"
        byte_count = len(BRANCHES) * n
        need(not path.is_symlink() and path.is_file() and path.stat().st_size == byte_count,
             f"prediction file type or byte length mismatch: {scene}")
        with path.open("rb") as stream:
            payload = stream.read(byte_count + 1)
        need(len(payload) == byte_count and sha256(payload) == row["prediction_sha256"],
             f"prediction byte length or SHA-256 mismatch: {scene}")
        pred = np.frombuffer(payload, dtype=np.uint8).reshape(len(BRANCHES), n)
        need(pred.max() < CLASSES, f"prediction label index outside [0,{CLASSES - 1}]: {scene}")
        bad = np.asarray(indices, dtype=np.intp)
        need(not count or np.all(pred[:, bad] == pred[0, bad]),
             f"pathological rows did not fall back to source labels: {scene}")
        # Retain only the verified immutable prediction bytes, not paths to reopen during evaluation.
        snapshots.append((scene, pred, bad))
    audit.pop("scene", None)
    audit["predictions_fully_verified"] = True
    return snapshots


def decode_target(payload, n, scene):
    need(payload.startswith(b"\x93NUMPY"), f"target is not an NPY array: {scene}")
    try:
        raw = np.load(io.BytesIO(payload), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"unable to decode target NPY ({type(exc).__name__}): {scene}") from None
    need(raw.dtype.kind in "iu" and raw.shape in ((n,), (n, 1)), f"target dtype or shape mismatch: {scene}")
    need(int(raw.min()) >= -1 and int(raw.max()) < 200, f"target values outside [-1,199]: {scene}")
    target = LUT[raw.reshape(-1)]
    raw_ignore = int(np.count_nonzero(raw == -1))
    identity = {"sha256": sha256(payload), "raw_shape": list(raw.shape), "raw_dtype": str(raw.dtype)}
    return target, raw_ignore, identity


def read_target(scene, n, audit):
    with (GT_ROOT / scene / "segment200.npy").open("rb") as stream:
        audit["query_labels_read"] = True
        audit["gt_files_opened"] += 1
        payload = stream.read()
    return decode_target(payload, n, scene)


def evaluate_scene(pred, bad, target, raw_ignore):
    valid = target >= 0
    valid_count = int(np.count_nonzero(valid))
    bad_valid = int(np.count_nonzero(valid[bad]))
    bad_count, n = int(bad.size), int(target.size)
    counts = dict(total_points=n, valid_points=valid_count, ignored_points=n - valid_count,
                  raw_ignore_points=raw_ignore, out_of_task_points=n - valid_count - raw_ignore,
                  pathological_rows=bad_count, legal_feature_rows=n - bad_count,
                  pathological_rows_with_valid_gt=bad_valid, legal_feature_rows_with_valid_gt=valid_count - bad_valid)
    valid_pred = pred[:, valid]
    offsets = target[valid].astype(np.int64) * CLASSES
    cms = np.empty((len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    flips = np.empty((len(BRANCHES), 2), dtype=np.int64)
    for idx in range(len(BRANCHES)):
        cms[idx] = np.bincount(offsets + valid_pred[idx], minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
        flips[idx, 0] = np.count_nonzero(pred[idx] != pred[FP64])
        flips[idx, 1] = np.count_nonzero(valid_pred[idx] != valid_pred[FP64])
    return counts, cms, flips


def flip_report(counts, flips):
    denominators = (counts["total_points"], counts["valid_points"], counts["legal_feature_rows"],
                    counts["legal_feature_rows_with_valid_gt"])
    # The preflight verified no branch can flip a label on a pathological row.
    return {
        branch: {scope: dict(flipped_points=int(changed), points=n, rate=int(changed) / n if n else None)
                 for scope, n, changed in zip(FLIP_SCOPES, denominators, (*flips[i], *flips[i]))}
        for i, branch in enumerate(BRANCHES)
    }


def summarize(cm):
    intersection, target, output = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    union = target + output - intersection
    iou = np.zeros(CLASSES, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:BASE].mean()), float(iou[BASE:].mean())
    points, correct = int(target.sum()), int(intersection.sum())
    metrics = dict(base_iou=100 * base, novel_iou=100 * novel,
                   hm=100 * (2 * base * novel / (base + novel) if base + novel else 0),
                   mean_iou=float(100 * iou.mean()), accuracy=100 * correct / points if points else None)
    return metrics, 100 * iou


def verify_baselines(metrics):
    result = {}
    for branch, historical in BASELINES.items():
        expected = dict(zip(METRICS, historical))
        observed = metrics[branch]
        delta = {key: observed[key] - expected[key] for key in METRICS}
        for key in METRICS:
            need(abs(delta[key]) <= BASELINE_ATOL_PP,
                 f"historical baseline mismatch: {branch}.{key} observed {observed[key]:.12f}, "
                 f"expected {expected[key]:.12f}, delta {delta[key]:+.12f} pp")
        result[branch] = dict(historical_branch="source" if branch == "source" else "linear",
                              expected=expected, observed_minus_expected_pp=delta)
    return dict(seed=SEED, tolerance_pp=BASELINE_ATOL_PP, passed=True, branches=result)


def evaluate(snapshots, audit):
    need(audit.get("predictions_fully_verified") is True, "full prediction preflight is required")
    total_cm = np.zeros((len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    total_flips = np.zeros((len(BRANCHES), 2), dtype=np.int64)
    counts, scenes = {}, []
    for scene, pred, bad in snapshots:
        audit["scene"] = scene
        target, raw_ignore, identity = read_target(scene, pred.shape[1], audit)
        local, local_cm, local_flips = evaluate_scene(pred, bad, target, raw_ignore)
        total_cm += local_cm
        total_flips += local_flips
        for key, value in local.items():
            counts[key] = counts.get(key, 0) + value
        scenes.append(dict(scene=scene, counts=local, gt_identity=identity,
                           label_flips_vs_fp64=flip_report(local, local_flips)))
        audit["evaluated_scene_count"] += 1
    audit.pop("scene", None)
    audit["stage"] = "historical_checks"
    need((counts["total_points"], counts["valid_points"], counts["ignored_points"])
         == (TOTAL_POINTS, VALID_POINTS, IGNORE_POINTS), f"historical point counts mismatch: {counts}")
    need(np.all(total_cm.sum(axis=(1, 2)) == VALID_POINTS), "confusion totals differ from valid point count")
    support = total_cm[0].sum(axis=1)
    need(np.all(total_cm.sum(axis=2) == support), "GT class counts differ across branches")
    summaries = {branch: summarize(cm) for branch, cm in zip(BRANCHES, total_cm)}
    metrics = {branch: value[0] for branch, value in summaries.items()}
    history = verify_baselines(metrics)
    flip_summaries = flip_report(counts, total_flips)
    aggregate = {}
    for branch, cm in zip(BRANCHES, total_cm):
        aggregate[branch] = dict(metrics=metrics[branch], correct_points=int(np.trace(cm)),
                                 confusion_matrix=cm.tolist(), label_flips_vs_fp64=flip_summaries[branch],
                                 delta_pp_vs_fp64={k: metrics[branch][k] - metrics["fp64"][k] for k in METRICS},
                                 delta_pp_vs_source={k: metrics[branch][k] - metrics["source"][k] for k in METRICS})
    classes = []
    for i, (raw_id, class_name) in enumerate(zip(RAW_CLASS_IDS, CLASS_NAMES)):
        row = dict(class_index=i, raw_class_id=raw_id, class_name=class_name,
                   split="base" if i < BASE else "novel", valid_gt_points=int(support[i]))
        values = {branch: float(summaries[branch][1][i]) for branch in BRANCHES}
        row.update({f"{b}_iou_pct": v for b, v in values.items()})
        row.update({f"{b}_delta_vs_fp64_pp": v - values["fp64"] for b, v in values.items()})
        row.update({f"{b}_delta_vs_source_pp": v - values["source"] for b, v in values.items()})
        classes.append(row)
    return dict(counts=counts, aggregate=aggregate, class_iou=classes, per_scene=scenes, historical_baseline=history)


def write_json(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def publish(out, result, bindings):
    write_json(out / "eval.json", result)
    with (out / "class_iou.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["class_iou"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["class_iou"])
        stream.flush()
        os.fsync(stream.fileno())
    files = {name: sha256((out / name).read_bytes()) for name in ("eval.json", "class_iou.csv")}
    temp = out / ".evaluation_seal.tmp"
    try:
        write_json(temp, dict(schema=SEAL_SCHEMA, status="sealed", seed=SEED, branches=list(BRANCHES),
                              scene_count=SCENE_COUNT, query_labels_read=True, evaluation_performed=True,
                              files=files, **bindings))
        temp.rename(out / "evaluation_seal.json")
    finally:
        if temp.exists():
            temp.unlink()


def absolute_path(value):
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("an absolute path is required")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=absolute_path, help="directory with experiment_inputs.json")
    parser.add_argument("--predictions", required=True, type=absolute_path, help="directory with prediction seal and bins")
    parser.add_argument("--out", required=True, type=absolute_path, help="new directory for evaluation artifacts")
    args = parser.parse_args(argv)
    audit = dict(stage="prediction_preflight", query_labels_read=False, gt_files_opened=0,
                 evaluated_scene_count=0, predictions_fully_verified=False)
    try:
        dataset = Path(os.path.abspath(GT_ROOT.parent))
        out = args.out.resolve()
        bin_dir = (args.predictions / "predictions").resolve()
        for path in (args.inputs.resolve(), args.predictions.resolve(), out):
            need(path != dataset and dataset not in path.parents, "artifact paths must be outside the target dataset")
        need(out != bin_dir and bin_dir not in out.parents, "output cannot be inside the prediction file inventory")
        args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Cannot create fresh output directory: {exc}", file=sys.stderr)
        return 1
    try:
        snapshots = verify_predictions(args.inputs, args.predictions, audit)
        bindings = {key: audit[key] for key in ("inputs_sha256", "pack_report_sha256", "prediction_seal_sha256")}
        bindings["evaluator_sha256"] = sha256(Path(__file__).read_bytes())
        audit["stage"] = "target_evaluation"
        result = evaluate(snapshots, audit)
        audit["stage"] = "publish"
        result.update(schema=EVAL_SCHEMA, status="completed", seed=SEED, scene_count=SCENE_COUNT,
                      branches=list(BRANCHES), device="cpu", query_labels_read=True, evaluation_performed=True,
                      predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                      protocol=dict(base_classes=BASE, novel_classes=CLASSES - BASE, num_classes=CLASSES,
                                    scene_axes_sha256=SCENE_AXES_SHA256, metric_units="percent",
                                    label_flip_rate_units="fraction", raw_class_id_semantics="segment200 index, not NYU ID",
                                    zero_union_policy="zero_iou_in_all_class_macro",
                                    confusion_axes=["mapped_gt_class", "predicted_class"],
                                    pathology="nonfinite or zero-norm features; predictions fall back to source"),
                      **bindings)
        publish(out, result, bindings)
    except (Exception, KeyboardInterrupt) as exc:
        failure = dict(schema="hcis_sgca_int8_evaluation_failure_v1", status="failed", evaluation_performed=False,
                       error=dict(type=type(exc).__name__, message=str(exc)), **audit)
        try:
            write_json(out / "evaluation_failure.json", failure)
        except OSError as log_error:
            print(f"Could not persist failure record: {log_error}", file=sys.stderr)
        print(f"Evaluation failed at {audit['stage']}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
