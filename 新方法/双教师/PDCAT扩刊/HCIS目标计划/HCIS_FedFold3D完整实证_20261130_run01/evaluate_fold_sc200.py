#!/usr/bin/env python3
"""Evaluate sealed SC200 folded/streaming SGCA labels on CPU (NumPy only)."""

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
SCENE_COUNT, TOTAL_POINTS, VALID_POINTS, IGNORE_POINTS = 312, 49_540_568, 39_214_245, 10_326_323
MANIFEST_SCHEMA = "hcis_sgca_int8_inputs_v1"
MANIFEST_SHA256 = "8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43"
SCENE_AXES_SHA256 = "aa86384010a4e679c3a796a2dfad43f9fa08b0277a3c418ea9d545b04e39a112"
PREDICTION_SCHEMA = "hcis_fold_sc200_prediction_seal_v1"
EVAL_SCHEMA = "hcis_fold_sc200_evaluation_v1"
SEAL_SCHEMA = "hcis_fold_sc200_evaluation_seal_v1"
SCENE_NAME = re.compile(r"scene[0-9]{4}_[0-9]{2}")
DIGEST = re.compile(r"[0-9a-f]{64}")

# Frozen GT mapping from the INT8 evaluate_sealed.py; these are segment200 indices, not NYU IDs.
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
CLASSES, BASE = 57, 12
LUT = np.full(201, -1, dtype=np.int16)  # Raw -1 selects the unused last entry.
LUT[list(RAW_CLASS_IDS)] = np.arange(CLASSES, dtype=np.int16)
LUT.flags.writeable = False
HISTORICAL_SGCA_METRICS = dict(base_iou=69.40461494031665, novel_iou=35.81053159196881,
                               hm=47.24445553446975, mean_iou=42.882970191620984,
                               accuracy=81.27130587366912)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def is_digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def decode_json(payload, name):
    document = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    need(isinstance(document, dict), f"expected a JSON object: {name}")
    return document


def read_regular(path, max_bytes=-1):
    need(not path.is_symlink() and path.is_file(), f"missing or non-regular file: {path}")
    with path.open("rb") as stream:
        return stream.read(max_bytes)


def load_plan(path):
    payload = read_regular(path)
    digest = sha256(payload)
    need(digest == MANIFEST_SHA256, "manifest SHA-256 differs from the pinned archive")
    manifest = decode_json(payload, path.name)
    need(manifest.get("schema") == MANIFEST_SCHEMA and type(manifest.get("seed")) is int
         and manifest["seed"] == SEED, "manifest schema or seed mismatch")
    rows = manifest.get("scenes")
    need(isinstance(rows, list) and len(rows) == SCENE_COUNT, f"manifest must contain {SCENE_COUNT} scenes")
    axes, names = [], set()
    for row in rows:
        need(isinstance(row, dict), "invalid manifest scene row")
        scene, n = row.get("scene"), row.get("points")
        need(isinstance(scene, str) and SCENE_NAME.fullmatch(scene) and scene not in names,
             f"invalid or duplicate manifest scene: {scene!r}")
        need(type(n) is int and 0 < n <= TOTAL_POINTS, f"invalid manifest point count: {scene}")
        axes.append((scene, n))
        names.add(scene)
    need(sum(n for _, n in axes) == TOTAL_POINTS, "manifest total point count mismatch")
    encoded_axes = json.dumps(axes, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    need(sha256(encoded_axes) == SCENE_AXES_SHA256, "manifest scene order or length differs from the archive")

    references = manifest.get("references")
    need(isinstance(references, dict) and set(references) == names, "invalid archive digest index")
    plan = []
    for scene, n in axes:
        ref = references[scene]
        labels = ref.get("labels") if isinstance(ref, dict) else None
        need(isinstance(ref, dict) and type(ref.get("points")) is int and ref["points"] == n
             and isinstance(labels, dict) and is_digest(labels.get("fp64")), f"invalid archive digest: {scene}")
        plan.append((scene, n, labels["fp64"]))
    return plan, digest


def preflight(manifest, pred_dir):
    plan, manifest_digest = load_plan(manifest)
    need(not pred_dir.is_symlink() and pred_dir.is_dir(), "missing or linked prediction directory")
    payload = read_regular(pred_dir / "prediction_seal.json")
    seal = decode_json(payload, "prediction_seal.json")
    need(seal.get("schema") == PREDICTION_SCHEMA and seal.get("status") == "sealed"
         and type(seal.get("seed")) is int and seal["seed"] == SEED
         and seal.get("query_labels_read") is False and seal.get("evaluation_performed", False) is False,
         "prediction seal identity mismatch")
    need(seal.get("manifest_sha256") == manifest_digest, "prediction seal does not bind the pinned manifest")
    rows = seal.get("rows")
    need(isinstance(rows, list) and len(rows) == SCENE_COUNT, f"prediction seal must contain {SCENE_COUNT} rows")
    for (scene, n, _), row in zip(plan, rows):
        need(isinstance(row, dict) and row.get("scene") == scene and type(row.get("points")) is int
             and row["points"] == n, f"prediction seal order or point count mismatch: {scene}")
        need(is_digest(row.get("sha256")) and type(row.get("archived_sgca_label_equal")) is bool,
             f"invalid prediction digest or archive parity flag: {scene}")

    bin_dir = pred_dir / "predictions"
    need(not bin_dir.is_symlink() and bin_dir.is_dir(), "missing or linked predictions inventory")
    need({p.name for p in bin_dir.iterdir()} == {f"{scene}.bin" for scene, _, _ in plan},
         "prediction file inventory mismatch")
    snapshots = []
    for (scene, n, archive_digest), row in zip(plan, rows):
        raw = read_regular(bin_dir / f"{scene}.bin", n + 1)
        need(len(raw) == n, f"prediction byte length mismatch: {scene}")
        digest = sha256(raw)
        need(digest == row["sha256"], f"prediction SHA-256 mismatch: {scene}")
        pred = np.frombuffer(raw, dtype=np.uint8)
        need(int(pred.max()) < CLASSES, f"prediction index outside [0,{CLASSES - 1}]: {scene}")
        archive_equal = digest == archive_digest
        need(row["archived_sgca_label_equal"] is archive_equal, f"archive parity flag does not match hashes: {scene}")
        # Evaluate exactly these immutable bytes, never reopen the prediction files.
        snapshots.append((scene, pred, archive_equal))
    return snapshots, dict(manifest_sha256=manifest_digest, prediction_seal_sha256=sha256(payload),
                           scene_axes_sha256=SCENE_AXES_SHA256)


def read_target(scene, n):
    with (GT_ROOT / scene / "segment200.npy").open("rb") as stream:
        payload = stream.read()
    need(payload.startswith(b"\x93NUMPY"), f"not an NPY target: {scene}")
    buffer = io.BytesIO(payload)
    try:
        raw = np.load(buffer, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"invalid target NPY: {scene}: {exc}") from exc
    need(buffer.tell() == len(payload) and raw.dtype.kind in "iu" and raw.shape in ((n,), (n, 1)),
         f"target byte length, dtype or shape mismatch: {scene}")
    need(int(raw.min()) >= -1 and int(raw.max()) < 200, f"target values outside [-1,199]: {scene}")
    identity = dict(sha256=sha256(payload), raw_shape=list(raw.shape), raw_dtype=str(raw.dtype))
    return LUT[raw.reshape(-1)], int(np.count_nonzero(raw == -1)), identity


def summarize(cm):
    intersection, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    union = support + predicted - intersection
    iou = np.zeros(CLASSES, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:BASE].mean()), float(iou[BASE:].mean())
    points, correct = int(support.sum()), int(intersection.sum())
    metrics = dict(base_iou=100 * base, novel_iou=100 * novel,
                   hm=100 * (2 * base * novel / (base + novel) if base + novel else 0),
                   mean_iou=float(100 * iou.mean()), accuracy=100 * correct / points if points else None)
    rows = [dict(class_index=i, raw_class_id=RAW_CLASS_IDS[i], class_name=CLASS_NAMES[i],
                 split="base" if i < BASE else "novel", valid_gt_points=int(support[i]),
                 predicted_valid_points=int(predicted[i]), intersection_points=int(intersection[i]),
                 union_points=int(union[i]), iou_pct=float(100 * iou[i])) for i in range(CLASSES)]
    return metrics, rows


def evaluate(snapshots):
    cm = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    per_scene = []
    for scene, pred, archive_equal in snapshots:
        n = pred.size
        target, raw_ignore, identity = read_target(scene, n)
        valid = target >= 0
        valid_gt, valid_pred = target[valid], pred[valid]
        joint = valid_gt.astype(np.int64) * CLASSES + valid_pred
        cm += np.bincount(joint, minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
        ignored = n - valid_gt.size
        counts = dict(total_points=n, valid_points=valid_gt.size, ignored_points=ignored,
                      raw_ignore_points=raw_ignore, out_of_task_points=ignored - raw_ignore,
                      correct_points=int(np.count_nonzero(valid_gt == valid_pred)))
        per_scene.append(dict(scene=scene, counts=counts, gt_identity=identity,
                              archived_sgca_label_equal=archive_equal))
    counts = {k: sum(row["counts"][k] for row in per_scene) for k in per_scene[0]["counts"]}
    need((len(per_scene), counts["total_points"], counts["valid_points"], counts["ignored_points"])
         == (SCENE_COUNT, TOTAL_POINTS, VALID_POINTS, IGNORE_POINTS), f"validation coverage mismatch: {counts}")
    need(int(cm.sum()) == counts["valid_points"] and int(np.trace(cm)) == counts["correct_points"],
         "confusion matrix counts do not match the point counts")
    metrics, classes = summarize(cm)
    return dict(counts=counts, metrics=metrics, class_iou=classes, per_scene=per_scene,
                confusion_matrix=cm.tolist(),
                archived_label_parity=dict(scope="all_raw_points", source="pinned_manifest_fp64_label_hashes_only",
                                           equal_scenes=sum(row["archived_sgca_label_equal"] for row in per_scene)),
                historical_sgca_reference=dict(
                    source="20261108_score_full/evaluate_attempt1_fetch1/artifacts/evaluation.json",
                    branch="linear (FP64 SGCA)", seed=SEED, metrics=dict(HISTORICAL_SGCA_METRICS),
                    delta_pp={k: metrics[k] - v for k, v in HISTORICAL_SGCA_METRICS.items()},
                    role="score_only_reference_not_ground_truth_or_scoring_input"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_exclusive(path, payload):
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def publish(out, result, bindings):
    csv_buffer = io.StringIO(newline="")
    rows = result["class_iou"]
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    artifacts = {"eval.json": json_bytes(result), "class_iou.csv": csv_buffer.getvalue().encode("utf-8")}
    for name, payload in artifacts.items():
        write_exclusive(out / name, payload)
    seal = dict(schema=SEAL_SCHEMA, status="sealed", seed=SEED, scene_count=SCENE_COUNT,
                query_labels_read=True, evaluation_performed=True, gt_files_opened=SCENE_COUNT,
                files={name: sha256(payload) for name, payload in artifacts.items()}, **bindings)
    temp = out / ".evaluation_seal.tmp"
    try:
        write_exclusive(temp, json_bytes(seal))
        temp.rename(out / "evaluation_seal.json")
    finally:
        temp.unlink(missing_ok=True)


def within(path, directory):
    return path == directory or directory in path.parents


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="pinned experiment_inputs.json")
    parser.add_argument("--pred", required=True, type=Path, help="directory with the seal and predictions/")
    parser.add_argument("--out", required=True, type=Path, help="nonexistent output directory with an existing parent")
    args = parser.parse_args(argv)
    stage = "prediction preflight"
    try:
        dataset = GT_ROOT.parent.resolve()
        out = args.out.resolve()
        for path in (args.manifest, args.pred, args.out):
            need(not within(path.resolve(), dataset), "artifact paths must be outside the GT dataset")
        need(not within(out, (args.pred / "predictions").resolve()), "output must be outside the prediction inventory")
        need(not args.out.exists() and not args.out.is_symlink(), "output directory must not exist")
        snapshots, bindings = preflight(args.manifest, args.pred)
        bindings["evaluator_sha256"] = sha256(Path(__file__).read_bytes())
        stage = "output directory"
        args.out.mkdir(mode=0o700, exist_ok=False)
        stage = "target evaluation"
        result = evaluate(snapshots)
        result.update(schema=EVAL_SCHEMA, status="completed", seed=SEED, scene_count=SCENE_COUNT,
                      device="cpu", gt_files_opened=SCENE_COUNT, query_labels_read=True, evaluation_performed=True,
                      predictions_fully_verified_before_gt_read=True, labels_used_only_for_evaluation=True,
                      protocol=dict(base_classes=BASE, novel_classes=CLASSES - BASE, num_classes=CLASSES,
                                    point_order="original NPY rows", metric_units="percent",
                                    raw_class_id_semantics="contiguous segment200 index, not NYU ID",
                                    zero_union_policy="zero_iou_in_all_class_macro",
                                    confusion_axes=["mapped_gt_class", "predicted_class"]), **bindings)
        stage = "publication"
        publish(args.out, result, bindings)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        print(f"SC200 evaluation failed at {stage}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
