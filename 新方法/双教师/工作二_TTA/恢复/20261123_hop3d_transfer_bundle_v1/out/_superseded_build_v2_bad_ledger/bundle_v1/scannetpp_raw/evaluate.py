"""CPU-only evaluation of two fully sealed raw prediction sets.

Rows of the confusion matrix are ground-truth classes and columns predictions.
No query ground truth is opened until both seals and every prediction file have
been verified and their arrays validated.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

BRANCHES = ("source", "zero", "raw")


class EvaluationError(ValueError):
    """Invalid inputs or violated evaluation provenance."""


def _sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _need(ok, message):
    if not ok:
        raise EvaluationError(message)


def _safe_scene(scene):
    _need(isinstance(scene, str) and scene and scene not in (".", "..")
          and "/" not in scene and "\\" not in scene, "invalid query scene")
    return scene


def _prediction_arrays(path, classes):
    with np.load(path, allow_pickle=False) as data:
        _need(set(data.files) == {"pred", "point_id"}, "prediction fields must be pred and point_id")
        pred, ids = data["pred"].copy(), data["point_id"].copy()
    _need(ids.dtype == np.int64 and ids.ndim == 1 and len(ids) > 0
          and np.array_equal(ids, np.arange(len(ids), dtype=np.int64)), "point IDs must be complete raw rows")
    _need(pred.dtype == np.int16 and pred.shape == (3, len(ids))
          and np.all((pred >= 0) & (pred < classes)), "invalid prediction array")
    _need(np.array_equal(pred[0], pred[1]), "source and zero predictions differ")
    return pred, ids


def confusion(target, pred, classes):
    """Count rows=true and columns=pred; ignore targets marked -1."""
    target, pred = np.asarray(target), np.asarray(pred)
    _need(target.ndim == 1 and pred.shape == target.shape and target.dtype.kind in "iu"
          and pred.dtype.kind in "iu" and np.all((target >= -1) & (target < classes))
          and np.all((pred >= 0) & (pred < classes)), "invalid target or prediction")
    valid = target >= 0
    flat = target[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
    return np.bincount(flat, minlength=classes * classes).reshape(classes, classes).astype(np.int64)


def summarize(matrix, num_base=12):
    """Return percentage IoUs from pooled confusion, assigning zero to empty union."""
    cm = np.asarray(matrix)
    _need(cm.ndim == 2 and cm.shape[0] == cm.shape[1] and 0 < num_base < len(cm)
          and cm.dtype.kind in "iu" and np.all(cm >= 0), "invalid confusion matrix")
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=0, dtype=np.float64) + cm.sum(axis=1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    base, novel = float(iou[:num_base].mean() * 100), float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    total = float(cm.sum(dtype=np.float64))
    accuracy = float(tp.sum() / total * 100) if total else 0.0
    return {"base_iou": base, "novel_iou": novel, "hm": hm, "accuracy": accuracy,
            "miou": float(iou.mean() * 100), "class_iou": (iou * 100).tolist()}


def _read_prediction_set(root, seal, scenes, classes):
    files = seal.get("files")
    _need(isinstance(files, dict), "prediction seal lacks files")
    out = {}
    for scene in scenes:
        rel = "predictions/" + scene + ".npz"
        _need(rel in files, "prediction missing from seal: " + rel)
        path = Path(root) / "predictions" / (scene + ".npz")
        # Recheck each opened file against the verified seal, binding the bytes
        # loaded here to that seal even if an artifact changed after verification.
        raw = path.read_bytes()
        _need(_sha256_bytes(raw) == files[rel], "prediction changed after seal verification")
        out[scene] = _prediction_arrays(io.BytesIO(raw), classes)
    return out


def _map_target(dataset, raw):
    if dataset == "sc200":
        from joint_inference import feature_io
        return feature_io.mask_raw_labels(raw, range(57), feature_io.RAW_CLASS_IDS)
    if dataset == "scpp":
        from scannetpp_raw import feature_io
        return feature_io.mask_raw_labels(raw, range(30), feature_io.RAW_CLASS_IDS)
    raise EvaluationError("dataset must be sc200 or scpp")


def evaluate_arrays(dataset, scenes, predictions_a, predictions_b, data_root):
    """Evaluate prevalidated predictions; caller must verify both complete seals first."""
    classes = {"sc200": 57, "scpp": 30}.get(dataset)
    _need(classes is not None, "unknown dataset")
    matrices = np.zeros((2, 3, classes, classes), dtype=np.int64)
    identities = {}
    for scene in scenes:
        a, aid = predictions_a[scene]
        b, bid = predictions_b[scene]
        _need(np.array_equal(aid, bid), "inference seeds have different raw point IDs")
        label_name = "segment200.npy" if dataset == "sc200" else "segment.npy"
        path = Path(data_root) / "val" / _safe_scene(scene) / label_name
        raw_bytes = path.read_bytes()
        raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        target = _map_target(dataset, raw)
        _need(target.shape == aid.shape, "ground truth and prediction raw point counts differ")
        identities[scene] = {"path": str(path.resolve()), "sha256": _sha256_bytes(raw_bytes),
                             "raw_points": len(target), "evaluated_points": int(np.count_nonzero(target >= 0))}
        for run, pred in enumerate((a, b)):
            for branch in range(3):
                matrices[run, branch] += confusion(target, pred[branch], classes)
    _need(all(matrices[i, 0].sum() > 0 for i in range(2)), "no evaluable query labels")
    return matrices, identities


def metric_results(matrices):
    per_seed = [{name: summarize(matrices[i, j]) for j, name in enumerate(BRANCHES)} for i in range(2)]
    means = {}
    for branch in BRANCHES:
        means[branch] = {key: (per_seed[0][branch][key] + per_seed[1][branch][key]) / 2
                         for key in ("base_iou", "novel_iou", "hm", "miou", "accuracy")}
        means[branch]["class_iou"] = [(a + b) / 2 for a, b in zip(per_seed[0][branch]["class_iou"],
                                                                  per_seed[1][branch]["class_iou"])]
    return {"branches": list(BRANCHES), "per_seed": per_seed, "equal_seed_mean": means,
            "policy": "pooled query confusion per seed; union-zero IoU=0; average metrics across seeds"}


def evaluate(args, common_module=None):
    """Verify both sealed query runs, then evaluate and seal CPU-only artifacts."""
    if common_module is None:
        from scannetpp_raw import common as common_module
    common = common_module
    ctx = common.load_context(args)
    entry, identity = ctx["entry"], common.input_identity(ctx)
    dataset = entry["dataset"]
    classes = {"sc200": 57, "scpp": 30}.get(dataset)
    _need(classes is not None and entry["num_classes"] == classes and entry["num_base"] == 12,
          "dataset class axis mismatch")
    scenes = entry["query_scenes"]
    _need(isinstance(scenes, list) and scenes and len(set(scenes)) == len(scenes), "invalid scene inventory")
    for scene in scenes:
        _safe_scene(scene)
    _need(set(entry["query_geometry"]) == set(scenes), "query geometry inventory differs")
    roots = [Path(args.prediction_dir_a).resolve(), Path(args.prediction_dir_b).resolve()]
    out = Path(ctx["out"]).resolve()
    _need(roots[0] != roots[1], "prediction runs must use different directories")
    for root in roots:
        _need(root != out and root not in out.parents and out not in root.parents,
              "evaluation output must not overlap prediction inputs")
    _need(out != Path(entry["data_root"]).resolve() and Path(entry["data_root"]).resolve() not in out.parents,
          "evaluation output must not be inside the dataset")
    names = ("confusion.npz", "metrics.json", "gt_identity.json", "input_identity.json", "audit.json", "seal.json")
    _need(not any((out / name).exists() for name in names), "evaluation output already exists")
    seals = [common.verify_seal(str(root), sha) for root, sha in
             zip(roots, (args.prediction_seal_a, args.prediction_seal_b))]
    for seal, seed in zip(seals, (20261106, 20261107)):
        _need(isinstance(seal, dict) and seal.get("schema_version") == 1
              and seal.get("status") == "complete" and seal.get("stage") == "query"
              and seal.get("key") == ctx["key"] and seal.get("seed") == seed
              and seal.get("inputs") == identity, "query seal identity mismatch")
        files = seal.get("files")
        _need(isinstance(files, dict), "missing query seal inventory")
        actual = {name for name in files if name.startswith("predictions/")}
        expected = {"predictions/" + scene + ".npz" for scene in scenes}
        _need(actual == expected, "query seal prediction inventory mismatch")
    # Do not open labels before verifying both seals, every scene, and both seeds.
    runs = [_read_prediction_set(root, seal, scenes, classes) for root, seal in zip(roots, seals)]
    for scene in scenes:
        _need(np.array_equal(runs[0][scene][1], runs[1][scene][1]), "prediction point ID mismatch")
    matrices, gt = evaluate_arrays(dataset, scenes, runs[0], runs[1], entry["data_root"])
    metrics = metric_results(matrices)
    metrics["seeds"] = [20261106, 20261107]
    metrics["dataset"] = dataset
    metrics["key"] = ctx["key"]
    metrics["num_classes"] = classes
    metrics["num_base"] = 12
    out.mkdir(parents=True, exist_ok=True)
    _need(not any((out / name).exists() for name in names), "evaluation output already exists")
    with (out / "confusion.npz").open("xb") as stream:
        np.savez_compressed(stream, confusion=matrices, seeds=np.asarray([20261106, 20261107], dtype=np.int64),
                            branches=np.asarray(BRANCHES))
    with np.load(out / "confusion.npz", allow_pickle=False) as stored:
        restored = stored["confusion"].copy()
        _need(np.array_equal(restored, matrices) and np.array_equal(stored["seeds"], [20261106, 20261107])
              and np.array_equal(stored["branches"], BRANCHES), "stored confusion differs")
    recomputed = metric_results(restored)
    _need(all(recomputed[k] == metrics[k] for k in ("branches", "per_seed", "equal_seed_mean", "policy")),
          "metrics differ on confusion recomputation")
    inputs = {"identity": identity, "prediction_seals": [args.prediction_seal_a, args.prediction_seal_b],
              "prediction_dirs": [str(root) for root in roots], "query_scenes": scenes,
              "query_geometry": entry["query_geometry"]}
    for name, value in (("metrics.json", metrics), ("gt_identity.json", gt), ("input_identity.json", inputs)):
        with (out / name).open("xb") as stream:
            stream.write(_json_bytes(value))
    audited_files = ("confusion.npz", "metrics.json", "gt_identity.json", "input_identity.json")
    audit = {"artifact_sha256": {name: _sha256_file(out / name) for name in audited_files},
             "metric_recomputation_match": True,
             "both_seals_and_all_predictions_verified_before_ground_truth": True}
    with (out / "audit.json").open("xb") as stream:
        stream.write(_json_bytes(audit))
    extra = {"prediction_seals": [args.prediction_seal_a, args.prediction_seal_b],
             "query_labels_used_only_for_evaluation": True, "metric_recomputation_match": True,
             "inference_seeds": [20261106, 20261107]}
    return common.seal_result(ctx, list(audited_files) + ["audit.json"], extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate two sealed predictions on CPU")
    for flag in ("manifest", "manifest-sha256", "key", "out-dir", "prediction-dir-a",
                 "prediction-seal-a", "prediction-dir-b", "prediction-seal-b"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    evaluate(args)


if __name__ == "__main__":
    main()
