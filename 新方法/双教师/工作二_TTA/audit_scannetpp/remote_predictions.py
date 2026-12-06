"""Read-only independent ScanNet++ prediction audit, executed over SSH stdin.

No project modules are imported and no remote files are written.
"""
import ast
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109")
REPO = ROOT.parent.parent
MANIFEST_SHA = "c335bf8b8dec8e12a13c5d556add7758ef39b510a7251e5e94bb70776a95ec14"
SUMMARY_SHA = "8314371e0f47f5cd83512302083bfe3b701bbeff8a93beb503b00de3d4808c75"
RAW_IDS = (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45, 16, 81, 48, 7, 27, 61, 28, 18, 37, 24, 38, 76)
BRANCHES = ("source", "zero", "raw")
METRICS = ("base_iou", "novel_iou", "hm", "miou", "accuracy")
SEEDS = (20261106, 20261107)
START = time.monotonic()
EXPORTED = set()


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def no_duplicates(pairs):
    value = {}
    for key, item in pairs:
        need(key not in value, "Duplicate JSON key")
        value[key] = item
    return value


def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)


def export_file(path):
    path = Path(path)
    relative = str(path.relative_to(ROOT))
    if relative in EXPORTED:
        return
    raw = path.read_bytes()
    need(len(raw) < 3 * 1024 * 1024, "Unexpected metadata export size: " + relative)
    emit({"kind": "artifact", "path": relative, "sha256": sha_bytes(raw),
          "data": base64.b64encode(raw).decode("ascii")})
    EXPORTED.add(relative)


def seal(root, expected=None, skip_predictions=False):
    root = Path(root)
    need(root.is_dir() and not root.is_symlink(), "Invalid stage directory")
    raw = (root / "seal.json").read_bytes()
    digest = sha_bytes(raw)
    need(expected is None or digest == expected, "Seal digest mismatch: " + str(root))
    value = json.loads(raw, object_pairs_hook=no_duplicates)
    need(value["schema_version"] == 1 and value["status"] == "complete", "Incomplete stage")
    for relative, expected_digest in value["files"].items():
        part = Path(relative)
        need(not part.is_absolute() and ".." not in part.parts, "Unsafe seal member")
        if skip_predictions and relative.startswith("predictions/"):
            continue
        path = root / part
        need(path.is_file() and not path.is_symlink(), "Missing sealed member")
        need(sha_file(path) == expected_digest, "Member digest mismatch: " + str(path))
    need(sha_file(root / "seal.json") == digest, "Seal changed while reading")
    export_file(root / "seal.json")
    return value, digest


def summarize(matrix):
    tp = np.diag(matrix).astype(np.float64)
    union = matrix.sum(0, dtype=np.float64) + matrix.sum(1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0) * 100.0
    b, n = float(iou[:12].mean()), float(iou[12:].mean())
    return {"base_iou": b, "novel_iou": n,
            "hm": 2 * b * n / (b + n) if b + n else 0.0,
            "miou": float(iou.mean()), "accuracy": float(tp.sum() / matrix.sum() * 100),
            "class_iou": iou.tolist()}


def compare_metric(actual, expected):
    for key in METRICS:
        need(abs(actual[key] - expected[key]) <= 1e-10, "Metric mismatch: " + key)
    if "class_iou" in expected:
        need(np.max(np.abs(np.asarray(actual["class_iou"]) - expected["class_iou"])) <= 1e-10,
             "Class IoU mismatch")


def confusion(target, pred):
    mask = target >= 0
    return np.bincount(target[mask].astype(np.int64) * 30 + pred[mask].astype(np.int64),
                       minlength=900).reshape(30, 30)


def softmax(scores):
    scores = scores - scores.max(1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(1, keepdims=True)


def main():
    manifest_path = ROOT / "plans_v1/manifest.json"
    need(sha_file(manifest_path) == MANIFEST_SHA, "Manifest identity mismatch")
    manifest = jread(manifest_path)
    ledger_path = ROOT / "plans_v1/source_ledger.json"
    need(sha_file(ledger_path) == manifest["ledger_sha256"], "Ledger mismatch")
    need(sha_file(ROOT / "protocol_v1.md") == manifest["protocol_sha256"], "Protocol mismatch")
    for relative, digest in manifest["code"].items():
        need(sha_file(ROOT / "bundle_v1" / relative) == digest, "Deployed code mismatch: " + relative)
    ledger = jread(ledger_path)["entries"]
    summary_path = ROOT / "summary/four_settings_attempt1/summary.json"
    need(sha_file(summary_path) == SUMMARY_SHA, "Summary archive identity mismatch")
    summary = jread(summary_path)
    for path in (manifest_path, ledger_path, ROOT / "protocol_v1.md", summary_path):
        export_file(path)

    # Parse trusted metadata as literal data. Never execute its source.
    metadata_path = REPO / "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py"
    metadata = {}
    for statement in ast.parse(metadata_path.read_text(encoding="utf-8")).body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in (
                        "CLASS_LABELS_BASE", "CLASS_LABELS_BASE_NOVEL", "CLASS_LABELS_100"):
                    metadata[target.id] = ast.literal_eval(statement.value)
    names = list(metadata["CLASS_LABELS_BASE"]) + [name for name in metadata["CLASS_LABELS_BASE_NOVEL"]
                                                       if name not in metadata["CLASS_LABELS_BASE"]]
    derived_ids = tuple(list(metadata["CLASS_LABELS_100"]).index(name) for name in names)
    need(derived_ids == RAW_IDS and len(names) == 30, "Official taxonomy mismatch")
    lookup = np.full(100, -1, dtype=np.int16)
    lookup[list(RAW_IDS)] = np.arange(30, dtype=np.int16)
    scenes = ledger["scpp_k1_r1"]["query_scenes"]
    data_root = Path(ledger["scpp_k1_r1"]["data_root"])
    need(len(scenes) == 50 and len(set(scenes)) == 50, "Query scene count")
    target_cache, geometry_checks, gt_checks = {}, {}, {}
    for scene in scenes:
        gt_path = data_root / "val" / scene / "segment.npy"
        raw_bytes = gt_path.read_bytes()
        raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        labels = raw[:, 0] if raw.ndim == 2 else raw
        need(labels.ndim == 1 and labels.dtype.kind in "iu" and np.all((labels >= -1) & (labels < 100)),
             "Ground-truth shape or range")
        target = np.full(labels.shape, -1, dtype=np.int16)
        mask = labels >= 0
        target[mask] = lookup[labels[mask]]
        target_cache[scene] = target
        gt_checks[scene] = {"path": str(gt_path), "sha256": sha_bytes(raw_bytes),
                            "raw_points": len(target), "evaluated_points": int((target >= 0).sum())}
        geometry_checks[scene] = {}
        for field in ("coord", "color", "normal"):
            path = data_root / "val" / scene / (field + ".npy")
            actual = {"sha256": sha_file(path), "bytes": path.stat().st_size}
            need(actual == ledger["scpp_k1_r1"]["query_geometry"][scene][field], "Query geometry changed")
            geometry_checks[scene][field] = actual
    emit({"kind": "progress", "stage": "geometry_and_gt", "scenes": len(scenes),
          "points": sum(len(value) for value in target_cache.values()), "elapsed_seconds": time.monotonic() - START})

    rows, done = {}, 0
    for shot in (1, 5):
        for regis in range(1, 6):
            key = "scpp_k%d_r%d" % (shot, regis)
            entry = ledger[key]
            need(entry["query_scenes"] == scenes and Path(entry["data_root"]) == data_root, "Query inventory mismatch")
            need(entry["query_geometry"] == geometry_checks, "Query geometry ledger mismatch")
            identity = {"key": key, "dataset": "scpp", "shot": shot, "regis": regis,
                        "manifest_sha256": MANIFEST_SHA, "ledger_sha256": manifest["ledger_sha256"],
                        "config_sha256": entry["config_sha256"], "checkpoint_sha256": entry["checkpoint_sha256"],
                        "support_sha256": entry["support_sha256"], "source_sha256": entry["source_sha256"],
                        "query_inventory_sha256": entry["query_inventory_sha256"]}
            eval_root = ROOT / "runs" / (key + "_evaluate_s20261106_a1")
            eval_state_path = ROOT / "jobs" / (key + "_evaluate_s20261106_a1/state.json")
            state = jread(eval_state_path)
            need(state["status"] == "complete" and state["returncode"] == 0, "Evaluation job not complete")
            es, esha = seal(eval_root, state["seal_sha256"])
            need(es["stage"] == "evaluate" and es["key"] == key and es["inputs"] == identity,
                 "Evaluation identity mismatch")
            stored_metric = jread(eval_root / "metrics.json")
            stored_gt = jread(eval_root / "gt_identity.json")
            need(stored_gt == gt_checks, "Ground-truth bytes differ from sealed evaluation")
            e_input = jread(eval_root / "input_identity.json")
            select_root = ROOT / "runs" / (key + "_select_s20261106_a1")
            ss, ssha = seal(select_root)
            need(ss["inputs"] == identity and ss["stage"] == "select" and ss["key"] == key, "Selection identity")
            selection = jread(select_root / "selection.json")
            with np.load(select_root / "models.npz", allow_pickle=False) as data:
                B = data["B"].copy()
            need(B.shape == (256, 30) and B.dtype == np.float64 and np.isfinite(B).all(), "Final readout matrix")
            alpha, temperature = selection["alpha"], selection["temperature"]
            matrices = np.zeros((2, 3, 30, 30), dtype=np.int64)
            scene_data, samples_data, prediction_seals = [], [], []
            for run, seed in enumerate(SEEDS):
                query_root = ROOT / "runs" / (key + "_query_s%d_a1" % seed)
                qstate_path = ROOT / "jobs" / (key + "_query_s%d_a1/state.json" % seed)
                qstate = jread(qstate_path)
                need(qstate["status"] == "complete" and qstate["returncode"] == 0, "Query job not complete")
                qs, qsha = seal(query_root, qstate["seal_sha256"], skip_predictions=True)
                need(qs["inputs"] == identity and qs["stage"] == "query" and qs["key"] == key and qs["seed"] == seed,
                     "Query seal identity mismatch")
                need(qs["extra"]["selection_seal_sha256"] == ssha, "Query selection pointer mismatch")
                need(qs["extra"]["model_state_sha256"] == ss["extra"]["model_state_sha256"], "Frozen state mismatch")
                need(qs["extra"]["query_gt_loaded"] is False, "Query reports GT read")
                need(set(name for name in qs["files"] if name.startswith("predictions/")) ==
                     {"predictions/" + scene + ".npz" for scene in scenes}, "Missing query predictions")
                prediction_seals.append(qsha)
                for scene in scenes:
                    rel = "predictions/" + scene + ".npz"
                    raw_bytes = (query_root / rel).read_bytes()
                    need(sha_bytes(raw_bytes) == qs["files"][rel], "Prediction byte digest mismatch")
                    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
                        need(set(data.files) == {"pred", "point_id"}, "Prediction fields")
                        pred, ids = data["pred"], data["point_id"]
                    target = target_cache[scene]
                    need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(len(target), dtype=np.int64)), "Point axis")
                    need(pred.dtype == np.int16 and pred.shape == (3, len(target)) and
                         np.all((pred >= 0) & (pred < 30)), "Prediction shape/range")
                    need(np.array_equal(pred[0], pred[1]), "Source-zero discrepancy")
                    checks_path = query_root / "checks" / (scene + ".json")
                    checks = jread(checks_path)
                    need(checks["query_gt_loaded"] is False and checks["same_forward"] is True and
                         checks["head_replaces_aggregated_prob"] is False and checks["invalid_feature_count"] == 0,
                         "Scene check discrepancy")
                    need(checks["geometry"] == geometry_checks[scene], "Scene geometry discrepancy")
                    need(checks["source_sha256"] == checks["zero_sha256"], "Source-zero probability digest mismatch")
                    source_cm, raw_cm = confusion(target, pred[0]), confusion(target, pred[2])
                    matrices[run, 0] += source_cm
                    matrices[run, 1] += source_cm
                    matrices[run, 2] += raw_cm
                    valid = target >= 0
                    changed = (pred[0] != pred[2]) & valid
                    source_right, raw_right = pred[0] == target, pred[2] == target
                    scene_data.append({"seed": seed, "scene": scene, "raw_points": len(target),
                                       "evaluated_points": int(valid.sum()), "changed_predictions": int(changed.sum()),
                                       "wrong_to_right": int((changed & raw_right).sum()),
                                       "right_to_wrong": int((changed & source_right).sum()),
                                       "both_wrong_changed": int((changed & ~raw_right & ~source_right).sum()),
                                       "source": summarize(source_cm), "raw": summarize(raw_cm)})
                    sample_path = query_root / "samples" / (scene + ".npz")
                    with np.load(sample_path, allow_pickle=False) as data:
                        feat, sample_prob = data["feat"].astype(np.float64), data["prob"].copy()
                        sample_ids, sample_valid = data["point_id"], data["valid"]
                        need(tuple(data["branches"]) == BRANCHES, "Sample branch order")
                    p0 = sample_prob[0]
                    expected_raw = (1.0 - alpha) * p0.astype(np.float64) + alpha * softmax(feat @ B / temperature)
                    expected_raw /= expected_raw.sum(1, keepdims=True)
                    expected_raw[~sample_valid] = p0[~sample_valid]
                    expected_raw = expected_raw.astype(np.float32)
                    error = float(np.max(np.abs(expected_raw - sample_prob[2])))
                    need(error <= 1e-6, "Real sample probability recomputation mismatch")
                    need(np.array_equal(sample_prob[0], sample_prob[1]), "Sample source-zero mismatch")
                    for branch in range(3):
                        need(np.array_equal(sample_prob[branch].argmax(1), pred[branch, sample_ids]), "Sample prediction mismatch")
                    ridge_prob = softmax(feat @ B / temperature)
                    samples_data.append({"seed": seed, "scene": scene, "points": len(sample_ids),
                                         "max_probability_error": error,
                                         "ridge_top1_probability_mean": float(ridge_prob.max(1).mean()),
                                         "ridge_entropy_mean": float(-(ridge_prob * np.log(np.maximum(ridge_prob, 1e-300))).sum(1).mean()),
                                         "source_top1_probability_mean": float(p0.max(1).mean()),
                                         "source_ridge_disagree": int((p0.argmax(1) != ridge_prob.argmax(1)).sum())})
                    done += 1
                    if done % 25 == 0:
                        elapsed = time.monotonic() - START
                        emit({"kind": "progress", "stage": "predictions", "done": done, "total": 1000,
                              "elapsed_seconds": elapsed, "eta_seconds": elapsed / done * (1000 - done),
                              "key": key, "seed": seed, "scene": scene, "gpu": "unused", "cpu_threads": 4})
                export_file(qstate_path)
            need(prediction_seals == es["extra"]["prediction_seals"] == e_input["prediction_seals"], "Evaluation query seal pointers")
            with np.load(eval_root / "confusion.npz", allow_pickle=False) as data:
                need(np.array_equal(data["confusion"], matrices), "Independent prediction->GT confusion mismatch")
                need(np.array_equal(data["seeds"], SEEDS) and tuple(data["branches"]) == BRANCHES, "Confusion axes")
            per_seed = [{name: summarize(matrices[run, branch]) for branch, name in enumerate(BRANCHES)} for run in range(2)]
            means = {}
            for run in range(2):
                for name in BRANCHES:
                    compare_metric(per_seed[run][name], stored_metric["per_seed"][run][name])
            for name in BRANCHES:
                means[name] = {metric: (per_seed[0][name][metric] + per_seed[1][name][metric]) / 2 for metric in METRICS}
                means[name]["class_iou"] = ((np.asarray(per_seed[0][name]["class_iou"]) + per_seed[1][name]["class_iou"]) / 2).tolist()
                compare_metric(means[name], stored_metric["equal_seed_mean"][name])
                if name != "zero":
                    compare_metric(means[name], summary["settings"]["scpp_k%d" % shot]["rows"][str(regis)]["metrics"][name])
            for path in eval_root.iterdir():
                if path.name in es["files"]:
                    export_file(path)
            export_file(eval_state_path)
            export_file(select_root / "selection.json")
            export_file(select_root / "models.npz")
            rows[key] = {"evaluation_seal_sha256": esha, "selection_seal_sha256": ssha,
                         "prediction_seals": prediction_seals, "confusion_exact_match": True,
                         "means": means, "per_seed": per_seed,
                         "scenes": scene_data, "samples": samples_data,
                         "sample_probability_max_error": max(item["max_probability_error"] for item in samples_data),
                         "confusion": matrices.tolist()}
            emit({"kind": "progress", "stage": "registration_complete", "key": key,
                  "source_hm": means["source"]["hm"], "raw_hm": means["raw"]["hm"],
                  "delta_hm": means["raw"]["hm"] - means["source"]["hm"], "exact_match": True})
    emit({"kind": "result", "value": {"schema_version": 1, "audit": "independent_predictions_to_confusion",
          "manifest_sha256": MANIFEST_SHA, "summary_sha256": SUMMARY_SHA,
          "official_raw_class_ids": RAW_IDS, "class_names": names, "geometry_checks": geometry_checks,
          "ground_truth_checks": gt_checks, "query_predictions_checked": done, "rows": rows,
          "elapsed_seconds": time.monotonic() - START, "gpu_used": False, "remote_files_written": False,
          "scope": "Independent recount of every stored prediction against original val GT; no model inference or hyperparameter change."}})


if __name__ == "__main__":
    main()
