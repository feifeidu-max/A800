#!/usr/bin/env python3
"""N1 fixed CPU probe. Only support labels fit models/T; all predictions precede dev GT.
CLI: --bank-dir BANK --dev-dir DEV --out-dir OUT --wall-seconds 1800
No checkpoint/code imports, query fitting, locked/val access, or automatic next task.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp, softmax

CONFIGS = tuple((f"{kind}_{p:g}", kind, p) for kind, ps in (("ridge", (.01, .1, 1.)), ("lda", (.1, .5, .9))) for p in ps) + (("cosine", "cosine", 0.),)
BETAS, TEMPERATURES = (.05, .1, .2, .4), (.25, .5, 1., 2., 4.)
CONTROL_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
RAW_IDS = (23,8,18,16,10,3,14,6,4,1,2,0,48,35,118,172,7,12,13,41,5,22,11,80,61,45,24,15,19,17,26,28,27,21,9,29,40,31,42,81,25,36,85,34,32,39,53,103,47,20,51,54,173,117,101,71,65)
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
COMMIT_FILES = {"query.npz", "predictions.npz", "query.json", "inference_sealed.json", "target_receipt.json"} | {f"evidence_{arm}.{ext}" for arm in ("control", "coverage") for ext in ("npz", "json")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in (f.files if keys is None else keys)}


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **arrays)  # Uncompressed scores avoid spending the CPU budget on ZIP.
    return sha(path)


def physical_room(scene):
    require(isinstance(scene, str) and re.fullmatch(r"scene\d{4}_\d{2}", scene), "invalid scan identity")
    return scene[:9]


def weights(y, rooms, num_classes=57):
    require(y.ndim == 1 and y.shape == rooms.shape and y.dtype.kind in "iu", "invalid support axes")
    require(np.array_equal(np.unique(y), np.arange(num_classes)), "not_valid: missing/out-of-range support class; no padding")
    _, rid = np.unique(rooms, return_inverse=True)
    pairs, inverse, counts = np.unique(np.column_stack((y, rid)), axis=0, return_inverse=True, return_counts=True)
    room_count = np.bincount(pairs[:, 0], minlength=num_classes)
    return 1. / (num_classes * room_count[y] * counts[inverse])


def fit_models(x, y, rooms, num_classes=57):
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 2 and len(x) == len(y) and np.isfinite(x).all(), "invalid support features")
    w, d = weights(y, rooms, num_classes), x.shape[1]
    center = w @ x
    scale = np.maximum(np.sqrt(w @ ((x - center) ** 2)), 1e-6)
    z = (x - center) / scale
    a = np.column_stack((z, np.ones(len(z))))
    gram, rhs = a.T @ (w[:, None] * a), a.T @ (w[:, None] * np.eye(num_classes)[y])
    means = np.zeros((num_classes, d))
    np.add.at(means, y, w[:, None] * z * num_classes)
    residual = z - means[y]
    within = residual.T @ (w[:, None] * residual)
    within = (within + within.T) / 2
    raw_means = np.zeros_like(means)
    np.add.at(raw_means, y, w[:, None] * x * num_classes)
    models = []
    for name, kind, p in CONFIGS:
        model = dict(center=center, scale=scale, class_mean=means, kind=np.asarray(kind))
        if kind == "ridge":
            regularizer = p * np.trace(gram[:d, :d]) / d
            penalty = np.diag(np.r_[np.full(d, regularizer), 0.])
            coef = solve(gram + penalty, rhs, assume_a="pos")
            model.update(coef=coef[:-1], intercept=coef[-1], gram=gram, rhs=rhs, lambda_absolute=np.asarray(regularizer))
        elif kind == "lda":
            covariance = (1 - p) * within + p * np.trace(within) / d * np.eye(d)
            coef = solve(covariance, means.T, assume_a="pos")
            model.update(coef=coef, intercept=-.5 * np.sum(means * coef.T, axis=1), covariance=covariance,
                         within_covariance=within, priors=np.full(num_classes, 1. / num_classes))
        else:
            norms = np.linalg.norm(raw_means, axis=1)
            require(np.all(norms > 0), "not_valid: zero cosine class mean")
            model.update(coef=(raw_means / norms[:, None]).T, intercept=np.zeros(num_classes), class_mean=raw_means)
        require(np.isfinite(model["coef"]).all(), "not_valid: nonfinite fitted readout")
        models.append(model)
    return models


def scores(model, x):
    x = np.asarray(x, dtype=np.float64)
    z = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12) if str(model["kind"]) == "cosine" else (x - model["center"]) / model["scale"]
    result = z @ model["coef"] + model["intercept"]
    require(np.isfinite(result).all(), "not_valid: nonfinite scores")
    return result


def leave_room_out(x, y, rooms, num_classes=57, progress=lambda *a: None):
    unique = np.unique(rooms)
    oof = np.empty((len(CONFIGS), len(y), num_classes), dtype=np.float64)
    centers, scales, counts = [], [], []
    for i, room in enumerate(unique):
        progress("support_leave_room_out_CPU", i, len(unique), str(room))
        held = rooms == room
        models = fit_models(x[~held], y[~held], rooms[~held], num_classes)
        centers.append(models[0]["center"]); scales.append(models[0]["scale"])
        counts.append(np.bincount(y[~held], minlength=num_classes))
        for j, model in enumerate(models):
            oof[j, held] = scores(model, x[held])
    return oof, dict(held_room=unique, center=np.asarray(centers), scale=np.asarray(scales), train_class_counts=np.asarray(counts))


def calibrate(oof, y, rooms, num_classes=57):
    w, report = weights(y, rooms, num_classes), []
    for s in oof:
        nll = [float(w @ (logsumexp(s / t, axis=1) - s[np.arange(len(y)), y] / t)) for t in TEMPERATURES]
        pred = s.argmax(1)
        cm = np.bincount(y * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
        balanced = np.bincount(y * num_classes + pred, weights=w, minlength=num_classes ** 2).reshape(cm.shape)
        report.append(dict(T=TEMPERATURES[int(np.argmin(nll))], nll=nll, cm=cm.tolist(), balanced_cm=balanced.tolist(),
                           class_accuracy=(100 * np.diag(cm) / cm.sum(1)).tolist(),
                           balanced_class_accuracy=(100 * np.diag(balanced) / balanced.sum(1)).tolist(),
                           balanced_macro_accuracy=float(100 * np.trace(balanced))))
    for row in report:
        row["oof_above_cosine"] = row["balanced_macro_accuracy"] > report[-1]["balanced_macro_accuracy"]
    return report


def predict_scene(out, scene, query, models, calibration, put, progress):
    point_id, feat, p0 = (query[k] for k in ("point_id", "feat", "prob"))
    n, c = p0.shape
    baseline = p0.argmax(1).astype(np.int16)
    put(f"scenes/{scene}/source.npz", point_id=point_id, prob=p0, baseline=baseline)
    pred, diagnostics = np.empty((35, n), dtype=np.int16), []  # Last 7: beta=1 diagnostics only.
    for j, (model, cal) in enumerate(zip(models, calibration)):
        progress("query_scores_and_predictions_CPU", j, 7, scene)
        s = np.empty((n, c), dtype=np.float64)
        for start in range(0, n, 32768):
            sl = slice(start, start + 32768)
            s[sl] = scores(model, feat[sl])
            q = softmax(s[sl] / cal["T"], axis=1)
            pred[28 + j, sl] = s[sl].argmax(1)
            for k, beta in enumerate(BETAS):
                pred[4 * j + k, sl] = ((1 - beta) * p0[sl] + beta * q).argmax(1)
        put(f"scenes/{scene}/scores_{CONFIGS[j][0]}.npz", point_id=point_id, scores=s, T=np.asarray(cal["T"]))
        diagnostics.append(dict(model=CONFIGS[j][0], T=cal["T"], score_min=float(s.min()), score_max=float(s.max()),
                                score_std=float(s.std()), score_norm_mean=float(np.linalg.norm(s, axis=1).mean())))
    put(f"scenes/{scene}/predictions.npz", point_id=point_id, baseline=baseline, predictions=pred)
    return diagnostics


def confusion_and_changes(y, baseline, predictions, num_classes=57, num_base=12):
    require(y.ndim == 1 and y.dtype.kind in "iu" and np.all((y >= -1) & (y < num_base)), "unauthorized target")
    require(baseline.shape == y.shape and predictions.ndim == 2 and predictions.shape[1] == len(y), "prediction shape")
    p = np.vstack((baseline, predictions))
    require(p.dtype.kind in "iu" and np.all((p >= 0) & (p < num_classes)), "prediction outside class space")
    keep = y >= 0
    y, b, p = y[keep], baseline[keep], p[:, keep]
    cms = np.asarray([np.bincount(y * num_classes + row, minlength=num_classes ** 2).reshape(num_classes, num_classes) for row in p])
    changes = np.asarray([[np.bincount(y[mask], minlength=num_base) for mask in
                          ((b != y) & (row == y), (b == y) & (row != y), (b != y) & (row != y) & (row != b))] for row in p[1:]])
    return cms, changes


def metrics(cm, num_base=12):
    hit = np.diag(cm)[:num_base]
    union = cm.sum(0)[:num_base] + cm.sum(1)[:num_base] - hit
    iou = np.divide(100. * hit, union, out=np.zeros(num_base), where=union > 0)
    return dict(macro_iou=float(iou.mean()), class_iou=iou.tolist(), target_counts=cm.sum(1)[:num_base].tolist(),
                prediction_counts=cm.sum(0).tolist(), classes_present=bool(np.all(cm.sum(1)[:num_base] > 0)))


def choose(rows, new_only=False):
    eligible = [r for r in rows if r["delta_macro_iou"] > 0 and r["net_corrected"] >= 0 and r["classes_present"] and (not new_only or r["kind"] != "cosine")]
    return min(eligible, key=lambda r: (-r["macro_iou"], r["beta"], -r["parameter"], r["index"])) if eligible else None


def evaluate_saved(out, dev, rows, commits, check, artifacts, progress):
    require((out / "prediction_seal.json").is_file(), "all predictions must be sealed before GT")
    seal = read_json(out / "prediction_seal.json")
    require(seal["predictions_before_GT"] is True and seal["artifacts"] == artifacts, "prediction seal mismatch")
    all_cm, all_changes = [], []
    for i, row in enumerate(rows):
        scene = row["scene"]
        progress("evaluate_saved_predictions_CPU", i, len(rows), scene)
        path = f"scenes/{scene}/predictions.npz"
        require(sha(out / path) == artifacts[path], "saved prediction changed")
        pred = load_npz(out / path)
        target_path = "evaluator/targets_" + scene + ".npz"
        check(dev / target_path, commits[scene]["evaluator_files"][target_path])
        target = load_npz(dev / target_path)  # Sole query-GT array reader, after GLOBAL prediction seal.
        require(set(target) == {"target", "point_id"} and np.array_equal(target["point_id"], pred["point_id"]), "GT point_id mismatch")
        cm, changes = confusion_and_changes(target["target"], pred["baseline"], pred["predictions"])
        require(cm[0].sum(1)[:12].tolist() == row["base_counts"] == commits[scene]["base_counts"], "base target permissions/counts changed")
        all_cm.append(cm); all_changes.append(changes)
    return np.asarray(all_cm), np.asarray(all_changes)


def execute(bank, dev, out, progress):
    inputs, stamps, artifacts = {}, {}, {}
    def check(path, expected=None):
        path = Path(path).resolve(); key = str(path)
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        if key not in inputs:
            inputs[key], stamps[key] = sha(path), stamp
        require(stamps[key] == stamp == (path.stat().st_size, path.stat().st_mtime_ns), "input changed: " + key)
        require(expected is None or inputs[key] == expected, "SHA256 mismatch: " + key)
        return inputs[key]
    def put(name, **arrays):
        artifacts[name] = save_npz(out / name, **arrays)
    progress("validate_inputs_CPU", 0, 7)
    manifest_sha, run_sha = check(bank / "manifest.json"), check(dev / "run.json")
    m, run = read_json(bank / "manifest.json"), read_json(dev / "run.json")
    ident = run["identity"]; rows = ident["scenes"]
    require(m["status"] == run["status"] == "completed" and ident["partition"] == "development" and ident["split"] == "train", "only completed development/train")
    require(json_sha(ident) == run["identity_sha256"] and ident["bank_manifest_sha256"] == manifest_sha, "bank/dev identity binding")
    require(m["dataset"] == "ScanNet200" and m["num_classes"] == 57 and m["num_base"] == 12 and m["shot"] == 5 and m["regis"] == 1, "dataset/class/registration mismatch")
    require(tuple(c["raw_class_id"] for c in m["classes"]) == RAW_IDS and all(c == dict(class_id=i, raw_class_id=RAW_IDS[i], name=m["class_names"][i], is_base=i < 12) for i, c in enumerate(m["classes"])), "57-class base-first mapping mismatch")
    require(m["model_sha256_before"] == m["model_sha256_after"] == ident["model_sha256"] == run["model_sha256_before"] == run["model_sha256_after"], "model state binding")
    require(all(m[k] is True for k in ("model_unchanged", "shared_forward", "selected_point_labels_rechecked")) and m["query_gt_used"] is False, "support label provenance")
    require(tuple(r["scene"] for r in rows) == SCENES and set(run["scene_commit_sha256"]) == set(SCENES), "fixed seven dev scans required")
    require(all(r["label_permission"] == "12 base classes only" and r["physical_room"] == physical_room(r["scene"]) for r in rows), "GT permissions/rooms")
    require(m["control_memory_sha256"] == CONTROL_SHA, "not the authorized control bank")
    check(bank / "control_memory.npz", CONTROL_SHA)
    memory = load_npz(bank / "control_memory.npz", ("feat", "label", "scene", "point_id"))
    x, y, scans, point_id = (memory[k] for k in ("feat", "label", "scene", "point_id"))
    require(x.shape == (7135, 256) and y.shape == scans.shape == point_id.shape == (7135,) and point_id.dtype.kind in "iu" and np.all(point_id >= 0), "7135 independent raw points required")
    require(len(set(zip(scans, point_id))) == 7135 and m["control_nodes"] == 7135, "duplicate support raw point")
    rooms = np.asarray([physical_room(str(s)) for s in scans])
    require(not set(rooms) & {physical_room(s) for s in SCENES}, "support/dev room overlap")
    weights(y, rooms)
    budget = {str(s): {str(int(c)): int(np.sum((scans == s) & (y == c))) for c in np.unique(y[scans == s])} for s in np.unique(scans)}
    require(budget == m["scene_class_unique_budgets"] and np.bincount(y, minlength=57).tolist() == [m["class_unique_budgets"][str(c)] for c in range(57)], "support budgets/mapping")
    registered = {(e["scene"], e["class_id"]) for e in m["registration"]["entries"]}
    require(all(int(c) in m["allowed_labels_by_scene"][s] and str(c) in m["authorized_labels"][s]["authorized_class_point_counts"] and (c < 12 or (str(s), int(c)) in registered) and int(p) < m["authorized_labels"][s]["raw_points"] for s, p, c in zip(scans, point_id, y)), "unauthorized support point/label")
    commits = {}
    for i, scene in enumerate(SCENES):
        progress("verify_committed_scene_CPU", i, 7, scene)
        folder = dev / "scenes" / scene
        check(folder / "commit.json", run["scene_commit_sha256"][scene]); rec = read_json(folder / "commit.json")
        require(rec["status"] == "committed" and rec["identity_sha256"] == run["identity_sha256"] and rec["scene"] == scene and rec["physical_room"] == physical_room(scene), "scene commit binding")
        require(set(rec["files"]) == COMMIT_FILES and set(rec["evaluator_files"]) == {f"evaluator/targets_{scene}.npz"}, "unexpected committed paths")
        require(all(rec["checks"][k] is True for k in ("prediction_before_targets", "targets_base_only", "raw_point_alignment", "inputs_unchanged")), "scene provenance")
        for name, digest in rec["files"].items():
            check(folder / name, digest)  # Every committed artifact once; GT is deferred.
        commits[scene] = rec
    source = {p.name: check(p) for p in (Path(__file__).resolve(), Path(__file__).with_name("test_probe.py").resolve())}
    oof, folds = leave_room_out(x, y, rooms, progress=progress)
    calibration = calibrate(oof, y, rooms)
    put("support_oof.npz", scores=oof, label=y, scene=scans, point_id=point_id, weight=weights(y, rooms), **folds)
    models = fit_models(x, y, rooms)
    for (name, _, p), model, cal in zip(CONFIGS, models, calibration):
        put(f"models/{name}.npz", **model, parameter=np.asarray(p), T=np.asarray(cal["T"]))
        cal["coef_norm"] = float(np.linalg.norm(model["coef"]))
        cal["class_mean_norm"] = np.linalg.norm(model["class_mean"], axis=1).tolist()
    diagnostics = {}
    for i, scene in enumerate(SCENES):
        progress("load_query_CPU", i, 7, scene)
        query = load_npz(dev / "scenes" / scene / "query.npz", ("feat", "prob", "point_id"))
        n = commits[scene]["n_points"]
        require(n > 0 and query["point_id"].dtype.kind in "iu" and np.array_equal(query["point_id"], np.arange(n)), "query point IDs")
        require(all(query[k].shape == (n, d) and query[k].dtype.kind == "f" and np.isfinite(query[k]).all() for k, d in (("feat", 256), ("prob", 57))), "query 256D/57-class arrays")
        require(np.all(query["prob"] >= 0) and np.allclose(query["prob"].sum(1), 1, atol=1e-5), "query probability simplex")
        saved_source = load_npz(dev / "scenes" / scene / "predictions.npz")
        require(np.array_equal(saved_source["point_id"], query["point_id"]) and np.array_equal(saved_source["baseline"], query["prob"].argmax(1)), "source argmax alignment")
        diagnostics[scene] = predict_scene(out, scene, query, models, calibration, put, progress)
    write_json(out / "prediction_seal.json", dict(predictions_before_GT=True, artifacts=artifacts, input_sha256=inputs, source_sha256=source, configs=CONFIGS, betas=BETAS, calibration=calibration))
    cms, changes = evaluate_saved(out, dev, rows, commits, check, artifacts, progress)
    put("evaluation.npz", cm=cms, changes=changes, scene=np.asarray(SCENES))
    total, change = cms.sum(0), changes.sum(0)
    base, results, pure_readout = metrics(total[0]), [], []
    for i in range(35):
        j = i // 4 if i < 28 else i - 28
        name, kind, param = CONFIGS[j]
        row = dict(index=i, model=name, kind=kind, parameter=param, beta=BETAS[i % 4] if i < 28 else 1., T=calibration[j]["T"], **metrics(total[i + 1]))
        row.update(delta_macro_iou=row["macro_iou"] - base["macro_iou"], net_corrected=int(change[i, 0].sum() - change[i, 1].sum()), cm=total[i + 1].tolist(),
                   corrected=change[i, 0].tolist(), damaged=change[i, 1].tolist(), wrong_to_wrong=change[i, 2].tolist(), oof_above_cosine=calibration[j]["oof_above_cosine"],
                   per_scene={s: dict(**metrics(cms[j, i + 1]), source=metrics(cms[j, 0]), corrected=changes[j, i, 0].tolist(), damaged=changes[j, i, 1].tolist(), wrong_to_wrong=changes[j, i, 2].tolist()) for j, s in enumerate(SCENES)})
        (results if i < 28 else pure_readout).append(row)
    best, candidate = choose(results), choose(results, new_only=True)
    old_path = dev.parent / "selection" / "summary.json"
    old_reference = dict(status="unavailable", used_for_selection=False)
    if old_path.is_file():
        old_hash = check(old_path); old = read_json(old_path)
        require(old["cache_run_sha256"] == run_sha and old["bank_manifest_sha256"] == manifest_sha and old["model_sha256"] == ident["model_sha256"] and old["scene_commit_sha256"] == run["scene_commit_sha256"], "frozen old control binding")
        old_reference = dict(status="frozen_development_reference_only", sha256=old_hash, name=old["best_strong_simple"], result=old["frozen_outputs"][old["best_strong_simple"]], used_for_selection=False)
    for path in inputs:
        check(path)  # Stat guard, deliberately no repeated multi-GB hashing.
    summary = dict(status="completed", decision="recommendation_for_locked_not_success" if candidate else "stop_N1", method_success=False, unlock_locked_validation=False,
                   selected_index=candidate["index"] if candidate else None, best_dev_index=best["index"] if best else None, results=results, baseline=dict(**base, cm=total[0].tolist()),
                   support_oof=calibration, candidate_diagnostics=diagnostics, pure_readout_diagnostics=pure_readout, old_control=old_reference, source_sha256=source, input_sha256=inputs, artifact_sha256=artifacts,
                   definitions=dict(cm="57x57; only legal base GT contributes; pooled counts before IoU, percent units", changes="per true base class; wrong_to_wrong requires changed prediction",
                                    weights="1/(57 * physical_rooms_of_class * points_of_class_in_room)", temperature="all-class/room balanced support OOF NLL; tie smaller T; selected NLL is calibration-development, not independent evidence",
                                    selection="delta base macro > 0 AND net >= 0; max macro, smaller beta, larger lambda/alpha, fixed config order; cosine is a control",
                                    exposure="support features and base development were seen by source training; not unseen generalization"))
    write_json(out / "summary.json", summary)
    return summary["decision"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank-dir", "dev-dir", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-seconds", type=float, default=1800.)
    args = parser.parse_args(argv)
    require(np.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 1800, "wall seconds must be in (0,1800]")
    bank, dev, out = (Path(p).resolve() for p in (args.bank_dir, args.dev_dir, args.out_dir))
    require(all(out != p and out not in p.parents and p not in out.parents for p in (bank, dev)), "OUT must be separate from inputs")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "OUT nonempty: refuse overwrite")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", index=0, total=7, phase="start_CPU", device="cpu", threads=4, pid=os.getpid(), wall_seconds=args.wall_seconds)
    def progress(phase, index, total, scene=None, status="running", **extra):
        with lock:
            state.update(status=status, phase=phase, index=index, total=total, scene=scene, elapsed_seconds=time.monotonic() - started, **extra)
            for filename in ("run.json", "progress.json"):
                write_json(out / filename, state)
            print(f"[CPU] {phase} {index}/{total} {scene or ''} {status}", flush=True)
    def expire():
        with lock:
            if state["status"] != "running":
                return
            progress(state["phase"], state["index"], state["total"], state.get("scene"), "budget_exhausted", decision="stop_N1", next_task=False)
            os._exit(2)  # This CLI worker only; never a process group or another task.
    watchdog = threading.Timer(args.wall_seconds, expire)
    watchdog.daemon = True
    progress("start_CPU", 0, 7); watchdog.start()
    try:
        decision = execute(bank, dev, out, progress)
        progress("finished_CPU", 28, 28, status="completed", decision=decision)
        return 0
    except Exception as error:
        progress(state["phase"], state["index"], state["total"], state.get("scene"), "not_valid" if "not_valid" in str(error) else "failed", error=str(error), decision="stop_N1")
        return 1
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    sys.exit(main())
