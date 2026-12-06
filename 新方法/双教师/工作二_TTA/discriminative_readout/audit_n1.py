#!/usr/bin/env python3
"""Independent saved-output audit; never imports N1 core or makes predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time
import traceback

START = time.monotonic()
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "4"
sys.dont_write_bytecode = True

WORK = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_readout_20261106")
SOURCE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs")
ROOT_HASHES = {
    "bank/manifest.json": "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42",
    "dev/run.json": "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    "selection/summary.json": "219397a39fe9f0c3aa6516ac7c9494b4a515281ccb2db24e27b1d6153b4c5643",
}
CORE_HASHES = {
    "run_probe.py": "1d6b409501d57779350e8998d12d3fcb8ab93d17a999b66b136071ff74989e5a",
    "test_probe.py": "b7aca998fb9f1185a6df84f33a083260e3d86aca3fcf0d963b9c7c692afd8f9a",
    "dispatch_probe.py": "c1e24c6fcacbb1927c4606600f006e2eade244bcc54dd9f8a9bac626fd99f614",
}
SNAPSHOT_HASHES = {
    "runs/N1/evaluation.npz": "f35b3ecf0d690e76735874f54e3076786e8f839605695bbc45e056b3a8387460",
    "runs/N1/prediction_seal.json": "0544372b4b738cd31a2bd6c4972641b8500d9b6e943153136625f15d27d0480b",
    "runs/N1/run.json": "5baf1910b3805e749b816f75a5705f81f5d5f72bea11507c82d56556168adc99",
    "runs/N1/summary.json": "32c7f9a69b3c312dc13e207574b77c5eac185b504edc65f596eab8342357d60d",
    "jobs/probe.json": "0cbdb3f4c89900bd917cc2f41a52f673f7fa0f70cc24a2f0e343b4803c79187e",
    "jobs/probe.launch.json": "2161d61f85ade8a080789a527d8fd7b2c094fc7f60716caeb007859097a529bd",
    "jobs/probe.log": "41bc75c691bd7e41cc6657040800d865df8092fd55bfedfe1458e23237d55a65",
}
CONTROL_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
CONFIGS = [("ridge_0.01", "ridge", .01), ("ridge_0.1", "ridge", .1), ("ridge_1", "ridge", 1.),
           ("lda_0.1", "lda", .1), ("lda_0.5", "lda", .5), ("lda_0.9", "lda", .9), ("cosine", "cosine", 0.)]
BETAS, TS = (.05, .1, .2, .4), (.25, .5, 1., 2., 4.)
COMMIT_FILES = {"query.npz", "predictions.npz", "query.json", "inference_sealed.json", "target_receipt.json"} | {
    "evidence_" + arm + "." + ext for arm in ("control", "coverage") for ext in ("npz", "json")}
REPORT = {"status": "running", "scope": "independent saved predictions and support OOF; no refitting or prediction", "checks": 0, "failures": [], "warnings": [], "hashes": {}}
STAMPS = {}
ALLOWED = set()
np = None


def need(condition, message):
    if not condition:
        raise ValueError(message)


def check(condition, message, detail=None):
    REPORT["checks"] += 1
    if not bool(condition):
        REPORT["failures"].append({"check": message, "detail": detail})
    return bool(condition)


def same(actual, expected, label, atol=1e-9):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        return check(False, label, {"actual_shape": list(a.shape), "expected_shape": list(b.shape)})
    if a.dtype.kind in "f" or b.dtype.kind in "f":
        ok = np.allclose(a, b, rtol=1e-12, atol=atol, equal_nan=False)
        error = float(np.max(np.abs(a - b))) if a.size else 0.
        return check(ok, label, None if ok else {"max_abs_error": error})
    return check(np.array_equal(a, b), label)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path, expected=None):
    path = Path(path).resolve()
    need(path in ALLOWED, "Read not on exact audit whitelist: " + str(path))
    st = path.stat()
    stamp = (st.st_size, st.st_mtime_ns)
    key = str(path)
    if key not in REPORT["hashes"]:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(block)
        REPORT["hashes"][key] = h.hexdigest()
        STAMPS[key] = stamp
    check(stamp == STAMPS[key] == (path.stat().st_size, path.stat().st_mtime_ns), "stable input " + key)
    value = REPORT["hashes"][key]
    if expected is not None:
        need(value == expected, "SHA256 mismatch: " + key)
        check(True, "SHA256 " + key)
    return value


def arrays(path, keys=None):
    path = Path(path).resolve()
    need(path in ALLOWED, "Array read not on exact audit whitelist: " + str(path))
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in (f.files if keys is None else keys)}


def metrics(cm):
    target = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    hit = np.diag(cm)[:12]
    union = target[:12] + predicted[:12] - hit
    iou = np.zeros(12, dtype=float)
    valid = union != 0
    iou[valid] = hit[valid] * 100. / union[valid]
    return {"macro_iou": float(iou.mean()), "class_iou": iou.tolist(), "target_counts": target[:12].tolist(),
            "prediction_counts": predicted.tolist(), "classes_present": bool((target[:12] > 0).all())}


def compare_metrics(value, recorded, label):
    for key in value:
        same(value[key], recorded[key], label + "/" + key)


def room_weights(labels, rooms):
    room_names, rid = np.unique(rooms, return_inverse=True)
    counts = np.zeros((57, len(room_names)), dtype=np.int64)
    np.add.at(counts, (labels, rid), 1)
    counts_rooms = np.count_nonzero(counts, axis=1)
    need(np.all(counts_rooms > 0), "OOF training partition missing class")
    w = 1. / (57 * counts_rooms[labels] * counts[labels, rid])
    return w, counts_rooms


def phase(text):
    REPORT["phase"] = text
    print("[AUDIT]", text, "elapsed", round(time.monotonic() - START, 3), flush=True)


def audit(args):
    n1, dev, bank = (Path(x).resolve() for x in (args.n1, args.dev, args.bank))
    need(n1 == WORK / "runs/N1" and dev == SOURCE / "dev" and bank == SOURCE / "bank", "Fixed N1/dev/bank paths required")
    expected_artifacts = {"support_oof.npz"} | {"models/" + c[0] + ".npz" for c in CONFIGS}
    for scene in SCENES:
        expected_artifacts |= {"scenes/" + scene + "/" + name for name in
                               ["source.npz", "predictions.npz"] + ["scores_" + c[0] + ".npz" for c in CONFIGS]}
    ALLOWED.update(SOURCE / p for p in ROOT_HASHES)
    ALLOWED.update(WORK / "code" / p for p in CORE_HASHES)
    ALLOWED.update(WORK / p for p in SNAPSHOT_HASHES)
    ALLOWED.add(bank / "control_memory.npz")
    ALLOWED.update(n1 / p for p in expected_artifacts)
    for scene in SCENES:
        ALLOWED.update(dev / "scenes" / scene / name for name in COMMIT_FILES | {"commit.json"})
        ALLOWED.add(dev / "evaluator" / ("targets_" + scene + ".npz"))
    phase("verify_fixed_roots_and_snapshot")
    for name, expected in ROOT_HASHES.items():
        digest(SOURCE / name, expected)
    for name, expected in CORE_HASHES.items():
        digest(WORK / "code" / name, expected)
    for name, expected in SNAPSHOT_HASHES.items():
        digest(WORK / name, expected)
    digest(bank / "control_memory.npz", CONTROL_SHA)
    summary, seal, run = (read_json(n1 / p) for p in ("summary.json", "prediction_seal.json", "run.json"))
    launch, driver = (read_json(WORK / "jobs" / p) for p in ("probe.launch.json", "probe.json"))
    d_run, manifest, old = (read_json(SOURCE / p) for p in ("dev/run.json", "bank/manifest.json", "selection/summary.json"))
    need(set(seal["artifacts"]) == expected_artifacts, "Seal artifact set mismatch")
    same(seal["configs"], [[a, b, c] for a, b, c in CONFIGS], "seven_fixed_configurations")
    same(seal["betas"], BETAS, "four_fixed_betas")
    check(seal["predictions_before_GT"] is True, "global_prediction_seal_flag")
    check(summary["artifact_sha256"] == dict(seal["artifacts"], **{"evaluation.npz": SNAPSHOT_HASHES["runs/N1/evaluation.npz"]}), "summary_artifacts_equal_seal_plus_evaluation")
    check(launch["source_sha256"] == CORE_HASHES and launch["input_sha256"] == ROOT_HASHES, "launch_frozen_sources_and_roots")
    check(driver["input_sha256"] == ROOT_HASHES and driver["command_sha256"] == SNAPSHOT_HASHES["jobs/probe.launch.json"], "driver_bound_to_launch_and_roots")
    expected_argv = ["/duqifei/duqifei/.conda/envs/pointcept/bin/python", "-I", "-B", str(WORK / "code/run_probe.py"),
                     "--bank-dir", str(bank), "--dev-dir", str(dev), "--out-dir", str(n1), "--wall-seconds", "1800"]
    check(launch["argv"] == expected_argv, "driver_fixed_command_and_paths")
    check(run["status"] == driver["status"] == summary["status"] == "completed" and driver["returncode"] == 0, "completed_exit_status")
    check(run["device"] == driver["device"] == "cpu" and run["threads"] == launch["cpu_threads"] == 4, "original_resource_declaration")
    check(0 < run["elapsed_seconds"] <= 1800 and driver["elapsed_seconds"] <= 1830 and run["wall_seconds"] == 1800, "original_wall_budget")
    check(run["pid"] == driver["child_pid"], "original_child_pid")
    check(summary["method_success"] is False and summary["unlock_locked_validation"] is False, "no_success_or_unlock_claim")
    check(summary["source_sha256"] == seal["source_sha256"] == {k: CORE_HASHES[k] for k in ("run_probe.py", "test_probe.py")}, "result_source_sha")
    expected_before = {str(SOURCE / p) for p in ("bank/manifest.json", "dev/run.json", "bank/control_memory.npz")}
    expected_before |= {str(WORK / "code" / p) for p in ("run_probe.py", "test_probe.py")}
    expected_before |= {str(dev / "scenes" / s / name) for s in SCENES for name in COMMIT_FILES | {"commit.json"}}
    expected_after = expected_before | {str(dev / "evaluator" / ("targets_" + s + ".npz")) for s in SCENES} | {str(SOURCE / "selection/summary.json")}
    need(set(seal["input_sha256"]) == expected_before, "Unexpected pre-GT path or missing authorized input")
    need(set(summary["input_sha256"]) == expected_after, "Unexpected post-GT path or missing authorized input")
    need(tuple(row["scene"] for row in d_run["identity"]["scenes"]) == SCENES, "Unexpected development scenes")
    check(d_run["identity"]["partition"] == "development" and d_run["identity"]["split"] == "train", "development_train_only")
    phase("stream_hash_all_sealed_artifacts")
    artifact_bytes = 0
    for index, name in enumerate(sorted(expected_artifacts)):
        digest(n1 / name, seal["artifacts"][name])
        artifact_bytes += (n1 / name).stat().st_size
        if index % 10 == 0:
            print("[AUDIT] artifact", index + 1, "/", len(expected_artifacts), flush=True)
    phase("verify_input_hash_chain_before_authorized_targets")
    for path, expected in seal["input_sha256"].items():
        digest(Path(path), expected)
        check(summary["input_sha256"][path] == expected, "input_hash_unchanged_in_summary " + path)
    REPORT["integrity"] = {"sealed_artifacts_verified": len(expected_artifacts), "sealed_artifact_bytes": artifact_bytes,
                           "local_snapshot_remote_match": True, "pre_GT_exact_whitelist": True, "post_GT_exact_whitelist": True}
    commits = {}
    for scene in SCENES:
        path = dev / "scenes" / scene / "commit.json"
        digest(path, d_run["scene_commit_sha256"][scene])
        commit = read_json(path)
        need(commit["scene"] == scene and commit["physical_room"] == scene[:9], "Commit scene identity")
        need(set(commit["files"]) == COMMIT_FILES, "Unexpected commit file set")
        need(set(commit["evaluator_files"]) == {"evaluator/targets_" + scene + ".npz"}, "Unexpected evaluator target path")
        check(commit["identity_sha256"] == d_run["identity_sha256"], "commit identity " + scene)
        for name, expected in commit["files"].items():
            digest(dev / "scenes" / scene / name, expected)
        commits[scene] = commit
    phase("audit_all_191_support_room_folds_and_calibration")
    memory = arrays(bank / "control_memory.npz", ("feat", "label", "scene", "point_id"))
    oof = arrays(n1 / "support_oof.npz")
    x = memory["feat"].astype(np.float64)
    y = memory["label"].astype(np.int64)
    scans = memory["scene"]
    need(x.shape == (7135, 256) and y.shape == (7135,) and np.isfinite(x).all(), "Support feature schema")
    need(np.array_equal(np.unique(y), np.arange(57)), "Support class coverage")
    need(all(re.fullmatch(r"scene\d{4}_\d{2}", str(s)) for s in scans), "Support scan identity")
    rooms = np.array([str(s)[:9] for s in scans])
    unique = np.unique(rooms)
    need(len(unique) == 191, "Expected 191 physical-room folds")
    check(not (set(unique) & {s[:9] for s in SCENES}), "support_development_room_disjoint")
    need(set(oof) == {"scores", "label", "scene", "point_id", "weight", "held_room", "center", "scale", "train_class_counts"}, "OOF schema")
    for key in ("label", "scene", "point_id"):
        same(oof[key], memory[key], "OOF_support_identity/" + key)
    same(oof["held_room"], unique, "all_191_rooms_exact_once")
    need(oof["scores"].shape == (7, 7135, 57) and np.isfinite(oof["scores"]).all(), "OOF scores complete/finite")
    need(oof["center"].shape == oof["scale"].shape == (191, 256) and oof["train_class_counts"].shape == (191, 57), "OOF fold metadata shape")
    w, room_counts = room_weights(y, rooms)
    same(oof["weight"], w, "support_class_room_weights", atol=1e-15)
    same(np.bincount(y, weights=w, minlength=57), np.ones(57) / 57, "equal_class_total_weight", atol=1e-14)
    registration = {(e["scene"], e["class_id"]) for e in manifest["registration"]["entries"]}
    check(len(set(zip(scans.tolist(), memory["point_id"].tolist()))) == 7135, "support_unique_raw_points")
    check(all(int(c) in manifest["allowed_labels_by_scene"][str(s)] and str(int(c)) in manifest["authorized_labels"][str(s)]["authorized_class_point_counts"]
              and (c < 12 or (str(s), int(c)) in registration) and 0 <= int(pid) < manifest["authorized_labels"][str(s)]["raw_points"]
              for s, pid, c in zip(scans, memory["point_id"], y)), "support_legal_scene_class_registration_and_point_bounds")
    fold_details = []
    for i, room in enumerate(unique):
        keep = rooms != room
        tx, ty, tr = x[keep], y[keep], rooms[keep]
        tw, training_room_counts = room_weights(ty, tr)
        center = np.einsum("n,nd->d", tw, tx)
        variance = np.einsum("n,nd->d", tw, (tx - center) ** 2)
        scale = np.maximum(np.sqrt(variance), 1e-6)
        counts = np.bincount(ty, minlength=57)
        same(oof["train_class_counts"][i], counts, "fold_train_class_counts/" + str(room))
        same(oof["center"][i], center, "fold_center/" + str(room), atol=1e-10)
        same(oof["scale"][i], scale, "fold_scale/" + str(room), atol=1e-10)
        fold_details.append({"room": str(room), "held_points": int((~keep).sum()), "min_training_class_points": int(counts.min()),
                             "min_training_class_rooms": int(training_room_counts.min()),
                             "center_max_error": float(np.max(np.abs(oof["center"][i] - center))),
                             "scale_max_error": float(np.max(np.abs(oof["scale"][i] - scale)))})
    support_rows = []
    for j, (name, _, _) in enumerate(CONFIGS):
        score = oof["scores"][j]
        nll = []
        for t in TS:
            a = score / t
            m = a.max(axis=1)
            loss = m + np.log(np.exp(a - m[:, None]).sum(axis=1)) - a[np.arange(len(y)), y]
            nll.append(float(np.sum(w * loss)))
        chosen_t = TS[min(range(len(TS)), key=lambda k: (nll[k], TS[k]))]
        label = score.argmax(axis=1)
        cm = np.zeros((57, 57), dtype=np.int64)
        balanced = np.zeros((57, 57), dtype=np.float64)
        np.add.at(cm, (y, label), 1)
        np.add.at(balanced, (y, label), w)
        ca = 100. * np.diag(cm) / cm.sum(axis=1)
        bca = 100. * np.diag(balanced) / balanced.sum(axis=1)
        recomputed = {"T": chosen_t, "nll": nll, "cm": cm.tolist(), "balanced_cm": balanced.tolist(),
                      "class_accuracy": ca.tolist(), "balanced_class_accuracy": bca.tolist(),
                      "balanced_macro_accuracy": float(np.trace(balanced) * 100.)}
        for k, value in recomputed.items():
            same(value, summary["support_oof"][j][k], "summary_support/" + name + "/" + k)
            same(value, seal["calibration"][j][k], "seal_support/" + name + "/" + k)
        model = arrays(n1 / ("models/" + name + ".npz"))
        same(model["T"], chosen_t, "saved_model_T/" + name)
        same(float(np.linalg.norm(model["coef"])), summary["support_oof"][j]["coef_norm"], "model_coefficient_norm/" + name)
        same(np.linalg.norm(model["class_mean"], axis=1), summary["support_oof"][j]["class_mean_norm"], "model_class_mean_norm/" + name)
        recomputed.update(model=name, balanced_base_accuracy=float(bca[:12].mean()), balanced_novel_accuracy=float(bca[12:].mean()))
        support_rows.append(recomputed)
    for j, row in enumerate(support_rows):
        above = row["balanced_macro_accuracy"] > support_rows[6]["balanced_macro_accuracy"]
        check(summary["support_oof"][j]["oof_above_cosine"] == above, "OOF_above_cosine/" + row["model"])
    REPORT["support"] = {"points": 7135, "physical_rooms": 191, "class_room_counts": room_counts.tolist(),
                         "folds": fold_details, "recomputed_calibration": support_rows,
                         "boundary_temperature_models": [r["model"] for r in support_rows if r["T"] in (TS[0], TS[-1])],
                         "OOF_scores_recomputed": False, "reason": "saved OOF scores audited; no refit or repeated prediction"}
    phase("recompute_36_saved_predictions_for_each_authorized_scene")
    all_cm = np.zeros((7, 36, 57, 57), dtype=np.int64)
    all_changes = np.zeros((7, 35, 3, 12), dtype=np.int64)
    scene_details = []
    for scene_index, scene in enumerate(SCENES):
        pred = arrays(n1 / "scenes" / scene / "predictions.npz")
        source = arrays(n1 / "scenes" / scene / "source.npz")
        original = arrays(dev / "scenes" / scene / "predictions.npz")
        target_name = "evaluator/targets_" + scene + ".npz"
        target_path = dev / target_name
        digest(target_path, commits[scene]["evaluator_files"][target_name])
        digest(target_path, summary["input_sha256"][str(target_path)])
        target = arrays(target_path)
        n = commits[scene]["n_points"]
        need(set(pred) == {"point_id", "baseline", "predictions"} and pred["predictions"].shape == (35, n), "Saved prediction schema")
        need(set(target) == {"point_id", "target"}, "Authorized target schema")
        for array, label in ((pred["point_id"], "saved"), (source["point_id"], "source"), (original["point_id"], "original"), (target["point_id"], "target")):
            same(array, np.arange(n), "point_identity/" + scene + "/" + label)
        for array, label in ((source["baseline"], "source"), (original["baseline"], "original"), (source["prob"].argmax(axis=1), "source_probability_argmax")):
            same(pred["baseline"], array, "baseline/" + scene + "/" + label)
        need(source["prob"].shape == (n, 57) and np.isfinite(source["prob"]).all(), "Source probability schema")
        yy = target["target"]
        need(yy.shape == (n,) and yy.dtype.kind in "iu" and np.all((yy >= -1) & (yy < 12)), "Unauthorized target label or shape")
        predictions = np.vstack((pred["baseline"], pred["predictions"]))
        need(predictions.shape == (36, n) and predictions.dtype.kind in "iu" and np.all((predictions >= 0) & (predictions < 57)), "Prediction class space")
        valid = yy != -1
        yy = yy[valid].astype(np.int64)
        base = predictions[0, valid]
        scene_rows = []
        for k in range(36):
            pp = predictions[k, valid].astype(np.int64)
            cm = np.bincount(57 * yy + pp, minlength=57 * 57).reshape(57, 57)
            all_cm[scene_index, k] = cm
            met = metrics(cm)
            rr, cc = np.nonzero(cm)
            entry = {"index": k - 1, **met, "cm_nonzero_true_pred_count": [[int(a), int(b), int(cm[a, b])] for a, b in zip(rr, cc)]}
            if k:
                masks = ((base != yy) & (pp == yy), (base == yy) & (pp != yy), (base != yy) & (pp != yy) & (pp != base))
                for j, mask in enumerate(masks):
                    all_changes[scene_index, k - 1, j] = np.bincount(yy[mask], minlength=12)
                entry.update(corrected=all_changes[scene_index, k-1, 0].tolist(), damaged=all_changes[scene_index, k-1, 1].tolist(),
                             wrong_to_wrong=all_changes[scene_index, k-1, 2].tolist())
                check(int((pp == yy).sum() - (base == yy).sum()) == int(all_changes[scene_index, k-1, 0].sum() - all_changes[scene_index, k-1, 1].sum()), "net_correction_identity/" + scene + "/" + str(k-1))
            scene_rows.append(entry)
        same(all_cm[scene_index, 0].sum(axis=1)[:12], commits[scene]["base_counts"], "authorized_class_counts/" + scene)
        same(commits[scene]["base_counts"], d_run["identity"]["scenes"][scene_index]["base_counts"], "fixed_development_class_counts/" + scene)
        scene_details.append({"scene": scene, "raw_points": n, "authorized_base_points": int(valid.sum()), "ignored_points": int((~valid).sum()), "rows": scene_rows})
        print("[AUDIT] evaluated", scene, "base_points", int(valid.sum()), flush=True)
    evaluation = arrays(n1 / "evaluation.npz")
    need(set(evaluation) == {"cm", "changes", "scene"}, "Saved evaluation schema")
    same(evaluation["scene"], SCENES, "evaluation_scene_order")
    same(all_cm, evaluation["cm"], "all_7x36x57x57_confusion_counts_exact")
    same(all_changes, evaluation["changes"], "all_7x35x3x12_correction_counts_exact")
    pooled_cm, pooled_changes = all_cm.sum(axis=0), all_changes.sum(axis=0)
    base_metrics = metrics(pooled_cm[0])
    compare_metrics(base_metrics, summary["baseline"], "pooled_baseline")
    same(pooled_cm[0], summary["baseline"]["cm"], "baseline_cm")
    need(len(summary["results"]) == 28 and len(summary["pure_readout_diagnostics"]) == 7, "28 selection rows and 7 diagnostics required")
    recorded_rows = summary["results"] + summary["pure_readout_diagnostics"]
    rows = []
    for i in range(35):
        j = i // 4 if i < 28 else i - 28
        name, kind, param = CONFIGS[j]
        met = metrics(pooled_cm[i+1])
        row = {"index": i, "model": name, "kind": kind, "parameter": param, "beta": BETAS[i % 4] if i < 28 else 1.,
               "T": support_rows[j]["T"], **met, "delta_macro_iou": met["macro_iou"] - base_metrics["macro_iou"],
               "net_corrected": int(pooled_changes[i, 0].sum() - pooled_changes[i, 1].sum()),
               "corrected": pooled_changes[i, 0].tolist(), "damaged": pooled_changes[i, 1].tolist(), "wrong_to_wrong": pooled_changes[i, 2].tolist(),
               "oof_above_cosine": support_rows[j]["balanced_macro_accuracy"] > support_rows[6]["balanced_macro_accuracy"]}
        saved = recorded_rows[i]
        for key in row:
            same(row[key], saved[key], "summary_row/" + str(i) + "/" + key)
        same(pooled_cm[i+1], saved["cm"], "summary_row_cm/" + str(i))
        need(set(saved["per_scene"]) == set(SCENES), "Per-scene result set mismatch")
        row["per_scene"] = {}
        for s_idx, scene in enumerate(SCENES):
            m = metrics(all_cm[s_idx, i+1])
            b = metrics(all_cm[s_idx, 0])
            rec = saved["per_scene"][scene]
            compare_metrics(m, rec, "summary_per_scene/" + scene + "/" + str(i))
            compare_metrics(b, rec["source"], "summary_per_scene_source/" + scene + "/" + str(i))
            for t, key in enumerate(("corrected", "damaged", "wrong_to_wrong")):
                same(all_changes[s_idx, i, t], rec[key], "summary_per_scene_changes/" + scene + "/" + str(i) + "/" + key)
            row["per_scene"][scene] = {"delta_macro_iou": m["macro_iou"] - b["macro_iou"],
                                       "corrected": int(all_changes[s_idx, i, 0].sum()), "damaged": int(all_changes[s_idx, i, 1].sum()),
                                       "net_corrected": int(all_changes[s_idx, i, 0].sum()-all_changes[s_idx, i, 1].sum())}
        row["total_corrected"] = int(pooled_changes[i, 0].sum())
        row["total_damaged"] = int(pooled_changes[i, 1].sum())
        row["cm"] = pooled_cm[i+1].tolist()
        rows.append(row)
    eligible = [r for r in rows[:28] if r["delta_macro_iou"] > 0 and r["net_corrected"] >= 0 and r["classes_present"]]
    ordering = lambda r: (-r["macro_iou"], r["beta"], -r["parameter"], r["index"])
    best = sorted(eligible, key=ordering)
    candidates = sorted((r for r in eligible if r["kind"] != "cosine"), key=ordering)
    selected = candidates[0]["index"] if candidates else None
    check(summary["selected_index"] == selected and summary["best_dev_index"] == (best[0]["index"] if best else None), "selection_only_28_fusions_and_fixed_ties")
    decision = "recommendation_for_locked_not_success" if candidates else "stop_N1"
    check(summary["decision"] == run["decision"] == decision, "fixed_probe_decision")
    check(summary["old_control"]["name"] == old["best_strong_simple"] and summary["old_control"]["result"] == old["frozen_outputs"][old["best_strong_simple"]]
          and summary["old_control"]["used_for_selection"] is False, "frozen_old_control_reference_not_selection")
    REPORT["evaluation"] = {"all_saved_CM_exact": bool(np.array_equal(all_cm, evaluation["cm"])),
                            "all_saved_changes_exact": bool(np.array_equal(all_changes, evaluation["changes"])),
                            "baseline": base_metrics, "recomputed_rows": rows, "per_scene": scene_details,
                            "selected_index": selected, "best_dev_index": best[0]["index"] if best else None,
                            "script_decision": decision, "decision_scope": "development-screen recommendation only; not final contribution or lock access",
                            "old_control": summary["old_control"]}
    phase("verify_log_order_and_final_stability")
    log = (WORK / "jobs/probe.log").read_text(encoding="utf-8").splitlines()
    fold_log = [re.fullmatch(r"\[CPU\] support_leave_room_out_CPU (\d+)/(\d+) (scene\d{4}) running", line) for line in log]
    fold_log = [m for m in fold_log if m]
    same([int(m.group(1)) for m in fold_log], np.arange(191), "log_all_191_fold_indices")
    same([m.group(3) for m in fold_log], unique, "log_191_fold_rooms")
    same([int(m.group(2)) for m in fold_log], np.full(191, 191), "log_191_fold_totals")
    score_lines = [i for i, line in enumerate(log) if "[CPU] query_scores_and_predictions_CPU " in line]
    eval_lines = [i for i, line in enumerate(log) if "[CPU] evaluate_saved_predictions_CPU " in line]
    check(len(score_lines) == 49 and len(eval_lines) == 7 and max(score_lines) < min(eval_lines), "all_scene_predictions_before_any_GT_evaluation_log")
    for path in STAMPS:
        st = Path(path).stat()
        check((st.st_size, st.st_mtime_ns) == STAMPS[path], "final_input_stat " + path)
    for name, expected in CORE_HASHES.items():
        check(hashlib.sha256((WORK / "code" / name).read_bytes()).hexdigest() == expected, "final_source_sha " + name)
    REPORT["original_resources"] = {"run": run, "driver": driver, "full_fold_log": len(fold_log), "score_log_events": len(score_lines), "eval_log_events": len(eval_lines),
                                    "limit": "CPU/thread count comes from launch/run declarations and reviewed code; no historical thread telemetry"}
    REPORT["limitations"] = ["OOF predictions are saved artifacts; this audit does not refit or regenerate them.",
                              "Calibration NLL reuses support OOF data; it is not independent validation.",
                              "Raw cosine and standardized ridge/LDA are complete readout comparisons, not isolated covariance ablations.",
                              "Base-only training development and repeated dev/val selection cannot establish novel/HM generalization.",
                              "Chronology uses frozen source, global seal, and ordered logs; a snapshot cannot independently prove historical memory access."]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("n1", "dev", "bank", "output"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    need(WORK / "audits" in output.parents and output.suffix == ".json", "Audit output must be isolated under WORK/audits")
    need(not output.exists(), "Refuse to overwrite existing audit")
    output.parent.mkdir(parents=True, exist_ok=True)
    def expired(signum, frame):
        raise TimeoutError("Audit 175-second internal deadline; external hard limit 180 seconds")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.1, 175. - (time.monotonic() - START)))
    try:
        if hasattr(os, "sched_getaffinity"):
            chosen = sorted(os.sched_getaffinity(0))[:4]
            os.sched_setaffinity(0, chosen)
            REPORT["audit_cpu_affinity"] = chosen
        global np
        import numpy as np
        try:
            from threadpoolctl import threadpool_limits, threadpool_info
            limiter = threadpool_limits(limits=4)
            REPORT["audit_threadpools"] = threadpool_info()
            need(all(p["num_threads"] <= 4 for p in REPORT["audit_threadpools"]), "Audit thread pool exceeded 4")
        except ImportError:
            REPORT["warnings"].append("threadpoolctl unavailable; affinity and pre-import environment enforce 4 CPU resources")
        audit(args)
        REPORT["status"] = "passed" if not REPORT["failures"] else "failed"
    except TimeoutError as error:
        REPORT["status"] = "incomplete_timeout"
        REPORT["error"] = str(error)
    except Exception as error:
        REPORT["status"] = "failed"
        REPORT["error"] = str(error)
        REPORT["traceback"] = traceback.format_exc()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        REPORT["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        REPORT["elapsed_seconds"] = time.monotonic() - START
        REPORT["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        REPORT["environment_threads"] = {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        REPORT["no_core_import"] = not any(k.endswith("run_probe") or k == "torch" for k in sys.modules)
        REPORT["read_whitelist_count"] = len(ALLOWED)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(REPORT, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps({k: REPORT.get(k) for k in ("status", "checks", "elapsed_seconds", "error")}), flush=True)
        print("[AUDIT] output", str(output), flush=True)
    return 0 if REPORT["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
