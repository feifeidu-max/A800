#!/usr/bin/env python3
"""B2 fixed information probe: NumPy/SciPy CPU only; all predictions precede GT.
Independent implementation of known N1 primitives; no imports or edits of old code.
B1_MANIFEST_SHA256 must bind the completed B1 cache before invocation.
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
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp, softmax

BANK_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
CONTROL_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
OLD_SHA = "219397a39fe9f0c3aa6516ac7c9494b4a515281ccb2db24e27b1d6153b4c5643"
WEIGHT_SHA = "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
CONFIG_SHA = "666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923"
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
SEED, BETAS, TEMPERATURES = 20261107, (.1, .3, .5), (.25, .5, 1., 2., 4.)
MODELS = (("external", "ncc"), ("external", "ridge"), ("source", "ncc"), ("source", "ridge"))
BLOCKS = {"external": (192, 384, 512), "source": (256,)}
REQUIRED_ARTIFACTS = ({"support_oof.npz", "projection/external.npz", "projection/source.npz"}
                      | {f"models/{rep}_{kind}.npz" for rep, kind in MODELS}
                      | {f"predictions/{scene}.npz" for scene in SCENES}
                      | {f"scores/{scene}/{rep}_{kind}.npz" for scene in SCENES for rep, kind in MODELS})
SEED_RULE = "first four SHA256 bytes, big endian, of UTF-8 20261106|train|scene_id"
OFFICIAL_SOURCE = {
    "sonata/__init__.py": "22638c884da43277f461e0bbd8ee30f462b5a114288bda3fc48eaaa45b580bab",
    "sonata/data.py": "b33cda801c7076c9120c7dccb4813c846909400726dd0a51a43a40c0d7fb5188",
    "sonata/model.py": "227ff72c2131fc35d351ec9e9021be1ebaeb0b90bffc8db9936ceb03e49a2f8c",
    "sonata/module.py": "bb9f455509b233eac2b798df0d8efeefa64124628f493ec15dfa92aecabf3cff",
    "sonata/registry.py": "4da4d76fc60eec722ef268077cf0f77ddb6f61fe63e0162bf24db8363ca1feec",
    "sonata/serialization/__init__.py": "e6461b37ccb5dcb24725943271259c4f74dac89d27b22becb97e48ce04c8a9b1",
    "sonata/serialization/default.py": "27a5b667b969256f37f9457e432fd0f7f396974ba26ef395719cfcdb6e0fef31",
    "sonata/serialization/hilbert.py": "da92628b80c4a396bd4027ee6f77e4a411037913bca05e5809fd2b0cba890355",
    "sonata/serialization/z_order.py": "a6cfc1db67eda5c653033664df84a789ca639df1a1f4836b20c09ae006fc2379",
    "sonata/structure.py": "61e696a46833292d7816d30a7f633d2728dceb5a037e0fb0bb7191a9111f6812",
    "sonata/transform.py": "cf799a0c2d4d835ee722ef6300b5c1ffc401b12a129bed783c081a6cce23c615",
    "sonata/utils.py": "373fb39316bc12f55c002d77ce6b4e1a48b049f47c1baac82f61ada20327be59",
}
B1_HELPERS = {"smoke_sonata.py": "dd714623e44d8bd37ff25c4704ad6eb03788b4ca1545aece166fd896ccae9b86",
              "test_smoke.py": "4f48295c51ff326a89dfd752c7af6f316cd0e1dccdf22289dfb37ce39dbbcb45"}
B1_PRODUCER = {"cache_sonata.py": "49754ab88cdfc469b978619cb7bf448c49a9b2851a93175efe222c892e12d95f",
               "test_cache.py": "2d8fa5a9f3d73816179b625ac814cd23ca9646645276fa0d2829fb72b336fd48"}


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
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path); tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def under(root, relative):
    path = (root / relative).resolve()
    require(root.resolve() in path.parents, "input path escapes declared root")
    return path


def npz(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate NPZ field")
        return {k: f[k] for k in (f.files if keys is None else keys)}


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return sha(path)


def room(scene):
    require(isinstance(scene, str) and re.fullmatch(r"scene\d{4}_\d{2}", scene), "invalid physical room identity")
    return scene[:9]


def row_l2(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 1e-12)


def projection(input_dim, output_dim=256):
    require(input_dim >= output_dim > 0, "invalid projection dimensions")
    matrix = np.random.RandomState(SEED).normal(size=(input_dim, output_dim))
    q, r = np.linalg.qr(matrix, mode="reduced")
    return q * np.where(np.diag(r) < 0, -1., 1.)


def transform(x, project, blocks):
    require(x.ndim == 2 and x.shape[1] == sum(blocks) == project.shape[0] and np.isfinite(x).all(), "feature/projection shape or finiteness")
    parts, start = [], 0
    for width in blocks:
        parts.append(row_l2(x[:, start:start + width])); start += width
    return row_l2(np.concatenate(parts, axis=1) @ project)


def weights(y, rooms, num_classes=57):
    require(y.ndim == 1 and y.shape == rooms.shape and y.dtype.kind in "iu", "support axes")
    require(np.array_equal(np.unique(y), np.arange(num_classes)), "not_valid: missing support class; no padding or skipped fold")
    _, ids = np.unique(rooms, return_inverse=True)
    pairs, inverse, counts = np.unique(np.column_stack((y, ids)), axis=0, return_inverse=True, return_counts=True)
    r = np.bincount(pairs[:, 0], minlength=num_classes)
    return 1. / (num_classes * r[y] * counts[inverse])


def fit_readouts(z, y, rooms, num_classes=57):
    z = np.asarray(z, dtype=np.float64)
    require(z.ndim == 2 and len(z) == len(y) and np.isfinite(z).all(), "support features invalid")
    w, d = weights(y, rooms, num_classes), z.shape[1]
    means = np.zeros((num_classes, d)); np.add.at(means, y, num_classes * w[:, None] * z)
    ncc = dict(kind=np.asarray("ncc"), class_mean=means, coef=row_l2(means).T, intercept=np.zeros(num_classes))
    center = w @ z
    scale = max(float(np.sqrt(w @ np.sum((z - center) ** 2, axis=1) / d)), 1e-6)
    x = (z - center) / scale
    a = np.column_stack((x, np.ones(len(x))))
    gram, rhs = a.T @ (w[:, None] * a), a.T @ (w[:, None] * np.eye(num_classes)[y])
    trace = float(np.trace(gram[:d, :d]))
    require(np.isfinite(trace) and trace > 0, "not_valid: ridge feature Gram trace is zero/nonfinite")
    penalty = .1 * trace / d
    coef = solve(gram + np.diag(np.r_[np.full(d, penalty), 0.]), rhs, assume_a="pos")
    ridge = dict(kind=np.asarray("ridge"), center=center, scale=np.asarray(scale), coef=coef[:-1], intercept=coef[-1],
                 lambda_absolute=np.asarray(penalty), gram=gram, rhs=rhs)
    return ncc, ridge


def scores(model, z):
    x = (z - model["center"]) / model["scale"] if str(model["kind"]) == "ridge" else z
    value = x @ model["coef"] + model["intercept"]
    require(np.isfinite(value).all(), "nonfinite readout scores")
    return value


def leave_room_out(features, y, rooms, num_classes=57, progress=lambda *a: None):
    unique = np.unique(rooms)
    oof = np.empty((4, len(y), num_classes), dtype=np.float64)
    centers, scales, counts, penalties = [], [], [], []
    for index, held_room in enumerate(unique):
        progress("support_physical_room_OOF_CPU", index, len(unique), str(held_room))
        train = rooms != held_room
        fold_centers, fold_scales, fold_penalties = [], [], []
        counts.append(np.bincount(y[train], minlength=num_classes))
        for rep, z in enumerate(features):
            models = fit_readouts(z[train], y[train], rooms[train], num_classes)
            for j, model in enumerate(models):
                oof[rep * 2 + j, ~train] = scores(model, z[~train])
            fold_centers.append(models[1]["center"]); fold_scales.append(models[1]["scale"]); fold_penalties.append(models[1]["lambda_absolute"])
        centers.append(fold_centers); scales.append(fold_scales); penalties.append(fold_penalties)
    return oof, dict(held_room=unique, center=np.asarray(centers), scale=np.asarray(scales), lambda_absolute=np.asarray(penalties), train_class_counts=np.asarray(counts))


def calibrate(oof, y, rooms, num_classes=57):
    w, report = weights(y, rooms, num_classes), []
    for s in oof:
        losses = [float(w @ (logsumexp(s / t, axis=1) - s[np.arange(len(y)), y] / t)) for t in TEMPERATURES]
        pred = s.argmax(1)
        cm = np.bincount(y * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
        balanced = np.bincount(y * num_classes + pred, weights=w, minlength=num_classes ** 2).reshape(cm.shape)
        report.append(dict(T=TEMPERATURES[int(np.argmin(losses))], balanced_nll=losses, cm=cm.tolist(), balanced_cm=balanced.tolist(),
                           class_accuracy=(100 * np.diag(cm) / cm.sum(1)).tolist(), balanced_class_accuracy=(100 * num_classes * np.diag(balanced)).tolist(),
                           balanced_macro_accuracy=float(100 * np.trace(balanced)), role="support OOF temperature-development statistic, not independent evaluation"))
    return report


def validate_support(memory, external):
    require(set(external) == {"feat", "coord", "label", "scene", "point_id"}, "external support fields")
    require(memory["feat"].shape == (7135, 256) and external["feat"].shape == (7135, 1088), "support feature dimensions")
    for key in ("coord", "label", "scene", "point_id"):
        require(memory[key].dtype == external[key].dtype and np.array_equal(memory[key], external[key]), "support row identity mismatch: " + key)
    require(memory["label"].dtype.kind in "iu" and memory["point_id"].dtype.kind in "iu" and len(set(zip(memory["scene"], memory["point_id"]))) == 7135, "support raw point identity")
    require(np.isfinite(memory["feat"]).all() and np.isfinite(external["feat"]).all(), "support nonfinite")
    rooms = np.asarray([room(str(s)) for s in memory["scene"]])
    require(len(np.unique(rooms)) == 191 and len(np.unique(memory["scene"])) == 237, "support physical-room/scan inventory")
    require(not set(rooms) & {room(s) for s in SCENES}, "support/dev physical overlap")
    weights(memory["label"], rooms)
    return rooms


def validate_query(query, cache):
    require(set(query) == {"point_id", "coord", "prob", "feat"}, "source query fields")
    n = len(query["point_id"])
    require(n > 0 and query["point_id"].dtype.kind in "iu" and np.array_equal(query["point_id"], np.arange(n)), "source point_id is not arange")
    for k, d in (("coord", 3), ("prob", 57), ("feat", 256)):
        require(query[k].shape == (n, d) and query[k].dtype.kind == "f" and np.isfinite(query[k]).all(), "source array invalid: " + k)
    require(np.all(query["prob"] >= 0) and np.allclose(query["prob"].sum(1), 1, rtol=0, atol=1e-5), "source probability simplex")
    require(set(cache) == {"grid_feat", "inverse", "point_id", "representative_point_id", "grid_coord"}, "B1 development fields")
    require(cache["point_id"].dtype.kind in "iu" and np.array_equal(cache["point_id"], query["point_id"]), "B1/query point_id mismatch")
    feat, inverse, representative, grid = (cache[k] for k in ("grid_feat", "inverse", "representative_point_id", "grid_coord"))
    m = len(feat)
    require(m > 0 and feat.shape == (m, 1088) and feat.dtype == np.float32 and np.isfinite(feat).all(), "B1 grid features")
    require(inverse.shape == (n,) and inverse.dtype.kind in "iu" and np.all((inverse >= 0) & (inverse < m)), "invalid inverse")
    require(representative.shape == (m,) and representative.dtype.kind in "iu" and np.all((representative >= 0) & (representative < n)) and len(np.unique(representative)) == m, "representative identity")
    require(np.array_equal(inverse[representative], np.arange(m)) and np.all(np.bincount(inverse, minlength=m) > 0), "representative/inverse shuffled")
    shifted = query["coord"].astype(np.float32, copy=True)
    lo, hi = shifted.min(0), shifted.max(0)
    shifted -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    expected = np.floor(shifted / np.array(.02)).astype(np.int64); expected -= expected.min(0)
    require(grid.shape == (m, 3) and grid.dtype.kind in "iu" and np.array_equal(grid[inverse], expected), "raw-grid identity mismatch or inverse shuffle")


def predict_scene(scene, query, cache, projections, models, calibration, put, progress, chunk=16384):
    n = len(query["point_id"]); baseline = query["prob"].argmax(1).astype(np.int16)
    predictions = np.empty((16, n), dtype=np.int16); diagnostics = []
    for rep, name in enumerate(("external", "source")):
        raw = cache["grid_feat"] if rep == 0 else query["feat"]
        z = np.empty((len(raw), 256), dtype=np.float64)
        for start in range(0, len(raw), chunk):
            z[start:start + chunk] = transform(raw[start:start + chunk], projections[rep], BLOCKS[name])
        for kind in range(2):
            j = 2 * rep + kind
            progress("query_grid_readout_and_raw_fusion_CPU", j, 4, scene)
            s = scores(models[j], z); t = calibration[j]["T"]
            put(f"scores/{scene}/{name}_{MODELS[j][1]}.npz", scores=s, T=np.asarray(t), axis=np.asarray("grid" if rep == 0 else "raw"))
            q = softmax(s / t, axis=1)
            for start in range(0, n, chunk):
                sl = slice(start, start + chunk)
                idx = cache["inverse"][sl] if rep == 0 else sl
                branch = q[idx]
                for k, beta in enumerate(BETAS):
                    predictions[j * 3 + k, sl] = ((1 - beta) * query["prob"][sl] + beta * branch).argmax(1)
                predictions[12 + j, sl] = s[idx].argmax(1)
            diagnostics.append(dict(model=list(MODELS[j]), T=t, score_min=float(s.min()), score_max=float(s.max()), score_std=float(s.std()),
                                    axis="grid" if rep == 0 else "raw", mean_score_norm=float(np.linalg.norm(s, axis=1).mean())))
        del z
    put(f"predictions/{scene}.npz", point_id=query["point_id"], baseline=baseline, predictions=predictions)
    return diagnostics


def evaluate_arrays(target, baseline, predictions, num_classes=57, num_base=12):
    require(target.ndim == 1 and target.dtype.kind in "iu" and np.all((target >= -1) & (target < num_base)), "unauthorized base GT")
    require(baseline.shape == target.shape and predictions.ndim == 2 and predictions.shape[1] == len(target), "prediction axes")
    all_pred = np.vstack((baseline, predictions))
    require(all_pred.dtype.kind in "iu" and np.all((all_pred >= 0) & (all_pred < num_classes)), "57-class prediction required")
    valid = target >= 0; y, b, p = target[valid], baseline[valid], all_pred[:, valid]
    cm = np.asarray([np.bincount(y * num_classes + row, minlength=num_classes ** 2).reshape(num_classes, num_classes) for row in p])
    changes = np.asarray([[np.bincount(y[mask], minlength=num_base) for mask in
                         ((b != y) & (row == y), (b == y) & (row != y), (b != y) & (row != y) & (row != b))] for row in p[1:]])
    return cm, changes


def metrics(cm):
    hit = np.diag(cm)[:12]; union = cm.sum(0)[:12] + cm.sum(1)[:12] - hit
    iou = np.divide(100 * hit, union, out=np.zeros(12), where=union > 0)
    return dict(macro_iou=float(iou.mean()), class_iou=iou.tolist(), classes_present=bool(np.all(cm.sum(1)[:12] > 0)),
                target_counts=cm.sum(1)[:12].tolist(), prediction_counts=cm.sum(0).tolist())


def choose(rows, representation):
    pool = [r for r in rows if r["representation"] == representation]
    safe = [r for r in pool if r["delta_macro_iou"] > 0 and r["net_corrected"] >= 0 and r["classes_present"]]
    eligible = safe if safe else pool if representation == "source" else []
    return min(eligible, key=lambda r: (-r["macro_iou"], r["beta"], r["readout"] == "ridge")) if eligible else None


def decision(rows, pure, old_macro, per_scene_correct):
    external, control = choose(rows, "external"), choose(rows, "source")
    record = dict(decision="stop_B2", external_index=external["index"] if external else None, matched_control_index=control["index"],
                  matched_control_safe=control["delta_macro_iou"] > 0 and control["net_corrected"] >= 0,
                  method_success=False, formal_eligible=False, unlock_locked_validation=False)
    if external is None:
        return dict(record, reason="no safe external fusion")
    net = per_scene_correct[:, external["index"] + 1] - per_scene_correct[:, control["index"] + 1]
    passes = external["macro_iou"] > control["macro_iou"] and int(np.sum(net > 0)) >= 5 and external["macro_iou"] >= old_macro
    best_pure = max(pure[:2], key=lambda r: r["macro_iou"])
    record.update(decision="continue_information_research_not_success" if passes else "stop_B2", scene_net_vs_matched_control=net.tolist(),
                  scenes_positive_vs_matched_control=int(np.sum(net > 0)), exceeds_matched_control=external["macro_iou"] > control["macro_iou"],
                  not_below_old_strong=external["macro_iou"] >= old_macro, best_external_pure_index=best_pure["index"],
                  fusion_above_best_external_pure=external["macro_iou"] > best_pure["macro_iou"],
                  pure_relation="fusion above pure external on reused development set" if external["macro_iou"] > best_pure["macro_iou"] else "fusion not above pure external on reused development set",
                  complementarity_interpretation="conditional signal on reused development set; not formal success" if passes and external["macro_iou"] > best_pure["macro_iou"] else "not established")
    return record


class InputHashes:
    """Hash each selected artifact once; retain stat guards for subsequent reads."""
    def __init__(self):
        self.hashes, self.stamps = {}, {}

    def check(self, path, expected=None):
        path = Path(path).resolve(); key = str(path)
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        if key not in self.hashes:
            self.hashes[key], self.stamps[key] = sha(path), stamp
        require(stamp == self.stamps[key] == (path.stat().st_size, path.stat().st_mtime_ns), "input changed: " + key)
        require(expected is None or expected == self.hashes[key], "input SHA mismatch: " + key)
        return self.hashes[key]


def validate_b1(feature, bank_manifest, dev_run, check, expected, progress):
    require(re.fullmatch(r"[0-9a-f]{64}", expected or ""), "B1_MANIFEST_SHA256 missing/invalid; dispatch must bind completed cache")
    check(feature / "manifest.json", expected); m = read_json(feature / "manifest.json")
    check(feature / "run.json"); run = read_json(feature / "run.json")
    require(m["status"] == run["status"] == "completed" and m["completed"] is True and run["completed"] is True and m["B2_allowed"] is True and run["B2_allowed"] is True, "B1 incomplete: B2 forbidden")
    require(m["scenes_total"] == m["scenes_completed"] == 244 and m["support_points"] == 7135 and m["support_scene_count"] == 237, "B1 scene/support budget")
    require(all(m[k] is True for k in ("support_rows_all_written_once", "model_unchanged", "BN_buffers_unchanged")) and all(m[k] is False for k in ("reused_smoke", "query_gt_loaded", "formal_eligible", "method_success", "unlock_locked_validation")), "B1 provenance flags")
    ident = m["identity"]
    require(json_sha(ident) == m["identity_sha256"] and ident["root_sha256"] == dict(bank_manifest=BANK_SHA, control_memory=CONTROL_SHA, dev_run=DEV_SHA), "B1 identity/root hashes")
    require(ident["weight_sha256"] == WEIGHT_SHA and ident["config_sha256"] == CONFIG_SHA and ident["official_source_sha256"] == OFFICIAL_SOURCE and ident["helper_sha256"] == B1_HELPERS, "B1 frozen model/source/config mismatch")
    require(m["seed_rule"] == ident["seed_rule"] == SEED_RULE and ident["source_sha256"] == B1_PRODUCER, "B1 seed/producer SHA mismatch")
    for name, digest in dict(ident["source_sha256"], **B1_HELPERS).items():
        paths = [p for p, d in m["input_sha256"].items() if Path(p).name == name and d == digest]
        require(len(paths) == 1 and Path(paths[0]).is_absolute(), "B1 producer/helper identity missing")
        check(paths[0], digest)
    for name, digest in OFFICIAL_SOURCE.items():
        paths = [p for p, d in m["input_sha256"].items() if p.endswith("/" + name) and d == digest]
        require(len(paths) == 1, "official source binding missing")
        check(paths[0], digest)
    required = {"support_sonata.npz", "model_before.json", "model_after.json", "effective_config.json", "runtime.json"}
    require(set(m["artifact_sha256"]) == required and m["support_sonata_sha256"] == m["artifact_sha256"]["support_sonata.npz"], "B1 root artifact binding")
    for name, digest in m["artifact_sha256"].items():
        check(under(feature, name), digest)
    before, after = read_json(feature / "model_before.json"), read_json(feature / "model_after.json")
    require(before == after and before["sha256"] == m["model_state_sha256_before"] == m["model_state_sha256_after"], "B1 model/BN changed")
    h = hashlib.sha256()
    for name, entry in sorted(before["entries"].items()):
        require(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), "model state entry hash")
        h.update(json.dumps([name, entry], sort_keys=True).encode())
    require(h.hexdigest() == before["sha256"] and all(before["entries"][k] == v for k, v in before["BN_buffers"].items()), "model state/BN fingerprint invalid")
    effective = read_json(feature / "effective_config.json")
    require(effective["public_config_sha256"] == CONFIG_SHA and effective["constructor_uses_checkpoint_config_unmodified"] is True and effective["effective_encoder_config"]["enc_mode"] is True, "B1 canonical config contract")
    support_scenes = set(bank_manifest["memory_scenes"])
    rows = {r["scene"]: r for r in ident["scenes"]}
    require(len(ident["scenes"]) == len(rows) == 244 and set(rows) == set(m["commits"]) == support_scenes | set(SCENES), "B1 complete scene inventory")
    for index, (scene, item) in enumerate(m["commits"].items()):
        progress("verify_B1_scene_commits_CPU", index, 244, scene)
        role = "support" if scene in support_scenes else "dev"
        row = rows[scene]
        require(item["directory"] == f"{role}/scenes/{scene}" and row["role"] == role, "B1 commit path/role")
        folder = under(feature, item["directory"])
        check(folder / "commit.json", item["commit_sha256"]); rec = read_json(folder / "commit.json")
        require(rec["status"] == "committed" and rec["scene"] == scene and rec["role"] == role and rec["identity_sha256"] == m["identity_sha256"], "B1 scene identity")
        require(rec["feature_sha256"] == item["feature_sha256"] and rec["raw_points"] == row["raw_points"] and rec["bank_rows"] == row["bank_rows"], "B1 per-scene arrays/row binding")
        require(rec["geometry_sha256_before"] == rec["geometry_sha256_after"] == row["geometry_sha256"] and rec["model_state_sha256"] == before["sha256"], "B1 scene input/model identity")
        require(rec["source_sha256"] == ident["source_sha256"] and rec["helper_sha256"] == B1_HELPERS and rec["weight_sha256"] == WEIGHT_SHA, "B1 scene producer identity")
        seed = int.from_bytes(hashlib.sha256(("20261106|train|" + scene).encode()).digest()[:4], "big")
        require(rec["seed_rule"] == SEED_RULE and rec["seed"] == row["seed"] == seed and rec["forward_count"] == 1, "B1 scene seed/forward")
        require(all(rec[k] is True for k in ("raw_point_identity_checked", "eval", "inference_mode", "RNG_state_restored")) and rec["query_gt_loaded"] is False, "B1 scene extraction boundary")
        if role == "support":
            require(rec["support_bank_coord_equal"] is True and rec["query_binding"] is None, "B1 support alignment")
        else:
            require(rec["query_binding"]["commit_sha256"] == dev_run["scene_commit_sha256"][scene], "B1 dev source binding")
    return m


def evaluate_saved(out, dev, rows, commits, hashes, put, progress):
    seal_path = out / "prediction_seal.json"
    require(seal_path.is_file(), "all seven scenes must be sealed before GT")
    seal = read_json(seal_path)
    require(seal["predictions_before_GT"] is True and seal["scenes"] == list(SCENES) and seal["predictions_per_scene"] == 16, "prediction seal incomplete")
    require(type(seal.get("artifact_sha256")) is dict and set(seal["artifact_sha256"]) == REQUIRED_ARTIFACTS, "prediction seal required artifact set incomplete/unexpected")
    for name, digest in seal["artifact_sha256"].items():
        require(sha(under(out, name)) == digest, "sealed prediction/model/score changed: " + name)
    all_cm, all_changes = [], []
    for i, row in enumerate(rows):
        scene = row["scene"]; progress("evaluate_saved_base_only_CPU", i, 7, scene)
        pred = npz(out / "predictions" / (scene + ".npz"))
        require(pred["predictions"].shape == (16, len(pred["point_id"])) and np.array_equal(pred["point_id"], np.arange(len(pred["point_id"]))), "sealed prediction identity")
        target_path = f"evaluator/targets_{scene}.npz"
        hashes.check(under(dev, target_path), commits[scene]["evaluator_files"][target_path])
        target = npz(dev / target_path)  # Sole GT array read, after complete global seal verification.
        require(set(target) == {"point_id", "target"} and np.array_equal(target["point_id"], pred["point_id"]), "GT original point identity")
        cm, change = evaluate_arrays(target["target"], pred["baseline"], pred["predictions"])
        require(cm[0].sum(1)[:12].tolist() == row["base_counts"] == commits[scene]["base_counts"], "base GT counts/permissions")
        all_cm.append(cm); all_changes.append(change)
    cms, changes = np.asarray(all_cm), np.asarray(all_changes)
    put("evaluation.npz", cm=cms, changes=changes, scenes=np.asarray(SCENES))
    total, modifications = cms.sum(0), changes.sum(0)
    baseline, results, pure = metrics(total[0]), [], []
    for i in range(16):
        j = i // 3 if i < 12 else i - 12
        representation, readout = MODELS[j]
        row = dict(index=i, representation=representation, readout=readout, beta=BETAS[i % 3] if i < 12 else 1., **metrics(total[i + 1]))
        row.update(delta_macro_iou=row["macro_iou"] - baseline["macro_iou"], net_corrected=int(modifications[i, 0].sum() - modifications[i, 1].sum()),
                   corrected=modifications[i, 0].tolist(), damaged=modifications[i, 1].tolist(), wrong_to_wrong=modifications[i, 2].tolist(), cm=total[i + 1].tolist(),
                   per_scene={s: dict(**metrics(cms[k, i + 1]), source=metrics(cms[k, 0]), corrected=changes[k, i, 0].tolist(), damaged=changes[k, i, 1].tolist(), wrong_to_wrong=changes[k, i, 2].tolist()) for k, s in enumerate(SCENES)})
        (results if i < 12 else pure).append(row)
    old_path = dev.parent / "selection" / "summary.json"
    hashes.check(old_path, OLD_SHA); old = read_json(old_path)  # Old control cannot influence fits, T, or candidate selection.
    require(old["cache_run_sha256"] == DEV_SHA and old["bank_manifest_sha256"] == BANK_SHA and old["best_strong_simple"] == "control_mean_margin", "old strong-control binding")
    old_reference = old["frozen_outputs"]["control_mean_margin"]
    require(np.array_equal(old_reference["base12"]["baseline"]["cm"], total[0][:12]), "old control/source evaluation population differs")
    correct = np.trace(cms, axis1=2, axis2=3)
    result = decision(results, pure, old_reference["base12"]["macro_iou"], correct)
    result.update(results=results, pure_diagnostics=pure, baseline=dict(**baseline, cm=total[0].tolist()),
                  old_strong_control=dict(sha256=OLD_SHA, name="control_mean_margin", frozen_result=old_reference, used_for_parameter_selection=False))
    return result


def execute(feature, bank, dev, out, progress):
    hashes, artifacts = InputHashes(), {}
    def put(name, **arrays):
        artifacts[name] = save_npz(out / name, **arrays)
    check = hashes.check
    check(bank / "manifest.json", BANK_SHA); check(bank / "control_memory.npz", CONTROL_SHA); check(dev / "run.json", DEV_SHA)
    bank_manifest, source_run = read_json(bank / "manifest.json"), read_json(dev / "run.json")
    require(source_run["status"] == bank_manifest["status"] == "completed" and source_run["identity"]["partition"] == "development" and source_run["identity"]["split"] == "train", "fixed source/bank status")
    require(bank_manifest["model_sha256_before"] == bank_manifest["model_sha256_after"] == source_run["model_sha256_before"] == source_run["model_sha256_after"] == source_run["identity"]["model_sha256"], "source model identity")
    b1 = validate_b1(feature, bank_manifest, source_run, check, os.environ.get("B1_MANIFEST_SHA256"), progress)
    source = {p.name: check(p) for p in (Path(__file__).resolve(), Path(__file__).with_name("test_readout.py").resolve())}
    memory = npz(bank / "control_memory.npz", ("feat", "label", "scene", "point_id", "coord"))
    external = npz(feature / "support_sonata.npz")
    rooms = validate_support(memory, external); y = memory["label"]
    require(set(memory["scene"].tolist()) == set(bank_manifest["memory_scenes"]), "bank scan identity")
    for row in b1["identity"]["scenes"]:
        expected = np.flatnonzero(memory["scene"] == row["scene"]).tolist() if row["role"] == "support" else []
        require(row["bank_rows"] == expected, "B1 support aggregate/scene row binding")
    rows = source_run["identity"]["scenes"]
    require(tuple(r["scene"] for r in rows) == SCENES and set(source_run["scene_commit_sha256"]) == set(SCENES), "fixed development whitelist")
    commits = {}
    for row in rows:
        scene = row["scene"]; folder = dev / "scenes" / scene
        require(row["label_permission"] == "12 base classes only" and row["physical_room"] == room(scene), "dev label permission")
        check(folder / "commit.json", source_run["scene_commit_sha256"][scene]); rec = read_json(folder / "commit.json")
        require(rec["status"] == "committed" and rec["scene"] == scene and rec["identity_sha256"] == source_run["identity_sha256"], "source query commit")
        require(set(rec["evaluator_files"]) == {f"evaluator/targets_{scene}.npz"}, "GT file whitelist")
        check(folder / "query.npz", rec["files"]["query.npz"])
        b1commit = read_json(feature / "dev" / "scenes" / scene / "commit.json")
        require(b1commit["query_binding"]["query_sha256"] == rec["files"]["query.npz"] and b1commit["raw_points"] == rec["n_points"], "B1/source query binding")
        for kind, digest in b1commit["geometry_sha256_before"].items():
            expected = [v for p, v in source_run["identity"]["query_input_sha256"].items() if p.endswith(f"/train/{scene}/{kind}.npy")]
            require(expected == [digest], "B1/source geometry hash mismatch")
        commits[scene] = rec
    progress("fixed_projection_and_support_transform_CPU", 0, 2)
    projections = [projection(1088), projection(256)]
    features = []
    for i, (name, raw) in enumerate((("external", external["feat"]), ("source", memory["feat"]))):
        put(f"projection/{name}.npz", matrix=projections[i], seed=np.asarray(SEED), blocks=np.asarray(BLOCKS[name]))
        features.append(transform(raw, projections[i], BLOCKS[name]))
    oof, folds = leave_room_out(features, y, rooms, progress=progress)
    calibration = calibrate(oof, y, rooms)
    put("support_oof.npz", scores=oof, label=y, scene=memory["scene"], point_id=memory["point_id"], weight=weights(y, rooms), **folds)
    models = list(fit_readouts(features[0], y, rooms)) + list(fit_readouts(features[1], y, rooms))
    for j, model in enumerate(models):
        put("models/" + "_".join(MODELS[j]) + ".npz", **model, T=np.asarray(calibration[j]["T"]))
    diagnostics = {}
    for i, scene in enumerate(SCENES):
        progress("load_and_validate_query_CPU", i, 7, scene)
        path = feature / "dev" / "scenes" / scene / "features.npz"
        check(path, b1["commits"][scene]["feature_sha256"])
        query, cache = npz(dev / "scenes" / scene / "query.npz"), npz(path)
        validate_query(query, cache)
        require(len(query["point_id"]) == commits[scene]["n_points"], "source raw point count")
        diagnostics[scene] = predict_scene(scene, query, cache, projections, models, calibration, put, progress)
        del query, cache
    for path in list(hashes.hashes):
        check(path)
    write_json(out / "prediction_seal.json", dict(predictions_before_GT=True, scenes=list(SCENES), predictions_per_scene=16,
               artifact_sha256=dict(artifacts), input_sha256=dict(hashes.hashes), source_sha256=source, calibration=calibration,
               models=MODELS, betas=BETAS, temperatures=TEMPERATURES, pure_diagnostics_only=True))
    result = evaluate_saved(out, dev, rows, commits, hashes, put, progress)
    for path in list(hashes.hashes):
        check(path)
    result.update(status="completed", support_oof=calibration, candidate_diagnostics=diagnostics, source_sha256=source,
                  input_sha256=hashes.hashes, artifact_sha256=artifacts, B1_manifest_sha256=os.environ["B1_MANIFEST_SHA256"],
                  B1_identity=b1["identity"], B1_cost={k: b1[k] for k in ("elapsed_seconds", "total_forward_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "forward_count")},
                  definitions=dict(weights="1/(57 * class physical-room count * class points in room); re-estimated each fold",
                      ridge="support weighted center/global RMS; lambda=.1*trace(featureGram)/256; intercept unpenalized",
                      temperature="pooled all-class/room OOF NLL; tie smaller T; calibration-development only",
                      selection="safe delta>0, net>=0; max pooled base macro; tie beta ascending, NCC then ridge; pure excluded",
                      cm="per-scene 17x57x57: source then 12 fusion then 4 pure; ignore omitted; pooled before macro, percent units",
                      changes="per true base class: corrected, damaged, changed wrong-to-wrong"),
                  disclosures=["Known readouts are information probes, not an innovation claim.",
                      "Sonata is an additional model; public SSL pretraining includes unlabelled evaluation-scene exposure.",
                      "Support/source base development have training and repeated development exposure; not strict inductive generalization.",
                      "1088-to-256 projection loses information; matched source 256-to-256 is an orthogonal rotation. Equal output dimension is not equal information.",
                      "Negative findings concern these fixed projected readouts, not all information in original 1088D features."])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("feature-dir", "bank-dir", "dev-dir", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-seconds", type=float, default=1800.)
    args = parser.parse_args(argv)
    require(np.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 1800, "wall budget must be in (0,1800]")
    require(re.fullmatch(r"[0-9a-f]{64}", os.environ.get("B1_MANIFEST_SHA256", "")), "B1_MANIFEST_SHA256 missing/invalid")
    feature, bank, dev, out = (Path(p).resolve() for p in (args.feature_dir, args.bank_dir, args.dev_dir, args.out_dir))
    require(all(out != p and out not in p.parents and p not in out.parents for p in (feature, bank, dev)), "OUT must be isolated")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "OUT nonempty; no overwrite/resume")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", phase="start_CPU", index=0, total=7, device="cpu", threads=4, wall_seconds=args.wall_seconds,
                 pid=os.getpid(), method_success=False, formal_eligible=False, unlock_locked_validation=False)
    def progress(phase, index, total, scene=None, **extra):
        with lock:
            state.update(phase=phase, index=index, total=total, scene=scene, elapsed_seconds=time.monotonic() - started, **extra)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
            print(f"[CPU] {phase} {index}/{total} {scene or ''} {state['status']}", flush=True)
    def fail(status, error):
        with lock:
            progress(state["phase"], state["index"], state["total"], state.get("scene"), status=status, error=error, decision="stop_B2")
            write_json(out / "summary.json", dict(state))
    def expire():
        with lock:
            if state["status"] == "running":
                try:
                    fail("budget_exhausted", "1800s-or-requested CPU budget exhausted; no next task")
                finally:
                    os._exit(2)
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True
    progress("start_CPU", 0, 7); timer.start()
    try:
        result = execute(feature, bank, dev, out, progress)
        with lock:
            if time.monotonic() - started >= args.wall_seconds:
                fail("budget_exhausted", "CPU wall budget exhausted")
                return 2
            result.update(wall_seconds=time.monotonic() - started)
            write_json(out / "summary.json", result)
            progress("finished_CPU", 16, 16, status="completed", decision=result["decision"])
        return 0
    except Exception as error:
        fail("not_valid" if "not_valid" in str(error) else "failed", str(error))
        return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
