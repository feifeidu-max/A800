#!/usr/bin/env python3
"""E6 support-only attribution and personalization. Run with python -I -B.

Real runs read only sealed training-support artifacts below USER_ROOT, and write
only below a private, new hcis_e6_* stage. Return the JSON, not the input banks.
"""
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from collections import Counter
import zipfile

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for var in THREAD_VARS:
    os.environ[var] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

D, REL, ETA, TAU = 256, 0.01, 0.5, 0.5
USER_ROOT = Path("/chencen005/users/duqifei")
DUAL_R1 = USER_ROOT / "work2_anchor_readout_20261111_v1/runs/sc200_k5_r1_support_s20261106_a5"
HOP_R1 = USER_ROOT / "work2_hop3d_readout_20261123_v3/runs/sc200_k5_r1_support_s20261106_a1"
PHASE1_SC200 = (USER_ROOT / "from_home/fewshot/HOP3D/exp/scannet200/"
               "hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1")
MODEL_R1 = {
    "dual": "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b",
    "hop3d": "84184b056546f1167cdd1983e652ea5736954d670ddfa0d42c321abfe8d4f609",
}
GROUP_SALT = "hcis-e6-room-groups-v1|"
ARMS = ("global", "local", "stats_blend")
MAX_BYTES = 64 * 1024**2


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def json_sha(obj):
    return sha(json.dumps(obj, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii"))


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_blob(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES,
            "expected bounded regular support artifact: " + path.name)
    blob = path.read_bytes()
    require(len(blob) <= MAX_BYTES, "support artifact grew past byte limit")
    return blob


def authorized(path):
    path = path.resolve(strict=True)
    require(path.is_relative_to(USER_ROOT), "input outside authorized user root")
    return path


def bank_keys(bank):
    return list(zip(bank["scene"].tolist(), bank["point_id"].tolist(), bank["label"].tolist()))


def load_support(path, dataset, shot, regis, seed, classes, expected_model=None):
    path = authorized(path)
    seal_blob = read_blob(path / "seal.json")
    seal = json.loads(seal_blob)
    key = f"{dataset}_k{shot}_r{regis}"
    require((seal.get("schema_version"), seal.get("status"), seal.get("stage"),
             seal.get("key"), seal.get("seed")) == (1, "complete", "support", key, seed),
            "not a complete support seal for the requested registration")

    def sealed(name):
        blob = read_blob(path / name)
        require(sha(blob) == seal["files"].get(name), "changed sealed input: " + name)
        return blob

    identity = json.loads(sealed("identity.json"))
    manifest = json.loads(sealed("support_manifest.json"))
    plan = json.loads(sealed("plan.json"))
    tags = identity["inputs"]
    require(tags == seal["inputs"] and identity["seed"] == seed and
            [tags[q] for q in ("dataset", "key", "shot", "regis")] == [dataset, key, shot, regis],
            "identity not bound to the requested support seal")
    model = identity["model_state_sha256"]
    require(valid_sha(model) and model == seal["extra"]["model_state_sha256"] and
            valid_sha(tags["checkpoint_sha256"]) and valid_sha(tags["config_sha256"]) and
            (expected_model is None or model == expected_model), "wrong sealed backbone identity")
    require([plan[q] for q in ("split", "shot", "regis", "seed", "num_classes")] ==
            ["train", shot, regis, seed, classes] and 0 < plan["num_base"] < classes and
            plan["registration_sha256"] == tags["support_sha256"] and
            valid_sha(tags["support_sha256"]) and valid_sha(plan["registration_entries_sha256"]) and
            plan["plan_sha256"] == manifest["plan_sha256"] and valid_sha(plan["plan_sha256"]) and
            manifest["mode"] == "full" and manifest["same_pass_checked"] is True,
            "training-support registration or extraction mismatch")

    rooms, labels, point_limits, exposures = {}, {}, {}, Counter()
    for row in manifest["scenes"]:
        scene, room, checks = row["scene"], row["room"], row["checks"]
        require(scene not in rooms and isinstance(scene, str) and scene and isinstance(room, str) and room
                and plan["scene_parents"].get(scene) == room and row["same_pass_checked"] is True
                and checks["query_gt_loaded"] is False and checks["point_id_is_raw_row"] is True
                and checks["same_forward"] is True and checks["class_order"] == "base_first"
                and checks["dataset"] in {"sc200": ("ScanNet200",), "scpp": ("ScanNet++", "ScanNetPP")}[dataset]
                and checks["feature_dim"] == D,
                "invalid site metadata or raw-row/forward provenance")
        allowed = set(row["allowed_classes"])
        require(allowed and all(type(c) is int and 0 <= c < classes for c in allowed)
                and allowed == set(plan["allowed_by_scene"][scene])
                and type(row["raw_points"]) is int and row["raw_points"] > 0,
                "support authorization missing or inconsistent")
        rooms[scene], labels[scene], point_limits[scene] = room, allowed, row["raw_points"]
        exposures[str(checks.get("support_train_exposure", "unknown"))] += 1
    require(set(rooms) == set(plan["scenes"]) == set(plan["allowed_by_scene"]),
            "manifest and registration scene inventories differ")

    blob = sealed("bank.npz")
    columns = ("scene", "point_id", "label", "room", "feat")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = [m.filename for m in archive.infolist()]
        require(len(names) == len(set(names)) and
                set(columns).issubset(n.removesuffix(".npy") for n in names) and
                sum(m.file_size for m in archive.infolist()) <= MAX_BYTES, "unexpected bank archive")
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as archive:
        bank = {name: archive[name] for name in columns}
    n = len(bank["label"])
    require(n > 0 and all(bank[k].shape == (n,) for k in columns[:-1]) and
            bank["scene"].dtype.kind == bank["room"].dtype.kind == "U" and
            bank["point_id"].dtype.kind in "iu" and bank["label"].dtype.kind in "iu" and
            bank["feat"].shape == (n, D) and bank["feat"].dtype.kind == "f" and
            np.isfinite(bank["feat"]).all(), "bad support arrays")
    keys = bank_keys(bank)
    require(len({(s, p) for s, p, _ in keys}) == n and
            all(rooms.get(s) == r and 0 <= p < point_limits[s] and c in labels[s]
                for (s, p, c), r in zip(keys, bank["room"].tolist())),
            "duplicate raw point or point outside support authorization")
    evidence = {
        "path": str(path), "seal_sha256": sha(seal_blob), "bound_files": {
            k: seal["files"][k] for k in ("identity.json", "plan.json", "support_manifest.json", "bank.npz")},
        "model_state_sha256": model, "checkpoint_sha256": tags["checkpoint_sha256"],
        "config_sha256": tags["config_sha256"], "plan_sha256": plan["plan_sha256"],
        "teacher_control": tags.get("teacher_control"), "manifest_scenes": len(rooms),
        "manifest_support_train_exposure_by_scene": dict(exposures),
    }
    registration = {"dataset": dataset, "shot": shot, "regis": regis, "seed": seed,
                    "classes": classes, "num_base": plan["num_base"], "class_order": "base_first",
                    "registration_sha256": plan["registration_sha256"],
                    "registration_entries_sha256": plan["registration_entries_sha256"]}
    return bank, evidence, registration


def align(banks, classes):
    lookup = {name: {key: i for i, key in enumerate(bank_keys(bank))} for name, bank in banks.items()}
    physical = {name: {(s, p): c for s, p, c in keys} for name, keys in lookup.items()}
    require(all(len(keys) == len(physical[name]) == len(banks[name]["label"])
                for name, keys in lookup.items()), "ambiguous raw-point rows")
    common = sorted(set.intersection(*(set(keys) for keys in lookup.values())))
    labels = np.asarray([c for _, _, c in common], dtype=np.int64)
    index = {name: np.array([keys[k] for k in common], dtype=np.int64) for name, keys in lookup.items()}
    rooms = {name: bank["room"][index[name]] for name, bank in banks.items()}
    ref_rooms = next(iter(rooms.values()))
    require(all(np.array_equal(ref_rooms, r) for r in rooms.values()), "matched points disagree on physical room")
    pairs = {}
    for j, a in enumerate(lookup):
        for b in list(lookup)[j + 1:]:
            exact = len(lookup[a].keys() & lookup[b].keys())
            ids = physical[a].keys() & physical[b].keys()
            pairs[f"{a}__{b}"] = {"exact_matched": exact, "only_left": len(lookup[a]) - exact,
                                   "only_right": len(lookup[b]) - exact,
                                   "same_scene_point_id_discordant_label":
                                       sum(physical[a][k] != physical[b][k] for k in ids)}
    fixed = set(common)
    sides = {}
    for name, keys in lookup.items():
        removed = keys.keys() - fixed
        sides[name] = {"rows": len(keys), "discarded_rows": len(removed),
                       "discarded_by_class": np.bincount([c for _, _, c in removed], minlength=classes).tolist()}
    diagnostics = {
        "key": ["scene", "point_id", "label"], "scope": "selected training-support bank rows only",
        "matched_rows": len(common), "matched_scenes": len({s for s, _, _ in common}),
        "matched_rooms": len(np.unique(ref_rooms)), "matched_by_class": np.bincount(labels, minlength=classes).tolist(),
        "matched_key_sha256": json_sha(common), "identical_selected_key_sets": not any(
            row["discarded_rows"] for row in sides.values()), "by_backbone": sides, "pairwise": pairs,
    }
    x = {name: np.asarray(bank["feat"][index[name]], dtype=np.float64) for name, bank in banks.items()}
    return x, labels, ref_rooms, diagnostics


def room_counts(y, room, classes):
    site, rid = np.unique(room, return_inverse=True)
    n = np.zeros((len(site), classes), dtype=np.int64)
    np.add.at(n, (rid, y), 1)
    return rid, n, (n > 0).sum(axis=0)


def weights(y, room, classes):
    rid, n, rc = room_counts(y, room, classes)
    require(np.all(rc > 0), "raw SGCA requires every class; never pad missing columns")
    a = 1.0 / (classes * rc[y] * n[rid, y])
    require(abs(float(a.sum()) - 1.0) < 1e-12, "SGCA mass must be one")
    return a


def gram_rhs(x, y, a, classes):
    return x.T @ (x * a[:, None]), x.T @ (np.eye(classes)[y] * a[:, None])


def stats(x, y, room, classes):
    return gram_rhs(x, y, weights(y, room, classes), classes)


def stats_with_class_mass(x, y, room, mass):
    rid, n, rc = room_counts(y, room, len(mass))
    require(np.all(mass[rc == 0] == 0), "nonzero mass assigned to an absent class")
    a = mass[y] / (rc[y] * n[rid, y])
    require(abs(float(a.sum() - mass.sum())) < 1e-12, "wrong class-wise statistical mass")
    return gram_rhs(x, y, a, len(mass))


def classwise_stats(global_data, local_data, global_stats, classes, tau=TAU, local_stats=None):
    # Local empirical moments are computed only from training rooms of the given group.
    require(0.0 <= tau <= 1.0, "tau must be a convex mixture weight")
    present = np.bincount(local_data[1], minlength=classes) > 0
    count = int(present.sum())
    if not count:
        return global_stats, None, present
    if local_stats is None:
        local_stats = stats_with_class_mass(*local_data, present / count)
    if tau == 0.0:
        return global_stats, local_stats, present
    if count == classes:
        return blend(global_stats, local_stats, tau), local_stats, present
    global_part = stats_with_class_mass(*global_data, (1.0 - tau * present) / classes)
    local_scale = tau * count / classes
    return tuple(g + local_scale * l for g, l in zip(global_part, local_stats)), local_stats, present


def blend(global_stats, local_stats, eta=ETA):
    return tuple((1.0 - eta) * g + eta * l for g, l in zip(global_stats, local_stats))


def solve(st):
    g, h = st
    trace = float(np.trace(g))
    lam = REL * trace / g.shape[0]
    require(np.isfinite(lam) and lam > 0, "invalid ridge scale")
    matrix = g + np.eye(g.shape[0]) * lam
    w = np.linalg.solve(matrix, h)
    residual = float(np.linalg.norm(matrix @ w - h) / max(float(np.linalg.norm(h)), 1e-30))
    require(np.isfinite(w).all() and residual < 1e-8, "invalid ridge solution")
    return w, {"trace_G": trace, "lambda_absolute": lam, "relative_solve_residual": residual}


def fisher(x, y, a, classes):
    means = np.zeros((classes, x.shape[1]), dtype=np.float64)
    np.add.at(means, y, x * a[:, None])
    means /= np.bincount(y, a, minlength=classes)[:, None]
    mu = means.mean(axis=0)
    between = float(np.square(means - mu).sum(axis=1).mean())
    within = float(a @ np.square(x - means[y]).sum(axis=1))
    total = float(a @ np.square(x - mu).sum(axis=1))
    require(abs(total - between - within) <= 1e-10 * max(1.0, total), "Fisher decomposition mismatch")
    return {"between_trace": between, "within_trace": within, "between_over_within":
            between / within if within > 0 else None, "total_trace": total}


def load_groups(room, dataset, metadata, expected_sha):
    unique = np.unique(room).tolist()
    if metadata is None:
        groups = {r: f"sim_{int.from_bytes(hashlib.sha256((GROUP_SALT + r).encode('utf-8')).digest()[:8], 'big') % 2}"
                  for r in unique}
        return np.array([groups[r] for r in room]), {
            "kind": "simulated_groups_not_buildings", "source": "sealed training-support physical-room ID only",
            "reason": "no authenticated real building map supplied",
            "routing": "uint64 big-endian of first 8 bytes SHA256(UTF8(salt + physical_room_id)) modulo 2",
            "salt": GROUP_SALT, "prefix": "sim_", "planned_group_ids": ["sim_0", "sim_1"],
            "label_use_for_assignment": False,
        }
    blob = read_blob(authorized(metadata))
    require(valid_sha(expected_sha) and sha(blob) == expected_sha, "certified group metadata digest mismatch")
    doc = json.loads(blob)
    require(doc.get("schema") == "hcis_e6_room_groups_v1" and doc.get("dataset") == dataset
            and doc.get("source_kind") == "certified_room_to_building_metadata",
            "unsupported certified room group metadata")
    groups = doc["room_to_group"]
    require(all(r in groups and isinstance(groups[r], str) and groups[r].strip() for r in unique),
            "certified mapping does not cover every matched support room")
    return np.array(["meta_" + sha(groups[r].encode("utf-8")) for r in room]), {
        "kind": "certified_building_map", "source_path": str(metadata), "source_sha256": expected_sha,
        "routing": "lookup certified group by physical_room_id then use 'meta_' + SHA256(UTF8(group))",
        "label_use_for_assignment": False,
    }


def accuracy(hit, y, a, base, classes):
    mass = np.bincount(y, a, minlength=classes)
    acc_c = np.bincount(y, a * hit, minlength=classes) / mass
    base_acc, novel_acc = float(acc_c[:base].mean()), float(acc_c[base:].mean())
    return {"class_room_balanced_accuracy": float(a @ hit), "point_accuracy": float(hit.mean()),
            "base_balanced_accuracy": base_acc, "novel_balanced_accuracy": novel_acc,
            "balanced_accuracy_hmean_not_iou":
            2.0 * base_acc * novel_acc / (base_acc + novel_acc) if base_acc + novel_acc > 0 else 0.0}


def nll(scores, y, a):
    shifted = scores - scores.max(axis=1, keepdims=True)
    return float(a @ (np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]))


def measure(scores, y, a, base, classes):
    target = scores[np.arange(len(y)), y]
    other = scores.copy()
    other[np.arange(len(y)), y] = -np.inf
    return {**accuracy(scores.argmax(axis=1) == y, y, a, base, classes),
            "class_room_balanced_nll_T1": nll(scores, y, a),
            "balanced_true_minus_best_other_raw_margin": float(a @ (target - other.max(axis=1)))}


def measure_classwise(global_scores, local_scores, mixed_scores, available, y, a, base, classes):
    target_available = available[np.arange(len(y)), y]
    require(np.all(np.isfinite(local_scores[available])) and np.all(np.isneginf(local_scores[~available]))
            and np.isfinite(mixed_scores).all(), "invalid mask or incomplete classwise OOF scores")
    local_pred = np.where(available.any(axis=1), local_scores.argmax(axis=1), -1)
    masked = accuracy(local_pred == y, y, a, base, classes)
    masked["class_room_balanced_nll_T1"] = nll(local_scores, y, a) if target_available.all() else None
    masked["full_nll_status"] = "finite" if target_available.all() else "infinite_under_hard_missing_class_mask"
    joint = {"global": measure(global_scores, y, a, base, classes), "local_masked": masked,
             "classwise_stats_blend": measure(mixed_scores, y, a, base, classes)}
    covered_mass = float(a[target_available].sum())
    for arm, scores in (("global", global_scores), ("local_masked", local_scores),
                        ("classwise_stats_blend", mixed_scores)):
        joint[arm]["nll_T1_on_local_target_covered_rows"] = (
            nll(scores[target_available], y[target_available], a[target_available] / covered_mass)
            if covered_mass > 0 else None)
    return {"oof": joint, "local_mask_coverage": {
                "target_covered_points": int(target_available.sum()),
                "target_missing_points_counted_as_wrong_for_local": int((~target_available).sum()),
                "local_abstained_points_no_classes": int(np.count_nonzero(local_pred < 0)),
                "balanced_target_coverage": covered_mass,
                "base_balanced_target_coverage": float(a[(y < base) & target_available].sum() / a[y < base].sum()),
                "novel_balanced_target_coverage": float(a[(y >= base) & target_available].sum() / a[y >= base].sum())},
            "blend_minus_global": {k: v - joint["global"][k]
                if v is not None and joint["global"][k] is not None else None
                for k, v in joint["classwise_stats_blend"].items()},
            "blend_prediction_disagreements_vs_global": int(np.count_nonzero(
                mixed_scores.argmax(axis=1) != global_scores.argmax(axis=1)))}


def make_folds(y, room, group, classes):
    folds = []
    for held in np.unique(room):
        test = room == held
        g = str(group[test][0])
        require(np.all(group[test] == g), "a physical room cannot span groups")
        local = ~test & (group == g)
        missing = np.flatnonzero(np.bincount(y[local], minlength=classes) == 0).tolist()
        folds.append((test, local, g, missing))
    return folds


def group_coverage(y, room, group, classes, folds, planned=()):
    out = {}
    for g in sorted(set(group.tolist()) | set(planned)):
        mask = group == g
        _, _, rc = room_counts(y[mask], room[mask], classes)
        held = [(test, missing) for test, _, fg, missing in folds if g == fg]
        out[g] = {"rooms": len(np.unique(room[mask])), "points": int(mask.sum()),
                  "classes_covered": int((rc > 0).sum()), "min_rooms_per_class": int(rc.min()),
                  "missing_local_full_fit_classes": np.flatnonzero(rc == 0).tolist(),
                  "oof_folds_with_global_fallback": sum(bool(missing) for _, missing in held),
                  "oof_points_with_global_fallback": sum(int(test.sum()) for test, missing in held if missing),
                  "oof_folds_non_fallback": sum(not missing for _, missing in held)}
    return out


def evaluate_backbone(name, x, y, room, group, coverage, folds, a, base, classes, include_classwise):
    global_stats = stats(x, y, room, classes)
    wg, fit = solve(global_stats)
    global_key = name + "__global"
    candidates = {global_key: wg}
    by_group = {}
    for g, counts in coverage.items():
        if counts["missing_local_full_fit_classes"]:
            by_group[g] = {"status": "fallback_global_missing_local_classes",
                           "local": global_key, "stats_blend": global_key}
            continue
        use = group == g
        local = stats(x[use], y[use], room[use], classes)
        wl, local_fit = solve(local)
        wb, blend_fit = solve(blend(global_stats, local))
        keys = {"local": name + "__local__" + g, "stats_blend": name + "__stats_blend__" + g}
        candidates.update({keys["local"]: wl, keys["stats_blend"]: wb})
        by_group[g] = {**keys, "status": "fit", "local_fit": local_fit, "stats_blend_fit": blend_fit}

    oof = {arm: np.full((len(y), classes), np.nan) for arm in ARMS}
    alternate = np.zeros(len(y), dtype=bool)
    if include_classwise:
        masked_scores = np.full((len(y), classes), -np.inf)
        mixed_scores = np.full((len(y), classes), np.nan)
        available = np.zeros((len(y), classes), dtype=bool)

    for test, local, _, missing in folds:
        train = ~test
        train_data = (x[train], y[train], room[train])
        local_data = (x[local], y[local], room[local])
        train_st = stats(*train_data, classes)
        w, _ = solve(train_st)
        oof["global"][test] = raw = x[test] @ w
        local_st = None
        if missing:
            oof["local"][test] = oof["stats_blend"][test] = raw
        else:
            local_st = stats(*local_data, classes)
            oof["local"][test] = x[test] @ solve(local_st)[0]
            oof["stats_blend"][test] = x[test] @ solve(blend(train_st, local_st))[0]
            alternate[test] = True
        if include_classwise:
            mixed_st, masked_st, present = classwise_stats(train_data, local_data, train_st, classes,
                                                          local_stats=local_st)
            require(np.flatnonzero(~present).tolist() == missing, "inconsistent training coverage")
            mixed_scores[test] = raw if masked_st is None else x[test] @ solve(mixed_st)[0]
            if masked_st is not None:
                available[test] = present
                masked_scores[test] = np.where(present, x[test] @ solve(masked_st)[0], -np.inf)
    require(all(np.isfinite(s).all() for s in oof.values()), "incomplete room OOF scores")
    metrics = {arm: measure(s, y, a, base, classes) for arm, s in oof.items()}
    personal = {arm: {"prediction_disagreements_vs_global": int(np.count_nonzero(
        oof[arm].argmax(axis=1) != oof["global"].argmax(axis=1))),
        "delta_balanced_accuracy_vs_global": metrics[arm]["class_room_balanced_accuracy"] -
        metrics["global"]["class_room_balanced_accuracy"],
        "delta_balanced_nll_vs_global": metrics[arm]["class_room_balanced_nll_T1"] -
        metrics["global"]["class_room_balanced_nll_T1"]} for arm in ARMS[1:]}
    detail = {"fisher": fisher(x, y, a, classes), "oof": metrics, "personalization_vs_global": personal,
              "personalization_oof_status": "evaluated_non_fallback_folds" if alternate.any() else "all_global_fallback",
              "personalization_oof_non_fallback_points": int(alternate.sum()), "candidate_routing": {
                  "global": global_key, "unknown_group": global_key, "groups": by_group, "global_fit": fit}}
    if include_classwise:
        classwise = measure_classwise(oof["global"], masked_scores, mixed_scores, available, y, a, base, classes)
        classwise["candidate_routing"] = {"global": global_key, "unknown_group": global_key, "groups": {}}
        all_data = (x, y, room)
        for g in coverage:
            use = group == g
            mixed_st, local_st, present = classwise_stats(all_data, (x[use], y[use], room[use]),
                                                           global_stats, classes)
            row = {"global_only_classes": np.flatnonzero(~present).tolist()}
            if local_st is None:
                row.update(status="fallback_global_no_local_evidence", classwise_stats_blend=global_key)
            else:
                key = name + "__classwise_stats_blend__" + g
                candidates[key], fit_info = solve(mixed_st)
                row.update(status="fit_full_K", classwise_stats_blend=key, fit=fit_info)
            classwise["candidate_routing"]["groups"][g] = row
        detail["classwise_personalization"] = classwise
    return detail, candidates


def run(banks, registration, group_metadata=None, group_sha=None, include_classwise=False):
    k, base = registration["classes"], registration["num_base"]
    x, y, room, pairing = align(banks, k)
    result = {"registration": registration, "pairing": pairing,
              "scope": "paired training-support readout diagnostic, not query generalization or causal attribution",
              "readout": {"schema": "raw_frozen_linear_v1", "score": "X @ W", "ridge_relative": REL,
                          "weights": "a_i = 1 / (K * R_{y_i} * n_{y_i,r_i}); recomputed on each fit subset",
                          "G": "X.T @ diag(a) @ X", "H": "X.T @ diag(a) @ onehot(y)",
                          "W": "solve(G + (ridge_relative * trace(G) / D) I, H)",
                          "preprocess": "raw features; FP64 solve; no center/normalization/intercept",
                          "temperature": 1.0, "alpha": 1.0, "source_head_used": False,
                          "fit_rule": "fixed settings; no per-backbone tuning; argmax over base-first vocabulary"},
              "holdout": {"design": "leave_one_physical_room_out; all scans of that room held out",
                          "required_global_training_rooms_per_class": 1,
                          "encoder_unseen_not_claimed": True, "query_gt_loaded": False},
              "fisher_definition": {"population": "all matched support rows; same SGCA class-room weights",
                  "mu_c": "sum_{i:y_i=c} a_i x_i / sum_{i:y_i=c} a_i", "mu": "mean_c mu_c",
                  "between_trace": "mean_c ||mu_c - mu||_2^2",
                  "within_trace": "sum_i a_i ||x_i - mu_{y_i}||_2^2",
                  "ratio": "between_trace / within_trace; null for zero within_trace",
                  "note": "trace-based linear separation proxy, not generalized eigenvalue or query metric"}}
    _, _, rc = room_counts(y, room, k)
    result["holdout"]["min_matched_rooms_per_class"] = int(rc.min())
    if not np.all(rc > 0):
        result.update(status="not_run", reason="paired_intersection_missing_classes",
                      missing_classes=np.flatnonzero(rc == 0).tolist())
        return result, {}
    a = weights(y, room, k)
    if not np.all(rc >= 2):
        result.update(status="fisher_only", reason="strict_room_holdout_would_lose_class_coverage",
                      classes_with_fewer_than_two_rooms=np.flatnonzero(rc < 2).tolist(),
                      backbones={name: {"fisher": fisher(z, y, a, k)} for name, z in x.items()})
        return result, {}
    group, provenance = load_groups(room, registration["dataset"], group_metadata, group_sha)
    folds = make_folds(y, room, group, k)
    coverage = group_coverage(y, room, group, k, folds, provenance.get("planned_group_ids", ()))
    result["holdout"].update(folds=len(folds), point_rows=len(y), train_test_room_overlap=0,
                             same_folds_all_backbones=True, test_weighting="global intersection class-room balance")
    result["personalization"] = {"group_provenance": provenance, "group_coverage": coverage,
        "eta": ETA, "stats_blend": "(1-eta) * (G_global,H_global) + eta * (G_local,H_local); solve once",
        "fallback": "local and blend both use global when local training lacks any class; no zero-padding; "
                    "unknown group uses global", "strict_full_K_checked_per_group_and_fold": True}
    if include_classwise:
        full_pairs = k * len(folds)
        global_only_pairs = sum(len(missing) for _, _, _, missing in folds)
        result["personalization"]["classwise_variant"] = {
            "tau": TAU, "tuned": False, "same_label_free_groups_as_strict_variant": True,
            "statistics": "G_c and h_c are means over rooms containing c of the within-(room,c) moments",
            "classwise_stats_blend": "if local training contains c, use (1-tau) global + tau local G_c/h_c; "
                                     "otherwise use global for that c; average G_c uniformly over full K, "
                                     "form H column c as mixed h_c / K, then solve one shared system",
            "missing_class_fallback_scope": "only statistics for the absent class fall back; all columns still depend on shared G",
            "local_masked": "fit with equal mass only on locally present training classes; mask absent scores to -inf; "
                            "unsupported targets count as wrong; no classes means abstain; diagnostic only, no export",
            "fold_class_pairs_with_local_evidence": full_pairs - global_only_pairs,
            "fold_class_pairs_global_statistics_only": global_only_pairs,
            "holdout_policy": "each arm excludes the whole held room before computing class moments or availability"}
    result["backbones"] = {}
    candidates = {}
    for name, z in x.items():
        detail, ws = evaluate_backbone(name, z, y, room, group, coverage, folds, a, base, k, include_classwise)
        result["backbones"][name] = detail
        candidates.update(ws)
    if "dual" in x and "hop3d" in x:
        dual, hop = (result["backbones"][m] for m in ("dual", "hop3d"))
        result["paired_delta_dual_minus_hop3d"] = {"global_oof": {
            m: v - hop["oof"]["global"][m] for m, v in dual["oof"]["global"].items()},
            "fisher_ratio": (dual["fisher"]["between_over_within"] - hop["fisher"]["between_over_within"]
                             if all(q["fisher"]["between_over_within"] is not None for q in (dual, hop)) else None)}
    result["status"] = "complete"
    return result, candidates


def phase1_config_evidence(blob):
    def fields(node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            return {item.arg: item.value for item in node.keywords}
        return {}

    def strings(mapping, keys):
        return {k: mapping[k].value for k in keys if isinstance(mapping.get(k), ast.Constant)}

    top = {stmt.targets[0].id: stmt.value for stmt in ast.parse(blob).body
           if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)}
    model, data = fields(top.get("model")), fields(top.get("data"))
    return {**strings(top, ("dataset_type", "data_root")),
            "model": strings(model, ("type", "num_classes", "backbone_out_channels")),
            "backbone": strings(fields(model.get("backbone")), ("type",)),
            "data": {s: strings(fields(data.get(s)), ("type", "split", "data_root")) for s in ("train", "val", "test")}}


def phase1_gap(dataset):
    if dataset != "sc200":
        return {"status": "not_run", "reason": "no authenticated same-support Phase1 bank; "
                "original ScanNet++ Phase1 checkpoint path not confirmed within access boundary"}
    cfg, ckpt = PHASE1_SC200 / "config.py", PHASE1_SC200 / "model/model_best.pth"
    files = {"config": str(cfg), "checkpoint": str(ckpt)}
    if cfg.is_file() and not cfg.is_symlink():
        raw = read_blob(authorized(cfg))
        declarations = phase1_config_evidence(raw)
        files["config_sha256"] = sha(raw)
        files["static_config_declarations"] = declarations
        files["static_config_num_classes"] = declarations["model"].get("num_classes")
    if ckpt.is_file() and not ckpt.is_symlink() and ckpt.resolve().is_relative_to(USER_ROOT):
        files["checkpoint_bytes_from_stat_only"] = ckpt.stat().st_size
    return {"status": "not_run", "reason": "no certified Phase1 features for the same authorized support points",
            "evidence": files, "source_logits_used": False, "checkpoint_tensors_loaded": False,
            "historical_checkpoint_substitute": False, "full_task_head_required_for_this_linear_comparison": False,
            "exact_extraction_prerequisites": [
                "resolve and verify original model config, checkpoint, source tree and the relative dataset alias before extraction",
                "bind original authorized train-support registration, dataset vocabulary and raw-row mapping; do not use BaseTrain labels as task labels",
                "verify frozen eval-mode 256-D feature hook and preprocessing/index round-trip; no novel source-head initialization",
                "seal feature-only support with same registration digests, then take the exact point intersection before any readout fit"]}


def save_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


def selftest():
    rng = np.random.default_rng(20261130)
    y = np.tile(np.repeat(np.arange(6, dtype=np.int64), 3), 8)
    room = np.repeat(np.array([f"synthetic_room_{i:02d}" for i in range(8)]), 18)
    scene = np.char.add(room, "_scan")
    p = np.tile(np.arange(18, dtype=np.int64), 8)
    proto = rng.standard_normal((6, D))
    broad = proto[y] + rng.standard_normal((len(y), D)) * 1.3
    narrow = proto[y] + rng.standard_normal((len(y), D)) * 0.45

    def bank(x, ix, labels=y):
        return {"feat": x[ix], "label": labels[ix], "room": room[ix], "scene": scene[ix], "point_id": p[ix]}

    reg = {"dataset": "synthetic", "shot": 5, "regis": 1, "classes": 6, "num_base": 2}
    ids, reorder = np.arange(len(y)), rng.permutation(len(y))
    noisy_y = y.copy()
    noisy_y[0] = 1
    ref, noisy = bank(narrow, ids), bank(broad, reorder[reorder != 1], noisy_y)
    _, _, _, check = align({"fixture_a": ref, "fixture_b": noisy}, 6)
    require(check["matched_rows"] == len(y) - 2 and
            check["pairwise"]["fixture_a__fixture_b"]["same_scene_point_id_discordant_label"] == 1 and
            [check["by_backbone"][n]["discarded_rows"] for n in ("fixture_a", "fixture_b")] == [2, 1],
            "pairing regression")
    full, w = run({"fixture_a": ref, "fixture_b": bank(broad, reorder)}, reg, include_classwise=True)
    require(full["status"] == "complete" and full["pairing"]["matched_rows"] == len(y) and
            full["backbones"]["fixture_a"]["fisher"]["between_over_within"] >
            full["backbones"]["fixture_b"]["fisher"]["between_over_within"] and
            all(m["personalization_oof_non_fallback_points"] > 0 for m in full["backbones"].values()) and
            len(w) > 2, "synthetic complete-coverage/fisher regression")
    grp, _ = load_groups(room, "synthetic", None, None)
    keep = ids[~((grp == grp[0]) & ((y == 0) | ((y == 1) & (room != room[0]))))]
    fallback, fw = run({"fixture_a": bank(narrow, keep), "fixture_b": bank(broad, keep[::-1])}, reg,
                       include_classwise=True)
    require(fallback["status"] == "complete" and any(
        r["oof_points_with_global_fallback"] for r in fallback["personalization"]["group_coverage"].values()) and
        all(len(m["candidate_routing"]["groups"]) == 2 and any(
            g["local"] == m["candidate_routing"]["global"] == g["stats_blend"]
            for g in m["candidate_routing"]["groups"].values()) for m in fallback["backbones"].values()),
        "missing-class fallback regression")
    classwise = fallback["backbones"]["fixture_a"]["classwise_personalization"]
    require(classwise["local_mask_coverage"]["target_missing_points_counted_as_wrong_for_local"] > 0
            and classwise["oof"]["local_masked"]["class_room_balanced_nll_T1"] is None
            and classwise["oof"]["local_masked"]["nll_T1_on_local_target_covered_rows"] is not None
            and len(fw) > 2, "class-wise global fallback or hard-mask metric regression")
    tx, ty, tr = np.array([[2., 0.], [4., 0.], [0., 2.], [0., 4.]]), np.array([0, 0, 1, 1]), np.array(list("abcd"))
    toy_global = stats(tx, ty, tr, 2)
    g_data, l_data = (tx, ty, tr), (tx[:1], ty[:1], tr[:1])
    (mg, mh), (lg, lh), present = classwise_stats(g_data, l_data, toy_global, 2)
    require(present.tolist() == [True, False] and np.array_equal(mg, np.diag([3.5, 5.0]))
            and np.array_equal(mh, np.diag([1.25, 1.5])) and np.array_equal(lg, np.diag([4., 0.]))
            and np.array_equal(lh, np.diag([2., 0.])), "analytical per-class moments regression")
    no_local = classwise_stats(g_data, (tx[:0], ty[:0], tr[:0]), toy_global, 2)
    require(no_local[0] is toy_global and no_local[1] is None and not no_local[2].any()
            and classwise_stats(g_data, l_data, toy_global, 2, tau=0.)[0] is toy_global,
            "empty-local or tau=0 must fall back to the exact global statistics")
    nofold_ids = ids[(y != 0) | (room == room[0])]
    nofold, nw = run({"fixture_a": bank(narrow, nofold_ids), "fixture_b": bank(broad, nofold_ids[::-1])}, reg)
    require(nofold["status"] == "fisher_only" and not nw, "strict global fold coverage regression")
    w0 = w["fixture_a__global"]
    require(w0.shape == (D, 6) and w0.dtype == np.float64 and np.allclose(
        (narrow[:15] @ w0).mean(axis=0), narrow[:15].mean(axis=0) @ w0, rtol=1e-12, atol=1e-12),
        "frozen forward shape/linearity regression")
    a, b = stats(narrow, y, room, 6), stats(broad, y, room, 6)
    require(all(np.array_equal(z, g) for z, g in zip(blend(a, b, 0), a)) and
            all(np.array_equal(z, l) for z, l in zip(blend(a, b, 1), b)), "blend endpoint regression")
    return {"schema": "hcis_e6_synthetic_v1", "synthetic_only": True, "seed": 20261130,
            "permuted_with_discards": check, "full_coverage": full, "missing_local_class": fallback,
            "strict_global_holdout_block": nofold, "candidate_count_complete": len(w),
            "candidate_count_missing_local_class": len(fw), "selftest": "passed"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_subparsers(dest="mode", required=True)
    syn = mode.add_parser("selftest")
    syn.add_argument("--json", type=Path)
    real = mode.add_parser("real")
    real.add_argument("--dataset", choices=("sc200", "scpp"), default="sc200")
    real.add_argument("--shot", choices=(1, 5), type=int, default=5)
    real.add_argument("--regis", choices=range(1, 6), type=int, default=1)
    real.add_argument("--seed", type=int, default=20261106)
    for name in ("dual", "hop3d", "phase1"):
        real.add_argument("--" + name, type=Path)
        real.add_argument("--" + name + "-model-sha256")
    real.add_argument("--group-metadata", type=Path)
    real.add_argument("--group-metadata-sha256")
    real.add_argument("--classwise", action="store_true", help="also evaluate fixed-tau per-class group pooling")
    real.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    require(sys.flags.isolated and sys.flags.dont_write_bytecode, "run with python -I -B")
    if args.mode == "selftest":
        result = selftest()
        if args.json:
            save_json(args.json, result)
        print("E6 synthetic selftest: passed")
        return

    stage = Path(__file__).resolve().parent
    require(stage.parent == USER_ROOT and stage.name.startswith("hcis_e6_") and
            stage.stat().st_uid == os.getuid() and stage.stat().st_mode & 0o077 == 0,
            "real run requires an owned private hcis_e6_* stage under the user root")
    out = args.out.resolve()
    require(out.parent == stage and not out.exists(), "real output must be a fresh direct child of this stage")
    k = {"sc200": 57, "scpp": 30}[args.dataset]
    r1 = (args.dataset, args.shot, args.regis, args.seed) == ("sc200", 5, 1, 20261106)
    require(bool(args.group_metadata) == bool(args.group_metadata_sha256), "metadata and its SHA must be supplied together")
    banks, evidence, registration = {}, {}, None
    started = time.monotonic()
    for name, default in (("dual", DUAL_R1), ("hop3d", HOP_R1), ("phase1", None)):
        path, expected = getattr(args, name), getattr(args, name + "_model_sha256")
        if name == "phase1" and path is None:
            require(expected is None, "Phase1 model digest without support bank")
            continue
        if r1 and name in MODEL_R1:
            path, expected = path or default, expected or MODEL_R1[name]
        require(path is not None and valid_sha(expected), "explicit support bank and authenticated model-state SHA required")
        banks[name], evidence[name], reg = load_support(path, args.dataset, args.shot, args.regis, args.seed, k, expected)
        require(registration is None or registration == reg, "backbones do not share the same support registration")
        registration = reg
    require(len({e["model_state_sha256"] for e in evidence.values()}) == len(evidence) and
            len({e["checkpoint_sha256"] for e in evidence.values()}) == len(evidence),
            "two model names resolve to the same backbone or checkpoint")
    result, ws = run(banks, registration, args.group_metadata, args.group_metadata_sha256, args.classwise)
    result.update(schema="hcis_e6_support_attribution_v1", source_evidence=evidence,
                  phase1={"status": "paired_support_available"} if "phase1" in banks else phase1_gap(args.dataset),
                  runtime={"python": sys.version.split()[0], "numpy": np.__version__, "numpy_allow_pickle": False,
                           "isolated_no_bytecode": True, "blas_threads_requested": 2, "device": "cpu",
                           "script_sha256": sha(Path(__file__).read_bytes()), "seconds": time.monotonic() - started,
                           "raw_support_rows_exported": False, "query_data_read": False})
    out.mkdir(mode=0o700)
    if ws:
        candidate_path = out / "e6_candidates.npz"
        require(all(w.shape == (D, k) and w.dtype == np.float64 and np.isfinite(w).all() for w in ws.values()),
                "candidate does not match frozen linear interface")
        with candidate_path.open("xb") as f:
            np.savez(f, **ws)
        with np.load(candidate_path, allow_pickle=False) as z:
            require(set(z.files) == set(ws) and all(np.array_equal(z[n], w) for n, w in ws.items()),
                    "candidate roundtrip changed")
        result["candidate_archive"] = {"server_path": str(candidate_path), "sha256": sha(candidate_path.read_bytes()),
            "state": "full_matched_support_fit_not_OOF", "forward": "unchanged frozen feature hook -> X @ W",
            "shape": [D, k], "dtype": "float64", "keys": sorted(ws), "temperature": 1.0, "alpha": 1.0,
            "class_binding": "base-first local task columns; require matching backbone state and registration",
            "backbone_model_sha256": {n: e["model_state_sha256"] for n, e in evidence.items()}}
    save_json(out / "e6_summary.json", result)
    print(json.dumps({"status": result["status"], "matched_rows": result["pairing"]["matched_rows"],
                      "backbones": sorted(banks), "out": str(out), "candidate_count": len(ws)}))


if __name__ == "__main__":
    main()
