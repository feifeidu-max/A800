#!/usr/bin/env python3
"""CPU-only budget-bound C anchor builder.

Inputs are the completed budget adapter, its current registration masks, and
completed strict semantic/instance evidence. No original geometry or GT is read.
The output is a new adapter_root/derived_banks/<registration> directory.
"""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys

import numpy as np


NUM_BASE = 12
SCENE_CLASS_CAP = 4096
TEACHER_SCHEMA = "pdcat_strict_regionplc_v1"
BANK_SCHEMA = "pdcat_budget_anchor_bank_v1"
REGISTRATION = re.compile(r"(sc200|scpp)_k(1|5)_r([1-5])\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest_json(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def relative(value):
    require(isinstance(value, str) and value and "\\" not in value and "\x00" not in value,
            "invalid relative path")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    require(not posix.is_absolute() and not windows.is_absolute() and not windows.drive and
            all(p not in ("", ".", "..") for p in value.split("/")) and str(posix) == value,
            "noncanonical or escaping relative path: " + value)
    return value


def inside(root, value):
    value = relative(value)
    root = Path(root).resolve(strict=True)
    path = root / value
    resolved = path.resolve(strict=True)
    require(resolved != root and root in resolved.parents and path == resolved and resolved.is_file(),
            "missing, linked, or escaping input: " + str(path))
    return resolved


def signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class Inputs:
    """Hash actual bytes, reject changes across reads, and recheck before commit."""
    def __init__(self):
        self.seen = {}

    def open(self, path, expected=None):
        path = Path(path)
        if expected is not None:
            require(valid_sha(expected), "invalid expected SHA-256: " + str(path))
        stream = path.open("rb")
        try:
            before = signature(os.fstat(stream.fileno()))
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
            sha = h.hexdigest()
            after = signature(os.fstat(stream.fileno()))
            require(before == after == signature(path.stat()), "input changed while reading: " + str(path))
            require(expected is None or sha == expected, "SHA-256 mismatch: " + str(path))
            require(path not in self.seen or self.seen[path] == (sha, before),
                    "input changed between reads: " + str(path))
            self.seen[path] = (sha, before)
            stream.seek(0)
            return stream
        except Exception:
            stream.close()
            raise

    def read_json(self, path, expected=None):
        with self.open(path, expected) as stream:
            value = json.load(stream)
        require(isinstance(value, dict), "expected JSON object: " + str(path))
        return value

    def array(self, path, expected):
        with self.open(path, expected) as stream:
            result = np.load(stream, allow_pickle=False)
        require(isinstance(result, np.ndarray), "expected NPY: " + str(path))
        return result

    def npz(self, path, expected, names, exact=False):
        with self.open(path, expected) as stream:
            with np.load(stream, allow_pickle=False) as data:
                require(set(data.files) == set(names) if exact else set(names) <= set(data.files),
                        "invalid NPZ fields: " + str(path))
                return {name: data[name] for name in names}

    def recheck(self):
        for path, (sha, old_signature) in list(self.seen.items()):
            require(signature(path.stat()) == old_signature, "input changed before commit: " + str(path))
            with self.open(path, sha):
                pass


def assemble_known_gt(base, masks):
    require(isinstance(base, np.ndarray) and base.ndim == 1 and
            np.issubdtype(base.dtype, np.signedinteger) and
            np.all((base >= -1) & (base < NUM_BASE)), "invalid base-only labels")
    known = base.astype(np.int16, copy=True)
    for cls, mask in masks:
        require(type(cls) is int and cls >= NUM_BASE and isinstance(mask, np.ndarray) and
                mask.dtype == np.bool_ and mask.shape == base.shape, "invalid support mask")
        require(not np.any(mask & (known != -1)), "support mask overlap with base or another support class")
        known[mask] = cls
    return known


def pava_fit(scores, correct):
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    require(scores.ndim == correct.ndim == 1 and len(scores) == len(correct) and len(scores) > 0 and
            np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)) and
            np.all((correct == 0) | (correct == 1)), "invalid isotonic data")
    x, inverse, weights = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=correct, minlength=len(x))
    starts, ends, totals, counts = [], [], [], []
    for i in range(len(x)):
        starts.append(i)
        ends.append(i + 1)
        totals.append(float(sums[i]))
        counts.append(int(weights[i]))
        while len(starts) > 1 and totals[-2] / counts[-2] > totals[-1] / counts[-1]:
            ends[-2] = ends[-1]
            totals[-2] += totals[-1]
            counts[-2] += counts[-1]
            starts.pop(); ends.pop(); totals.pop(); counts.pop()
    y = np.empty(len(x), dtype=np.float64)
    for start, end, total, count in zip(starts, ends, totals, counts):
        y[start:end] = total / count
    if len(x) > 2:
        keep = np.r_[True, (y[1:-1] != y[:-2]) | (y[1:-1] != y[2:]), True]
        x, y = x[keep], y[keep]
    return {"x": x.tolist(), "y": y.tolist(), "interpolation": "linear_clip"}


def pava_apply(model, scores):
    return np.interp(np.asarray(scores, dtype=np.float64), model["x"], model["y"])


def fit_class(scores, correct, groups):
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.bool_)
    groups = np.asarray(groups)
    require(scores.ndim == correct.ndim == groups.ndim == 1 and
            len(scores) == len(correct) == len(groups) and np.isfinite(scores).all() and
            np.all((scores >= 0) & (scores <= 1)), "invalid per-class calibration data")
    positive_scenes = len(np.unique(groups[correct]))
    negative_scenes = len(np.unique(groups[~correct]))
    result = dict(domain="raw", threshold=.8, model=None, fallback_reason=None,
                  known_count=int(len(scores)), positive_count=int(correct.sum()),
                  negative_count=int((~correct).sum()), scene_count=int(len(np.unique(groups))),
                  positive_scene_count=positive_scenes, negative_scene_count=negative_scenes, oof=None)
    if len(scores) < 50:
        result["fallback_reason"] = "fewer_than_50_known"
    elif not correct.any() or correct.all():
        result["fallback_reason"] = "missing_positive_or_negative"
    elif positive_scenes < 2 or negative_scenes < 2:
        result["fallback_reason"] = "insufficient_independent_scenes"
    else:
        oof = np.empty(len(scores), dtype=np.float64)
        folds = []
        for group in np.unique(groups):
            train = groups != group
            held = ~train
            require(correct[train].any() and (~correct[train]).any(), "degenerate leave-one-scene-out fold")
            oof[held] = pava_apply(pava_fit(scores[train], correct[train]), scores[held])
            folds.append(dict(scene=str(group), train_count=int(train.sum()), held_count=int(held.sum()),
                              train_positives=int(correct[train].sum()),
                              train_negatives=int((~correct[train]).sum())))
        curve, chosen = [], None
        for i in range(1, 20):
            threshold = i / 20.0
            selected = oof >= threshold
            count = int(selected.sum())
            precision = float(correct[selected].mean()) if count else None
            curve.append(dict(threshold=threshold, count=count, precision=precision))
            if chosen is None and count >= 20 and precision >= .55:
                chosen = curve[-1]
        result["oof"] = dict(folds=folds, grid=curve,
                             selected_count=chosen["count"] if chosen else 0,
                             selected_precision=chosen["precision"] if chosen else None)
        if chosen is None:
            result["fallback_reason"] = "no_oof_grid_point_qualifies"
        else:
            result.update(domain="calibrated", threshold=chosen["threshold"],
                          model=pava_fit(scores, correct), fallback_reason=None)
    return result


def semantic_thresholds(prob, margin):
    prob, margin = np.asarray(prob, dtype=np.float64), np.asarray(margin, dtype=np.float64)
    require(prob.ndim == margin.ndim == 1 and len(prob) == len(margin), "invalid semantic calibration data")
    if not len(prob):
        return dict(min_prob=.5, min_margin=.1, source="historical_fallback", correct_count=0)
    return dict(min_prob=float(np.quantile(prob, .1)), min_margin=float(np.quantile(margin, .1)),
                source="correct_agreement_q10", correct_count=int(len(prob)))


def scene_class_topk(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    require(labels.ndim == scores.ndim == 1 and len(labels) == len(scores) and
            np.isfinite(scores).all(), "invalid scene-class candidates")
    selected = np.zeros(len(labels), dtype=np.bool_)
    for cls in np.unique(labels):
        indices = np.flatnonzero(labels == cls)
        order = np.argsort(-scores[indices], kind="mergesort")
        selected[indices[order[:SCENE_CLASS_CAP]]] = True
    return selected


def validate_source_provenance(instance, inputs, geometry_name, dataset, adapter_sha, ds):
    source_path = instance.get("source_manifest")
    source_sha = instance.get("source_manifest_sha256")
    source = instance.get("source_provenance")
    require(isinstance(source_path, str) and source_path and valid_sha(source_sha) and isinstance(source, dict),
            "missing instance source manifest and provenance")
    path = Path(source_path)
    require(path.is_absolute() and path.suffix.lower() == ".json", "invalid source manifest path")
    path_name = os.path.normcase(os.path.abspath(str(path)))
    require(os.path.commonpath([path_name, geometry_name]) != geometry_name,
            "source manifest may not be under original geometry")
    require(path.resolve(strict=True) == path and path.is_file(), "missing or linked source manifest")
    require(inputs.read_json(path, source_sha) == source, "embedded source provenance differs from source manifest")
    require(source.get("schema") == "pdcat_instance_source_manifest_v1" and source.get("complete") is True and
            source.get("source_kind") == "derived_raw_prediction" and source.get("dataset") == dataset and
            source.get("adapter_sha256") == adapter_sha and source.get("class_space") == "basefirst" and
            source.get("class_names") == ds["classes"] and
            source.get("official_class_table_sha256") == ds.get("official_class_table_sha256") and
            valid_sha(source.get("official_class_table_sha256")) and
            isinstance(source.get("producer_path"), str) and source["producer_path"] and
            valid_sha(source.get("producer_sha256")), "invalid source manifest identity")
    proof = source.get("source_provenance")
    require(isinstance(proof, dict) and
            proof.get("artifact_kind") == "CPU_reprojection_of_annotation_free_predictions" and
            proof.get("support_inputs_used") is False and proof.get("gt_inputs_used") is False and
            isinstance(proof.get("scope"), str) and proof["scope"] and
            isinstance(proof.get("limitation"), str) and proof["limitation"],
            "missing CPU reprojection no-support/no-GT declaration or limitation")
    def reference(item):
        return (isinstance(item, dict) and isinstance(item.get("path"), str) and bool(item["path"]) and
                valid_sha(item.get("sha256")))
    refs = proof.get("producer_source_hashes")
    require(isinstance(refs, list) and refs and all(reference(item) for item in refs) and
            reference(proof.get("map_hash")) and reference(proof.get("candidate_config_hash")) and
            "historical_run_config" in proof and
            (proof["historical_run_config"] is None or reference(proof["historical_run_config"])),
            "missing producer, map, or candidate configuration hashes")
    require(isinstance(source.get("files"), dict) and isinstance(source.get("predictions"), dict) and
            isinstance(source.get("source_status"), dict) and
            isinstance(source.get("unavailable_parent_scenes"), list), "missing source scene provenance")
    return source


def load_context(args, inputs):
    match = REGISTRATION.fullmatch(args.registration or "")
    require(match is not None, "invalid registration name")
    dataset, shot, fold = match.group(1), int(match.group(2)), int(match.group(3))
    adapter_path = Path(args.adapter).resolve(strict=True)
    require(adapter_path.name == "adapter.json" and adapter_path.is_file(), "adapter.json is required")
    root = adapter_path.parent
    adapter = inputs.read_json(adapter_path)
    adapter_sha = inputs.seen[adapter_path][0]
    require(adapter.get("schema") == "pdcat_budget_adapter_v1" and adapter.get("complete") is True,
            "budget adapter is incomplete")
    ds = adapter["datasets"][dataset]
    base_names, novel_names, classes = ds["base_names"], ds["novel_names"], ds["classes"]
    require(isinstance(base_names, list) and len(base_names) == NUM_BASE and
            isinstance(novel_names, list) and novel_names and classes == base_names + novel_names and
            len(classes) < np.iinfo(np.int16).max and len(set(classes)) == len(classes) and
            all(isinstance(x, str) and x for x in classes), "invalid base-first class names")
    prefixes = ds["allowed_train_prefixes"]
    require(isinstance(prefixes, list) and prefixes and
            all(relative(p) == p and "/" not in p and (p.startswith("train") or p.startswith("chunktrain"))
                for p in prefixes), "invalid training prefixes")
    geometry_root = ds.get("original_geometry_root")
    require(isinstance(geometry_root, str) and geometry_root, "missing original geometry root metadata")
    # Lexical checks only: the original dataset tree is never opened or scanned.
    geometry_name = os.path.normcase(os.path.abspath(geometry_root))
    for path in (root, Path(args.teacher_dir).resolve(strict=True), Path(args.instance_dir).resolve(strict=True)):
        name = os.path.normcase(os.path.abspath(str(path)))
        require(os.path.commonpath([name, geometry_name]) not in (name, geometry_name),
                "inputs must be disjoint from original geometry root")
    entry = adapter["registrations"][args.registration]
    require(entry.get("dataset") == dataset and entry.get("shot") == shot and entry.get("fold") == fold and
            valid_sha(entry.get("support_sha256")) and valid_sha(entry.get("sha256")) and
            entry.get("path") == "registrations/%s.json" % args.registration, "registration binding mismatch")
    registry = inputs.read_json(inside(root, entry["path"]), entry["sha256"])
    require(registry.get("schema") == "pdcat_budget_registration_v1" and
            all(registry.get(k) == entry[k] for k in ("dataset", "shot", "fold", "support_sha256")),
            "registration identity mismatch")
    bases = ds["base_labels"]
    require(isinstance(bases, dict) and bases, "missing projected base labels")
    for rel, item in bases.items():
        relative(rel)
        require(len(PurePosixPath(rel).parts) == 2 and rel.split("/")[0] in prefixes and
                isinstance(item, dict) and item.get("path") == "base/%s/%s.npy" % (dataset, rel) and
                type(item.get("n_points")) is int and item["n_points"] > 0 and
                valid_sha(item.get("sha256")) and valid_sha(item.get("coord_sha256")) and
                isinstance(item.get("scene"), str) and item["scene"] and
                "relative_chunk" in item, "invalid projected base record: " + rel)
        if item["relative_chunk"] is not None:
            require(relative(item["relative_chunk"]) == rel, "chunk identity mismatch")
    records = registry.get("records")
    require(isinstance(records, list) and records, "missing registration records")
    grouped, seen, counts = defaultdict(list), set(), Counter()
    mapping = ds["raw_id_to_basefirst"]
    require(isinstance(mapping, dict), "missing raw class map")
    for r in records:
        rel, raw, cls = r["relative_path"], r["raw_id"], r["basefirst_id"]
        require(rel in bases and type(raw) is int and type(cls) is int and NUM_BASE <= cls < len(classes) and
                mapping.get(str(raw)) == cls and (raw, rel) not in seen, "invalid support registration")
        seen.add((raw, rel)); counts[cls] += 1
        base = bases[rel]
        require(r.get("n_points") == base["n_points"] and r.get("coord_sha256") == base["coord_sha256"] and
                r.get("scene") == base["scene"] and r.get("relative_chunk") == base["relative_chunk"] and
                r.get("mask_path") == "masks/%s/%d/%s.npy" % (dataset, raw, rel) and
                valid_sha(r.get("mask_sha256")) and type(r.get("positive_count")) is int and
                0 < r["positive_count"] <= base["n_points"], "invalid support mask identity")
        grouped[rel].append(r)
    require(set(counts) == set(range(NUM_BASE, len(classes))) and all(v == shot for v in counts.values()),
            "registration does not cover every novel class and shot")
    teacher_root, instance_root = Path(args.teacher_dir).resolve(strict=True), Path(args.instance_dir).resolve(strict=True)
    require(teacher_root.is_dir() and instance_root.is_dir(), "teacher and instance directories are required")
    tm_path, im_path = inside(teacher_root, "manifest.json"), inside(instance_root, "manifest.json")
    teacher, instance = inputs.read_json(tm_path), inputs.read_json(im_path)
    require(teacher.get("schema") == TEACHER_SCHEMA and teacher.get("complete") is True,
            "semantic teacher is incomplete")
    identity = teacher.get("identity")
    require(isinstance(identity, dict) and identity.get("schema") == TEACHER_SCHEMA and
            all(identity.get(k) == v for k, v in dict(dataset=dataset, shot=shot, fold=fold,
                adapter_sha256=adapter_sha, registration_sha256=entry["sha256"],
                support_sha256=entry["support_sha256"]).items()), "semantic teacher identity mismatch")
    require(instance.get("schema") == "pdcat_instance_evidence_v1" and instance.get("complete") is True and
            all(instance.get(k) == v for k, v in dict(adapter_sha256=adapter_sha, dataset=dataset,
                registration=args.registration, shot=shot, fold=fold, support_sha256=entry["support_sha256"],
                classes=classes).items()), "instance evidence identity mismatch")
    source = validate_source_provenance(instance, inputs, geometry_name, dataset, adapter_sha, ds)
    require(instance.get("source_class_names") == classes and
            instance.get("source_to_basefirst") == list(range(len(classes))),
            "instance source class-name mapping mismatch")
    prefix = identity.get("prefix")
    require(prefix in prefixes, "teacher prefix outside permitted training data")
    paths = sorted(rel for rel in bases if rel.startswith(prefix + "/"))
    require(paths and set(grouped).issubset(set(paths)), "teacher split does not cover support registration")
    require(identity.get("scene_count") == len(paths) and
            identity.get("scene_inventory_sha256") == digest_json(paths) and
            isinstance(teacher.get("scenes"), dict) and set(teacher["scenes"]) == set(paths),
            "semantic teacher scene inventory mismatch")
    evidence = identity.get("support_evidence")
    require(isinstance(evidence, list) and len(evidence) == len(records), "teacher support binding missing")
    for r, e in zip(records, evidence):
        base = bases[r["relative_path"]]
        require(isinstance(e, dict) and all(e.get(k) == r[k] for k in
                ("relative_path", "raw_id", "basefirst_id", "mask_sha256")) and
                e.get("base_sha256") == base["sha256"] and isinstance(e.get("geometry"), dict) and
                e["geometry"].get("coord.npy") == base["coord_sha256"], "teacher support binding mismatch")
    instance_rows = instance.get("records")
    require(isinstance(instance_rows, dict) and set(paths).issubset(instance_rows) and
            set(instance_rows).issubset(bases), "instance evidence missing or contains unknown training samples")
    require(instance.get("missing_teacher_policy") == "explicit_abstention" and
            instance.get("artifact_inventory_complete") is True and
            type(instance.get("prediction_coverage_complete")) is bool,
            "instance evidence lacks explicit abstention inventory")
    unavailable = instance.get("unavailable_scenes")
    require(isinstance(unavailable, list) and all(isinstance(rel, str) for rel in unavailable) and
            len(unavailable) == len(set(unavailable)) and set(unavailable).issubset(instance_rows),
            "invalid unavailable_scenes inventory")
    statuses = {"derived_raw_prediction", "original_all_invalid", "unavailable_original_prediction"}
    declared_missing = set()
    for rel, row in instance_rows.items():
        require(isinstance(row, dict) and row.get("source_status") in statuses,
                "invalid instance source_status: " + rel)
        scene = bases[rel]["scene"]
        status = row["source_status"]
        require(source["source_status"].get(scene) == status and row.get("parent") == "train/" + scene,
                "instance source scene identity mismatch: " + rel)
        if status in ("unavailable_original_prediction", "original_all_invalid"):
            declared_missing.add(rel)
            require(scene in source["unavailable_parent_scenes"], "missing source abstention provenance: " + rel)
        else:
            require(scene not in source["unavailable_parent_scenes"], "source prediction availability mismatch: " + rel)
        if status == "unavailable_original_prediction":
            require(row.get("source_sha256") is None and scene not in source["files"],
                    "unavailable source unexpectedly has a cache hash: " + rel)
        else:
            require(valid_sha(row.get("source_sha256")) and source["files"].get(scene) == row["source_sha256"],
                    "instance source cache hash mismatch: " + rel)
        if status == "derived_raw_prediction":
            prediction = source["predictions"].get(scene)
            require(isinstance(prediction, dict) and isinstance(prediction.get("path"), str) and
                    prediction["path"] and valid_sha(prediction.get("sha256")),
                    "missing original prediction identity: " + rel)
    require(declared_missing == set(unavailable) and
            instance["prediction_coverage_complete"] == (not unavailable),
            "inconsistent prediction coverage inventory")
    valid_total = 0
    for rel in paths:
        row = instance_rows[rel]
        require(isinstance(row, dict) and type(row.get("valid_count")) is int and
                0 <= row["valid_count"] <= bases[rel]["n_points"], "invalid instance valid_count")
        valid_total += row["valid_count"]
    require(valid_total > 0, "instance evidence is globally invalid")
    proto = teacher.get("prototypes")
    require(isinstance(proto, dict) and valid_sha(proto.get("sha256")) and
            proto.get("support_sha256") == entry["support_sha256"], "teacher prototypes missing")
    identity_sha = digest_json(identity)
    pp = inputs.npz(inside(teacher_root, "prototypes.npz"), proto["sha256"],
                    ("prototypes", "identity_sha256", "support_sha256"), exact=True)
    require(pp["prototypes"].shape == (len(novel_names), 512) and pp["prototypes"].dtype == np.float32 and
            np.isfinite(pp["prototypes"]).all() and scalar(pp, "identity_sha256") == identity_sha and
            scalar(pp, "support_sha256") == entry["support_sha256"], "invalid semantic prototypes")
    return dict(root=root, adapter_path=adapter_path, adapter_sha256=adapter_sha, dataset=dataset,
                registration=args.registration, shot=shot, fold=fold, entry=entry, bases=bases,
                classes=classes, paths=paths, support=grouped, records=records, teacher=teacher,
                teacher_root=teacher_root, instance=instance, instance_root=instance_root,
                teacher_manifest_sha256=inputs.seen[tm_path][0], instance_manifest_sha256=inputs.seen[im_path][0],
                identity_sha256=identity_sha, prototype_sha256=proto["sha256"])


def scalar(data, name):
    value = data[name]
    require(value.ndim == 0, "expected scalar " + name)
    return value.item()


def load_base(ctx, inputs, rel):
    row = ctx["bases"][rel]
    base = inputs.array(inside(ctx["root"], row["path"]), row["sha256"])
    require(base.shape == (row["n_points"],) and np.issubdtype(base.dtype, np.signedinteger) and
            np.all((base >= -1) & (base < NUM_BASE)), "invalid projected base labels: " + rel)
    return base


def load_known(ctx, inputs, rel, base):
    masks = []
    for row in ctx["support"].get(rel, []):
        mask = inputs.array(inside(ctx["root"], row["mask_path"]), row["mask_sha256"])
        require(mask.dtype == np.bool_ and mask.shape == base.shape and
                int(mask.sum()) == row["positive_count"], "invalid support mask: " + rel)
        masks.append((row["basefirst_id"], mask))
    return assemble_known_gt(base, masks)


def load_scene(ctx, inputs, rel):
    base_row = ctx["bases"][rel]
    n = base_row["n_points"]
    row = ctx["teacher"]["scenes"][rel]
    binding = row.get("input")
    require(isinstance(binding, dict) and row.get("relative_path") == rel and
            row.get("n_vertices") == n and binding.get("relative_path") == rel and
            binding.get("n_points") == n and binding.get("base_sha256") == base_row["sha256"] and
            isinstance(binding.get("geometry"), dict) and
            binding["geometry"].get("coord.npy") == base_row["coord_sha256"] and
            row.get("prototype_sha256") == ctx["prototype_sha256"] and valid_sha(row.get("sha256")),
            "semantic scene binding mismatch: " + rel)
    scene_path = inside(ctx["teacher_root"], PurePosixPath(rel).name + ".npz")
    required = ("scene_id", "relative_path", "point_index", "n_vertices", "raw_pred", "orig_ai",
                "vlm_top1_prob", "vlm_margin", "region_label_space", "identity_sha256", "prototype_sha256")
    a = inputs.npz(scene_path, row["sha256"], required)
    require(scalar(a, "scene_id") == PurePosixPath(rel).name and scalar(a, "relative_path") == rel and
            scalar(a, "n_vertices") == n and scalar(a, "region_label_space") == "basefirst" and
            scalar(a, "identity_sha256") == ctx["identity_sha256"] and
            scalar(a, "prototype_sha256") == ctx["prototype_sha256"], "semantic archive identity mismatch: " + rel)
    ids = a["point_index"]
    require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.signedinteger) and len(ids) > 0 and
            np.all((ids >= 0) & (ids < n)) and (len(ids) < 2 or np.all(ids[1:] > ids[:-1])) and
            row.get("n_exported") == len(ids) and row.get("n_uncovered") == n - len(ids),
            "invalid or duplicate original point_index: " + rel)
    for key in ("raw_pred", "orig_ai"):
        v = a[key]
        require(v.shape == ids.shape and np.issubdtype(v.dtype, np.signedinteger) and
                np.all((v >= (0 if key == "raw_pred" else -1)) & (v < len(ctx["classes"]))),
                "invalid semantic labels: " + rel)
    for key in ("vlm_top1_prob", "vlm_margin"):
        v = a[key]
        require(v.shape == ids.shape and np.issubdtype(v.dtype, np.floating) and
                np.isfinite(v).all() and np.all((v >= 0) & (v <= 1)), "invalid semantic confidence: " + rel)
    require(np.all(a["vlm_margin"] <= a["vlm_top1_prob"] + 1e-6), "semantic margin exceeds top probability")
    inst_row = ctx["instance"]["records"][rel]
    require(isinstance(inst_row, dict) and inst_row.get("n_points") == n and
            inst_row.get("coord_sha256") == base_row["coord_sha256"] and
            valid_sha(inst_row.get("sha256")) and type(inst_row.get("valid_count")) is int and
            0 <= inst_row["valid_count"] <= n, "instance scene binding mismatch: " + rel)
    inst = inputs.npz(inside(ctx["instance_root"], inst_row["path"]), inst_row["sha256"],
                      ("instance_label", "instance_conf", "instance_valid"), exact=True)
    labels, conf, valid = inst["instance_label"], inst["instance_conf"], inst["instance_valid"]
    require(labels.shape == conf.shape == valid.shape == (n,) and labels.dtype == np.int16 and
            conf.dtype == np.float32 and valid.dtype == np.bool_ and
            np.all((labels >= -1) & (labels < len(ctx["classes"]))) and
            np.isfinite(conf).all() and np.all((conf >= 0) & (conf <= 1)) and
            int(valid.sum()) == inst_row["valid_count"] and np.all(labels[valid] >= 0),
            "invalid instance evidence: " + rel)
    if inst_row["source_status"] == "unavailable_original_prediction":
        require(not valid.any() and np.all(labels == -1) and np.all(conf == 0),
                "unavailable instance payload must explicitly abstain: " + rel)
    if inst_row["source_status"] == "original_all_invalid":
        require(not valid.any(), "original-all-invalid instance payload must abstain: " + rel)
    agree = valid[ids] & (a["orig_ai"] >= NUM_BASE) & (a["orig_ai"] == labels[ids])
    return dict(ids=ids, label=a["orig_ai"], prob=a["vlm_top1_prob"], margin=a["vlm_margin"],
                conf=conf[ids], agree=agree, instance_valid_count=int(valid.sum()))


def collect_calibration(ctx, inputs):
    chunks = []
    scene_names = sorted({ctx["bases"][rel]["scene"] for rel in ctx["support"]})
    scene_ids = {name: index for index, name in enumerate(scene_names)}
    for rel in sorted(ctx["support"]):
        base = load_base(ctx, inputs, rel)
        known = load_known(ctx, inputs, rel, base)
        scene = load_scene(ctx, inputs, rel)
        selected = scene["agree"]
        ids = scene["ids"][selected]
        chunks.append(dict(label=scene["label"][selected], score=scene["conf"][selected],
                           prob=scene["prob"][selected], margin=scene["margin"][selected],
                           known=known[ids], group=np.full(len(ids), scene_ids[ctx["bases"][rel]["scene"]],
                                                           dtype=np.int32)))
    def collect(key):
        return np.concatenate([chunk[key] for chunk in chunks])
    label, score, prob, margin, known, group = [collect(k) for k in
                                                  ("label", "score", "prob", "margin", "known", "group")]
    correct = (known >= 0) & (known == label)
    sem = semantic_thresholds(prob[correct], margin[correct])
    gated = (prob >= sem["min_prob"]) & (margin >= sem["min_margin"])
    classes = {}
    for cls in range(NUM_BASE, len(ctx["classes"])):
        choose = (label == cls) & gated & (known >= 0)
        info = fit_class(score[choose], correct[choose], group[choose])
        if info["oof"] is not None:
            for fold in info["oof"]["folds"]:
                fold["scene"] = scene_names[int(fold["scene"])]
        info.update(name=ctx["classes"][cls], agreement_count=int((label == cls).sum()),
                    unknown_excluded=int(((label == cls) & gated & (known < 0)).sum()))
        classes[str(cls)] = info
    return dict(schema="pdcat_strict_c_calibration_v1", dataset=ctx["dataset"],
                registration=ctx["registration"], adapter_sha256=ctx["adapter_sha256"],
                support_sha256=ctx["entry"]["support_sha256"], classes=classes,
                semantic_gates=sem,
                gt_budget=dict(base="projected base labels only", novel="current registration true masks only",
                               false_masks="unknown", unknown_candidates_excluded=int((known < 0).sum()),
                               known_candidates=int((known >= 0).sum()),
                               agreement_candidates=int(len(known)), validation_used=False,
                               support_masks=[dict(relative_path=r["relative_path"],
                                                   basefirst_id=r["basefirst_id"],
                                                   mask_sha256=r["mask_sha256"],
                                                   positive_count=r["positive_count"])
                                              for r in ctx["records"]]),
                fit_policy="scene-group leave-one-out PAVA; 50 known, both outcomes in every training fold; "
                           "smallest calibrated grid 0.05..0.95 with precision >= 0.55 and count >= 20; "
                           "otherwise raw >= 0.8",
                bias_note="Support-selected and possibly overlapping chunks; OOF precision is not a "
                          "deployment precision guarantee. Chunks are grouped by original scene, not deduplicated.")


def write_json(path, data):
    payload = json_bytes(data) + b"\n"
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(payload).hexdigest()


def build_group(ctx, inputs, rels, calibration, out, records, totals):
    parts, candidates = [], []
    sem = calibration["semantic_gates"]
    for rel in rels:
        base = load_base(ctx, inputs, rel)
        scene = load_scene(ctx, inputs, rel)
        ids, label, raw = scene["ids"], scene["label"], scene["conf"]
        candidate = scene["agree"] & (base[ids] == -1) & (scene["prob"] >= sem["min_prob"]) & \
                    (scene["margin"] >= sem["min_margin"])
        calibrated = np.zeros(len(ids), dtype=np.float64)
        gate = np.zeros(len(ids), dtype=np.bool_)
        for cls in np.unique(label[candidate]):
            take = candidate & (label == cls)
            fit = calibration["classes"][str(int(cls))]
            calibrated[take] = pava_apply(fit["model"], raw[take]) if fit["domain"] == "calibrated" else raw[take]
            gate[take] = calibrated[take] >= fit["threshold"]
        selected = np.flatnonzero(candidate & gate)
        rank = raw[selected].astype(np.float64) + .20 * scene["prob"][selected] + .02 * scene["margin"][selected]
        parts.append((rel, base, scene, calibrated, selected))
        candidates.append((label[selected], rank))
        totals["teacher_points"] += len(ids)
        totals["instance_valid_points"] += scene["instance_valid_count"]
        totals["instance_total_points"] += len(base)
        if scene["instance_valid_count"] == 0:
            totals["zero_valid_samples"].append(rel)
        totals["agreement_points"] += int(scene["agree"].sum())
        totals["base_protected_agreements"] += int((scene["agree"] & (base[ids] != -1)).sum())
        totals["eligible_before_scene_cap"] += len(selected)
    labels = np.concatenate([item[0] for item in candidates])
    ranks = np.concatenate([item[1] for item in candidates])
    keep = scene_class_topk(labels, ranks)
    offset = 0
    for rel, base, scene, calibrated, selected in parts:
        choose = selected[keep[offset:offset + len(selected)]]
        offset += len(selected)
        segment = np.full(len(base), -1, dtype=np.int16)
        confidence = np.zeros(len(base), dtype=np.float32)
        points = scene["ids"][choose]
        segment[points] = scene["label"][choose]
        confidence[points] = calibrated[choose].astype(np.float32)
        require(np.all(segment[base != -1] == -1) and np.all(confidence[segment == -1] == 0),
                "internal anchor protection failure")
        filename = "payloads/" + rel + ".npz"
        path = out / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, segment=segment, confidence=confidence)
            stream.flush()
            os.fsync(stream.fileno())
        with path.open("rb") as stream:
            sha = hashlib.sha256(stream.read()).hexdigest()
        row = ctx["bases"][rel]
        records[rel] = dict(path=filename, sha256=sha, n_points=len(base), coord_sha256=row["coord_sha256"],
                            base_sha256=row["sha256"], teacher_sha256=ctx["teacher"]["scenes"][rel]["sha256"],
                            instance_sha256=ctx["instance"]["records"][rel]["sha256"],
                            instance_source_status=ctx["instance"]["records"][rel]["source_status"],
                            instance_valid_count=scene["instance_valid_count"],
                            candidate_count=int(len(selected)), anchor_count=int(len(choose)))
        totals["anchor_points"] += len(choose)
        for cls, count in zip(*np.unique(segment[segment >= NUM_BASE], return_counts=True)):
            totals["class_counts"][str(int(cls))] += int(count)
    totals["scene_class_cap_skipped"] += int(len(labels) - keep.sum())


def run(args):
    inputs = Inputs()
    ctx = load_context(args, inputs)
    calibration = collect_calibration(ctx, inputs)
    root = ctx["root"]
    parent = root / "derived_banks"
    if not parent.exists():
        parent.mkdir(mode=0o700)
    require(parent.is_dir() and not parent.is_symlink() and parent.resolve() == parent,
            "invalid derived_banks directory")
    out = parent / ctx["registration"]
    out.mkdir(mode=0o700, exist_ok=False)
    records = {}
    totals = dict(teacher_points=0, instance_valid_points=0, instance_total_points=0, zero_valid_samples=[],
                  agreement_points=0, base_protected_agreements=0, eligible_before_scene_cap=0,
                  anchor_points=0, scene_class_cap_skipped=0, class_counts=Counter())
    groups = defaultdict(list)
    for rel in ctx["paths"]:
        groups[ctx["bases"][rel]["scene"]].append(rel)
    for scene, paths in sorted(groups.items()):
        build_group(ctx, inputs, sorted(paths), calibration, out, records, totals)
        print(json.dumps(dict(event="scene", scene=scene, chunks=len(paths)), sort_keys=True), flush=True)
    require(set(records) == set(ctx["paths"]), "incomplete anchor scene inventory")
    totals["class_counts"] = dict(sorted(totals["class_counts"].items(), key=lambda x: int(x[0])))
    unavailable = sorted(set(ctx["instance"]["unavailable_scenes"]) & set(ctx["paths"]))
    coverage = dict(missing_teacher_policy="explicit_abstention", artifact_inventory_complete=True,
                    prediction_coverage_complete=not unavailable, unavailable_scenes=unavailable,
                    source_prediction_coverage_complete=ctx["instance"]["prediction_coverage_complete"],
                    source_unavailable_scenes=ctx["instance"]["unavailable_scenes"],
                    instance_valid_points=totals["instance_valid_points"],
                    instance_total_points=totals["instance_total_points"],
                    zero_valid_samples=totals["zero_valid_samples"],
                    note="Zero valid points need not imply the original prediction was unavailable.")
    calibration["candidate_statistics"] = totals
    calibration["instance_coverage"] = coverage
    calibration_sha = write_json(out / "calibration.json", calibration)
    inputs.recheck()
    manifest = dict(schema=BANK_SCHEMA, complete=True, adapter_sha256=ctx["adapter_sha256"],
                    dataset=ctx["dataset"], registration=ctx["registration"], shot=ctx["shot"], fold=ctx["fold"],
                    support_sha256=ctx["entry"]["support_sha256"], classes=ctx["classes"],
                    registration_sha256=ctx["entry"]["sha256"],
                    teacher_manifest_sha256=ctx["teacher_manifest_sha256"],
                    instance_manifest_sha256=ctx["instance_manifest_sha256"],
                    instance_source_manifest_sha256=ctx["instance"]["source_manifest_sha256"],
                    source_provenance_scope="CPU reprojection only; historical run config is not necessarily bound",
                    calibration_sha256=calibration_sha, records=records, candidate_statistics=totals,
                    missing_teacher_policy=coverage["missing_teacher_policy"], artifact_inventory_complete=True,
                    prediction_coverage_complete=coverage["prediction_coverage_complete"],
                    unavailable_scenes=coverage["unavailable_scenes"], instance_coverage=coverage,
                    confidence_policy="fitted class: calibrated score; fallback class: raw instance score",
                    rank_policy="raw instance confidence + 0.20 * semantic top1 + 0.02 * semantic margin",
                    scene_class_cap=SCENE_CLASS_CAP, per_instance_cap=None,
                    per_instance_cap_note="No verified instance ID; historical 2048 cap is not applied. "
                                          "This C differs from historical H.",
                    duplicate_chunk_note="Counts include overlapping chunks; no unproven cross-chunk point IDs.")
    write_json(out / "manifest.json", manifest)
    print(json.dumps(dict(event="complete", output=str(out), anchors=totals["anchor_points"]), sort_keys=True), flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="completed adapter.json")
    parser.add_argument("--registration", required=True, help="dataset_k{1,5}_r{1..5}")
    parser.add_argument("--teacher-dir", required=True, help="completed strict semantic teacher directory")
    parser.add_argument("--instance-dir", required=True, help="completed instance evidence directory")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print("STRICT_BANK_FAILED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
