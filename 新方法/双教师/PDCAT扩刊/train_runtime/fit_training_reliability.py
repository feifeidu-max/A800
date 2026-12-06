#!/usr/bin/env python3
"""Fit training-only reliability from completed, budget-bound CPU caches.

No original labels, model checkpoints, geometry, or GPU are loaded. The two
meta-tasks simulate base-to-novel transfer, not novel deployment accuracy.
"""

import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re

import numpy as np

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from . import export_strict_teacher as ex
    from . import reliability_sampling as rs
except ImportError:
    import export_strict_teacher as ex
    import reliability_sampling as rs


NUM_BASE = 12
REGISTRATION = re.compile(r"(sc200|scpp)_k(1|5)_r([1-5])\Z")
SCHEMA = "pdcat_reliability_v1"
RECORD_DTYPE = np.dtype([
    ("target", "<i2"), ("raw", "<i2"), ("known", "<i2"),
    ("instance", "<i2"), ("valid", "?"), ("margin", "<f4"),
    ("confidence", "<f4"), ("top", "<f4"),
])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable_hash(*parts):
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def signature(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


class Inputs:
    """Hash files once and reject changes between reads and before publication."""

    def __init__(self):
        self.seen = {}

    def check(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        require(path.is_file(), "input is not a regular file: " + str(path))
        if path not in self.seen:
            before = signature(path)
            sha = ex.sha_file(path)
            require(before == signature(path), "input changed: " + str(path))
            self.seen[path] = (sha, before)
        sha, before = self.seen[path]
        require(before == signature(path), "input changed: " + str(path))
        require(expected is None or (ex.valid_sha(expected) and sha == expected),
                "SHA-256 mismatch: " + str(path))
        return sha

    def json(self, path, expected=None):
        self.check(path, expected)
        with Path(path).open("rb") as stream:
            result = json.load(stream)
        self.check(path, expected)
        require(isinstance(result, dict), "expected JSON object: " + str(path))
        return result

    def array(self, path, expected):
        self.check(path, expected)
        with Path(path).open("rb") as stream:
            result = np.load(stream, allow_pickle=False)
        self.check(path, expected)
        require(isinstance(result, np.ndarray), "expected NPY array")
        return result

    def npz(self, path, expected, names, exact=False):
        self.check(path, expected)
        with np.load(str(path), allow_pickle=False) as data:
            require(set(data.files) == set(names) if exact else set(names) <= set(data.files),
                    "invalid NPZ fields: " + str(path))
            result = {name: data[name] for name in names}
        self.check(path, expected)
        return result

    def recheck(self):
        for path, (_, old) in self.seen.items():
            require(signature(path) == old, "input changed before publication: " + str(path))


def is_disjoint(first, second):
    first, second = Path(first).resolve(), Path(second).resolve()
    return first != second and first not in second.parents and second not in first.parents


def registration(adapter, root, dataset, key, inputs):
    match = REGISTRATION.fullmatch(key)
    require(match is not None and match.group(1) == dataset, "invalid registration")
    shot, fold = int(match.group(2)), int(match.group(3))
    entry = adapter["registrations"][key]
    require(all(entry.get(k) == v for k, v in dict(dataset=dataset, shot=shot, fold=fold,
                path="registrations/{}.json".format(key)).items()) and
            ex.valid_sha(entry.get("sha256")) and ex.valid_sha(entry.get("support_sha256")),
            "invalid registration binding")
    reg = inputs.json(ex.inside(root, entry["path"]), entry["sha256"])
    require(reg.get("schema") == "pdcat_budget_registration_v1" and
            all(reg.get(k) == entry[k] for k in ("dataset", "shot", "fold", "support_sha256")),
            "registration identity mismatch")
    ds = adapter["datasets"][dataset]
    records = reg.get("records")
    require(isinstance(records, list) and len(records) == len(ds["novel_names"]) * shot,
            "wrong support count")
    seen, counts = set(), Counter()
    for row in records:
        rel, raw, cls = row["relative_path"], row["raw_id"], row["basefirst_id"]
        require(rel in ds["base_labels"] and type(raw) is int and type(cls) is int and
                NUM_BASE <= cls < len(ds["classes"]) and
                ds["raw_id_to_basefirst"].get(str(raw)) == cls and (raw, rel) not in seen,
                "invalid support registration")
        seen.add((raw, rel))
        counts[cls] += 1
        base = ds["base_labels"][rel]
        require(row.get("scene") == base["scene"] and row.get("relative_chunk") == base["relative_chunk"] and
                row.get("n_points") == base["n_points"] and row.get("coord_sha256") == base["coord_sha256"] and
                row.get("mask_path") == "masks/{}/{}/{}.npy".format(dataset, raw, rel) and
                ex.valid_sha(row.get("mask_sha256")) and type(row.get("positive_count")) is int and
                0 < row["positive_count"] <= base["n_points"], "invalid support mask identity")
    require(set(counts) == set(range(NUM_BASE, len(ds["classes"]))) and
            all(v == shot for v in counts.values()), "invalid class/shot support coverage")
    return entry, records


def archive_header(path, n, features):
    expected = {name + ".npy" for name in (
        "scene_id", "relative_path", "point_index", "n_vertices", "raw_pred", "ps_pred", "orig_ai",
        "vlm_top1_prob", "vlm_margin", "region_label_space", "identity_sha256", "prototype_sha256")}
    if features:
        expected.add("all_feats.npy")
    with zipfile.ZipFile(str(path)) as archive:
        names = archive.namelist()
        require(len(names) == len(expected) and set(names) == expected,
                "missing all_feats or invalid semantic archive fields: " + str(path))
        if not features:
            return
        with archive.open("all_feats.npy") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            else:
                require(version == (2, 0), "unsupported NPY feature header")
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            require(shape == (n, 512) and dtype == np.dtype("float16"), "all_feats must be FP16 Nx512")


def teacher_manifest(root, adapter, adapter_sha, dataset, key, inputs, features_required):
    entry, records = registration(adapter, Path(adapter["_root"]), dataset, key, inputs)
    root = Path(root).resolve(strict=True)
    manifest_path = ex.inside(root, "manifest.json")
    manifest = inputs.json(manifest_path)
    identity = manifest.get("identity")
    require(manifest.get("schema") == ex.SCHEMA and manifest.get("complete") is True and
            isinstance(identity, dict) and identity.get("schema") == ex.SCHEMA and
            all(identity.get(k) == v for k, v in dict(dataset=dataset, shot=entry["shot"], fold=entry["fold"],
                adapter_sha256=adapter_sha, registration_sha256=entry["sha256"],
                support_sha256=entry["support_sha256"]).items()), "semantic manifest identity mismatch")
    require(type(identity.get("save_features")) is bool and
            (not features_required or identity["save_features"]), "prior teacher requires saved features")
    require(identity.get("teacher_weight_sha256") == ex.WEIGHT_SHA256 and
            identity.get("clip_sha256") == ex.CLIP_SHA256 and
            ex.valid_sha(identity.get("teacher_code_sha256")) and ex.valid_sha(identity.get("exporter_sha256")) and
            identity.get("grid_size") == .02 and type(identity.get("voxel_cap")) is int and
            identity["voxel_cap"] > 0 and identity.get("partition") == "deterministic_longest_axis_median" and
            identity.get("seed_policy") == "sha256_relative_path_v1", "invalid strict exporter identity")
    config = identity.get("config")
    require(ex.valid_sha(identity.get("config_sha256")) and isinstance(config, dict) and
            type(config.get("enable_ai")) is bool and config["enable_ai"] and
            type(config.get("ps")) in (int, float) and type(config.get("ai")) in (int, float) and
            math.isfinite(config["ps"]) and math.isfinite(config["ai"]) and
            abs(config["ps"] - .6) < 1e-8 and -1 <= config["ai"] <= 1,
            "missing or incompatible baseline PS/AI configuration")
    ds = adapter["datasets"][dataset]
    prefix = identity.get("prefix")
    require(prefix in ds["allowed_train_prefixes"], "teacher split is not an allowed training split")
    paths = sorted(rel for rel in ds["base_labels"] if rel.startswith(prefix + "/"))
    require(paths and identity.get("scene_count") == len(paths) and
            identity.get("scene_inventory_sha256") == ex.digest_json(paths) and
            isinstance(manifest.get("scenes"), dict) and set(manifest["scenes"]) == set(paths),
            "incomplete semantic scene inventory")
    evidence = identity.get("support_evidence")
    require(isinstance(evidence, list) and len(evidence) == len(records), "missing teacher support binding")
    for row, item in zip(records, evidence):
        base = ds["base_labels"][row["relative_path"]]
        require(isinstance(item, dict) and all(item.get(k) == row[k] for k in
                ("relative_path", "raw_id", "basefirst_id", "mask_sha256")) and
                item.get("base_sha256") == base["sha256"] and isinstance(item.get("geometry"), dict) and
                set(item["geometry"]) == set(ex.GEOMETRY_FILES) and
                all(ex.valid_sha(v) for v in item["geometry"].values()) and
                item["geometry"].get("coord.npy") == base["coord_sha256"], "teacher support binding mismatch")
    proto = manifest.get("prototypes")
    require(isinstance(proto, dict) and ex.valid_sha(proto.get("sha256")) and
            proto.get("support_sha256") == entry["support_sha256"], "missing teacher prototypes")
    pp = inputs.npz(ex.inside(root, "prototypes.npz"), proto["sha256"],
                    ("prototypes", "identity_sha256", "support_sha256"), exact=True)
    require(pp["prototypes"].shape == (len(ds["novel_names"]), 512) and
            pp["prototypes"].dtype == np.float32 and np.isfinite(pp["prototypes"]).all() and
            pp["identity_sha256"].item() == ex.digest_json(identity) and
            pp["support_sha256"].item() == entry["support_sha256"], "invalid teacher prototypes")
    for rel in paths:
        row, base = manifest["scenes"][rel], ds["base_labels"][rel]
        binding = row.get("input")
        require(isinstance(binding, dict) and row.get("relative_path") == rel and
                row.get("n_vertices") == base["n_points"] and binding.get("relative_path") == rel and
                binding.get("n_points") == base["n_points"] and binding.get("base_sha256") == base["sha256"] and
                isinstance(binding.get("geometry"), dict) and
                set(binding["geometry"]) == set(ex.GEOMETRY_FILES) and
                all(ex.valid_sha(v) for v in binding["geometry"].values()) and
                binding["geometry"].get("coord.npy") == base["coord_sha256"] and
                row.get("prototype_sha256") == proto["sha256"] and ex.valid_sha(row.get("sha256")) and
                type(row.get("n_exported")) is int and 0 < row["n_exported"] <= base["n_points"] and
                row.get("n_uncovered") == base["n_points"] - row["n_exported"] and
                row.get("coverage") == row["n_exported"] / base["n_points"], "invalid semantic scene binding")
        path = ex.inside(root, PurePosixPath(rel).name + ".npz")
        inputs.check(path, row.get("sha256"))
        archive_header(path, row["n_exported"], identity["save_features"])
    return dict(root=root, manifest=manifest, identity=identity, paths=paths, entry=entry,
                manifest_sha256=inputs.check(manifest_path), identity_sha256=ex.digest_json(identity))


def instance_manifest(root, ctx, inputs):
    root = Path(root).resolve(strict=True)
    path = ex.inside(root, "manifest.json")
    inst = inputs.json(path)
    entry, ds = ctx["entry"], ctx["ds"]
    require(inst.get("schema") == "pdcat_instance_evidence_v1" and inst.get("complete") is True and
            all(inst.get(k) == v for k, v in dict(adapter_sha256=ctx["adapter_sha"], dataset=ctx["dataset"],
                registration=ctx["key"], shot=entry["shot"], fold=entry["fold"],
                support_sha256=entry["support_sha256"], classes=ds["classes"]).items()) and
            inst.get("source_class_names") == ds["classes"] and
            inst.get("source_class_space") == "basefirst" and
            inst.get("source_to_basefirst") == list(range(len(ds["classes"]))) and
            inst.get("support_independent") is True and
            inst.get("missing_teacher_policy") == "explicit_abstention" and
            inst.get("artifact_inventory_complete") is True and
            type(inst.get("prediction_coverage_complete")) is bool, "invalid instance manifest identity")
    source_path = Path(inst.get("source_manifest", ""))
    require(source_path.is_absolute() and source_path.suffix.lower() == ".json" and
            ex.valid_sha(inst.get("source_manifest_sha256")) and
            is_disjoint(source_path, ctx["geometry_root"]), "invalid instance source manifest path")
    source = inputs.json(source_path, inst.get("source_manifest_sha256"))
    require(source == inst.get("source_provenance") and source.get("complete") is True and
            source.get("schema") == "pdcat_instance_source_manifest_v1" and
            source.get("source_kind") == "derived_raw_prediction" and
            source.get("dataset") == ctx["dataset"] and source.get("adapter_sha256") == ctx["adapter_sha"] and
            source.get("class_space") == "basefirst" and source.get("class_names") == ds["classes"] and
            source.get("official_class_table_sha256") == ds.get("official_class_table_sha256") and
            ex.valid_sha(source.get("official_class_table_sha256")), "invalid instance source provenance")
    proof = source.get("source_provenance")
    require(isinstance(proof, dict) and proof.get("artifact_kind") == "CPU_reprojection_of_annotation_free_predictions" and
            proof.get("support_inputs_used") is False and proof.get("gt_inputs_used") is False and
            proof.get("scope") and proof.get("limitation"), "instance source is not support/GT independent")
    rows = inst.get("records")
    require(isinstance(rows, dict) and set(rows) == set(ds["base_labels"]), "incomplete instance inventory")
    missing = inst.get("unavailable_scenes")
    require(isinstance(missing, list) and len(set(missing)) == len(missing), "invalid instance abstentions")
    unavailable = set()
    for rel, row in rows.items():
        base = ds["base_labels"][rel]
        scene = base["scene"]
        status = row.get("source_status")
        require(status in ("derived_raw_prediction", "original_all_invalid", "unavailable_original_prediction") and
                source.get("source_status", {}).get(scene) == status and row.get("parent") == "train/" + scene and
                row.get("n_points") == base["n_points"] and row.get("coord_sha256") == base["coord_sha256"] and
                type(row.get("valid_count")) is int and 0 <= row["valid_count"] <= base["n_points"] and
                ex.valid_sha(row.get("sha256")), "invalid instance scene binding")
        ex.inside(root, row["path"])
        if status != "derived_raw_prediction":
            unavailable.add(rel)
            require(scene in source.get("unavailable_parent_scenes", []), "missing abstention provenance")
        else:
            pred = source.get("predictions", {}).get(scene)
            require(scene not in source.get("unavailable_parent_scenes", []) and isinstance(pred, dict) and
                    ex.valid_sha(pred.get("sha256")) and isinstance(pred.get("path"), str) and
                    source.get("files", {}).get(scene) == row.get("source_sha256"), "missing source prediction binding")
    require(unavailable == set(missing), "instance abstention inventory mismatch")
    if inst["prediction_coverage_complete"]:
        require(not unavailable and not inst.get("geometry_incomplete_scenes", []), "invalid coverage claim")
    return dict(root=root, manifest=inst, source=source, manifest_sha256=inputs.check(path))


def load_context(args, inputs):
    match = REGISTRATION.fullmatch(args.registration)
    require(match is not None, "invalid registration name")
    dataset = match.group(1)
    adapter_path = Path(args.adapter).resolve(strict=True)
    require(adapter_path.name == "adapter.json", "expected adapter.json")
    adapter = inputs.json(adapter_path)
    adapter_sha = inputs.check(adapter_path)
    require(adapter.get("schema") == "pdcat_budget_adapter_v1" and adapter.get("complete") is True,
            "incomplete budget adapter")
    ds = adapter["datasets"][dataset]
    require(isinstance(ds.get("base_names"), list) and len(ds["base_names"]) == NUM_BASE and
            isinstance(ds.get("novel_names"), list) and ds["novel_names"] and
            ds.get("classes") == ds["base_names"] + ds["novel_names"] and
            len(set(ds["classes"])) == len(ds["classes"]) and
            all(isinstance(x, str) and x for x in ds["classes"]), "invalid base-first classes")
    prefixes = ds.get("allowed_train_prefixes")
    require(isinstance(prefixes, list) and prefixes and all(isinstance(p, str) and "/" not in p and
            (p.startswith("train") or p.startswith("chunktrain")) for p in prefixes), "invalid training prefixes")
    bases = ds.get("base_labels")
    require(isinstance(bases, dict) and bases, "missing base labels")
    for rel, row in bases.items():
        ex.checked_relative(rel)
        require(len(PurePosixPath(rel).parts) == 2 and rel.split("/")[0] in prefixes and
                row.get("path") == "base/{}/{}.npy".format(dataset, rel) and
                type(row.get("n_points")) is int and row["n_points"] > 0 and
                ex.valid_sha(row.get("sha256")) and ex.valid_sha(row.get("coord_sha256")) and
                isinstance(row.get("scene"), str) and row["scene"] and
                row.get("relative_chunk") in (None, rel), "invalid base sample identity")
    root = adapter_path.parent
    geometry_root = Path(ds["original_geometry_root"])
    require(geometry_root.is_absolute(), "invalid geometry root metadata")
    for value in (root, args.prior_teacher_dir, args.teacher_dir, args.instance_dir, args.out_dir):
        require(is_disjoint(value, geometry_root), "input/output must be outside original geometry")
    out = Path(args.out_dir).resolve()
    for value in (root, args.prior_teacher_dir, args.teacher_dir, args.instance_dir):
        require(is_disjoint(out, value), "output must be disjoint from input directories")
    adapter["_root"] = str(root)
    entry, records = registration(adapter, root, dataset, args.registration, inputs)
    ctx = dict(adapter=adapter, adapter_sha=adapter_sha, root=root, ds=ds, dataset=dataset,
               key=args.registration, entry=entry, records=records, geometry_root=geometry_root)
    prior_path = ex.inside(Path(args.prior_teacher_dir).resolve(strict=True), "manifest.json")
    prior_id = inputs.json(prior_path).get("identity", {})
    prior_key = "{}_k{}_r{}".format(prior_id.get("dataset"), prior_id.get("shot"), prior_id.get("fold"))
    ctx["prior"] = teacher_manifest(args.prior_teacher_dir, adapter, adapter_sha, dataset, prior_key, inputs, True)
    ctx["teacher"] = teacher_manifest(args.teacher_dir, adapter, adapter_sha, dataset, args.registration, inputs, False)
    require(ctx["prior"]["paths"] == ctx["teacher"]["paths"] and
            ctx["prior"]["identity"]["config"]["ps"] == ctx["teacher"]["identity"]["config"]["ps"] and
            ctx["prior"]["identity"]["config"]["ai"] == ctx["teacher"]["identity"]["config"]["ai"],
            "teachers disagree on training split or baseline thresholds")
    ctx["instance"] = instance_manifest(args.instance_dir, ctx, inputs)
    grouped = defaultdict(list)
    for rel in ctx["prior"]["paths"]:
        grouped[bases[rel]["scene"]].append(rel)
    ctx["groups"] = dict(grouped)
    ctx["support_groups"] = {bases[r["relative_path"]]["scene"] for r in records}
    require(ctx["support_groups"] <= set(grouped) and
            {r["relative_path"] for r in records} <= set(ctx["prior"]["paths"]),
            "support sample outside teacher split")
    ctx["support_by_rel"] = defaultdict(list)
    for row in records:
        ctx["support_by_rel"][row["relative_path"]].append(row)
    return ctx


def load_base(ctx, inputs, rel):
    row = ctx["ds"]["base_labels"][rel]
    a = inputs.array(ex.inside(ctx["root"], row["path"]), row["sha256"])
    require(a.shape == (row["n_points"],) and np.issubdtype(a.dtype, np.signedinteger) and
            np.all((a >= -1) & (a < NUM_BASE)), "invalid derived base labels")
    return a


def known_gt(ctx, inputs, rel, base):
    known = base.astype(np.int16, copy=True)
    for row in ctx["support_by_rel"].get(rel, []):
        mask = inputs.array(ex.inside(ctx["root"], row["mask_path"]), row["mask_sha256"])
        require(mask.dtype == np.bool_ and mask.shape == base.shape and
                int(mask.sum()) == row["positive_count"], "invalid support mask")
        cls = row["basefirst_id"]
        require(not np.any(mask & (known != -1) & (known != cls)), "conflicting known labels")
        known[mask] = cls
    return known


def load_scene(ctx, inputs, teacher, rel, features=False):
    row = teacher["manifest"]["scenes"][rel]
    path = ex.inside(teacher["root"], PurePosixPath(rel).name + ".npz")
    names = ["scene_id", "relative_path", "point_index", "n_vertices", "raw_pred", "ps_pred", "orig_ai",
             "vlm_top1_prob", "vlm_margin", "region_label_space", "identity_sha256", "prototype_sha256"]
    if features:
        names.append("all_feats")
    a = inputs.npz(path, row["sha256"], names)
    require(a["scene_id"].item() == PurePosixPath(rel).name and a["relative_path"].item() == rel and
            a["n_vertices"].item() == row["n_vertices"] and a["region_label_space"].item() == "basefirst" and
            a["identity_sha256"].item() == teacher["identity_sha256"] and
            a["prototype_sha256"].item() == row["prototype_sha256"], "semantic archive identity mismatch")
    ids = a["point_index"]
    require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer) and len(ids) == row["n_exported"] and
            np.all((ids >= 0) & (ids < row["n_vertices"])) and
            (len(ids) < 2 or np.all(ids[1:] > ids[:-1])), "invalid teacher point_index")
    for name in ("raw_pred", "ps_pred", "orig_ai"):
        v = a[name]
        require(v.shape == ids.shape and np.issubdtype(v.dtype, np.integer) and
                np.all((v >= (0 if name == "raw_pred" else -1)) & (v < len(ctx["ds"]["classes"]))),
                "invalid semantic labels")
    for name in ("vlm_top1_prob", "vlm_margin"):
        v = a[name]
        require(v.shape == ids.shape and np.issubdtype(v.dtype, np.floating) and
                np.isfinite(v).all() and np.all((v >= 0) & (v <= 1)), "invalid semantic confidence")
    require(np.all(a["vlm_margin"] <= a["vlm_top1_prob"] + 1e-6), "invalid semantic margin")
    if features:
        require(a["all_feats"].dtype == np.float16 and a["all_feats"].shape == (len(ids), 512) and
                np.isfinite(a["all_feats"]).all(), "invalid FP16 teacher features")
    return a


def load_instance(ctx, inputs, rel, ids):
    item = ctx["instance"]["manifest"]["records"][rel]
    a = inputs.npz(ex.inside(ctx["instance"]["root"], item["path"]), item["sha256"],
                   ("instance_label", "instance_conf", "instance_valid"), exact=True)
    label, conf, valid = a["instance_label"], a["instance_conf"], a["instance_valid"]
    n = item["n_points"]
    require(label.dtype == np.int16 and conf.dtype == np.float32 and valid.dtype == np.bool_ and
            label.shape == conf.shape == valid.shape == (n,) and
            np.all((label >= -1) & (label < len(ctx["ds"]["classes"]))) and
            np.isfinite(conf).all() and np.all((conf >= 0) & (conf <= 1)) and
            int(valid.sum()) == item["valid_count"] and np.all(label[valid] >= 0), "invalid instance payload")
    if item["source_status"] != "derived_raw_prediction":
        require(not valid.any(), "unavailable instance data must abstain")
    return label[ids], conf[ids], valid[ids]


def verify_prediction(ctx, inputs, scene):
    source = ctx["instance"]["source"]
    if source["source_status"][scene] != "derived_raw_prediction":
        return None
    pred = source["predictions"][scene]
    path = Path(pred["path"])
    require(path.is_absolute() and path.suffix.lower() == ".pth" and path.stem == scene and
            is_disjoint(path, ctx["geometry_root"]), "invalid prediction source path")
    return inputs.check(path, pred["sha256"])


def split_groups(dataset, groups, forced_fit, max_fit, max_dev):
    require(max_fit > 0 and max_dev > 0 and set(forced_fit) <= set(groups), "invalid scene caps")
    order = sorted(groups, key=lambda g: stable_hash("split-v1", dataset, g))
    fit = [g for g in order if int(stable_hash("split-v1", dataset, g)[:16], 16) < (1 << 64) * 4 // 5]
    fit_set = set(fit)
    dev = [g for g in order if g not in fit_set]
    chosen = set(fit[:max_fit]) | set(forced_fit)
    chosen_dev = set(dev[:max_dev]) - set(forced_fit)
    require(chosen_dev and chosen, "empty fit or dev scene split")
    return chosen, chosen_dev, fit_set | set(forced_fit)


def choose_meta_support(ctx, inputs, eligible):
    candidates = sorted(eligible, key=lambda g: stable_hash("meta-support-v1", ctx["dataset"], g))
    selected = {i: [] for i in range(NUM_BASE)}
    for group in candidates:
        need = {c for c in range(NUM_BASE) if len(selected[c]) < 5}
        for rel in sorted(ctx["groups"][group]):
            if not need:
                break
            base = load_base(ctx, inputs, rel)
            scene = load_scene(ctx, inputs, ctx["prior"], rel, features=False)
            labels = base[scene["point_index"]]
            classes = [c for c in sorted(need) if np.any(labels == c)]
            if not classes:
                continue
            scene = load_scene(ctx, inputs, ctx["prior"], rel, features=True)
            for c in classes:
                feat = scene["all_feats"][labels == c].astype(np.float32)
                mean = feat.mean(axis=0, dtype=np.float64).astype(np.float32)
                require(np.isfinite(mean).all() and np.linalg.norm(mean) > 1e-8, "invalid support prototype")
                selected[c].append((group, rel, mean, int(len(feat))))
                need.remove(c)
        if all(len(v) == 5 for v in selected.values()):
            break
    missing = {str(c): len(v) for c, v in selected.items() if len(v) < 5}
    require(not missing, "not fittable: fewer than five distinct fit scenes for base classes " + str(missing))
    prototypes = {}
    for k in (1, 5):
        prototypes[k] = np.stack([np.average([x[2] for x in selected[c][:k]], axis=0,
                                              weights=[x[3] for x in selected[c][:k]])
                                  for c in range(NUM_BASE)]).astype(np.float32)
    return selected, prototypes


def simulate_ps_ai(raw, features, prototypes, ps_thresh, ai_thresh):
    raw = np.asarray(raw)
    feat = np.asarray(features, dtype=np.float32)
    proto = np.asarray(prototypes, dtype=np.float32)
    require(raw.ndim == 1 and feat.shape == (len(raw), 512) and proto.shape == (NUM_BASE, 512) and
            np.isfinite(feat).all() and np.isfinite(proto).all(), "invalid simulation inputs")
    result = np.full(len(raw), -1, dtype=np.int16)
    current = proto.copy()
    for c in range(NUM_BASE):
        mask = raw == c
        if not mask.any():
            continue
        mean = feat[mask].mean(axis=0)
        denom = max(float(np.linalg.norm(mean)), 1e-8) * max(float(np.linalg.norm(proto[c])), 1e-8)
        if float(np.dot(mean, proto[c]) / denom) >= ps_thresh:
            result[mask] = c
            current[c] = mean
    norms = np.maximum(np.linalg.norm(current, axis=1), 1e-8)
    unit = current / norms[:, None]
    missing = np.flatnonzero(result == -1)
    for start in range(0, len(missing), 16384):
        index = missing[start:start + 16384]
        f = feat[index]
        scores = (f / np.maximum(np.linalg.norm(f, axis=1), 1e-8)[:, None]).dot(unit.T)
        best = np.argmax(scores, axis=1)
        maximum = scores[np.arange(len(index)), best]
        result[index[maximum >= ai_thresh]] = best[maximum >= ai_thresh]
    return result


def make_records(scene, target, known, inst):
    ids = scene["point_index"]
    require(len(target) == len(ids), "target shape mismatch")
    result = np.empty(len(ids), dtype=RECORD_DTYPE)
    result["target"], result["raw"], result["known"] = target, scene["raw_pred"], known[ids]
    result["instance"], result["confidence"], result["valid"] = inst
    result["margin"], result["top"] = scene["vlm_margin"], scene["vlm_top1_prob"]
    return result


def make_class_records(scene, base, known, inst):
    native_base = base[scene["point_index"]] >= 0
    target = np.where((scene["orig_ai"] >= NUM_BASE) & ~native_base, scene["orig_ai"], -1)
    records = make_records(scene, target, known, inst)
    records["known"][native_base] = -1
    return records


class ExactMedian:
    """Exact float32 median with two bounded histograms over ordered float bits."""
    def __init__(self):
        self.high = np.zeros(65536, dtype=np.int64)
        self.low = {}
        self.targets = []

    def add(self, values):
        v = np.asarray(values, dtype=np.float32)
        require(np.isfinite(v).all() and np.all((v >= 0) & (v <= 1)), "invalid quantile values")
        bits = v.view(np.uint32) & np.uint32(0x7fffffff)
        self.high += np.bincount(bits >> 16, minlength=65536)

    def prepare(self):
        total = int(self.high.sum())
        require(total > 0, "empty fit-only quantile data")
        cumulative = np.cumsum(self.high)
        for rank in ((total - 1) // 2, total // 2):
            hi = int(np.searchsorted(cumulative, rank, side="right"))
            before = int(cumulative[hi - 1]) if hi else 0
            self.targets.append((hi, rank - before))
            self.low.setdefault(hi, np.zeros(65536, dtype=np.int64))

    def add_low(self, values):
        bits = np.asarray(values, dtype=np.float32).view(np.uint32) & np.uint32(0x7fffffff)
        for hi, counts in self.low.items():
            selected = bits[(bits >> 16) == hi] & 65535
            counts += np.bincount(selected, minlength=65536)

    def value(self):
        values = []
        for hi, rank in self.targets:
            lo = int(np.searchsorted(np.cumsum(self.low[hi]), rank, side="right"))
            values.append(float(np.array([(hi << 16) | lo], dtype=np.uint32).view(np.float32)[0]))
        return (values[0] + values[1]) / 2.0


def spool_quantiles(paths):
    margin, conf = ExactMedian(), ExactMedian()
    for low in (False, True):
        if low:
            margin.prepare()
            conf.prepare()
        for path in paths:
            a = np.load(str(path), mmap_mode="r", allow_pickle=False)
            use = a["target"] >= 0
            (margin.add_low if low else margin.add)(a["margin"][use])
            (conf.add_low if low else conf.add)(a["confidence"][use & a["valid"]])
    return {"semantic_margin": margin.value(), "instance_conf": conf.value()}


def bins_for(a, q):
    return rs.evidence_bins(a["raw"] == a["instance"], a["margin"] >= q["semantic_margin"],
                            a["confidence"] >= q["instance_conf"])


class GroupEvidence:
    def __init__(self):
        self.groups = defaultdict(lambda: [0, 0])
        self.unknown = self.invalid = self.candidates = 0

    def add(self, group, a, q):
        candidates = a["target"] >= 0
        self.candidates += int(candidates.sum())
        self.unknown += int((candidates & (a["known"] == -1)).sum())
        self.invalid += int((candidates & (a["known"] >= 0) & ~a["valid"]).sum())
        keep = candidates & (a["known"] >= 0) & a["valid"]
        if not keep.any():
            return
        b = a[keep]
        bins = bins_for(b, q)
        keys = b["target"].astype(np.int64) * rs.NUM_BINS + bins
        good = b["target"] == b["known"]
        for key in np.unique(keys):
            at = keys == key
            value = self.groups[(group, int(key // rs.NUM_BINS), int(key % rs.NUM_BINS))]
            value[0] += int(at.sum())
            value[1] += int(good[at].sum())

    def arrays(self, scene_codes):
        keys = sorted(self.groups)
        groups = np.array([(scene_codes[g], c, b) for g, c, b in keys], dtype=np.int64).reshape(-1, 3)
        means = np.array([self.groups[k][1] / self.groups[k][0] for k in keys], dtype=np.float64)
        return groups, means, sum(v[0] for v in self.groups.values())


def fit_grouped(prior, classes):
    scenes = sorted({k[0] for k in prior.groups} | {k[0] for k in classes.groups})
    codes = {scene: i for i, scene in enumerate(scenes)}
    pg, pm, pn = prior.arrays(codes)
    cg, cm, cn = classes.arrays(codes)
    require(pn > 0 and cn > 0, "empty known valid prior or class evidence")
    sums = np.bincount(pg[:, 0], weights=pm)
    counts = np.bincount(pg[:, 0])
    active = counts > 0
    grand = float(np.mean(sums[active] / counts[active]))
    bp, bc = rs._shared_prior(pg, pm, pg[:, 2], rs.NUM_BINS, grand)
    sp, _ = rs._shared_prior(pg, pm, pg[:, 2] // 2, 4, grand)
    ids, inverse = np.unique(cg[:, 1], return_inverse=True)
    cs = np.zeros((len(ids), rs.NUM_BINS))
    cc = np.zeros((len(ids), rs.NUM_BINS), dtype=np.int64)
    neg = np.zeros_like(cc)
    np.add.at(cs, (inverse, cg[:, 2]), cm)
    np.add.at(cc, (inverse, cg[:, 2]), 1)
    np.add.at(neg, (inverse, cg[:, 2]), cm < 1)
    scores = np.where(neg > 0, (cs + rs.KAPPA * bp) / (cc + rs.KAPPA), bp)
    return rs.ReliabilityModel(grand, False, tuple(map(float, bp)), tuple(map(float, sp)),
        tuple(map(int, ids)), tuple(tuple(map(float, row)) for row in scores), tuple(map(int, bc)), pn, cn)


def dev_report(paths, model, q):
    report = {}
    for k in (1, 5):
        grouped = defaultdict(list)
        for scene, kk, path in paths:
            if kk == k:
                grouped[scene].append(path)
        unknown = invalid = candidates = 0
        scene_ids = []
        precision = {c: {"reliability": [], "top1_confidence": [], "coverage": []}
                     for c in (.25, .5, .75)}
        for scene in sorted(grouped):
            parts = []
            for path in grouped[scene]:
                a = np.load(str(path), mmap_mode="r", allow_pickle=False)
                selected = a["target"] >= 0
                candidates += int(selected.sum())
                unknown += int((selected & (a["known"] == -1)).sum())
                selected &= a["known"] >= 0
                b = a[selected]
                invalid += int((~b["valid"]).sum())
                if not len(b):
                    continue
                r = np.full(len(b), model.global_prior, dtype=np.float64)
                valid = b["valid"]
                if valid.any():
                    r[valid] = model.score(b["target"][valid], bins_for(b[valid], q))
                parts.append((r, b["top"].copy(), b["target"] == b["known"]))
            if not parts:
                continue
            scene_ids.append(scene)
            r, top, correct = [np.concatenate([p[i] for p in parts]) for i in range(3)]
            for coverage in (.25, .5, .75):
                count = max(1, int(math.ceil(len(r) * coverage)))
                precision[coverage]["coverage"].append(count / len(r))
                for name, scores in (("reliability", r), ("top1_confidence", top)):
                    order = np.argsort(-scores, kind="stable")[:count]
                    precision[coverage][name].append(float(correct[order].mean()))
        require(scene_ids, "empty known dev data for meta K=" + str(k))
        curves = {str(int(c * 100)): dict(
            reliability=float(np.mean(precision[c]["reliability"])),
            top1_confidence=float(np.mean(precision[c]["top1_confidence"])),
            mean_actual_coverage=float(np.mean(precision[c]["coverage"]))) for c in precision}
        report[str(k)] = dict(scene_ids=scene_ids, scene_count=len(scene_ids),
                              candidates=candidates, unknown_gt_excluded=unknown,
                              instance_unknown_global_fallback=invalid, precision=curves)
    return report


def run(args):
    inputs = Inputs()
    ctx = load_context(args, inputs)
    fit, dev, eligible = split_groups(ctx["dataset"], ctx["groups"], ctx["support_groups"],
                                      args.max_fit_scenes, args.max_dev_scenes)
    selected, prototypes = choose_meta_support(ctx, inputs, eligible)
    meta_groups = {v[0] for values in selected.values() for v in values}
    fit |= meta_groups
    require(not (fit & dev), "fit/dev original scene leakage")
    query_fit = fit - meta_groups
    require(query_fit, "no independent fit query scenes after meta support exclusion")
    config = ctx["prior"]["identity"]["config"]
    prior, class_evidence = GroupEvidence(), GroupEvidence()
    verified_predictions = {}
    with tempfile.TemporaryDirectory(prefix="pdcat_reliability_") as temp:
        folder = Path(temp)
        fit_paths, dev_paths, class_paths = [], [], []
        index = 0
        for group in sorted(fit | dev):
            verified_predictions[group] = verify_prediction(ctx, inputs, group)
            for rel in sorted(ctx["groups"][group]):
                base = load_base(ctx, inputs, rel)
                if group in query_fit or group in dev:
                    a = load_scene(ctx, inputs, ctx["prior"], rel, features=True)
                    inst = load_instance(ctx, inputs, rel, a["point_index"])
                    for k in (1, 5):
                        target = simulate_ps_ai(a["raw_pred"], a["all_feats"], prototypes[k],
                                                config["ps"], config["ai"])
                        records = make_records(a, target, base, inst)
                        path = folder / ("{}.npy".format(index)); index += 1
                        np.save(str(path), records, allow_pickle=False)
                        if group in query_fit:
                            fit_paths.append((group, k, path))
                        else:
                            dev_paths.append((group, k, path))
                    del a
                if group in ctx["support_groups"]:
                    known = known_gt(ctx, inputs, rel, base)
                    a = load_scene(ctx, inputs, ctx["teacher"], rel)
                    inst = load_instance(ctx, inputs, rel, a["point_index"])
                    path = folder / ("{}.npy".format(index)); index += 1
                    np.save(str(path), make_class_records(a, base, known, inst), allow_pickle=False)
                    class_paths.append((group, path))
        q = spool_quantiles([p for _, _, p in fit_paths])
        for group, _, path in fit_paths:
            prior.add(group, np.load(str(path), mmap_mode="r", allow_pickle=False), q)
        for group, path in class_paths:
            class_evidence.add(group, np.load(str(path), mmap_mode="r", allow_pickle=False), q)
        model = fit_grouped(prior, class_evidence)
        development = dev_report(dev_paths, model, q)
    inputs.recheck()
    table = {name: getattr(model, name) for name in rs.ReliabilityModel.__slots__}
    supports = {str(c): [dict(scene=g, relative_path=rel, positive_points=n) for g, rel, _, n in rows]
                for c, rows in selected.items()}
    payload = dict(schema=SCHEMA, complete=True,
        provenance=dict(fit_split="train", validation_gt_used=False, test_gt_used=False,
            support_sha256=ctx["entry"]["support_sha256"], class_names=ctx["ds"]["classes"],
            semantic_margin="softmax_top2_difference", agreement="vlm_argmax_equals_instance_label",
            dataset=ctx["dataset"], registration=ctx["key"], adapter_sha256=ctx["adapter_sha"],
            registration_sha256=ctx["entry"]["sha256"], prior_teacher_manifest_sha256=ctx["prior"]["manifest_sha256"],
            teacher_manifest_sha256=ctx["teacher"]["manifest_sha256"],
            instance_manifest_sha256=ctx["instance"]["manifest_sha256"],
            instance_source_manifest_sha256=ctx["instance"]["manifest"]["source_manifest_sha256"],
            prior_config_sha256=ctx["prior"]["identity"]["config_sha256"],
            config_sha256=ctx["teacher"]["identity"]["config_sha256"],
            config_hash_source="semantic export identity; config file not supplied to fitter",
            prior_support_sha256=ctx["prior"]["entry"]["support_sha256"],
            prior_registration_sha256=ctx["prior"]["entry"]["sha256"],
            teacher_weight_sha256=ctx["teacher"]["identity"]["teacher_weight_sha256"],
            support_mask_sha256={r["mask_path"]: r["mask_sha256"] for r in ctx["records"]},
            source_prediction_sha256=verified_predictions, fit_scene_ids=sorted(fit),
            fit_query_scene_ids=sorted(query_fit), dev_scene_ids=sorted(dev),
            registered_support_scene_ids=sorted(ctx["support_groups"]), meta_support=supports,
            split="sha256 original-scene 80/20; registered support forced fit; deterministic scene caps",
            quantiles="exact median of unlabeled fit pseudo candidates; confidence uses valid instance only",
            mask_semantics=dict(
                prior="base labels are hidden simulated-novel ground truth; unknown remains excluded",
                class_evidence="native base points excluded; only registered true masks are known; "
                               "another registered novel class may be a negative; all other points unknown"),
            limitations="training base-to-novel proxy, FP16 feature approximation; no novel deployment guarantee",
            ps_thresh=config["ps"], ai_thresh=config["ai"], max_fit_scenes=args.max_fit_scenes,
            max_dev_scenes=args.max_dev_scenes),
        model=table, quantiles=q, development=development,
        counts=dict(prior_candidates=prior.candidates, prior_unknown_gt_excluded=prior.unknown,
                    prior_known_instance_unknown=prior.invalid, class_candidates=class_evidence.candidates,
                    class_unknown_gt_excluded=class_evidence.unknown,
                    class_known_instance_unknown=class_evidence.invalid))
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "reliability.json"
    require(not destination.exists(), "reliability output already exists")
    encoded = (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with destination.open("xb") as stream:
        stream.write(encoded)
    return destination, payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--prior-teacher-dir", required=True)
    parser.add_argument("--teacher-dir", required=True)
    parser.add_argument("--instance-dir", required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-fit-scenes", type=int, default=96)
    parser.add_argument("--max-dev-scenes", type=int, default=32)
    args = parser.parse_args(argv)
    path, payload = run(args)
    print(json.dumps(dict(output=str(path), prior_records=payload["model"]["prior_records_used"],
                          class_records=payload["model"]["class_records_used"],
                          development=payload["development"]), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
