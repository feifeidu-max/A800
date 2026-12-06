#!/usr/bin/env python3
"""Export budget-bound, original-point-indexed frozen RegionPLC evidence.

This program never opens original semantic or instance labels. The adapter is
an integrity contract, not a sandbox for untrusted Python code. Run only after
the GPU reservation starts, in the independent Pointcept repository.
"""

import argparse
import ast
import collections
import hashlib
import json
import logging
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import numpy as np


WEIGHT_SHA256 = "2386bc977085fcdf59bf6d714bf6a983eb25bb0470d455b75add36502944aeaf"
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
GEOMETRY_FILES = ("coord.npy", "color.npy", "normal.npy")
SCHEMA = "pdcat_strict_regionplc_v1"
UTC8 = timezone(timedelta(hours=8))


class DeadlineReached(RuntimeError):
    pass


def check_gpu_deadline(now=None):
    value = os.environ.get("PDCAT_GPU_DEADLINE_UTC8", "").strip()
    require(value, "PDCAT_GPU_DEADLINE_UTC8 is required before GPU work")
    try:
        deadline = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError as exc:
        raise ValueError("invalid PDCAT_GPU_DEADLINE_UTC8 ISO timestamp") from exc
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC8)
    now = datetime.now(timezone.utc) if now is None else now
    require(now.tzinfo is not None, "deadline comparison requires an aware clock")
    seconds = (deadline - now).total_seconds()
    if seconds < 300:
        raise DeadlineReached("less than 300 seconds remain before GPU deadline {}".format(value))
    return seconds


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest_json(value):
    return digest_bytes(json_bytes(value))


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def sha_file(path):
    with Path(path).open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        after = os.fstat(stream.fileno())
    current = Path(path).stat()
    require(signature(before) == signature(after) == signature(current), "file changed while hashing: " + str(path))
    return digest.hexdigest()


def checked_relative(value):
    require(isinstance(value, str) and value and "\\" not in value and "\x00" not in value,
            "invalid relative path")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    require(not posix.is_absolute() and not windows.is_absolute() and not windows.drive and
            all(x not in ("", ".", "..") for x in value.split("/")) and str(posix) == value,
            "noncanonical or escaping relative path: " + value)
    return value


def inside(root, relative):
    relative = checked_relative(relative)
    root = Path(root).resolve(strict=True)
    candidate = root / relative
    resolved = candidate.resolve(strict=True)
    require(resolved != root and root in resolved.parents and candidate == resolved,
            "asset escapes its root or traverses a symlink: " + str(candidate))
    require(resolved.is_file(), "missing regular file: " + str(resolved))
    return resolved


def disjoint(first, second):
    first, second = Path(first).resolve(), Path(second).resolve()
    return first != second and first not in second.parents and second not in first.parents


def read_npy(path, expected_sha=None):
    with Path(path).open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        actual = digest.hexdigest()
        require(expected_sha is None or actual == expected_sha, "SHA-256 mismatch: " + str(path))
        stream.seek(0)
        array = np.load(stream, allow_pickle=False)
        after = os.fstat(stream.fileno())
    require(signature(before) == signature(after) == signature(Path(path).stat()),
            "file changed while reading: " + str(path))
    require(isinstance(array, np.ndarray), "expected an NPY array")
    return array, actual


def geometry_path(root, relative, filename):
    # Reject forbidden assets before path resolution or file opening.
    require(filename in GEOMETRY_FILES, "original GT and non-geometry assets are forbidden")
    checked_relative(relative)
    require(len(PurePosixPath(relative).parts) == 2, "geometry sample must be split/name")
    return inside(root, relative + "/" + filename)


def geometry_signature(root, relative, base):
    result = {name: sha_file(geometry_path(root, relative, name)) for name in GEOMETRY_FILES}
    require(result["coord.npy"] == base["coord_sha256"], "coordinate identity mismatch: " + relative)
    return result


def load_geometry(root, relative, n_points, expected):
    result = {}
    for filename in GEOMETRY_FILES:
        array, _ = read_npy(geometry_path(root, relative, filename), expected[filename])
        require(array.shape == (n_points, 3) and np.issubdtype(array.dtype, np.number) and
                np.isfinite(array).all(), "invalid geometry: " + relative + "/" + filename)
        result[filename[:-4]] = array.astype(np.float32, copy=False)
    result["name"] = PurePosixPath(relative).name
    return result


def load_adapter(path, dataset, shot, fold):
    path = Path(path).resolve(strict=True)
    require(path.name == "adapter.json", "expected completed adapter.json")
    raw = path.read_bytes()
    adapter = json.loads(raw)
    require(adapter.get("schema") == "pdcat_budget_adapter_v1" and adapter.get("complete") is True,
            "budget adapter is not complete")
    require(dataset in ("sc200", "scpp") and shot in (1, 5) and 1 <= fold <= 5,
            "invalid dataset/shot/fold")
    root = path.parent
    spec = adapter["datasets"][dataset]
    geometry_root = Path(spec["original_geometry_root"])
    require(geometry_root.is_absolute() and geometry_root.is_dir(), "invalid geometry root")
    geometry_root = geometry_root.resolve(strict=True)
    require(disjoint(root, geometry_root), "adapter and geometry roots must be disjoint")
    base, novel = spec["base_names"], spec["novel_names"]
    require(isinstance(base, list) and isinstance(novel, list) and len(base) == 12 and
            len(novel) == (45 if dataset == "sc200" else 18) and
            all(isinstance(x, str) and x for x in base + novel) and
            len(set(base + novel)) == len(base + novel) and spec["classes"] == base + novel,
            "invalid base-first class table")
    mapping = spec["raw_id_to_basefirst"]
    require(isinstance(mapping, dict) and len(mapping) == len(base) + len(novel) and
            all(isinstance(k, str) and k.isdigit() and str(int(k)) == k and
                type(v) is int for k, v in mapping.items()) and
            set(mapping.values()) == set(range(len(base) + len(novel))), "invalid raw class mapping")
    prefixes = spec.get("allowed_train_prefixes")
    require(isinstance(prefixes, list) and prefixes and all(checked_relative(p) == p and "/" not in p
                                                           for p in prefixes), "invalid training prefixes")
    require(set(spec.get("geometry_filenames", [])) == set(GEOMETRY_FILES), "invalid geometry allowlist")
    labels = spec["base_labels"]
    require(isinstance(labels, dict) and labels, "no base labels")
    for rel, item in labels.items():
        checked_relative(rel)
        parts = PurePosixPath(rel).parts
        require(len(parts) == 2 and parts[0] in prefixes and isinstance(item, dict), "invalid base sample")
        require(item.get("path") == "base/{}/{}.npy".format(dataset, rel) and
                type(item.get("n_points")) is int and item["n_points"] > 0 and
                valid_sha(item.get("sha256")) and valid_sha(item.get("coord_sha256")),
                "invalid projected-label record: " + rel)
    key = "{}_k{}_r{}".format(dataset, shot, fold)
    entry = adapter["registrations"][key]
    require(entry.get("dataset") == dataset and entry.get("shot") == shot and entry.get("fold") == fold and
            valid_sha(entry.get("sha256")) and valid_sha(entry.get("support_sha256")),
            "invalid registration identity")
    require(entry.get("path") == "registrations/{}.json".format(key), "invalid registration path")
    reg_path = inside(root, entry["path"])
    reg_bytes = reg_path.read_bytes()
    require(digest_bytes(reg_bytes) == entry["sha256"], "registration SHA-256 mismatch")
    registry = json.loads(reg_bytes)
    require(registry.get("schema") == "pdcat_budget_registration_v1" and
            all(registry.get(k) == entry[k] for k in ("dataset", "shot", "fold", "support_sha256")),
            "registration metadata mismatch")
    records = registry.get("records")
    require(isinstance(records, list) and len(records) == len(novel) * shot, "wrong support count")
    seen, counts = set(), collections.Counter()
    for item in records:
        rel, raw_id, cls = item["relative_path"], item["raw_id"], item["basefirst_id"]
        require(type(raw_id) is int and type(cls) is int and mapping.get(str(raw_id)) == cls and
                len(base) <= cls < len(base) + len(novel) and rel in labels, "invalid support class/sample")
        require((raw_id, rel) not in seen, "duplicate support sample")
        seen.add((raw_id, rel))
        counts[cls] += 1
        b = labels[rel]
        require(item.get("mask_path") == "masks/{}/{}/{}.npy".format(dataset, raw_id, rel) and
                valid_sha(item.get("mask_sha256")) and item.get("n_points") == b["n_points"] and
                item.get("coord_sha256") == b["coord_sha256"] and
                type(item.get("positive_count")) is int and item["positive_count"] > 0,
                "invalid support mask binding")
    require(set(counts) == set(range(len(base), len(base) + len(novel))) and
            all(count == shot for count in counts.values()), "support does not cover all novel classes and shots")
    return dict(path=path, root=root, sha256=digest_bytes(raw), spec=spec, geometry_root=geometry_root,
                dataset=dataset, shot=shot, fold=fold, key=key, entry=entry, records=records)


def load_base(adapter, rel):
    item = adapter["spec"]["base_labels"][rel]
    array, _ = read_npy(inside(adapter["root"], item["path"]), item["sha256"])
    require(array.shape == (item["n_points"],) and np.issubdtype(array.dtype, np.integer) and
            np.all((array >= -1) & (array < len(adapter["spec"]["base_names"]))),
            "invalid base-only labels: " + rel)
    return array.astype(np.int32, copy=False)


def support_evidence(adapter):
    evidence = []
    for record in adapter["records"]:
        rel = record["relative_path"]
        base = adapter["spec"]["base_labels"][rel]
        geometry = geometry_signature(adapter["geometry_root"], rel, base)
        mask, _ = read_npy(inside(adapter["root"], record["mask_path"]), record["mask_sha256"])
        labels = load_base(adapter, rel)
        require(mask.dtype == np.bool_ and mask.shape == (base["n_points"],) and
                int(mask.sum()) == record["positive_count"] and not np.any(mask & (labels != -1)),
                "invalid or base-overlapping support mask: " + rel)
        evidence.append(dict(relative_path=rel, raw_id=record["raw_id"], basefirst_id=record["basefirst_id"],
                             mask_sha256=record["mask_sha256"], base_sha256=base["sha256"], geometry=geometry))
    return evidence


def voxel_pick(coord, seed, grid_size=0.02):
    require(coord.ndim == 2 and coord.shape[1] == 3 and len(coord) > 0 and grid_size == 0.02,
            "voxel input must be nonempty Nx3 at 0.02 m")
    grid = np.floor(coord / np.float64(grid_size)).astype(np.int64)
    grid -= grid.min(axis=0)
    h = np.full(len(grid), np.uint64(14695981039346656037), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for column in range(3):
            h *= np.uint64(1099511628211)
            h ^= grid[:, column].astype(np.uint64)
    order = np.argsort(h, kind="stable")
    _, counts = np.unique(h[order], return_counts=True)
    rng = np.random.RandomState(seed & 0x7fffffff)
    picks = np.cumsum(np.r_[0, counts[:-1]]) + rng.randint(0, counts.max(), counts.size) % counts
    return np.sort(order[picks].astype(np.int64))


def spatial_partitions(coord, cap):
    require(coord.ndim == 2 and coord.shape[1] == 3 and len(coord) > 0 and cap > 0,
            "invalid spatial partition input")
    pending, result = [np.arange(len(coord), dtype=np.int64)], []
    while pending:
        ids = pending.pop()
        if len(ids) <= cap:
            result.append(ids)
            continue
        axis = int(np.argmax(np.ptp(coord[ids], axis=0)))
        order = np.lexsort((ids, coord[ids, axis]))
        middle = len(ids) // 2
        pending.append(ids[order[middle:]])
        pending.append(ids[order[:middle]])
    return result


def center_shift(coord, apply_z):
    low, high = coord.min(axis=0), coord.max(axis=0)
    shift = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2,
                      low[2] if apply_z else 0], dtype=coord.dtype)
    return coord - shift


def top1_and_margin(logits):
    import torch
    require(logits.ndim == 2 and logits.shape[1] >= 2 and bool(torch.isfinite(logits).all()),
            "VLM logits must be finite with at least two classes")
    probs = torch.softmax(logits.float(), dim=1)
    top = torch.topk(probs, k=2, dim=1).values
    return top[:, 0], top[:, 0] - top[:, 1]


def refine_predictions(torch, trainer, predictions, features, labels, num_base, num_total, ps, ai, enable_ai):
    require(predictions.ndim == labels.ndim == 1 and features.ndim == 2 and
            len(predictions) == len(features) == len(labels) and
            bool(torch.isfinite(features).all()) and
            bool(((predictions >= 0) & (predictions < num_total)).all()), "invalid teacher output")
    filtered = trainer.pseudo_label_selection(predictions.clone(), features, [len(labels)], ps_thresh=ps)
    refined = filtered.clone()
    if enable_ai:
        bg = labels == -1
        bg_pred, bg_features = filtered[bg], features[bg]
        current = {}
        for class_id in bg_pred.unique():
            cid = int(class_id.item())
            if cid >= 0:
                require(num_base <= cid < num_total, "PS returned an invalid class")
                current[cid] = bg_features[bg_pred == cid].mean(dim=0)
        prototypes = torch.stack([current.get(cid, trainer.vlm_novel_proto[cid - num_base])
                                  for cid in range(num_base, num_total)])
        target = (filtered == -1) & bg
        if bool(target.any()):
            similarities = torch.cosine_similarity(features[target, None, :], prototypes[None, :, :], dim=-1)
            maximum, indices = similarities.max(dim=1)
            refined[target] = torch.where(maximum >= ai, indices + num_base, -1)
    return filtered, refined


def write_json_atomic(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(json_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(tmp), str(path))


def write_npz_atomic(path, arrays):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(tmp), str(path))
    return sha_file(path)


def check_resume_identity(previous, current):
    require(previous == current, "resume identity mismatch (adapter/teacher/config/support/settings)")


def validate_scene_archive(path, row, identity, n_classes, save_features):
    require(path.is_file() and sha_file(path) == row["sha256"], "resume scene SHA-256 mismatch: " + str(path))
    with np.load(str(path), allow_pickle=False) as data:
        required = {"scene_id", "relative_path", "point_index", "n_vertices", "raw_pred", "ps_pred",
                    "orig_ai", "vlm_top1_prob", "vlm_margin", "region_label_space", "identity_sha256",
                    "prototype_sha256"}
        if save_features:
            required.add("all_feats")
        require(set(data.files) == required and str(data["identity_sha256"].item()) == digest_json(identity),
                "resume scene fields or identity mismatch")
        require(str(data["relative_path"].item()) == row["relative_path"] and
                str(data["scene_id"].item()) == PurePosixPath(row["relative_path"]).name and
                str(data["region_label_space"].item()) == "basefirst" and
                str(data["prototype_sha256"].item()) == row["prototype_sha256"], "scene identity mismatch")
        ids, vertices = data["point_index"], int(data["n_vertices"].item())
        require(vertices > 0 and vertices == row["n_vertices"] and ids.ndim == 1 and
                np.issubdtype(ids.dtype, np.integer) and 0 < len(ids) == row["n_exported"] <= vertices and
                row["n_uncovered"] == vertices - len(ids) and row["coverage"] == len(ids) / vertices and
                np.all((ids >= 0) & (ids < vertices)) and
                (len(ids) < 2 or np.all(ids[1:] > ids[:-1])), "invalid original point IDs or coverage")
        for name in ("raw_pred", "ps_pred", "orig_ai"):
            values = data[name]
            require(values.shape == ids.shape and np.issubdtype(values.dtype, np.integer) and
                    np.all((values >= (-1 if name != "raw_pred" else 0)) & (values < n_classes)),
                    "invalid scene prediction: " + name)
        for name in ("vlm_top1_prob", "vlm_margin"):
            values = data[name]
            require(values.shape == ids.shape and np.isfinite(values).all() and
                    np.all((values >= 0) & (values <= 1)), "invalid scene confidence: " + name)
        if save_features:
            require(data["all_feats"].dtype == np.float16 and data["all_feats"].shape == (len(ids), 512) and
                    np.isfinite(data["all_feats"]).all(), "invalid scene features")


def scene_input_identity(adapter, rel):
    item = adapter["spec"]["base_labels"][rel]
    base_path = inside(adapter["root"], item["path"])
    require(sha_file(base_path) == item["sha256"], "base-label SHA-256 mismatch: " + rel)
    return dict(relative_path=rel, n_points=item["n_points"], base_sha256=item["sha256"],
                geometry=geometry_signature(adapter["geometry_root"], rel, item))


def select_scenes(adapter, prefix):
    checked_relative(prefix)
    require("/" not in prefix and prefix in adapter["spec"]["allowed_train_prefixes"],
            "data prefix is not an allowed train split")
    paths = sorted(x for x in adapter["spec"]["base_labels"] if x.startswith(prefix + "/"))
    require(paths, "no projected training samples for split: " + prefix)
    directory = adapter["geometry_root"] / prefix
    require(directory.is_dir() and directory.resolve() == directory, "invalid training split directory")
    actual = set()
    for item in directory.iterdir():
        require(not item.is_symlink(), "symlink in training split")
        if item.is_dir():
            actual.add(prefix + "/" + item.name)
    require(actual == set(paths), "adapter and geometry training inventories differ")
    return paths


def hash_teacher_code(repo):
    paths = [repo / "pointcept/engines/train.py", repo / "pointcept/datasets/transform.py"]
    pla = repo / "pointcept/models/PLA"
    require(pla.is_dir(), "missing RegionPLC source tree")
    paths.extend(p for p in pla.rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".yml"))
    require(len(paths) > 2, "missing RegionPLC source files")
    result = {}
    for path in sorted(set(paths)):
        require(path.resolve() == path and repo in path.parents, "linked teacher source is forbidden")
        result[str(path.relative_to(repo)).replace("\\", "/")] = sha_file(path)
    return digest_json(result)


def config_literal(node):
    if isinstance(node, ast.Call):
        require(isinstance(node.func, ast.Name) and node.func.id == "dict" and
                not node.args and all(item.arg is not None for item in node.keywords),
                "config contains a nonliteral call")
        keys = [item.arg for item in node.keywords]
        require(len(keys) == len(set(keys)), "duplicate config key")
        return {item.arg: config_literal(item.value) for item in node.keywords}
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [config_literal(item) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict):
        require(all(key is not None for key in node.keys), "config contains dictionary expansion")
        keys = [config_literal(key) for key in node.keys]
        require(len(keys) == len(set(keys)), "duplicate config key")
        return {key: config_literal(value) for key, value in zip(keys, node.values)}
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError) as exc:
        raise ValueError("config contains a nonliteral value") from exc


def parse_config(config_path, dataset, shot, fold, adapter):
    tree = ast.parse(config_path.read_bytes(), filename=str(config_path))
    wanted = {"data", "k_shot", "ps_thresh", "ai_thresh", "enable_ai"}
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in wanted:
                require(target.id not in values, "duplicate config assignment: " + target.id)
                values[target.id] = config_literal(node.value)
    require({"data", "k_shot", "ps_thresh", "ai_thresh"} <= set(values), "missing config settings")
    data = values["data"]
    reg = data["regis{}".format(fold)]
    require(values["k_shot"] == shot and reg["k_shot"] == shot and reg["seed"] == 10 * fold,
            "config shot/fold does not match registration")
    require(data["num_bases"] == len(adapter["spec"]["base_names"]) and
            data["num_base_novels"] == len(adapter["spec"]["classes"]), "config class count mismatch")
    expected_type = "ScanNet200" if dataset == "sc200" else "ScanNetPP"
    require(str(data["train"]["type"]).startswith(expected_type) and str(reg["type"]).startswith(expected_type),
            "config dataset does not match adapter")
    require(isinstance(data["train"]["split"], str), "config train split must be a string")
    transforms = [dict(x) for x in reg["transform"]]
    require([x.get("type") for x in transforms] == ["CenterShift", "GridSample", "CenterShift",
                                                     "NormalizeColor", "ToTensor", "Collect"],
            "unsupported original support transform")
    grid = transforms[1]
    require(grid.get("grid_size") == 0.02 and grid.get("mode") == "train" and
            grid.get("hash_type", "fnv") == "fnv", "unsupported registration voxelization")
    ps, ai, enable = float(values["ps_thresh"]), float(values["ai_thresh"]), values.get("enable_ai", True)
    require(np.isfinite(ps) and np.isfinite(ai) and -1 <= ps <= 1 and -1 <= ai <= 1 and
            type(enable) is bool, "invalid PS/AI configuration")
    return dict(train_split=data["train"]["split"], transforms=transforms, ps=ps, ai=ai, enable_ai=enable)


def init_teacher(repo, weight, clip_path, cfg_values, adapter):
    import torch
    import clip.clip as clip_module
    from pcseg.config import cfg as pcseg_cfg
    from pointcept.engines.train import GFS_VL_Trainer
    require(torch.cuda.is_available(), "CUDA unavailable; do not start this exporter before the GPU reservation")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    pcseg_cfg.LOCAL_RANK = 0
    trainer = object.__new__(GFS_VL_Trainer)
    data = SimpleNamespace(num_bases=len(adapter["spec"]["base_names"]),
                           num_base_novels=len(adapter["spec"]["classes"]))
    trainer.cfg = SimpleNamespace(data=data, vlm_3d_weight=str(weight), ps_thresh=cfg_values["ps"],
                                  ai_thresh=cfg_values["ai"], enable_ai=cfg_values["enable_ai"])
    trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(base_class_names=adapter["spec"]["base_names"],
                                                                    novel_class_names=adapter["spec"]["novel_names"]))
    trainer.logger = logging.getLogger("pdcat.strict_teacher")
    trainer.logger.addHandler(logging.StreamHandler())
    trainer.logger.setLevel(logging.INFO)
    original_download = clip_module._download

    def local_clip_only(url, root):
        require(Path(root).resolve() == clip_path.parent and str(url).endswith("/ViT-B-32.pt") and
                CLIP_SHA256 in str(url) and sha_file(clip_path) == CLIP_SHA256,
                "CLIP must use the verified offline local cache")
        return str(clip_path)

    clip_module._download = local_clip_only
    try:
        with torch.no_grad():
            trainer.build_zero_shot_model()
    finally:
        clip_module._download = original_download
    trainer.VLM_3D.eval()
    require(all(not p.requires_grad for p in trainer.VLM_3D.parameters()), "VLM parameters are not frozen")
    return torch, trainer


def support_loader(adapter, evidence, transforms, cap, torch):
    from pointcept.datasets.transform import Compose
    transform = Compose(transforms)
    for record, binding in zip(adapter["records"], evidence):
        rel = record["relative_path"]
        data = load_geometry(adapter["geometry_root"], rel, record["n_points"], binding["geometry"])
        mask, _ = read_npy(inside(adapter["root"], record["mask_path"]), record["mask_sha256"])
        require(mask.dtype == np.bool_ and mask.shape == (record["n_points"],) and
                int(mask.sum()) == record["positive_count"], "support mask changed")
        data["segment"] = np.where(mask, record["basefirst_id"], -1).astype(np.int32)
        seed = int(digest_json(dict(support=adapter["entry"]["support_sha256"], record=binding))[:8], 16)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        data = transform(data)
        require(all(k in data for k in ("coord", "color", "segment", "offset")) and
                len(data["coord"]) == len(data["segment"]) and len(data["coord"]) > 0,
                "support transform lost aligned points")
        n = len(data["coord"])
        for ids in spatial_partitions(data["coord"].cpu().numpy(), cap):
            check_gpu_deadline()
            selected = torch.as_tensor(ids, dtype=torch.long)
            batch = {key: value[selected] if isinstance(value, torch.Tensor) and value.ndim > 0 and
                     len(value) == n and key != "offset" else value for key, value in data.items()}
            batch["offset"] = torch.tensor([len(ids)], dtype=torch.long)
            yield batch


def scene_arrays(adapter, rel, binding, trainer, torch, cfg_values, cap, save_features, identity, prototype_sha256):
    base_record = adapter["spec"]["base_labels"][rel]
    data = load_geometry(adapter["geometry_root"], rel, base_record["n_points"], binding["geometry"])
    labels = load_base(adapter, rel)
    coord = center_shift(data["coord"], True)
    seed = int(hashlib.sha256(rel.encode("utf-8")).hexdigest()[:8], 16)
    ids = voxel_pick(coord, seed)
    coord_kept, color_kept, labels_kept = coord[ids], data["color"][ids] / 127.5 - 1.0, labels[ids]
    n = len(ids)
    raw, ps_out, ai_out = (np.empty(n, dtype=np.int32) for _ in range(3))
    top, margin = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32)
    all_feats = np.empty((n, 512), dtype=np.float16) if save_features else None
    assigned = np.zeros(n, dtype=bool)
    num_base, num_total = len(adapter["spec"]["base_names"]), len(adapter["spec"]["classes"])
    for part in spatial_partitions(coord_kept, cap):
        check_gpu_deadline()
        require(not assigned[part].any(), "overlapping voxel partitions")
        inputs = dict(coord=torch.from_numpy(center_shift(coord_kept[part], False)).float().cuda(),
                      color=torch.from_numpy(color_kept[part]).float().cuda(),
                      segment=torch.from_numpy(labels_kept[part]).long().cuda(),
                      offset=torch.tensor([len(part)], dtype=torch.long))
        with torch.no_grad():
            built = trainer.construct_3D_vlm_input(inputs)
            require(bool((built["spatial_shape"] >= 32).all()), "VLM spatial shape too small; no evidence produced")
            output = trainer.VLM_3D(built)
            require("seg_preds" in output and "all_feats" in output, "missing VLM predictions/features")
            logits = output.get("seg_logits", output.get("seg_scores"))
            require(logits is not None and logits.shape == (len(part), num_total), "missing or invalid VLM logits")
            feats, predictions = output["all_feats"].float(), output["seg_preds"].long()
            require(feats.shape == (len(part), 512), "invalid VLM feature shape")
            first, difference = top1_and_margin(logits)
            selected, refined = refine_predictions(torch, trainer, predictions, feats, inputs["segment"],
                                                    num_base, num_total, cfg_values["ps"], cfg_values["ai"],
                                                    cfg_values["enable_ai"])
        raw[part], ps_out[part], ai_out[part] = (x.cpu().numpy().astype(np.int32)
                                                 for x in (predictions, selected, refined))
        top[part], margin[part] = first.cpu().numpy(), difference.cpu().numpy()
        if save_features:
            all_feats[part] = feats.cpu().numpy().astype(np.float16)
        assigned[part] = True
    require(assigned.all(), "voxel partitions did not cover all selected points")
    result = dict(scene_id=np.array(PurePosixPath(rel).name), relative_path=np.array(rel), point_index=ids,
                  n_vertices=np.array(base_record["n_points"], dtype=np.int64), raw_pred=raw, ps_pred=ps_out,
                  orig_ai=ai_out, vlm_top1_prob=top, vlm_margin=margin,
                  region_label_space=np.array("basefirst"), identity_sha256=np.array(digest_json(identity)),
                  prototype_sha256=np.array(prototype_sha256))
    if save_features:
        result["all_feats"] = all_feats
    return result


def run(args):
    require(args.scene_limit >= 0 and args.voxel_cap > 0, "invalid scene limit or voxel cap")
    adapter = load_adapter(args.adapter, args.dataset, args.shot, args.fold)
    repo = Path(args.repo).resolve(strict=True)
    config_path = Path(args.config).resolve(strict=True)
    out = Path(args.out_dir).resolve()
    require(repo.is_dir() and disjoint(out, repo) and disjoint(out, adapter["root"]) and
            disjoint(out, adapter["geometry_root"]), "output must be outside repo, adapter and dataset")
    weight, clip_path = repo / "pretrain_weights/sparseunet32_636.pth", repo.parent / "assets/clip/ViT-B-32.pt"
    require(sha_file(weight) == WEIGHT_SHA256 and sha_file(clip_path) == CLIP_SHA256,
            "teacher or CLIP checkpoint SHA-256 mismatch")
    os.environ["PDCAT_CLIP_CACHE"] = str(clip_path.parent)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(repo))
    pla = repo / "pointcept/models/PLA"
    sys.path.insert(0, str(pla))
    os.chdir(str(repo))
    config_sha = sha_file(config_path)
    values = parse_config(config_path, args.dataset, args.shot, args.fold, adapter)
    require(sha_file(config_path) == config_sha, "config changed while parsing")
    prefix = args.data_prefix or values["train_split"]
    scenes = select_scenes(adapter, prefix)
    evidence = support_evidence(adapter)
    identity = dict(schema=SCHEMA, dataset=args.dataset, shot=args.shot, fold=args.fold,
                    adapter_sha256=adapter["sha256"], registration_sha256=adapter["entry"]["sha256"],
                    support_sha256=adapter["entry"]["support_sha256"], support_evidence=evidence,
                    config_sha256=config_sha, teacher_weight_sha256=WEIGHT_SHA256,
                    clip_sha256=CLIP_SHA256, teacher_code_sha256=hash_teacher_code(repo),
                    exporter_sha256=sha_file(Path(__file__).resolve()), config=values, prefix=prefix,
                    scene_inventory_sha256=digest_json(scenes), scene_count=len(scenes), grid_size=0.02,
                    voxel_cap=args.voxel_cap, save_features=args.save_features,
                    partition="deterministic_longest_axis_median", seed_policy="sha256_relative_path_v1")
    identity = json.loads(json_bytes(identity))
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".strict_teacher.lock"
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        run_locked(args, adapter, values, identity, scenes, weight, clip_path, out)
    finally:
        lock.unlink()


def run_locked(args, adapter, values, identity, scenes, weight, clip_path, out):
    progress_path, manifest_path = out / "progress.json", out / "manifest.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_bytes())
        require(progress.get("schema") == SCHEMA and progress.get("complete") is False, "invalid progress")
        check_resume_identity(progress.get("identity"), identity)
    else:
        require(not manifest_path.exists() and not (out / "prototypes.npz").exists(),
                "output has untracked prior evidence")
        progress = dict(schema=SCHEMA, complete=False, status="short_probe" if args.scene_limit else "in_progress",
                        identity=identity, prototypes=None, scenes={})
        write_json_atomic(progress_path, progress)
    require(set(progress["scenes"]).issubset(set(scenes)), "progress contains unknown scenes")
    require(not progress["scenes"] or progress["prototypes"] is not None,
            "existing scenes cannot be resumed without their prototypes")
    if manifest_path.exists():
        require(not args.scene_limit, "short test must use an output without a complete manifest")
        manifest = json.loads(manifest_path.read_bytes())
        require(manifest.get("schema") == SCHEMA and manifest.get("complete") is True and
                manifest.get("identity") == identity and manifest.get("scenes") == progress["scenes"] and
                manifest.get("prototypes") == progress["prototypes"] and
                set(progress["scenes"]) == set(scenes), "existing manifest identity or inventory mismatch")
    if not manifest_path.exists():
        desired_status = "short_probe" if args.scene_limit else "in_progress"
        if progress.get("status") != desired_status:
            progress["status"] = desired_status
            write_json_atomic(progress_path, progress)
    proto_path = out / "prototypes.npz"
    existing_proto = progress["prototypes"]
    if existing_proto is not None:
        require(proto_path.is_file() and sha_file(proto_path) == existing_proto["sha256"],
                "resume prototype SHA-256 mismatch")
        with np.load(str(proto_path), allow_pickle=False) as data:
            require(set(data.files) == {"prototypes", "identity_sha256", "support_sha256"} and
                    str(data["identity_sha256"].item()) == digest_json(identity) and
                    str(data["support_sha256"].item()) == adapter["entry"]["support_sha256"],
                    "prototype identity mismatch")
            proto = data["prototypes"].copy()
        require(proto.shape == (len(adapter["spec"]["novel_names"]), 512) and
                proto.dtype == np.float32 and np.isfinite(proto).all(), "invalid saved prototypes")
    else:
        require(not proto_path.exists(), "untracked prototype file; manual inspection required")
        proto = None
    chosen = scenes[:args.scene_limit] if args.scene_limit else scenes
    pending = []
    for rel in chosen:
        binding = scene_input_identity(adapter, rel)
        path = out / (PurePosixPath(rel).name + ".npz")
        row = progress["scenes"].get(rel)
        if row is None:
            require(not path.exists(), "untracked scene file: " + str(path))
            pending.append((rel, binding, path))
        else:
            require(row.get("input") == binding and row.get("relative_path") == rel and
                    row.get("n_vertices") == binding["n_points"] and
                    row.get("prototype_sha256") == progress["prototypes"]["sha256"],
                    "resume scene input or prototype identity mismatch: " + rel)
            validate_scene_archive(path, row, identity, len(adapter["spec"]["classes"]), args.save_features)
    if pending or proto is None:
        check_gpu_deadline()
        torch, trainer = init_teacher(Path(args.repo).resolve(), weight, clip_path, values, adapter)
        if proto is None:
            check_gpu_deadline()
            loader = support_loader(adapter, identity["support_evidence"], values["transforms"], args.voxel_cap, torch)
            with torch.no_grad():
                proto_tensor = trainer.extract_3d_vlm_proto(loader)
            proto = proto_tensor.detach().float().cpu().numpy()
            require(proto.shape == (len(adapter["spec"]["novel_names"]), 512) and np.isfinite(proto).all(),
                    "missing or invalid novel prototypes")
            sha = write_npz_atomic(proto_path, dict(prototypes=proto,
                                   identity_sha256=np.array(digest_json(identity)),
                                   support_sha256=np.array(adapter["entry"]["support_sha256"])))
            progress["prototypes"] = dict(sha256=sha, support_sha256=adapter["entry"]["support_sha256"])
            write_json_atomic(progress_path, progress)
        check_gpu_deadline()
        trainer.vlm_novel_proto = torch.from_numpy(proto).cuda()
        for rel, binding, path in pending:
            check_gpu_deadline()
            arrays = scene_arrays(adapter, rel, binding, trainer, torch, values, args.voxel_cap,
                                  args.save_features, identity, progress["prototypes"]["sha256"])
            n_exported, n_vertices = len(arrays["point_index"]), int(arrays["n_vertices"])
            row = dict(relative_path=rel, input=binding, n_vertices=n_vertices, n_exported=n_exported,
                       prototype_sha256=progress["prototypes"]["sha256"],
                       n_uncovered=n_vertices - n_exported, coverage=n_exported / n_vertices)
            row["sha256"] = write_npz_atomic(path, arrays)
            validate_scene_archive(path, row, identity, len(adapter["spec"]["classes"]), args.save_features)
            progress["scenes"][rel] = row
            write_json_atomic(progress_path, progress)
            print("scene {} {}/{} selected/total".format(rel, n_exported, n_vertices), flush=True)
    if args.scene_limit:
        print("STRICT_TEACHER_SHORT_PROBE: {}/{} scenes; complete=false; no manifest".format(
            len(chosen), len(scenes)), flush=True)
        return
    require(len(progress["scenes"]) == len(scenes) and progress["prototypes"] is not None,
            "cannot commit an incomplete export")
    require(sha_file(adapter["path"]) == adapter["sha256"] and
            sha_file(inside(adapter["root"], adapter["entry"]["path"])) == adapter["entry"]["sha256"] and
            sha_file(Path(args.config).resolve()) == identity["config_sha256"] and
            sha_file(weight) == WEIGHT_SHA256 and sha_file(clip_path) == CLIP_SHA256 and
            sha_file(proto_path) == progress["prototypes"]["sha256"] and
            sha_file(Path(__file__).resolve()) == identity["exporter_sha256"] and
            hash_teacher_code(Path(args.repo).resolve()) == identity["teacher_code_sha256"] and
            support_evidence(adapter) == identity["support_evidence"], "locked inputs changed during export")
    for rel in scenes:
        row = progress["scenes"][rel]
        require(scene_input_identity(adapter, rel) == row["input"], "scene changed during export: " + rel)
        validate_scene_archive(out / (PurePosixPath(rel).name + ".npz"), row, identity,
                               len(adapter["spec"]["classes"]), args.save_features)
    manifest = dict(schema=SCHEMA, complete=True, identity=identity, prototypes=progress["prototypes"],
                    scenes=progress["scenes"], coverage_policy="only selected 0.02m voxel representatives; others uncovered")
    write_json_atomic(manifest_path, manifest)
    print("complete: {} scenes, manifest {}".format(len(scenes), manifest_path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--dataset", required=True, choices=("sc200", "scpp"))
    parser.add_argument("--shot", required=True, type=int, choices=(1, 5))
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--config", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data-prefix", help="adapter training split; defaults to config data.train.split")
    parser.add_argument("--scene-limit", type=int, default=0, help="short test only; never commits manifest")
    parser.add_argument("--voxel-cap", type=int, default=300000)
    parser.add_argument("--save-features", action="store_true", help="also store per-point all_feats as float16")
    args = parser.parse_args(argv)
    try:
        run(args)
    except DeadlineReached as exc:
        print("STRICT_TEACHER_PARTIAL: {}; complete=false".format(exc), file=sys.stderr, flush=True)
        return 75
    except Exception as exc:
        print("STRICT_TEACHER_FAILED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
