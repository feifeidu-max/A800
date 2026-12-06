"""Authorized, parameterized support banks. No data access except extractor APIs.

Shot-1 point folds are not independent physical-room holdouts and are not an
unbiased generalization estimate; class weights must still use bank['room'].
"""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

_BUILDER_SHA = "6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37"
_BUILDER_PATH = Path(__file__).resolve().parent.parent / "joint_inference" / "build_memory.py"


class SupportError(ValueError):
    """Support authorization, provenance, or coverage contract failed."""


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _seed(seed, *parts):
    return int(_hash_json([int(seed)] + [str(part) for part in parts])[:8], 16)


def _load_helpers():
    # Compile only the two audited helpers, not the old builder's fixed taxonomy.
    source = _BUILDER_PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != _BUILDER_SHA:
        raise SupportError("original patch helper SHA-256 mismatch")
    tree = ast.parse(source, filename=str(_BUILDER_PATH))
    names = {"patch_budget", "select_local_patches"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(functions) != 2 or {node.name for node in functions} != names:
        raise SupportError("original patch helpers missing or duplicated")
    scope = {"np": np, "stable_seed": _seed, "ProtocolError": SupportError,
             "MAX_PATCHES": 8, "PATCH_RADIUS_M": 0.5, "NODES_PER_PATCH": 16}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(_BUILDER_PATH), "exec"), scope)
    return scope["patch_budget"], scope["select_local_patches"]


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _identity(extractor, seed):
    values = [extractor.num_classes, extractor.num_base, extractor.regis, extractor.shot, seed]
    if not all(_integer(v) for v in values):
        raise SupportError("class counts, regis, shot and seed must be integers")
    classes, base, regis, shot, seed = map(int, values)
    if not (0 < base < classes and regis > 0 and shot in (1, 5) and seed >= 0):
        raise SupportError("invalid class counts, regis, shot or seed")
    if hasattr(extractor, "seed") and extractor.seed != seed:
        raise SupportError("extractor and plan seeds differ")
    registration = extractor.support_manifest
    if not isinstance(registration, dict) or not isinstance(registration.get("entries"), list):
        raise SupportError("support manifest must contain entries")
    for key, expected in (("shot", shot), ("regis", regis)):
        if key in registration and registration[key] != expected:
            raise SupportError("registration identity mismatch: " + key)
    return classes, base, regis, shot, seed


def _group(physical_group, scene):
    room = physical_group(scene)
    if not isinstance(room, str) or not room:
        raise SupportError("physical_group must return a nonempty string")
    return room


def _masked(labels, allowed, classes):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise SupportError("masked labels must be a one-dimensional integer array")
    if np.any(labels < -1) or np.any(labels >= classes):
        raise SupportError("masked labels are outside the class axis")
    if not set(np.unique(labels).tolist()).issubset(set(allowed) | {-1}):
        raise SupportError("label reader returned unauthorized classes")
    return labels


def make_support_plan(extractor, physical_group, seed, query_parents=()):
    """Select training scenes using masked base labels; return a JSON-safe plan.

    query_parents contains physical IDs. The extractor maps split 'train' to
    the dataset-specific training split where required.
    """
    classes, base, regis, shot, seed = _identity(extractor, seed)
    if not callable(physical_group):
        raise SupportError("physical_group must be callable")
    if isinstance(query_parents, (str, bytes)):
        raise SupportError("query_parents must be a collection of physical IDs")
    blocked = set(query_parents)
    if any(not isinstance(p, str) or not p for p in blocked):
        raise SupportError("invalid query physical ID")
    scenes = list(extractor.list_scenes("train"))
    if any(not isinstance(s, str) or not s for s in scenes) or len(scenes) != len(set(scenes)):
        raise SupportError("invalid or duplicate training scene inventory")
    inventory = set(scenes)
    entries = extractor.support_manifest["entries"]
    novel = {c: [] for c in range(base, classes)}
    registered = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise SupportError("invalid registration entry")
        scene, cls = entry.get("scene"), entry.get("class_id")
        if not isinstance(scene, str) or scene not in inventory or not _integer(cls) or not base <= cls < classes:
            raise SupportError("illegal novel registration entry")
        cls = int(cls)
        if scene in novel[cls]:
            raise SupportError("duplicate novel registration entry")
        if _group(physical_group, scene) in blocked:
            raise SupportError("registered novel support overlaps a query parent")
        novel[cls].append(scene)
        registered.setdefault(scene, set()).add(cls)
    if any(len(v) != shot for v in novel.values()):
        raise SupportError("novel registration does not cover every class at requested shot")
    novel_parents = {_group(physical_group, s) for s in registered}
    candidates = sorted((s for s in scenes if _group(physical_group, s) not in blocked),
                        key=lambda s: (_group(physical_group, s) in novel_parents,
                                       _seed(seed, "base-selection", s), s))
    by_class = {c: [] for c in range(base)}
    parent_sets = {c: set() for c in range(base)}
    inspections = []
    for scene in candidates:
        labels = _masked(extractor.load_base_labels(scene, "train"), range(base), classes)
        counts = {str(c): int(np.count_nonzero(labels == c)) for c in range(base)}
        parent = _group(physical_group, scene)
        inspections.append({"scene": scene, "parent": parent, "split": "train",
                            "reader": "load_base_labels", "masked_labels_sha256": hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest(),
                            "raw_points": len(labels), "base_counts": counts})
        for c in range(base):
            if counts[str(c)] and len(by_class[c]) < 2 and parent not in parent_sets[c]:
                by_class[c].append(scene)
                parent_sets[c].add(parent)
        if all(len(v) == 2 for v in by_class.values()):
            break
    if any(len(v) != 2 for v in by_class.values()):
        raise SupportError("fewer than two distinct legal base parents for some classes")
    budget_fn, _ = _load_helpers()
    all_classes = dict(by_class)
    all_classes.update(novel)
    class_budgets = {str(c): budget_fn(v, seed, c) for c, v in all_classes.items()}
    selected = {s for budgets in class_budgets.values() for s in budgets}
    ordered = sorted(selected, key=lambda s: (_seed(seed, "build-scene", s), s))
    scene_budgets = {s: {} for s in ordered}
    for cls, budgets in class_budgets.items():
        for scene, budget in budgets.items():
            scene_budgets[scene][cls] = budget
    registration = extractor.support_manifest
    plan = {"version": 1, "seed": seed, "num_classes": classes, "num_base": base,
            "regis": regis, "shot": shot, "split": "train", "query_parents": sorted(blocked),
            "registration_entries_sha256": _hash_json(entries),
            "registration_path": str(registration["path"]) if registration.get("path") is not None else None,
            "registration_sha256": registration.get("sha256"),
            "helper_path": str(_BUILDER_PATH), "helper_sha256": _BUILDER_SHA,
            "class_scenes": {str(c): list(v) for c, v in all_classes.items()},
            "class_budgets": class_budgets, "scene_budgets": scene_budgets,
            "allowed_by_scene": {s: list(range(base)) + sorted(registered.get(s, set())) for s in ordered},
            "scenes": ordered, "scene_parents": {s: _group(physical_group, s) for s in ordered},
            "base_inspection": inspections,
            "inspection_path_policy": "extractor-owned train scene; no label filesystem path assumed"}
    plan["plan_sha256"] = _hash_json(plan)
    return plan


def build(extractor, plan, physical_group, seed, check="full", on_scene=None):
    """Return (bank, manifest); smoke extracts only the first planned scene.

    check is 'full', 'smoke', or a no-argument cancellation callback (full).
    on_scene receives a per-scene audit after successful extraction.
    """
    classes, base, regis, shot, seed = _identity(extractor, seed)
    if not isinstance(plan, dict) or plan.get("plan_sha256") != _hash_json({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise SupportError("support plan hash mismatch")
    if (plan.get("version"), plan.get("num_classes"), plan.get("num_base"), plan.get("regis"),
            plan.get("shot"), plan.get("seed"), plan.get("split")) != (1, classes, base, regis, shot, seed, "train"):
        raise SupportError("support plan identity mismatch")
    if plan.get("registration_entries_sha256") != _hash_json(extractor.support_manifest["entries"]):
        raise SupportError("registration changed after planning")
    if on_scene is not None and not callable(on_scene):
        raise SupportError("on_scene must be callable")
    callback = check if callable(check) else None
    mode = "full" if callback else check
    if mode not in ("smoke", "full"):
        raise SupportError("check must be full, smoke, or a callback")
    _, patch_fn = _load_helpers()
    if mode == "full" and shot == 5:
        for cls, class_scenes in plan["class_scenes"].items():
            if len({_group(physical_group, s) for s in class_scenes}) < 2:
                raise SupportError("class %s lacks required physical groups" % cls)
    inspected = {row["scene"]: row for row in plan["base_inspection"]}
    fields = ("scene", "point_id", "coord", "feat", "label", "room", "p0")
    rows = {key: [] for key in fields}
    seen, scene_audit = {}, []
    scenes = plan["scenes"][:1] if mode == "smoke" else plan["scenes"]
    for scene in scenes:
        if callback:
            callback()
        room = _group(physical_group, scene)
        if room != plan["scene_parents"][scene] or room in plan["query_parents"]:
            raise SupportError("physical grouping changed or overlaps query")
        allowed = plan["allowed_by_scene"][scene]
        novel = [c for c in allowed if c >= base]
        labels = _masked(extractor.load_authorized_support_labels(scene, novel, allow_base=True), allowed, classes)
        if scene in inspected:
            masked_base = np.where(labels < base, labels, -1).astype("<i8")
            if (len(labels) != inspected[scene]["raw_points"] or
                    hashlib.sha256(masked_base.tobytes()).hexdigest() != inspected[scene]["masked_labels_sha256"]):
                raise SupportError("base labels changed after planning")
        extracted = extractor.extract_scene(scene, split="train")
        checks = extracted.get("checks", {})
        if (checks.get("same_forward") is not True or checks.get("point_id_is_raw_row") is not True
                or checks.get("query_gt_loaded") is not False
                or ("scene_seed" in checks and checks["scene_seed"] != _seed(seed, "train", scene))
                or ("raw_points" in checks and checks["raw_points"] != len(labels))):
            raise SupportError("extractor did not attest to same-pass raw-row label-free extraction")
        ids, coord, feat, prob = (np.asarray(extracted[k]) for k in ("point_id", "coord", "feat", "prob"))
        n = len(ids) if ids.ndim == 1 else 0
        if (not n or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(labels))
                or len(np.unique(ids)) != n or coord.shape != (n, 3) or feat.shape != (n, 256)
                or prob.shape != (n, classes) or any(x.dtype.kind != "f" for x in (coord, feat, prob))
                or any(not np.isfinite(x).all() for x in (coord, feat, prob))
                or np.any(np.linalg.norm(feat.astype(np.float64), axis=1) <= 0)
                or np.any(prob < 0) or np.any(prob > 1)
                or not np.allclose(prob.sum(axis=1, dtype=np.float64), 1, atol=1e-5, rtol=0)):
            raise SupportError("invalid same-pass feature/probability/coordinate/raw-point arrays")
        coord, feat, prob = (x.astype(np.float32) for x in (coord, feat, prob))
        if any(not np.isfinite(x).all() for x in (coord, feat, prob)) or np.any(np.linalg.norm(feat.astype(np.float64), axis=1) <= 0):
            raise SupportError("float32 conversion produced invalid support values")
        coverage = {}
        for cls_text, budget in sorted(plan["scene_budgets"][scene].items(), key=lambda kv: int(kv[0])):
            cls = int(cls_text)
            indices = np.flatnonzero(labels[ids] == cls)
            if not len(indices):
                raise SupportError("budgeted class has no authorized extracted points")
            patches = patch_fn(coord[indices], ids[indices], budget, _seed(seed, "patch-nodes", scene, cls))
            occurrences = 0
            for patch in patches:
                for index in indices[patch]:
                    key = (scene, int(ids[index]), cls)
                    current = (coord[index], feat[index], prob[index])
                    if key in seen:
                        if any(not np.array_equal(a, b) for a, b in zip(seen[key], current)):
                            raise SupportError("duplicate support point has inconsistent same-pass data")
                        continue
                    seen[key] = tuple(v.copy() for v in current)
                    values = (scene, int(ids[index]), coord[index].copy(), feat[index].copy(), cls, room, prob[index].copy())
                    for name, value in zip(fields, values):
                        rows[name].append(value)
                    occurrences += 1
            coverage[cls_text] = {"authorized_points": len(indices), "patches": len(patches), "unique_points": occurrences}
        audit = {"scene": scene, "room": room, "allowed_classes": allowed,
                 "masked_labels_sha256": hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest(),
                 "raw_points": len(labels), "extracted_points": n, "coverage": coverage,
                 "checks": dict(checks), "same_pass_checked": True}
        scene_audit.append(audit)
        if on_scene:
            on_scene(audit)
    if not rows["label"]:
        raise SupportError("empty support bank")
    bank = {"scene": np.asarray(rows["scene"], dtype=str), "point_id": np.asarray(rows["point_id"], dtype=np.int64),
            "coord": np.asarray(rows["coord"], dtype=np.float32), "feat": np.asarray(rows["feat"], dtype=np.float32),
            "label": np.asarray(rows["label"], dtype=np.int64), "room": np.asarray(rows["room"], dtype=str),
            "p0": np.asarray(rows["p0"], dtype=np.float32)}
    statistics = {}
    for cls in range(classes):
        mask = bank["label"] == cls
        statistics[str(cls)] = {"points": int(mask.sum()), "groups": len(np.unique(bank["room"][mask])),
                                "support_scans": len(np.unique(bank["scene"][mask]))}
        if mode == "full" and (mask.sum() < 2 or (shot == 5 and statistics[str(cls)]["groups"] < 2)):
            raise SupportError("class %d lacks required support points or physical groups" % cls)
    manifest = {"mode": mode, "plan_sha256": plan["plan_sha256"], "class_statistics": statistics,
                "scenes": scene_audit, "same_pass_checked": True,
                "fold_note": "shot 1 uses same-scene point splits, not unbiased physical holdout"}
    return bank, manifest


def make_fold_ids(bank, shot):
    """Return physical-LOO sentinel for 5-shot, deterministic point folds for 1-shot."""
    if not _integer(shot) or shot not in (1, 5):
        raise SupportError("shot must be 1 or 5")
    if shot == 5:
        return None
    y, coord, scenes, ids = (np.asarray(bank[k]) for k in ("label", "coord", "scene", "point_id"))
    n = len(y) if y.ndim == 1 else 0
    if (not n or y.dtype.kind not in "iu" or np.any(y < 0) or coord.shape != (n, 3)
            or coord.dtype.kind != "f" or not np.isfinite(coord).all() or scenes.shape != (n,)
            or scenes.dtype.kind != "U" or np.any(scenes == "") or ids.shape != (n,)
            or ids.dtype.kind not in "iu" or np.any(ids < 0)):
        raise SupportError("invalid bank for support-point folds")
    folds = np.empty(n, dtype=np.int64)
    for cls in np.unique(y):
        ix = np.flatnonzero(y == cls)
        if len(ix) < 2 or len({(scenes[i], int(ids[i])) for i in ix}) != len(ix):
            raise SupportError("every class needs two unique support points")
        order = np.lexsort((ids[ix], scenes[ix], coord[ix, 2], coord[ix, 1], coord[ix, 0]))
        folds[ix[order]] = np.arange(len(ix)) * 2 // len(ix)
    return folds
