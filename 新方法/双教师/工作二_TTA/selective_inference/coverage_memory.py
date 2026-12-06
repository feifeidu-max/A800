"""D1 support coverage, Python 3.8 / NumPy; Torch is loaded only by OLD_CODE.

build_memories() is the runner entry point. Importing this file never loads a
model. OUT is a dedicated, locked, resumable directory; manifest.json is its
final commit marker. CLI exit codes: 0 completed, 1 failed, 2 budget_exhausted.
The cumulative wall budget is checked at scene boundaries (an in-flight scene
is committed before stopping). No query/dev labels or new registrations are used.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


FIELDS = ("coord", "feat", "label", "scene", "point_id", "patch")
BANKS = ("control", "coverage", "legacy")
BUILDER = "selective_coverage_v1"
OLD_IDENTITY_FIELDS = (
    "format_version", "dataset", "regis", "shot", "seed", "checkpoint_sha256",
    "config_sha256", "registration_sha256", "registration_entries_sha256",
    "class_names", "source_sha256", "feature_io_sha256", "build_memory_sha256", "budget",
)


class ProtocolError(ValueError):
    pass


class BudgetExhausted(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def check_hash(path, expected):
    require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected),
            "missing/invalid SHA256 for %s" % path)
    require(sha256_file(path) == expected, "SHA256 mismatch: %s" % path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(str(path), allow_pickle=False) as stored:
        return {key: stored[key].copy() for key in stored.files}


def _atomic_write(path, writer):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    try:
        with temp.open("wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def atomic_json(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(data))


def atomic_npz(path, arrays):
    _atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))


@contextmanager
def output_lock(out_dir):
    """Nonblocking flock on Linux; Windows equivalent for CPU tests."""
    path = Path(out_dir) / ".coverage_memory.lock"
    require(not path.is_symlink(), "output lock must not be a symlink")
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b" ")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ProtocolError("another process owns OUT") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def physical_scene(scene):
    require(isinstance(scene, str) and re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", scene),
            "expected an original ScanNet scan ID")
    return scene.split("_")[0]


def validate_arrays(arrays, num_classes):
    require(set(arrays) == set(FIELDS), "memory fields differ from standard schema")
    n = len(arrays["label"])
    require(n > 0 and all(len(v) == n for v in arrays.values()), "empty/misaligned bank")
    for key, width in (("feat", 256), ("coord", 3)):
        require(arrays[key].shape == (n, width) and arrays[key].dtype.kind == "f"
                and np.isfinite(arrays[key]).all(), "invalid " + key)
    for key in ("label", "point_id", "patch"):
        require(arrays[key].shape == (n,) and arrays[key].dtype.kind in "iu"
                and np.all(arrays[key] >= 0), "invalid " + key)
    require(np.all(arrays["label"] < num_classes), "class ID out of range")
    require(arrays["scene"].shape == (n,) and arrays["scene"].dtype.kind == "U",
            "scene must be a Unicode vector, never a pickled object")
    for scene in np.unique(arrays["scene"]):
        physical_scene(str(scene))


def deduplicate_memory(arrays):
    """Keep the first occurrence of each (scene, raw point, class), without casts."""
    seen, keep = {}, []
    for row, (scene, point, label) in enumerate(zip(
            arrays["scene"], arrays["point_id"], arrays["label"])):
        key = (str(scene), int(point), int(label))
        if key in seen:
            first = seen[key]
            require(all(np.array_equal(arrays[k][row], arrays[k][first]) for k in ("feat", "coord")),
                    "duplicate identity has conflicting raw coordinates/features")
        else:
            seen[key] = row
            keep.append(row)
    return {key: value[np.asarray(keep, dtype=np.int64)].copy() for key, value in arrays.items()}


def unique_budgets(memory):
    """JSON-friendly budgets: scene -> class ID string -> unique raw-point count."""
    groups = {}
    for scene, point, label in zip(memory["scene"], memory["point_id"], memory["label"]):
        groups.setdefault(str(scene), {}).setdefault(str(int(label)), set()).add(int(point))
    return {s: {c: len(ids) for c, ids in sorted(classes.items(), key=lambda x: int(x[0]))}
            for s, classes in sorted(groups.items())}


def load_old_bank(old_bank_dir):
    directory = Path(old_bank_dir).resolve()
    manifest = read_json(directory / "manifest.json")
    require(sha256_json({k: manifest[k] for k in OLD_IDENTITY_FIELDS}) == manifest["identity_sha256"],
            "old formal manifest identity mismatch")
    check_hash(directory / "memory.npz", manifest["memory_sha256"])
    require(manifest["model_sha256_before"] == manifest["model_sha256_after"]
            and manifest["all_classes_covered"] and manifest["query_gt_used"] is False,
            "old bank is not a completed frozen authorized bank")
    memory = read_npz(directory / "memory.npz")
    validate_arrays(memory, manifest["num_classes"])
    control = deduplicate_memory(memory)
    budgets = unique_budgets(control)
    expected = {}
    for class_id, scenes in manifest["selection"]["base_by_class"].items():
        require(0 <= int(class_id) < manifest["num_base"], "invalid old base permission")
        for scene in scenes:
            expected.setdefault(scene, set()).add(str(int(class_id)))
    registration = manifest["registration"]
    require(sha256_json(registration["entries"]) == registration["entries_sha256"]
            == manifest["registration_entries_sha256"]
            and registration["sha256"] == manifest["registration_sha256"],
            "old registration identity mismatch")
    for entry in registration["entries"]:
        require(manifest["num_base"] <= entry["class_id"] < manifest["num_classes"],
                "invalid registered novel class")
        expected.setdefault(entry["scene"], set()).add(str(entry["class_id"]))
    require({s: set(c) for s, c in budgets.items()} == expected,
            "old nodes do not match exact selected base/registered novel permissions")
    require(set(budgets) == set(manifest["memory_scenes"]) == set(manifest["authorized_labels"]),
            "old support scene set mismatch")
    for class_id in range(manifest["num_classes"]):
        counts = {s: cs[str(class_id)] for s, cs in budgets.items() if str(class_id) in cs}
        require(0 < sum(counts.values()) <= 128, "unique class budget must be in [1,128]")
        require(set(counts) == set(manifest["class_scene_patch_budgets"][str(class_id)]),
                "old per-class scene authorization mismatch")
    require(len(memory["label"]) == manifest["nodes"], "old occurrence count mismatch")
    return manifest, memory, control, budgets


def load_frozen_module(extractor_code, expected_sha256):
    """Load exactly the checked source bytes, without touching OLD_CODE's pycache."""
    path = Path(extractor_code).resolve()
    if path.is_dir():
        path = path / "feature_io.py"
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == expected_sha256, "feature_io SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("_d1_frozen_" + expected_sha256, str(path))
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def validate_extractor(extractor, old, seed):
    for key in ("checkpoint_sha256", "config_sha256", "source_sha256", "class_names",
                "num_base", "num_classes", "regis", "shot"):
        require(getattr(extractor, key) == old[key], "extractor identity mismatch: " + key)
    require(extractor.seed == seed == old["seed"], "extraction seed must match old formal bank")
    classes = [dict(class_id=i, name=n, raw_class_id=extractor.raw_class_ids[i],
                    is_base=i < extractor.num_base) for i, n in enumerate(extractor.class_names)]
    require(classes == old["classes"], "raw/class-name ordering mismatch")
    for key in ("sha256", "entries_sha256", "entries", "shot", "regis"):
        require(extractor.support_manifest[key] == old["registration"][key],
                "support registration mismatch: " + key)


def load_masked_labels(extractor, old, scene, quotas):
    """Check the old mask hash first, then narrow to this scan's actual bank classes."""
    novel = [e["class_id"] for e in old["registration"]["entries"] if e["scene"] == scene]
    labels = np.asarray(extractor.load_authorized_support_labels(scene, novel, allow_base=True))
    audit = old["authorized_labels"][scene]
    require(labels.ndim == 1 and labels.dtype.kind in "iu"
            and len(labels) == audit["raw_points"]
            and np.all((labels >= -1) & (labels < old["num_classes"])), "invalid support label axis")
    require(hashlib.sha256(labels.astype("<i4").tobytes()).hexdigest() == audit["masked_labels_sha256"],
            "authorized masked labels changed: " + scene)
    require(set(quotas) == set(audit["authorized_class_point_counts"]), "old label audit class mismatch")
    for class_id, quota in quotas.items():
        count = int(np.count_nonzero(labels == int(class_id)))
        require(count == audit["authorized_class_point_counts"][class_id] and count >= quota,
                "authorized class cannot meet exact unique quota")
    return np.where(np.isin(labels, [int(c) for c in quotas]), labels, -1)


def verify_point_labels(memory, masked_labels, scene):
    ids = memory["point_id"]
    require(ids.dtype.kind in "iu" and ids.ndim == 1
            and np.all((ids >= 0) & (ids < len(masked_labels)))
            and np.all(memory["scene"] == scene), "stored point ID/scene mapping mismatch")
    require(np.array_equal(masked_labels[ids], memory["label"]),
            "stored raw point does not have the authorized class label")


def select_feature_fps(features, point_ids, quota):
    """Return input row indices; Euclidean FPS on a normalized COPY, ties by raw ID.

    Start at the real point closest to the mean of normalized features. Sorting
    before the mean makes this invariant to input row order. No random tie-break
    is used: the CLI seed belongs to the frozen extraction, not to this sampler.
    Zero feature vectors remain zero. Distinct IDs may have identical features.
    """
    features, point_ids = np.asarray(features), np.asarray(point_ids)
    require(features.ndim == 2 and features.shape[0] == len(point_ids)
            and point_ids.ndim == 1 and point_ids.dtype.kind in "iu"
            and np.all(point_ids >= 0) and len(np.unique(point_ids)) == len(point_ids)
            and np.isfinite(features).all(), "invalid FPS feature/point axis")
    require(isinstance(quota, (int, np.integer)) and 0 < quota <= len(point_ids),
            "FPS quota cannot be padded or silently reduced")
    order = np.argsort(point_ids, kind="stable")
    normalized = np.array(features[order], dtype=np.float64, copy=True)
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    normalized /= np.maximum(norms, 1e-12)

    def distances(center):
        result = np.empty(len(normalized), dtype=np.float64)
        for start in range(0, len(normalized), 8192):
            delta = normalized[start:start + 8192] - center
            result[start:start + 8192] = np.einsum("ij,ij->i", delta, delta)
        return result

    current = int(np.argmin(distances(normalized.mean(axis=0))))
    selected, nearest = [], np.full(len(normalized), np.inf)
    for _ in range(quota):
        selected.append(current)
        nearest = np.minimum(nearest, distances(normalized[current]))
        nearest[selected] = -np.inf
        current = int(np.argmax(nearest))
    return order[np.asarray(selected, dtype=np.int64)]


def _take_scene(memory, scene):
    return {k: v[memory["scene"] == scene].copy() for k, v in memory.items()}


def feature_difference(old, fresh):
    delta = np.asarray(fresh, dtype=np.float64) - old
    return dict(max_abs=float(np.max(np.abs(delta))), mean_abs=float(np.mean(np.abs(delta))),
                rmse=float(np.sqrt(np.mean(delta * delta))),
                changed_rows=int(np.count_nonzero(np.any(delta != 0, axis=1))), rows=len(delta))


def build_scene_memories(scene, extracted, masked, old_control, old_legacy, quotas, patch_ids):
    """All three banks share ONE extract_scene result; only features replace legacy data."""
    ids, feat, coord = (np.asarray(extracted[k]) for k in ("point_id", "feat", "coord"))
    n = len(masked)
    require(ids.shape == (n,) and ids.dtype.kind in "iu" and len(np.unique(ids)) == n
            and np.all((ids >= 0) & (ids < n)) and feat.shape == (n, 256)
            and coord.shape == (n, 3) and feat.dtype.kind == "f" and coord.dtype.kind == "f"
            and np.isfinite(feat).all() and np.isfinite(coord).all(), "invalid original-point extraction")
    row_for_id = np.empty(n, dtype=np.int64)
    row_for_id[ids] = np.arange(n)
    banks = {}
    for kind, original in (("control", old_control), ("legacy", old_legacy)):
        verify_point_labels(original, masked, scene)
        rows = row_for_id[original["point_id"]]
        require(np.array_equal(coord[rows], original["coord"]), "raw coordinates changed since old bank")
        banks[kind] = {k: v.copy() for k, v in original.items()}
        banks[kind]["feat"] = feat[rows].copy()
    blocks = []
    for class_id, quota in sorted(quotas.items(), key=lambda x: int(x[0])):
        c = int(class_id)
        rows = np.flatnonzero(masked[ids] == c)
        chosen = rows[select_feature_fps(feat[rows], ids[rows], quota)]
        blocks.append(dict(coord=coord[chosen].copy(), feat=feat[chosen].copy(),
                           label=np.full(quota, c, dtype=np.int32), scene=np.full(quota, scene),
                           point_id=ids[chosen].astype(np.int64),
                           patch=np.full(quota, patch_ids[(scene, class_id)], dtype=np.int32)))
    banks["coverage"] = {k: np.concatenate([block[k] for block in blocks]) for k in FIELDS}
    for kind in ("control", "coverage"):
        require(unique_budgets(banks[kind]) == {scene: quotas}
                and len(deduplicate_memory(banks[kind])["label"]) == len(banks[kind]["label"]),
                "control/coverage quota or uniqueness mismatch")
    return banks


def build_memories(config_file, weight, old_bank_dir, out_dir, extractor_code,
                   seed=20261106, wall_budget_seconds=6000):
    """Build/reuse a dedicated NEW bank. Requires only GPU7, device cuda:0.

    Completed outputs are hash/label checked on CPU without sha256_model() or
    extract_scene(). Interrupted scene shards are reused only for identical
    inputs/code. Increasing an exhausted budget requires an explicit larger CLI
    value; retries never reset the cumulative elapsed wall time.
    """
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "requires CUDA_VISIBLE_DEVICES=7")
    require(np.isfinite(wall_budget_seconds) and wall_budget_seconds > 0, "invalid wall budget")
    started = time.monotonic()
    old_dir, out = Path(old_bank_dir).resolve(), Path(out_dir).resolve()
    code = Path(extractor_code).resolve()
    code = code / "feature_io.py" if code.is_dir() else code
    require(old_dir != out and old_dir not in out.parents and out not in old_dir.parents,
            "OUT must be separate from the immutable old bank")
    require(code.parent != out and code.parent not in out.parents, "OUT cannot be in frozen code")
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out):
        previous_path = out / "run.json"
        previous = read_json(previous_path) if previous_path.exists() else {}
        occupied = [p for p in out.iterdir() if p.name != ".coverage_memory.lock"]
        require(not occupied or previous.get("builder") == BUILDER, "OUT is not a dedicated D1 output")
        require(not any(p.is_symlink() for p in out.rglob("*")), "OUT must not contain symlinks")
        return _build(config_file, weight, old_dir, out, code, int(seed),
                      float(wall_budget_seconds), started, previous)


def _build(config_file, weight, old_dir, out, code, seed, limit, started, previous):
    carried = float(previous.get("elapsed_wall_seconds", 0.0))
    # A killed process cannot report its last interval. Conservatively charge
    # time since its last journal write (including downtime), never reset it.
    if previous.get("status") == "running":
        carried += max(0.0, time.time() - previous["updated_unix"])
    state = dict(previous, builder=BUILDER, status="running", pid=os.getpid(),
                 wall_budget_seconds=limit, invocation_started_unix=time.time())
    state.setdefault("completed", {})
    state.setdefault("started_unix", time.time())
    index, scene, total, writable = 0, None, 0, not bool(previous)
    extractor, model_loaded = None, False
    files_before = {}

    def elapsed():
        return carried + time.monotonic() - started

    def publish(status, phase, error=None):
        state.update(status=status, phase=phase, index=index, total=total, scene=scene,
                     elapsed_wall_seconds=elapsed(), updated_unix=time.time())
        state["error"] = error
        atomic_json(out / "run.json", state)
        keys = ("status", "phase", "index", "total", "scene", "elapsed_wall_seconds",
                "wall_budget_seconds", "updated_unix", "error", "pid")
        atomic_json(out / "progress.json", dict({k: state[k] for k in keys},
                                               completed_scenes=len(state["completed"])))

    def check_budget():
        if elapsed() >= limit:
            raise BudgetExhausted("cumulative scene-boundary wall budget exhausted")

    def check_inputs_unchanged():
        for path, digest in files_before.items():
            check_hash(path, digest)
        if extractor is not None:
            for relative, digest in old["source_sha256"].items():
                check_hash(extractor.root / relative, digest)

    try:
        if writable:
            publish("running", "preflight")
        old, legacy_old, control_old, budgets = load_old_bank(old_dir)
        total = len(budgets)
        config_path, weight_path = Path(config_file).resolve(), Path(weight).resolve()
        files_before = {old_dir / "manifest.json": sha256_file(old_dir / "manifest.json"),
                        old_dir / "memory.npz": old["memory_sha256"],
                        config_path: old["config_sha256"], weight_path: old["checkpoint_sha256"],
                        code: old["feature_io_sha256"], Path(__file__).resolve(): sha256_file(__file__)}
        for path, digest in files_before.items():
            check_hash(path, digest)
        identity = dict(builder=BUILDER, seed=seed, input_sha256={str(p): d for p, d in files_before.items()},
                        scene_class_unique_budgets=budgets)
        identity_hash = sha256_json(identity)
        require(previous.get("identity_sha256", identity_hash) == identity_hash,
                "OUT belongs to different inputs/code; use a new directory")
        writable = True
        state.update(identity=identity, identity_sha256=identity_hash)
        publish("running", "preflight")
        module = load_frozen_module(code, old["feature_io_sha256"])
        extractor = module.FrozenExtractor(config_path, weight_path, device="cuda:0", seed=seed)
        validate_extractor(extractor, old, seed)
        files_before[Path(extractor.support_manifest["path"]).resolve()] = old["registration_sha256"]
        check_inputs_unchanged()
        completed_manifest = out / "manifest.json"
        if completed_manifest.exists():
            manifest = read_json(completed_manifest)
            require(manifest["status"] == "completed" and manifest["identity_sha256"] == identity_hash,
                    "committed manifest identity mismatch")
            for kind in BANKS:
                check_hash(out / (kind + "_memory.npz"), manifest[kind + "_memory_sha256"])
                bank = read_npz(out / (kind + "_memory.npz"))
                validate_arrays(bank, old["num_classes"])
                require(unique_budgets(bank) == budgets, "committed bank budget mismatch")
                for scene, quotas in budgets.items():
                    masked = load_masked_labels(extractor, old, scene, quotas)
                    verify_point_labels(_take_scene(bank, scene), masked, scene)
            check_inputs_unchanged()
            index, scene = total, None
            publish("completed", "already_complete")
            return manifest
        check_budget()
        for scene, quotas in budgets.items():
            masked = load_masked_labels(extractor, old, scene, quotas)
            verify_point_labels(_take_scene(control_old, scene), masked, scene)
            check_budget()
        shard_dir = out / "scene_shards"
        shard_dir.mkdir(exist_ok=True)
        patch_ids = {(s, c): i for i, (s, c) in enumerate(
            (s, c) for s, qs in budgets.items() for c in sorted(qs, key=int))}
        control, legacy = ({k: v.copy() for k, v in original.items()} for original in (control_old, legacy_old))
        coverage_blocks, records = [], []
        for index, (scene, quotas) in enumerate(budgets.items(), 1):
            check_budget()
            publish("running", "scene_start")
            scene_started = time.monotonic()
            shard_path = shard_dir / (scene + ".npz")
            record = state["completed"].get(scene)
            if shard_path.exists():
                if record:
                    check_hash(shard_path, record["sha256"])
                stored = read_npz(shard_path)
                require(str(stored.pop("identity_sha256").item()) == identity_hash, "scene shard identity mismatch")
                meta = json.loads(str(stored.pop("metadata_json").item()))
                require(meta["scene"] == scene and meta["model_sha256_before"]
                        == meta["model_sha256_after"] == old["model_sha256_after"], "shard model mismatch")
                require(set(stored) == {kind + "_" + k for kind in BANKS for k in FIELDS}, "invalid shard schema")
                banks = {kind: {k: stored[kind + "_" + k] for k in FIELDS} for kind in BANKS}
                print("[%d/%d] reuse %s" % (index, total, scene), flush=True)
            else:
                require(record is None, "committed shard missing; refusing unreported re-extraction")
                masked = load_masked_labels(extractor, old, scene, quotas)
                if not model_loaded:
                    check_budget()
                    before = extractor.sha256_model()
                    model_loaded = True
                    require(before == old["model_sha256_before"], "loaded model parameters/buffers mismatch")
                    state["model_sha256_before"] = before
                check_budget()
                print("[%d/%d] extract %s" % (index, total, scene), flush=True)
                extracted = extractor.extract_scene(scene, split="train")
                banks = build_scene_memories(scene, extracted, masked, _take_scene(control_old, scene),
                                             _take_scene(legacy_old, scene), quotas, patch_ids)
                after = extractor.sha256_model()
                state["model_sha256_after"] = after
                require(after == state["model_sha256_before"], "model parameters/buffers changed")
                meta = dict(scene=scene, physical_scene=physical_scene(scene),
                            quotas=quotas, timings=extracted["timings"], checks=extracted["checks"],
                            model_sha256_before=state["model_sha256_before"], model_sha256_after=after,
                            old_vs_fresh_control=feature_difference(_take_scene(control_old, scene)["feat"],
                                                                   banks["control"]["feat"]))
                del extracted
            # Independently read the authorized mask after selection, including reused shards.
            masked = load_masked_labels(extractor, old, scene, quotas)
            for kind, bank in banks.items():
                validate_arrays(bank, old["num_classes"])
                verify_point_labels(bank, masked, scene)
                require(unique_budgets(bank) == {scene: quotas}, "shard quota mismatch")
                if kind in ("control", "legacy"):
                    original = _take_scene(control_old if kind == "control" else legacy_old, scene)
                    require(all(np.array_equal(bank[k], original[k]) for k in FIELDS if k != "feat"),
                            "old selected IDs/coordinates/patch structure changed")
                else:
                    require(len(bank["label"]) == sum(quotas.values()), "coverage contains duplicate padding")
            if not shard_path.exists():
                meta["wall_seconds"] = time.monotonic() - scene_started
                payload = {kind + "_" + k: banks[kind][k] for kind in BANKS for k in FIELDS}
                atomic_npz(shard_path, dict(payload, identity_sha256=np.asarray(identity_hash),
                                           metadata_json=np.asarray(json.dumps(meta, sort_keys=True))))
            state["completed"][scene] = dict(sha256=sha256_file(shard_path), metadata=meta)
            for target, kind in ((control, "control"), (legacy, "legacy")):
                target["feat"][target["scene"] == scene] = banks[kind]["feat"]
            coverage_blocks.append(banks["coverage"])
            records.append(meta)
            publish("running", "scene_committed")
            check_budget()  # A completed atomic shard survives an over-budget scene.
        scene = None
        if model_loaded:
            state["model_sha256_after"] = extractor.sha256_model()
            require(state["model_sha256_before"] == state["model_sha256_after"], "final model state changed")
        check_inputs_unchanged()
        check_budget()
        result_banks = dict(control=control, legacy=legacy,
                            coverage={k: np.concatenate([b[k] for b in coverage_blocks]) for k in FIELDS})
        hashes = {}
        for kind, bank in result_banks.items():
            require(unique_budgets(bank) == budgets, "final bank quota mismatch")
            atomic_npz(out / (kind + "_memory.npz"), bank)
            hashes[kind + "_memory_sha256"] = sha256_file(out / (kind + "_memory.npz"))
        check_budget()
        class_budgets = {str(c): {s: qs[str(c)] for s, qs in budgets.items() if str(c) in qs}
                         for c in range(old["num_classes"])}
        manifest = dict(
            status="completed", builder=BUILDER, identity=identity, identity_sha256=identity_hash,
            old_manifest_path=str(old_dir / "manifest.json"),
            old_manifest_sha256=files_before[old_dir / "manifest.json"],
            old_memory_sha256=old["memory_sha256"], config=str(config_path), checkpoint=str(weight_path),
            extractor_code=str(code), seed=seed, device="cuda:0", cuda_visible_devices="7",
            **{k: old[k] for k in ("checkpoint_sha256", "config_sha256", "feature_io_sha256",
                                  "source_sha256", "class_names", "classes", "num_classes", "num_base",
                                  "dataset", "regis", "shot", "registration", "registration_sha256",
                                  "registration_entries_sha256", "authorized_labels")},
            **hashes,
            memory_scenes=list(budgets), physical_scene_by_scene={s: physical_scene(s) for s in budgets},
            allowed_labels_by_scene={s: sorted(map(int, qs)) for s, qs in budgets.items()},
            scene_class_unique_budgets=budgets, class_scene_unique_budgets=class_budgets,
            class_unique_budgets={c: sum(qs.values()) for c, qs in class_budgets.items()},
            physical_sources_by_class={c: sorted({physical_scene(s) for s in qs}) for c, qs in class_budgets.items()},
            control_nodes=len(control["label"]), coverage_nodes=len(control["label"]),
            legacy_occurrences=len(legacy["label"]), legacy_unique_nodes=len(control["label"]),
            duplicate_occurrences_removed=len(legacy["label"]) - len(control["label"]),
            max_unique_nodes_per_class=128, same_scene_class_unique_budget=True,
            feature_space=dict(old["feature_space"], normalization="none"),
            coverage_selection="normalized-copy Euclidean FPS; nearest-to-mean start; raw-point-ID ties",
            coverage_patch_semantics="one global integer per scene/class; NOT a spatial patch",
            control_patch_semantics="old patch IDs after first-occurrence deduplication",
            legacy_patch_semantics="all old occurrences and spatial patch IDs unchanged",
            shared_forward=True, query_gt_used=False, selected_point_labels_rechecked=True,
            old_vs_fresh_control=feature_difference(control_old["feat"], control["feat"]),
            model_sha256_before=old["model_sha256_before"], model_sha256_after=old["model_sha256_after"],
            model_unchanged=True, model_hash_scope="all parameters and buffers via frozen sha256_model",
            checkpoint_sha256_before=old["checkpoint_sha256"], checkpoint_sha256_after=sha256_file(weight_path),
            scene_records=records, wall_budget_seconds=limit,
            budget_enforcement="cumulative scene-start/end checks; finish and commit in-flight scene",
            timings=dict(elapsed_wall_seconds=elapsed(), this_invocation_s=time.monotonic() - started,
                         scene_wall_seconds=sum(r["wall_seconds"] for r in records),
                         scene_extract_seconds=sum(r["timings"]["total_s"] for r in records)),
            completed_unix=time.time())
        atomic_json(completed_manifest, manifest)
        publish("completed", "committed")
        return manifest
    except BaseException as error:
        if writable:
            if model_loaded:
                try:
                    state["model_sha256_after"] = extractor.sha256_model()
                    state["model_unchanged"] = state.get("model_sha256_before") == state["model_sha256_after"]
                except Exception as hash_error:
                    state["model_hash_error"] = str(hash_error)
            try:
                check_inputs_unchanged()
                state["inputs_unchanged"] = True
            except Exception as hash_error:
                state["inputs_unchanged"] = False
                state["input_hash_error"] = str(hash_error)
                if isinstance(error, BudgetExhausted):
                    error = hash_error
            status = "budget_exhausted" if isinstance(error, BudgetExhausted) else "failed"
            publish(status, status, "%s: %s" % (type(error).__name__, error))
        raise error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config-file", "weight", "old-bank-dir", "out-dir", "extractor-code"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--wall-budget-seconds", type=float, default=6000)
    args = parser.parse_args(argv)
    try:
        manifest = build_memories(**vars(args))
    except BudgetExhausted as error:
        print("budget_exhausted: %s" % error, file=sys.stderr, flush=True)
        return 2
    except Exception as error:
        print("failed: %s: %s" % (type(error).__name__, error), file=sys.stderr, flush=True)
        return 1
    print("completed: %s (%d unique nodes per bank)" % (args.out_dir, manifest["control_nodes"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
