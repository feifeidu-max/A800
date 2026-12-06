"""Build a bounded, provenance-checked ScanNet200 support memory.

Run from the HOP3D environment; no inference happens on import.  A single
FrozenExtractor is reused, and completed scene shards are atomically committed
before proceeding.  Development selection reads only masked base train labels.
"""
import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

try:
    from .feature_io import (
        FrozenExtractor, ProtocolError, assert_scene_disjoint, parent_scene,
        sha256_file, sha256_json, stable_seed,
    )
except ImportError:
    from feature_io import (
        FrozenExtractor, ProtocolError, assert_scene_disjoint, parent_scene,
        sha256_file, sha256_json, stable_seed,
    )


MAX_PATCHES = 8
NODES_PER_PATCH = 16
BASE_SCENES_PER_CLASS = 2
DEV_SCENES = 12
PATCH_RADIUS_M = 0.5
MEMORY_FIELDS = ("feat", "coord", "label", "patch", "scene", "point_id")


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def atomic_npz(path, arrays):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def read_npz(path):
    with np.load(str(path), allow_pickle=False) as stored:
        return {key: stored[key].copy() for key in stored.files}


def select_base_and_dev(extractor, novel_scenes, seed, dev_count=DEV_SCENES,
                        base_scenes_per_class=BASE_SCENES_PER_CLASS):
    """Deterministic train-only selection; never inspect novel/query labels.

    'base-only' is a LABEL permission, not a claim that novel objects are absent.
    Up to two scenes per class are selected, and one scene can serve many base
    classes.  Candidates are inspected only until base coverage and dev are full.
    """
    if not 1 <= base_scenes_per_class <= BASE_SCENES_PER_CLASS or dev_count < 1:
        raise ProtocolError("invalid base/development budget")
    blocked = {parent_scene(scene) for scene in novel_scenes}
    candidates = sorted(extractor.list_scenes("train"),
                        key=lambda scene: (stable_seed(seed, "base-dev", scene), scene))
    by_class = {c: [] for c in range(extractor.num_base)}
    base_scenes, inspected = set(), 0
    for scene in candidates:
        if parent_scene(scene) in blocked:
            continue
        labels = extractor.load_base_labels(scene)
        inspected += 1
        for class_id in range(extractor.num_base):
            if len(by_class[class_id]) < base_scenes_per_class and np.any(labels == class_id):
                by_class[class_id].append(scene)
                base_scenes.add(scene)
        if all(len(scenes) == base_scenes_per_class for scenes in by_class.values()):
            break
    missing = [c for c, scenes in by_class.items() if not scenes]
    if missing:
        raise ProtocolError("legal base train candidates do not cover classes %s" % missing)
    dev, excluded = [], blocked | {parent_scene(scene) for scene in base_scenes}
    for scene in candidates:
        if parent_scene(scene) in excluded:
            continue
        labels = extractor.load_base_labels(scene)
        inspected += 1
        if np.any(labels >= 0):
            dev.append(scene)
            # Explicitly prevent two chunks from producing two development units.
            excluded.add(parent_scene(scene))
            if len(dev) == dev_count:
                break
    if len(dev) != dev_count:
        raise ProtocolError("not enough disjoint base-labeled train development scenes")
    assert_scene_disjoint(set(novel_scenes) | base_scenes, dev)
    return dict(base_by_class={str(c): scenes for c, scenes in by_class.items()},
                base_scenes=sorted(base_scenes), dev_scenes=dev,
                inspected_masked_train_labels=inspected,
                dev_label_policy="only_12_base_labels_other_points_ignore",
                dev_is_encoder_unseen=False)


def patch_budget(scenes, seed, class_id, maximum=MAX_PATCHES):
    """Round-robin budgets guarantee each registered scene at least one patch."""
    scenes = sorted(set(scenes), key=lambda s: (stable_seed(seed, "patch-budget", class_id, s), s))
    if not scenes or len(scenes) > maximum:
        raise ProtocolError("cannot represent every support scene within the patch budget")
    result = {scene: 1 for scene in scenes}
    for i in range(maximum - len(scenes)):
        result[scenes[i % len(scenes)]] += 1
    return result


def select_local_patches(coord, point_ids, count, seed, radius=PATCH_RADIUS_M,
                         nodes=NODES_PER_PATCH):
    """Spatial patches without instances, unknown labels, or padded fake nodes.

    Farthest centers use authorized points only.  Each patch uses deterministic
    farthest-point sampling of at most 16 authorized nodes inside a fixed 0.5m
    radius, beginning at its center.  A point can occur in overlapping patches;
    each patch contains distinct raw IDs.  No duplicate patch is created just
    to fill a budget when a class has very few points.
    """
    coord = np.asarray(coord, dtype=np.float32)
    point_ids = np.asarray(point_ids)
    if coord.shape != (len(point_ids), 3) or len(np.unique(point_ids)) != len(point_ids):
        raise ProtocolError("authorized coordinates/point IDs are not aligned")
    if not np.isfinite(coord).all() or count < 1 or count > MAX_PATCHES:
        raise ProtocolError("invalid patch coordinates/budget")
    if len(point_ids) == 0:
        raise ProtocolError("registered class has no authorized points")
    rng = np.random.RandomState(seed)
    center = int(rng.randint(len(point_ids)))
    nearest_center = np.full(len(coord), np.inf, dtype=np.float32)
    chosen_centers, patches, signatures = set(), [], set()
    # Bound work by the fixed patch budget; fewer patches are valid.
    for _ in range(min(count, len(coord))):
        chosen_centers.add(center)
        dist2 = np.sum((coord - coord[center]) ** 2, axis=1)
        local = np.flatnonzero(dist2 <= radius * radius)
        local = local[np.argsort(point_ids[local], kind="stable")]
        local_center = int(np.flatnonzero(local == center)[0])
        selected_local, local_min = [], np.full(len(local), np.inf, dtype=np.float32)
        for _node in range(min(nodes, len(local))):
            selected_local.append(local_center)
            distances = np.sum((coord[local] - coord[local[local_center]]) ** 2, axis=1)
            local_min = np.minimum(local_min, distances)
            local_min[selected_local] = -1
            local_center = int(np.argmax(local_min))
        selected = local[np.asarray(selected_local, dtype=np.int64)]
        signature = tuple(sorted(int(point_ids[i]) for i in selected))
        if signature not in signatures:
            signatures.add(signature)
            patches.append(selected)
        nearest_center = np.minimum(nearest_center, dist2)
        nearest_center[list(chosen_centers)] = -1
        center = int(np.argmax(nearest_center))
    return patches


def _scene_memory(scene, extracted, labels, class_budgets, seed):
    coord = np.asarray(extracted["coord"], dtype=np.float32)
    feat = np.asarray(extracted["feat"], dtype=np.float32)
    point_id = np.asarray(extracted["point_id"])
    if (coord.shape != (len(point_id), 3) or feat.shape != (len(point_id), 256)
            or not np.issubdtype(point_id.dtype, np.integer)
            or len(np.unique(point_id)) != len(point_id)
            or np.any((point_id < 0) | (point_id >= len(labels)))):
        raise ProtocolError("extracted feature rows do not map to original support points")
    blocks = {key: [] for key in MEMORY_FIELDS}
    coverage = []
    for class_id, budget in sorted(class_budgets.items()):
        rows = np.flatnonzero(labels[point_id] == class_id)
        patches = select_local_patches(
            coord[rows], point_id[rows], budget,
            stable_seed(seed, "patch-nodes", scene, class_id),
        )
        for patch_number, selected in enumerate(patches):
            selected_rows = rows[selected]
            patch_id = "%02d:%s:%02d" % (class_id, scene, patch_number)
            n = len(selected_rows)
            blocks["feat"].append(feat[selected_rows])
            blocks["coord"].append(coord[selected_rows])
            blocks["label"].append(np.full(n, class_id, dtype=np.int32))
            blocks["patch"].append(np.full(n, patch_id))
            blocks["scene"].append(np.full(n, scene))
            blocks["point_id"].append(point_id[selected_rows].astype(np.int64))
        coverage.append(dict(scene=scene, class_id=int(class_id),
                             authorized_points=int(len(rows)), patches=len(patches),
                             nodes=sum(len(patch) for patch in patches)))
    return {key: np.concatenate(values) for key, values in blocks.items()}, coverage


def validate_memory(arrays, class_budgets, allowed_by_scene, num_classes, num_base):
    n = len(arrays["label"])
    if set(arrays) != set(MEMORY_FIELDS) or any(len(value) != n for value in arrays.values()):
        raise ProtocolError("memory schema/row mismatch")
    if arrays["feat"].shape != (n, 256) or arrays["coord"].shape != (n, 3):
        raise ProtocolError("memory feature/coordinate shape mismatch")
    if not np.isfinite(arrays["feat"]).all() or not np.isfinite(arrays["coord"]).all():
        raise ProtocolError("memory contains non-finite values")
    label = arrays["label"]
    if (not np.issubdtype(label.dtype, np.integer) or np.any((label < 0) | (label >= num_classes))
            or not np.issubdtype(arrays["point_id"].dtype, np.integer)
            or np.any(arrays["point_id"] < 0)):
        raise ProtocolError("invalid memory labels/point IDs")
    for patch in np.unique(arrays["patch"]):
        rows = arrays["patch"] == patch
        if (rows.sum() > NODES_PER_PATCH or len(np.unique(label[rows])) != 1
                or len(np.unique(arrays["scene"][rows])) != 1
                or len(np.unique(arrays["point_id"][rows])) != rows.sum()):
            raise ProtocolError("patch spans scenes/classes, repeats points, or exceeds node budget")
    for class_id in range(num_classes):
        rows = label == class_id
        if not np.any(rows) or len(np.unique(arrays["patch"][rows])) > MAX_PATCHES:
            raise ProtocolError("class coverage or patch budget violated")
        actual_scenes = set(arrays["scene"][rows].tolist())
        if actual_scenes != set(class_budgets[str(class_id)]):
            raise ProtocolError("not every budgeted support scene is represented")
        for scene in actual_scenes:
            scene_rows = rows & (arrays["scene"] == scene)
            if len(np.unique(arrays["patch"][scene_rows])) > class_budgets[str(class_id)][scene]:
                raise ProtocolError("per-scene patch budget violated")
            if class_id >= num_base and class_id not in allowed_by_scene.get(scene, set()):
                raise ProtocolError("novel memory point is not authorized by registration")


@contextmanager
def _output_lock(out_dir):
    """OS lock is released on process death; no stale PID cleanup is needed."""
    path = Path(out_dir) / ".build_memory.lock"
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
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
            raise ProtocolError("another builder owns this out-dir") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def build_memory(extractor, out_dir, regis=1, shot=5, seed=20261106):
    """CPU preflight/selection, then resumable frozen extraction and final commit."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with _output_lock(out_dir):
        return _build_memory(extractor, out_dir, regis, shot, seed)


def _build_memory(extractor, out_dir, regis, shot, seed):
    if int(regis) != extractor.regis or int(shot) != extractor.shot:
        raise ProtocolError("requested shot/regis disagrees with config/registration")
    if seed != extractor.seed:
        raise ProtocolError("memory seed disagrees with extractor seed")
    if shot > MAX_PATCHES:
        raise ProtocolError("first version cannot cover all shots with eight patches")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = out_dir / "scene_shards"
    shards.mkdir(exist_ok=True)
    started = time.perf_counter()
    registration = extractor.support_manifest
    novel_scenes = sorted({entry["scene"] for entry in registration["entries"]})
    allowed_by_scene = {}
    novel_by_class = {str(c): [] for c in range(extractor.num_base, extractor.num_classes)}
    for entry in registration["entries"]:
        allowed_by_scene.setdefault(entry["scene"], set()).add(entry["class_id"])
        novel_by_class[str(entry["class_id"])].append(entry["scene"])
    identity = dict(
        format_version=1, dataset="ScanNet200", regis=int(regis), shot=int(shot), seed=int(seed),
        checkpoint_sha256=extractor.checkpoint_sha256, config_sha256=extractor.config_sha256,
        registration_sha256=registration["sha256"],
        registration_entries_sha256=registration["entries_sha256"],
        class_names=extractor.class_names, source_sha256=extractor.source_sha256,
        feature_io_sha256=sha256_file(Path(__file__).with_name("feature_io.py")),
        build_memory_sha256=sha256_file(__file__),
        budget=dict(max_patches_per_class=MAX_PATCHES, nodes_per_patch=NODES_PER_PATCH,
                    base_scenes_per_class=BASE_SCENES_PER_CLASS,
                    patch_radius_m=PATCH_RADIUS_M, dev_scenes=DEV_SCENES),
    )
    identity_hash = sha256_json(identity)
    manifest_path, memory_path = out_dir / "manifest.json", out_dir / "memory.npz"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("identity_sha256") != identity_hash:
            raise ProtocolError("output belongs to different inputs/code; choose a new out-dir")
        if sha256_file(memory_path) != existing.get("memory_sha256"):
            raise ProtocolError("committed memory checksum mismatch")
        print("memory already complete; no GPU/model load needed", flush=True)
        return existing
    state_path = out_dir / "build_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("identity_sha256") != identity_hash:
            raise ProtocolError("partial build belongs to different inputs/code")
        selection = state["selection"]
    else:
        selection = select_base_and_dev(extractor, novel_scenes, seed)
        state = dict(identity_sha256=identity_hash, selection=selection,
                     created_unix=time.time(), completed={})
        atomic_json(state_path, state)
    memory_scenes = sorted(set(novel_scenes) | set(selection["base_scenes"]))
    assert_scene_disjoint(memory_scenes, selection["dev_scenes"])
    class_budgets = {
        str(class_id): patch_budget(scenes, seed, int(class_id))
        for class_id, scenes in dict(selection["base_by_class"], **novel_by_class).items()
    }
    scene_budgets = {scene: {} for scene in memory_scenes}
    for class_id, budgets in class_budgets.items():
        for scene, budget in budgets.items():
            scene_budgets[scene][int(class_id)] = budget
    # Validate ALL authorized classes before the first GPU task.  Hash only the
    # masked labels, so the audit never records unknown novel GT values.
    label_audit = {}
    for scene in memory_scenes:
        labels = extractor.load_authorized_support_labels(
            scene, sorted(allowed_by_scene.get(scene, set())), allow_base=True)
        counts = {str(c): int(np.count_nonzero(labels == c)) for c in scene_budgets[scene]}
        if any(count == 0 for count in counts.values()):
            raise ProtocolError("registered/budgeted class absent after masking in %s" % scene)
        label_audit[scene] = dict(
            masked_labels_sha256=hashlib.sha256(labels.astype("<i4").tobytes()).hexdigest(),
            raw_points=len(labels), authorized_class_point_counts=counts,
        )
    if "label_audit" in state and state["label_audit"] != label_audit:
        raise ProtocolError("authorized labels changed since partial build")
    state["label_audit"] = label_audit
    # Hash and store frozen parameters before and after extraction, not filenames.
    model_before = extractor.sha256_model()
    if state.get("model_sha256", model_before) != model_before:
        raise ProtocolError("model state differs from resumed shards")
    state["model_sha256"] = model_before
    atomic_json(state_path, state)
    blocks, coverage, scene_records = [], [], []
    for number, scene in enumerate(memory_scenes, 1):
        shard_path = shards / (scene + ".npz")
        record = state["completed"].get(scene)
        if shard_path.exists():
            stored = read_npz(shard_path)
            if str(stored.pop("identity_sha256").item()) != identity_hash:
                raise ProtocolError("shard provenance mismatch")
            meta = json.loads(str(stored.pop("metadata_json").item()))
            digest = sha256_file(shard_path)
            if record and record["sha256"] != digest:
                raise ProtocolError("committed scene shard checksum mismatch")
            # A crash after shard rename but before state commit is recoverable.
            record = dict(sha256=digest, metadata=meta)
            arrays = stored
            print("[%d/%d] reused %s" % (number, len(memory_scenes), scene), flush=True)
        else:
            if record:
                raise ProtocolError("committed shard is missing; refusing hidden repeated GPU work")
            print("[%d/%d] extracting %s" % (number, len(memory_scenes), scene), flush=True)
            labels = extractor.load_authorized_support_labels(
                scene, sorted(allowed_by_scene.get(scene, set())), allow_base=True)
            extracted = extractor.extract_scene(scene, split="train")
            arrays, scene_coverage = _scene_memory(scene, extracted, labels, scene_budgets[scene], seed)
            meta = dict(scene=scene, coverage=scene_coverage, timings=extracted["timings"],
                        checks=extracted["checks"])
            atomic_npz(shard_path, dict(arrays, identity_sha256=np.asarray(identity_hash),
                                       metadata_json=np.asarray(json.dumps(meta, sort_keys=True))))
            record = dict(sha256=sha256_file(shard_path), metadata=meta)
            del extracted, labels
        # Check the stored IDs against independently re-read masked permissions.
        masked = extractor.load_authorized_support_labels(
            scene, sorted(allowed_by_scene.get(scene, set())), allow_base=True)
        ids = arrays["point_id"]
        if (not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= len(masked)))
                or not np.array_equal(masked[ids], arrays["label"])
                or not np.all(arrays["scene"] == scene)):
            raise ProtocolError("stored memory node lacks point-level label authorization")
        state["completed"][scene] = record
        atomic_json(state_path, state)
        blocks.append(arrays)
        coverage.extend(record["metadata"]["coverage"])
        scene_records.append(record["metadata"])
    memory = {key: np.concatenate([block[key] for block in blocks]) for key in MEMORY_FIELDS}
    validate_memory(memory, class_budgets, allowed_by_scene, extractor.num_classes, extractor.num_base)
    model_after = extractor.sha256_model()
    if model_before != model_after:
        raise ProtocolError("frozen model parameters/buffers changed during memory extraction")
    # Stable global integer IDs; each patch still belongs to one scene/class.
    patch_names, patch_ids = np.unique(memory["patch"], return_inverse=True)
    memory["patch"] = patch_ids.astype(np.int32)
    atomic_npz(memory_path, memory)
    manifest = dict(
        identity, identity_sha256=identity_hash,
        checkpoint=str(extractor.weight_path), config=str(extractor.config_path),
        num_classes=extractor.num_classes, num_base=extractor.num_base,
        classes=[dict(class_id=i, name=name, raw_class_id=extractor.raw_class_ids[i],
                      is_base=i < extractor.num_base)
                 for i, name in enumerate(extractor.class_names)],
        registration=registration, registration_path=registration["path"],
        novel_scenes=novel_scenes, base_scenes=selection["base_scenes"],
        memory_scenes=memory_scenes, dev_scenes=selection["dev_scenes"],
        dev_split="train", selection=selection, class_scene_patch_budgets=class_budgets,
        coverage=coverage, authorized_labels=label_audit,
        all_classes_covered=True, every_registered_scene_represented=True,
        memory_dev_parent_disjoint=True, query_gt_used=False,
        support_encoder_exposure="support participated in source model training",
        dev_encoder_exposure="base train scenes may have been seen by encoder",
        support_loo_is_encoder_unseen=False,
        feature_space=dict(dimension=256, layer="backbone final point.feat", normalization="none",
                           aggregation="official fragment average", query_shared_forward=True),
        coord_space="original raw meters; subtract within patch for relative geometry",
        point_id_semantics="row index of original coord.npy/segment200.npy",
        patch_id_semantics="global integer ID; one class and one scene per patch",
        timings=dict(this_invocation_s=time.perf_counter() - started,
                     total_scene_extract_s=sum(r["timings"]["total_s"] for r in scene_records),
                     model_load_s=extractor.timings.get("model_load_s", 0.0)),
        scene_records=scene_records, model_sha256_before=model_before, model_sha256_after=model_after,
        memory_sha256=sha256_file(memory_path), memory_bytes=memory_path.stat().st_size,
        arrays_bytes=sum(array.nbytes for array in memory.values()),
        shard_bytes=sum((shards / (scene + ".npz")).stat().st_size for scene in memory_scenes),
        nodes=len(memory["label"]), patches=len(np.unique(memory["patch"])),
        completed_unix=time.time(),
    )
    manifest["patch_sources"] = patch_names.tolist()
    atomic_json(manifest_path, manifest)  # manifest is the final commit marker
    print("committed %s (%d nodes, %d patches)" % (
        memory_path, manifest["nodes"], manifest["patches"]), flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--regis", type=int, default=1)
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "7":
        parser.error("standalone builder requires CUDA_VISIBLE_DEVICES=7 and --device cuda:0")
    extractor = FrozenExtractor(args.config_file, args.weight, args.device, args.seed)
    build_memory(extractor, args.out_dir, args.regis, args.shot, args.seed)


if __name__ == "__main__":
    main()
