"""Frozen, geometry-only support extraction; no process launcher or evaluator.

CLI execution is gated by execution_spec_gpu.json and CUDA_VISIBLE_DEVICES=7.
Entry NPZ files contain only features, support_target and point_id. A JSON sidecar
is the commit marker: a completed entry is checked and reused without a forward.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import tempfile
import time

import numpy as np
import torch

from audit_registration import parse_registration
from head_train import tensor_state_hash, validate_entries
from novel_head import CrossDomainHead, SOURCE_BASE_NAMES
from protocol import digest_json
from target_adapter import (GEOMETRY_KEYS, MODEL_INPUT_KEYS, TargetSceneAdapter,
                            build_query_geometry, recipes_from_snapshots)

HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d"
CONFIG_SHA256 = "d8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549"
CACHE_SCHEMA = "cross_domain_support_cache_v1"
HEAD_KEYS = ("base_proto", "classifier.0.weight", "classifier.2.weight", "classifier.4.weight")
CACHE_KEYS = frozenset(("features", "support_target", "point_id"))
MAX_FRAGMENT_POINTS = 102400
CACHE_POINTS = 4096
GPU_FRACTION = 0.35
SEEDS = (20261106, 20261107)
FIXED_TRAINING = dict(optimizer="AdamW", learning_rate=0.001, weight_decay=0.01,
    steps_per_entry=10, positive_points_per_entry=1024, unlabelled_points_per_entry=1024,
    gradient_clip_norm=5.0, anchor_weight_B1=0.0, anchor_weight_A1=0.1,
    source_confidence_threshold=0.9, exclude_authorized_novel_from_anchor=True)


class CacheBoundaryError(ValueError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic(path, lambda stream: stream.write(payload))


def atomic_torch(path, value):
    _atomic(path, lambda stream: torch.save(value, stream))


@contextmanager
def directory_lock(directory):
    """OS advisory lock is released on process exit, including an interrupted run."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise CacheBoundaryError("Another writer owns this output directory") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise CacheBoundaryError("Another writer owns this output directory") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def validate_spec(spec):
    if spec.get("gpu_execution_allowed") is not True or spec.get("allowed_future_gpu") != 7:
        raise CacheBoundaryError("Explicit GPU7 execution specification is required")
    if spec.get("source_checkpoint_sha256") != SOURCE_SHA256:
        raise CacheBoundaryError("Only the audited 4cea Phase1 source is allowed")
    if spec.get("initialization_seeds") != list(SEEDS) or (spec.get("first_shot"), spec.get("first_trial")) != (5, 1):
        raise CacheBoundaryError("Expected the two predeclared seeds and 5-shot trial 1")
    if any(spec.get("head_training", {}).get(k) != v for k, v in FIXED_TRAINING.items()):
        raise CacheBoundaryError("Head hyperparameters differ from the predeclared experiment")
    expected = dict(internal_classes=30, evaluation_base_classes=7, evaluation_novel_classes=18,
        source_base_internal_ids=list(range(12)), protected_common_base_internal_ids=list(range(5, 12)),
        trainable_parameters=["novel_proto", "classifier_n"],
        frozen_parameters=["backbone", "base_proto", "classifier"], frozen_backbone_mode="eval")
    if any(spec.get(k) != v for k, v in expected.items()):
        raise CacheBoundaryError("Execution specification changes the frozen/class-space contract")


def configure_device(device):
    device = torch.device(device)
    if device.type == "cpu":
        return device
    if str(device) != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "7":
        raise CacheBoundaryError("Production CUDA use requires CUDA_VISIBLE_DEVICES=7 and cuda:0")
    if not torch.cuda.is_available():
        raise CacheBoundaryError("CUDA is unavailable")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, device)
    torch.cuda.reset_peak_memory_stats(device)
    # The source and CPU-reconstructed frozen head must use float32 arithmetic.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def peak_memory(device):
    if torch.device(device).type == "cpu":
        return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0)
    return dict(cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                cuda_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))


def validate_registration(registration, protocol, train_scenes, val_scenes, *, require_all=True):
    if registration.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise CacheBoundaryError("Registration/protocol mismatch")
    train, val = set(train_scenes), set(val_scenes)
    if train & val:
        raise CacheBoundaryError("Parent train/validation overlap")
    seen, classes = set(), Counter()
    for entry in registration["entries"]:
        rel = PurePosixPath(entry["relative_path"])
        match = re.fullmatch(r"([0-9a-f]{10})_(\d+)", rel.name)
        if (len(rel.parts) != 2 or rel.parts[0] != "train_grid1mm_chunk6x6_stride3x3"
                or not match or rel.as_posix() in seen):
            raise CacheBoundaryError("Malformed or repeated official support chunk")
        parent = match.group(1)
        if (parent != entry["parent_scene"] or parent not in train or parent in val
                or entry.get("scene", rel.name) != rel.name
                or entry.get("chunk", int(match.group(2))) != int(match.group(2))):
            raise CacheBoundaryError("Support parent/chunk identity is inconsistent")
        if (entry["shot"], entry["trial"]) != (registration["shot"], registration["trial"]):
            raise CacheBoundaryError("Mixed support budget")
        if protocol["target_novel_raw_to_internal"].get(str(entry["raw_class_id"])) != entry["internal_class_id"]:
            raise CacheBoundaryError("Unregistered novel class")
        if entry["internal_class_id"] not in range(12, 30):
            raise CacheBoundaryError("Target base labels cannot enter support")
        seen.add(rel.as_posix())
        classes[entry["internal_class_id"]] += 1
    if require_all and ((registration["shot"], registration["trial"]) != (5, 1)
                        or classes != Counter({c: 5 for c in range(12, 30)})):
        raise CacheBoundaryError("Production requires all 90 official 5-shot trial-1 entries")
    return dict(entries=len(seen), parent_scenes=len({e["parent_scene"] for e in registration["entries"]}),
                per_class=dict(sorted(classes.items())),
                parent_policy="strict path/parent validation; official repeated parents retained")


def entry_seed(seed, entry_id):
    return int.from_bytes(hashlib.sha256((str(seed) + ":" + entry_id).encode()).digest()[:4], "little")


def seed_forward(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed(seed)


def sample_cache_points(target, authorized_class, *, seed, positive_limit=CACHE_POINTS,
                        unlabelled_limit=CACHE_POINTS):
    target = np.asarray(target)
    if (target.dtype != np.int64 or target.ndim != 1 or authorized_class not in range(12, 30)
            or not np.isin(target, [-1, authorized_class]).all() or not (target == authorized_class).any()):
        raise CacheBoundaryError("Only the current authorized novel positive mask is accepted")
    if positive_limit < 1 or unlabelled_limit < 0:
        raise CacheBoundaryError("Invalid cache budget")
    rng = np.random.RandomState(seed)
    pools = [np.flatnonzero(target == authorized_class), np.flatnonzero(target == -1)]
    sampled = [p if len(p) <= cap else p[rng.permutation(len(p))[:cap]]
               for p, cap in zip(pools, (positive_limit, unlabelled_limit))]
    # Keep canonical raw-point order in storage; per-step training sampling is independent.
    ids = np.sort(np.concatenate(sampled)).astype(np.int64)
    budget = dict(raw_points=len(target), authorized_positive_points=len(pools[0]),
        unlabelled_points=len(pools[1]), cached_positive_points=len(sampled[0]),
        cached_unlabelled_points=len(sampled[1]), positive_limit=positive_limit,
        unlabelled_limit=unlabelled_limit, seed=int(seed),
        point_id_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        authorized_mask_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
        policy="deterministic original-point sampling without replacement after geometry forwards")
    return ids, budget


def accumulate_features(query, source, source_head, *, maximum_points=MAX_FRAGMENT_POINTS):
    """One source call per geometry fragment; average in prepared-point space.

    The raw inverse is applied only to selected raw IDs by extract_entry, avoiding
    a second raw_count x 256 allocation. This is exactly inverse-then-sample.
    """
    count = np.zeros(query["num_points"], dtype=np.int64)
    total = np.zeros((query["num_points"], 256), dtype=np.float32)
    calibration_error, checked, max_points = 0.0, 0, 0
    for number, fragment in enumerate(query["fragment_list"], 1):
        inputs, index = fragment["model_input"], np.asarray(fragment["index"])
        n = len(index)
        if (set(inputs) != MODEL_INPUT_KEYS or n < 1 or n > maximum_points
                or len(np.unique(index)) != n or np.any(index < 0) or np.any(index >= len(count))):
            raise CacheBoundaryError("Invalid/oversized geometry fragment; never forward a whole support crop")
        if not np.array_equal(fragment["point_id"], query["point_id"][index]):
            raise CacheBoundaryError("Fragment prepared/raw point identity differs")
        with torch.inference_mode():
            output = source.infer_fragment(inputs)
        if set(output) != {"features", "base_logits"}:
            raise CacheBoundaryError("FrozenSource must return exactly features and base_logits")
        features, base_logits = output["features"], output["base_logits"]
        if (not isinstance(features, torch.Tensor) or not isinstance(base_logits, torch.Tensor)
                or features.shape != (n, 256) or base_logits.shape != (n, 12)
                or features.requires_grad or base_logits.requires_grad
                or not torch.isfinite(features).all() or not torch.isfinite(base_logits).all()):
            raise CacheBoundaryError("Invalid frozen source outputs")
        cpu_features = features.detach().to(device="cpu", dtype=torch.float32)
        # Check a fixed geometry-only sample against the four transferred source tensors.
        ids = torch.linspace(0, n - 1, steps=min(32, n)).long()
        with torch.inference_mode():
            reference = source_head.source_logits(cpu_features[ids])
        actual = base_logits.detach()[ids.to(base_logits.device)].float().cpu()
        difference = float((reference - actual).abs().max())
        calibration_error = max(calibration_error, difference)
        if not torch.allclose(reference, actual, rtol=1e-4, atol=5e-5):
            raise CacheBoundaryError("Same-forward source/head logits differ")
        total[index] += cpu_features.numpy()
        count[index] += 1
        checked += len(ids)
        max_points = max(max_points, n)
        if number % 10 == 0 or number == len(query["fragment_list"]):
            print(json.dumps(dict(stage="support_fragments", completed=number,
                total=len(query["fragment_list"]), prepared_points=len(count))), flush=True)
        del output, features, base_logits, cpu_features
    if not len(count) or np.any(count == 0) or not np.isfinite(total).all():
        raise CacheBoundaryError("Incomplete/non-finite frozen feature coverage")
    # In-place, chunked division avoids another large feature array.
    for start in range(0, len(count), maximum_points):
        stop = min(start + maximum_points, len(count))
        total[start:stop] /= count[start:stop, None]
    return total, dict(fragment_count=len(query["fragment_list"]), max_fragment_points=max_points,
        prepared_points=len(count), raw_points=query["num_raw_points"],
        contribution_min=int(count.min()), contribution_max=int(count.max()),
        same_forward_logit_checked_points=checked, same_forward_logit_max_abs_error=calibration_error,
        aggregation="float32 mean features across all fragments in prepared space, then raw inverse",
        teacher="unchanged source head on aggregated cached features; no averaged-logit substitution")


def extract_entry(adapter, entry, source, source_head, *, seed, device="cpu",
                  positive_limit=CACHE_POINTS, unlabelled_limit=CACHE_POINTS):
    key = (entry["relative_path"], entry["raw_class_id"])
    if key not in adapter.boundary.entries or adapter.boundary.entries[key] != entry:
        raise CacheBoundaryError("Requested support entry is not the registered entry")
    start = time.perf_counter()
    seed_forward(seed, device)
    # Annotations are unopened until every geometry-only fragment has been forwarded.
    geometry = adapter.boundary.load_unlabelled_train(entry["relative_path"])
    query = build_query_geometry(geometry, adapter.test_recipe, seed=seed)
    del geometry
    source.assert_frozen()
    before = source.state_hash()
    total, statistics = accumulate_features(query, source, source_head)
    source.assert_frozen()
    after = source.state_hash()
    if before != after:
        raise CacheBoundaryError("Source parameters/buffers changed during extraction")
    loaded = adapter.boundary.load_support(*key)
    target = np.asarray(loaded["support_target"])
    if len(target) != query["num_raw_points"]:
        raise CacheBoundaryError("Authorized support mask/raw geometry mismatch")
    ids, budget = sample_cache_points(target, entry["internal_class_id"], seed=seed,
        positive_limit=positive_limit, unlabelled_limit=unlabelled_limit)
    inverse = query["inverse"]
    mapping = np.argsort(query["point_id"]) if inverse is None else inverse
    if len(mapping) != len(target):
        raise CacheBoundaryError("Raw inverse has the wrong length")
    arrays = dict(features=np.ascontiguousarray(total[mapping[ids]], dtype=np.float32),
                  support_target=np.ascontiguousarray(target[ids], dtype=np.int64), point_id=ids)
    statistics.update(budget=budget, frozen_before=before, frozen_after=after,
        elapsed_seconds=time.perf_counter() - start, preparation_metadata=query["metadata"])
    return arrays, statistics


def _safe_child(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / relative).resolve()
    if directory not in path.parents:
        raise CacheBoundaryError("Artifact path escapes its cache")
    return path


def cache_entry(arrays, meta, identity):
    if set(arrays) != CACHE_KEYS:
        raise CacheBoundaryError("NPZ has unexpected fields, possibly unauthorized labels")
    if (arrays["features"].dtype != np.float32 or arrays["support_target"].dtype != np.int64
            or arrays["point_id"].dtype != np.int64):
        raise CacheBoundaryError("NPZ requires float32 features and int64 target/point_id")
    return dict(entry_id=meta["entry_id"], features=torch.from_numpy(arrays["features"]),
        support_target=torch.from_numpy(arrays["support_target"]), point_id=torch.from_numpy(arrays["point_id"]),
        authorized_class_id=meta["authorized_class_id"], parent_scene=meta["parent_scene"], split="train",
        protocol_sha256=identity["protocol_sha256"], source_checkpoint_sha256=identity["source_checkpoint_sha256"])


def read_entry(directory, meta, identity):
    if meta.get("schema") != CACHE_SCHEMA or meta.get("cache_identity_sha256") != digest_json(identity):
        raise CacheBoundaryError("Entry identity mismatch")
    path = _safe_child(directory, meta["entry_file"])
    if sha256_file(path) != meta["entry_sha256"]:
        raise CacheBoundaryError("Cache entry bytes changed")
    with np.load(path, allow_pickle=False) as stored:
        arrays = {k: stored[k] for k in stored.files}
    entry = cache_entry(arrays, meta, identity)
    budget = meta["statistics"]["budget"]
    pos = int((entry["support_target"] == entry["authorized_class_id"]).sum())
    unlab = int((entry["support_target"] == -1).sum())
    if (pos != budget["cached_positive_points"] or unlab != budget["cached_unlabelled_points"]
            or pos > CACHE_POINTS or unlab > CACHE_POINTS
            or hashlib.sha256(arrays["point_id"].tobytes()).hexdigest() != budget["point_id_sha256"]):
        raise CacheBoundaryError("Cache sampling budget/hash differs")
    return entry


def load_cache(directory, registration, *, require_all=True):
    manifest = read_json(Path(directory) / "manifest.json")
    identity = manifest["identity"]
    if (manifest.get("schema") != CACHE_SCHEMA or manifest.get("status") != "complete"
            or manifest["cache_identity_sha256"] != digest_json(identity)
            or identity["registration_manifest_sha256"] != digest_json(registration)
            or identity["source_checkpoint_sha256"] != SOURCE_SHA256):
        raise CacheBoundaryError("Cache manifest is incomplete or its identity differs")
    entries = []
    for meta in manifest["entries"]:
        sidecar = read_json(_safe_child(directory, meta["metadata_file"]))
        if sidecar != meta:
            raise CacheBoundaryError("Manifest and committed entry metadata differ")
        entries.append(read_entry(directory, meta, identity))
    validate_entries(entries, identity["protocol_sha256"], SOURCE_SHA256, registration,
                     require_all_novel=require_all)
    source_meta = manifest["source_head"]
    path = _safe_child(directory, source_meta["file"])
    if sha256_file(path) != source_meta["file_sha256"]:
        raise CacheBoundaryError("Source head artifact changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if set(state) != set(HEAD_KEYS):
        raise CacheBoundaryError("source_head.pt must contain exactly four source-head tensors")
    head = CrossDomainHead.from_source_state(state, SOURCE_BASE_NAMES, seed=SEEDS[0])
    if tensor_state_hash(head, ("base_proto", "classifier")) != source_meta["tensor_sha256"]:
        raise CacheBoundaryError("Source head tensor hash differs")
    return entries, state, manifest


def build_cache(*, adapter, registration, identity, output, source_factory, seed=SEEDS[0],
                device="cpu", args=None, require_all=True, max_entries=None):
    """Injectable CPU test seam; production factory constructs one FrozenSource lazily."""
    output = Path(output)
    if max_entries is not None and (isinstance(max_entries, bool) or not isinstance(max_entries, int)
                                    or not 0 < max_entries < len(registration["entries"])):
        raise CacheBoundaryError("Smoke max_entries must be smaller than the complete registered budget")
    validate_registration(registration, adapter.protocol, adapter.boundary.train,
                          adapter.boundary.val, require_all=require_all)
    if (identity.get("source_checkpoint_sha256") != SOURCE_SHA256
            or identity.get("protocol_sha256") != adapter.protocol["protocol_sha256"]
            or identity.get("registration_manifest_sha256") != digest_json(registration)):
        raise CacheBoundaryError("Cache input identity does not match the source/protocol/registration")
    token = digest_json(identity)
    source, source_head = None, None
    started = time.perf_counter()
    with directory_lock(output):
        path = output / "manifest.json"
        if path.exists():
            manifest = read_json(path)
            if (manifest.get("schema") != CACHE_SCHEMA or manifest.get("cache_identity_sha256") != token
                    or manifest.get("smoke_max_entries") != max_entries):
                raise CacheBoundaryError("Refuse mixing a cache/smoke directory with different inputs or budget")
        else:
            manifest = dict(schema=CACHE_SCHEMA, status="building", identity=identity,
                cache_identity_sha256=token, args=args or {}, entries=[], smoke_max_entries=max_entries,
                budget=dict(entries=len(registration["entries"]), positive_limit=CACHE_POINTS,
                    unlabelled_limit=CACHE_POINTS, training_positive_points=1024, training_unlabelled_points=1024),
                recipe=adapter.test_recipe, additional_augmentation=False,
                calibration_identity=dict(temperature=1.0, fitted=False,
                    threshold=0.9, source_checkpoint_sha256=SOURCE_SHA256,
                    teacher="frozen source head of cached mean features"),
                source_head=None, sessions=[])
            atomic_json(path, manifest)
        committed, reused, forwarded = [], 0, 0
        active_entries = registration["entries"] if max_entries is None else registration["entries"][:max_entries]
        for number, entry in enumerate(active_entries):
            name = hashlib.sha256(entry["relative_path"].encode()).hexdigest()[:24]
            relative_npz, relative_json = "entries/" + name + ".npz", "entries/" + name + ".json"
            sidecar = output / relative_json
            geom_dir = adapter.boundary._path(entry["relative_path"], "train")
            geometry_hashes = {k: sha256_file(geom_dir / (k + ".npy")) for k in ("coord", "color", "normal")}
            if sidecar.exists():
                meta = read_json(sidecar)
                if (meta["entry_id"] != entry["relative_path"] or meta["parent_scene"] != entry["parent_scene"]
                        or meta["authorized_class_id"] != entry["internal_class_id"]
                        or meta["geometry_sha256"] != geometry_hashes):
                    raise CacheBoundaryError("Completed entry input identity changed")
                checked = read_entry(output, meta, identity)
                validate_entries([checked], identity["protocol_sha256"], SOURCE_SHA256,
                                 registration, require_all_novel=False)
                # Only the authorized binary mask is checked; no GT is returned to training.
                authorized = adapter.boundary.load_support(entry["relative_path"], entry["raw_class_id"])
                mask_hash = hashlib.sha256(authorized["support_target"].tobytes()).hexdigest()
                if mask_hash != meta["statistics"]["budget"]["authorized_mask_sha256"]:
                    raise CacheBoundaryError("Completed entry authorized mask changed")
                del checked, authorized
                reused += 1
            else:
                if source is None:
                    source = source_factory()
                    source.assert_frozen()
                    source_head = source.make_head(seed).cpu().eval()
                    source_head.requires_grad_(False)
                    state = {k: v.detach().cpu().clone() for k, v in source_head.state_dict().items() if k in HEAD_KEYS}
                    if set(state) != set(HEAD_KEYS):
                        raise CacheBoundaryError("FrozenSource.make_head did not expose the audited head")
                    source_meta = dict(file="source_head.pt", tensor_sha256=tensor_state_hash(source_head, ("base_proto", "classifier")))
                    if manifest["source_head"] is None:
                        atomic_torch(output / source_meta["file"], state)
                        source_meta["file_sha256"] = sha256_file(output / source_meta["file"])
                        manifest["source_head"] = source_meta
                        manifest["source_frozen_before"] = source.state_hash()
                        atomic_json(path, manifest)
                    else:
                        if (source_meta["tensor_sha256"] != manifest["source_head"]["tensor_sha256"]
                                or sha256_file(output / source_meta["file"]) != manifest["source_head"]["file_sha256"]
                                or source.state_hash() != manifest["source_frozen_before"]):
                            raise CacheBoundaryError("Resumed source state differs")
                arrays, statistics = extract_entry(adapter, entry, source, source_head,
                    seed=entry_seed(seed, entry["relative_path"]), device=device)
                _atomic(output / relative_npz, lambda stream: np.savez(stream, **arrays))
                meta = dict(schema=CACHE_SCHEMA, cache_identity_sha256=token,
                    entry_id=entry["relative_path"], parent_scene=entry["parent_scene"],
                    authorized_class_id=entry["internal_class_id"], raw_class_id=entry["raw_class_id"],
                    shot=entry["shot"], trial=entry["trial"], split="train",
                    entry_file=relative_npz, metadata_file=relative_json,
                    entry_sha256=sha256_file(output / relative_npz), geometry_sha256=geometry_hashes,
                    statistics=statistics)
                validate_entries([cache_entry(arrays, meta, identity)], identity["protocol_sha256"],
                                 SOURCE_SHA256, registration, require_all_novel=False)
                atomic_json(sidecar, meta)
                del arrays
                forwarded += 1
                print(json.dumps(dict(stage="support_cache", entry=number + 1, total=len(registration["entries"]),
                    entry_id=entry["relative_path"], seconds=statistics["elapsed_seconds"],
                    fragments=statistics["fragment_count"], budget=statistics["budget"])), flush=True)
            committed.append(meta)
            manifest["entries"] = committed
            manifest["status"] = "building"
            atomic_json(path, manifest)
        if source is not None:
            source.assert_frozen()
            manifest["source_frozen_after"] = source.state_hash()
            if manifest["source_frozen_before"] != manifest["source_frozen_after"]:
                raise CacheBoundaryError("Frozen source changed")
        elif manifest.get("source_frozen_after") is None:
            # Every entry has committed before/after hashes even if the process died before finalization.
            values = {e["statistics"][k] for e in committed for k in ("frozen_before", "frozen_after")}
            if values != {manifest["source_frozen_before"]}:
                raise CacheBoundaryError("Completed shards disagree on the source state")
            manifest["source_frozen_after"] = manifest["source_frozen_before"]
        manifest["sessions"].append(dict(elapsed_seconds=time.perf_counter() - started,
            reused_entries=reused, forwarded_entries=forwarded, peak_memory=peak_memory(device)))
        manifest["status"] = "complete" if max_entries is None else "smoke_partial"
        atomic_json(path, manifest)
        if max_entries is None:
            # A complete cache is consumable using CPU-only restricted artifact loading.
            entries, _, _ = load_cache(output, registration, require_all=require_all)
            del entries
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execution-spec", default=str(HERE / "execution_spec_gpu.json"))
    ap.add_argument("--protocol", default=str(HERE / "evidence/protocol_7plus18_candidate.json"))
    ap.add_argument("--registration-manifest", default=str(HERE / "evidence/target_k5_trial1_manifest.json"))
    ap.add_argument("--registration", default=str(HERE / "evidence/remote_registration_20261106/scpp_regis_5_10.txt"))
    ap.add_argument("--train-split", default=str(HERE / "evidence/remote_registration_20261106/nvs_sem_train.txt"))
    ap.add_argument("--val-split", default=str(HERE / "evidence/remote_registration_20261106/nvs_sem_val.txt"))
    ap.add_argument("--target-config", default=str(HERE / "evidence/source_snapshot_20261106/pp_phase2.py"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--repository-root", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--target-root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-entries", type=int, help="Smoke only: separate directory; partial cache cannot train")
    ap.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    args = ap.parse_args()
    spec, protocol, registration = map(read_json, (args.execution_spec, args.protocol, args.registration_manifest))
    validate_spec(spec)
    if (protocol["protocol_sha256"] != spec["protocol_sha256"]
            or digest_json({k: v for k, v in protocol.items() if k != "protocol_sha256"}) != protocol["protocol_sha256"]
            or tuple(protocol["source_base_names"]) != SOURCE_BASE_NAMES):
        raise CacheBoundaryError("Protocol identity/class order differs")
    audited = parse_registration(args.registration, args.train_split, args.val_split, protocol)
    if audited != registration:
        raise CacheBoundaryError("Official registration/split manifest differs")
    train = Path(args.train_split).read_text(encoding="utf-8").splitlines()
    val = Path(args.val_split).read_text(encoding="utf-8").splitlines()
    registration_info = validate_registration(registration, protocol, train, val)
    source_hash, config_hash = sha256_file(args.weight), sha256_file(args.config)
    if source_hash != SOURCE_SHA256 or config_hash != CONFIG_SHA256:
        raise CacheBoundaryError("Source checkpoint/config differs from CPU audit")
    source_snapshot = HERE / "evidence/source_snapshot_20261106/source_phase1.py"
    target_snapshot = HERE / "evidence/source_snapshot_20261106/pp_phase2.py"
    if config_hash != sha256_file(source_snapshot) or sha256_file(args.target_config) != sha256_file(target_snapshot):
        raise CacheBoundaryError("Live source/target configuration differs from the fixed recipe snapshots")
    recipes = recipes_from_snapshots(source_snapshot, target_snapshot)
    recipe = recipes["test_recipe"]
    if recipe["crop"] != dict(type="SphereCrop", point_max=MAX_FRAGMENT_POINTS, mode="all"):
        raise CacheBoundaryError("Use the audited bounded all-fragment test recipe")
    identity = dict(protocol_sha256=protocol["protocol_sha256"],
        protocol_file_sha256=sha256_file(args.protocol), registration_manifest_sha256=digest_json(registration),
        registration_sha256=registration["registration_sha256"], train_split_sha256=registration["train_split_sha256"],
        val_split_sha256=registration["val_split_sha256"], source_checkpoint_sha256=source_hash,
        source_config_sha256=config_hash, target_config_sha256=sha256_file(args.target_config),
        recipe_sha256=digest_json(recipe), execution_spec_sha256=digest_json(spec),
        target_root=str(Path(args.target_root).resolve()), cache_seed=SEEDS[0],
        cache_sampling=dict(positive_limit=CACHE_POINTS, unlabelled_limit=CACHE_POINTS),
        registration_budget=registration_info,
        implementation_sha256={name: sha256_file(HERE / name) for name in
            ("target_adapter.py", "target_data.py", "novel_head.py", "live_model.py", "build_support_cache.py")})
    adapter = TargetSceneAdapter(args.target_root, protocol, registration, train, val, recipe)
    device = configure_device(args.device)

    def factory():
        from live_model import FrozenSource, activate_repository
        activate_repository(args.repository_root)
        return FrozenSource(args.config, args.weight, SEEDS[0], device=str(device))

    manifest = build_cache(adapter=adapter, registration=registration, identity=identity,
        output=args.output, source_factory=factory, seed=SEEDS[0], device=device, args=vars(args),
        max_entries=args.max_entries)
    print(json.dumps(dict(status=manifest["status"], cache_identity_sha256=manifest["cache_identity_sha256"],
                          entries=len(manifest["entries"]))), flush=True)


if __name__ == "__main__":
    main()
