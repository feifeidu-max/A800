#!/usr/bin/env python
"""One frozen forward per selected train scan; evidence before base-only targets.

Python 3.8+. Importing this module is CPU-only. Each committed scene contains
query.npz (point_id, coord, feat, prob), predictions.npz (point_id, baseline),
evidence_{control,coverage}.npz and matching JSON metadata. Targets live only
in evaluator/targets_<scene>.npz (point_id, target). commit.json binds every
artifact by SHA256. A partial query with a valid query.json is reusable; an
interrupted forward without that receipt must not be silently repeated.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
import uuid

import numpy as np

NUM_CLASSES = 57
NUM_BASE = 12
ARMS = ("control", "coverage")
FORMAT_VERSION = 1
EVIDENCE_DTYPES = {
    "candidate_classes": "int64", "bilateral": "float32",
    "unilateral": "float32", "mean_margin": "float32", "baseline": "int64",
    "candidate_room_counts": "int32", "available": "bool",
    "class_scores": "float32",
}


class ProtocolError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def arrays_sha(values):
    digest = hashlib.sha256()
    for key in sorted(values):
        value = np.ascontiguousarray(values[key])
        if value.dtype.hasobject:
            raise ProtocolError("Object arrays are forbidden")
        digest.update(sha256_json([key, value.dtype.str, list(value.shape)]).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_npz(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **values)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()
    return sha256_file(path)


def load_npz(path):
    with np.load(str(path), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def physical_room(scene):
    if not isinstance(scene, str) or not re.fullmatch(r"scene\d{4}_\d{2}", scene):
        raise ProtocolError("Expected strict sceneXXXX_YY: %r" % (scene,))
    return scene[:9]


def validate_split(plan, old_manifest, partition):
    """Check BOTH lists using metadata only; never open the other pool's query."""
    if partition not in ("development", "locked_validation") or plan.get("passed") is not True:
        raise ProtocolError("Split plan is not passed")
    rules = plan.get("rules", {})
    if (rules.get("minimum_base_points_per_class_scan") != 256 or
            rules.get("distinct_rooms_per_class_per_partition") != 3 or
            rules.get("physical_group") != "sceneXXXX"):
        raise ProtocolError("Split coverage rules differ from the authorized design")
    memory_rooms = {physical_room(s) for s in old_manifest["memory_scenes"]}
    old_dev_rooms = {physical_room(s) for s in old_manifest["dev_scenes"]}
    if not memory_rooms or not old_dev_rooms:
        raise ProtocolError("Full old memory and development manifests are required")
    if (set(plan.get("excluded_memory_rooms", [])) != memory_rooms or
            set(plan.get("excluded_old_dev_rooms", [])) != old_dev_rooms):
        raise ProtocolError("Split exclusions do not match the full OLD bank")
    room_sets = {}
    for name in ("development", "locked_validation"):
        part = plan["partitions"][name]
        rows = part.get("selected", [])
        if part.get("passed") is not True or len(rows) != 7 or part.get("quota") != 3:
            raise ProtocolError("Expected the passed, fixed seven-scene partition: " + name)
        rooms, coverage = [], np.zeros(NUM_BASE, dtype=np.int64)
        for row in rows:
            room = physical_room(row["scene"])
            if row.get("physical_room") != room:
                raise ProtocolError("Incorrect physical_room for " + row["scene"])
            counts, eligible = np.asarray(row["base_counts"]), np.asarray(row["eligible_classes"])
            if (counts.shape != (NUM_BASE,) or not np.issubdtype(counts.dtype, np.integer)
                    or np.any(counts < 0) or eligible.shape != (NUM_BASE,)
                    or eligible.dtype != np.dtype(bool) or not np.array_equal(eligible, counts >= 256)):
                raise ProtocolError("Invalid base_counts/eligible_classes")
            rooms.append(room)
            coverage += eligible
        if len(set(rooms)) != len(rooms):
            raise ProtocolError("Repeated physical scene within " + name)
        if set(rooms) & (memory_rooms | old_dev_rooms):
            raise ProtocolError("Physical scene overlaps full OLD memory or OLD dev")
        if np.any(coverage < 3) or coverage.tolist() != part.get("coverage"):
            raise ProtocolError("All 12 classes must meet the three-room coverage quota")
        room_sets[name] = set(rooms)
    if room_sets["development"] & room_sets["locked_validation"]:
        raise ProtocolError("Physical overlap between development and locked validation")
    return plan["partitions"][partition]["selected"]


def current_source_hashes(feature_path, include_selection=False):
    """Keep dev cache identity stable; bind selection separately at D3 unlock."""
    feature_path = Path(feature_path).resolve()
    directory = Path(__file__).resolve().parent
    paths = set(feature_path.parent.glob("*.py")) | {feature_path}
    paths.update(directory / name for name in (
        "cache_development.py", "diagnose_candidates.py", "coverage_memory.py", "evidence_solver.py"))
    if include_selection:
        paths.add(directory / "select_development.py")
    return {str(path.resolve()): sha256_file(path) for path in sorted(paths)}


def verify_freeze(freeze, bank_hash, split_hash, model_hash, scenes, seed, current_sources):
    """Unlock only the selected seed and all unchanged D1/D2 source files.

    Both freeze hash tables use absolute file paths. All listed entries are
    rehashed, including selection-only inputs such as dev_candidates.json;
    matching basenames alone cannot authorize different code locations.
    """
    expected = dict(status="frozen", unlock_locked_validation=True, eligible=True,
                    decision="qualified_for_locked_validation_only",
                    bank_manifest_sha256=bank_hash, split_plan_sha256=split_hash,
                    model_sha256=model_hash, locked_validation_scenes=scenes, seed=seed, seeds=[seed])
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise ProtocolError("Locked validation freeze mismatch: " + key)
    if type(seed) is not int or type(freeze.get("seed")) is not int:
        raise ProtocolError("Locked validation freeze seed must be an integer")
    if not isinstance(freeze["seeds"], list) or any(type(value) is not int for value in freeze["seeds"]):
        raise ProtocolError("Locked validation freeze mismatch: seeds")
    if freeze.get("unlock_locked_validation") is not True or freeze.get("eligible") is not True:
        raise ProtocolError("Locked validation freeze requires explicit eligible unlock")

    def checked_hashes(mapping, field):
        if not isinstance(mapping, dict) or not mapping:
            raise ProtocolError("Locked validation requires nonempty " + field)
        checked = {}
        for name, digest in mapping.items():
            if (not isinstance(name, str) or not name or not Path(name).is_absolute()
                    or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
                raise ProtocolError("Invalid frozen source path/SHA256 in " + field)
            path = Path(name).resolve()
            normalized = str(path)
            if normalized in checked:
                raise ProtocolError("Duplicate normalized frozen source path: " + name)
            try:
                actual = sha256_file(path)
            except OSError as error:
                raise ProtocolError("Frozen source unavailable: " + name) from error
            if actual != digest:
                raise ProtocolError("Frozen source hash mismatch: " + name)
            checked[normalized] = digest
        return checked

    current = checked_hashes(current_sources, "current_sources")
    required = {"cache_development.py", "evidence_solver.py", "feature_io.py", "select_development.py"}
    if not required.issubset({Path(name).name for name in current}):
        raise ProtocolError("Current source inventory omits required inference/selection files")
    source = checked_hashes(freeze.get("source_sha256"), "source_sha256")
    code = checked_hashes(freeze.get("code_sha256"), "code_sha256")
    frozen = dict(source)
    for name, digest in code.items():
        if name in frozen and frozen[name] != digest:
            raise ProtocolError("Conflicting frozen source hashes: " + name)
        frozen[name] = digest
    for name, digest in current.items():
        if frozen.get(name) != digest:
            raise ProtocolError("Freeze does not bind current source: " + name)
    # Keep the D2 selection producer itself explicitly in code_sha256.
    for name in current:
        if Path(name).name == "select_development.py" and code.get(name) != current[name]:
            raise ProtocolError("code_sha256 must bind the current selection source")


def validate_query(query):
    if set(query) != {"point_id", "coord", "feat", "prob"}:
        raise ProtocolError("Only raw point identity, geometry, feature and probability may enter inference")
    n = len(query["point_id"])
    if (n == 0 or query["point_id"].ndim != 1 or
            not np.issubdtype(query["point_id"].dtype, np.integer) or
            not np.array_equal(query["point_id"], np.arange(n))):
        raise ProtocolError("point_id must be arange in original point order")
    for key, shape in (("coord", (n, 3)), ("feat", (n, 256)), ("prob", (n, NUM_CLASSES))):
        value = query[key]
        if value.shape != shape or not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
            raise ProtocolError("Invalid raw query array: " + key)
    prob = query["prob"]
    if np.any(prob < 0) or not np.allclose(prob.sum(1), 1, atol=1e-5):
        raise ProtocolError("Query probabilities are not normalized")
    return n


def validate_evidence(result, baseline):
    if not isinstance(result, dict) or set(result) != {"arrays", "metadata"}:
        raise ProtocolError("compute_evidence must return exactly arrays and metadata")
    arrays, metadata = result["arrays"], result["metadata"]
    if (not isinstance(metadata, dict) or metadata.get("format_version") != 1
            or metadata.get("num_classes") != 57 or metadata.get("missing_classes") != []):
        raise ProtocolError("Evidence requires the complete frozen 57-class bank")
    # Encoding now fails on tensors, ndarrays nested in metadata, and NaN JSON.
    sha256_json(metadata)
    if not isinstance(arrays, dict) or set(arrays) != set(EVIDENCE_DTYPES):
        raise ProtocolError("Evidence arrays differ from the agreed schema")
    baseline = np.asarray(baseline)
    if (baseline.ndim != 1 or not np.issubdtype(baseline.dtype, np.integer)
            or np.any((baseline < 0) | (baseline >= NUM_CLASSES))):
        raise ProtocolError("Invalid source baseline")
    n = len(baseline)
    for key, dtype in EVIDENCE_DTYPES.items():
        array = arrays[key]
        shape = (n,) if key == "baseline" else (n, 57 if key == "class_scores" else 6)
        if not isinstance(array, np.ndarray) or array.dtype != np.dtype(dtype) or array.shape != shape:
            raise ProtocolError("Evidence shape/dtype mismatch: " + key)
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ProtocolError("Nonfinite evidence: " + key)
    candidates = arrays["candidate_classes"]
    if (np.any((candidates < 0) | (candidates >= NUM_CLASSES)) or
            np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0) or
            not np.all((candidates == baseline[:, None]).any(1)) or
            not np.array_equal(arrays["baseline"], baseline)):
        raise ProtocolError("Candidates must contain source top1 exactly once and six unique classes")
    if np.any(arrays["candidate_room_counts"] < 1):
        raise ProtocolError("Candidate support rooms are missing")
    own = candidates == baseline[:, None]
    own_rooms = arrays["candidate_room_counts"][own]
    expected = (arrays["candidate_room_counts"] >= 2) & (own_rooms[:, None] >= 2)
    if not np.array_equal(arrays["available"], expected) or np.any(arrays["bilateral"][own] != 0):
        raise ProtocolError("Bilateral availability/source-class zero mismatch")
    return arrays, metadata


def safe_artifact(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if path == root or root not in path.parents:
        raise ProtocolError("Artifact escapes cache directory")
    return path


def verify_hashes(root, hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ProtocolError("Missing artifact hashes")
    for relative, expected in hashes.items():
        path = safe_artifact(root, relative)
        if not path.is_file() or sha256_file(path) != expected:
            raise ProtocolError("Artifact hash mismatch: " + relative)


def assert_resume_identity(saved, identity):
    digest = sha256_json(identity)
    if saved.get("identity") != identity or saved.get("identity_sha256") != digest:
        raise ProtocolError("Refuse resume: source/resource/scene/partition/seed identity changed")
    return digest


def read_commit(outdir, scene, identity_hash):
    folder = Path(outdir) / "scenes" / scene
    record = read_json(folder / "commit.json")
    if (record.get("identity_sha256") != identity_hash or record.get("scene") != scene
            or record.get("physical_room") != physical_room(scene) or record.get("status") != "committed"):
        raise ProtocolError("Scene commit identity mismatch")
    verify_hashes(folder, record["files"])
    verify_hashes(outdir, record["evaluator_files"])
    return record


def resource_snapshot(torch=None):
    result = {"rss_bytes": None, "peak_rss_bytes": None}
    try:
        import psutil
        info = psutil.Process().memory_info()
        result.update(rss_bytes=int(info.rss), peak_rss_bytes=int(getattr(info, "peak_wset", info.rss)))
    except ImportError:
        try:
            import resource
            scale = 1 if sys.platform == "darwin" else 1024
            result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    result["rss_bytes"] = int(line.split()[1]) * 1024
        except (ImportError, OSError):
            pass
    if torch is not None:
        result.update(gpu_allocated_bytes=int(torch.cuda.memory_allocated()),
                      gpu_reserved_bytes=int(torch.cuda.memory_reserved()),
                      peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                      peak_gpu_reserved_bytes=int(torch.cuda.max_memory_reserved()))
    return result


@contextmanager
def output_lock(outdir):
    """OS advisory lock is released even when the wall watchdog terminates us."""
    path = Path(outdir) / ".lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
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
            raise ProtocolError("OUT is already locked") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class WallBudget:
    def __init__(self, outdir, started, previous, limit, parent_remaining=None):
        if not np.isfinite(limit) or not 0 < limit <= 7200:
            raise ProtocolError("Stage wall budget must be in (0, 7200] seconds")
        remaining = limit - previous
        if parent_remaining is not None:
            if not np.isfinite(parent_remaining) or parent_remaining <= 0:
                raise ProtocolError("Parent remaining wall budget must be positive")
            remaining = min(remaining, parent_remaining)
        self.outdir, self.started, self.previous = Path(outdir), started, previous
        self.started_unix = time.time() - (time.monotonic() - started)
        self.deadline = started + remaining
        self.limit = limit
        self.check()
        self.timer = threading.Timer(max(0, self.deadline - time.monotonic()), self._expire)
        self.timer.daemon = True
        self.timer.start()

    def elapsed(self):
        return self.previous + time.monotonic() - self.started

    def check(self):
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("Full stage/parent remaining wall budget exhausted")

    def _expire(self):
        info = dict(status="budget_exhausted", elapsed_seconds=self.elapsed(),
                    wall_budget_seconds=self.limit, stopped_unix=time.time(), pid=os.getpid())
        try:
            for name in ("run.json", "progress.json"):
                path = self.outdir / name
                data = read_json(path) if path.exists() else {}
                data.update(info)
                atomic_json(path, data)
        finally:
            # Only this worker process, never a process group or other GPU user.
            os.kill(os.getpid(), signal.SIGTERM)

    def close(self):
        self.timer.cancel()


def cache_scene(outdir, row, identity_hash, extractor, memories, compute_evidence,
                check_budget=lambda: None, torch=None):
    """Dependency-injected scene transaction, also exercised by CPU-only tests."""
    outdir, scene = Path(outdir), row["scene"]
    final = outdir / "scenes" / scene
    if final.exists():
        return read_commit(outdir, scene, identity_hash)
    folder = outdir / ".partial" / scene
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "transaction.json"
    started = time.monotonic()
    if marker.exists():
        transaction = read_json(marker)
        if transaction.get("identity_sha256") != identity_hash or transaction.get("scene") != scene:
            raise ProtocolError("Partial scene identity mismatch")
    else:
        if any(folder.iterdir()):
            raise ProtocolError("Untracked partial scene; refuse a second extraction")
        transaction = dict(scene=scene, identity_sha256=identity_hash, status="extraction_started")
        atomic_json(marker, transaction)
        check_budget()
        extracted = extractor.extract_scene(scene, split="train")
        query = {key: extracted[key] for key in ("point_id", "coord", "feat", "prob")}
        n = validate_query(query)
        if torch is not None:
            torch.cuda.synchronize()
        check_budget()
        baseline = query["prob"].argmax(1).astype(np.int64)
        hashes = {
            "query.npz": atomic_npz(folder / "query.npz", query),
            "predictions.npz": atomic_npz(folder / "predictions.npz", dict(
                point_id=query["point_id"], baseline=baseline)),
        }
        atomic_json(folder / "query.json", dict(
            identity_sha256=identity_hash, scene=scene, n_points=n, files=hashes,
            arrays_sha256=arrays_sha(query), extraction_timings=extracted.get("timings", {}),
            extraction_checks=extracted.get("checks", {}),
            extraction_and_save_seconds=time.monotonic() - started,
            geometry=dict(coord_shape=list(query["coord"].shape), raw_point_order=True,
                          coord_sha256=arrays_sha({"coord": query["coord"]}))))
        del extracted, query
    if not (folder / "query.json").exists():
        raise ProtocolError("Interrupted forward lacks a verified query cache; refuse a second extraction")
    query_meta = read_json(folder / "query.json")
    if query_meta.get("identity_sha256") != identity_hash or query_meta.get("scene") != scene:
        raise ProtocolError("Query receipt identity mismatch")
    verify_hashes(folder, query_meta["files"])
    query = load_npz(folder / "query.npz")
    n = validate_query(query)
    input_hash = arrays_sha(query)
    if input_hash != query_meta["arrays_sha256"]:
        raise ProtocolError("Query array hash mismatch")
    predictions = load_npz(folder / "predictions.npz")
    baseline = query["prob"].argmax(1).astype(np.int64)
    if (not np.array_equal(predictions["point_id"], query["point_id"]) or
            not np.array_equal(predictions["baseline"], baseline)):
        raise ProtocolError("Saved baseline/raw point alignment mismatch")
    inference_files = dict(query_meta["files"])
    inference_files["query.json"] = sha256_file(folder / "query.json")
    for arm in ARMS:
        check_budget()
        evidence_name, metadata_name = "evidence_%s.npz" % arm, "evidence_%s.json" % arm
        metadata_path = folder / metadata_name
        memory_hash = arrays_sha(memories[arm])
        if metadata_path.exists():
            saved = read_json(metadata_path)
            if saved.get("query_sha256") != input_hash or saved.get("memory_arrays_sha256") != memory_hash:
                raise ProtocolError("Partial evidence resource mismatch")
            verify_hashes(folder, {evidence_name: saved["npz_sha256"]})
            result = dict(arrays=load_npz(folder / evidence_name), metadata=saved["metadata"])
            validate_evidence(result, baseline)
        else:
            t0 = time.monotonic()
            result = compute_evidence(query["feat"], query["prob"], memories[arm], device="cuda:0")
            if torch is not None:
                torch.cuda.synchronize()
            evidence, metadata = validate_evidence(result, baseline)
            if arrays_sha(query) != input_hash or arrays_sha(memories[arm]) != memory_hash:
                raise ProtocolError("Evidence mutated query or memory inputs")
            check_budget()
            digest = atomic_npz(folder / evidence_name, evidence)
            saved = dict(format_version=1, metadata=metadata, npz_sha256=digest,
                         query_sha256=input_hash, memory_arrays_sha256=memory_hash,
                         seconds=time.monotonic() - t0, checks=dict(
                             query_unchanged=True, memory_unchanged=True, baseline_unchanged=True))
            atomic_json(metadata_path, saved)
        inference_files[evidence_name] = saved["npz_sha256"]
        inference_files[metadata_name] = sha256_file(metadata_path)
        del result
    verify_hashes(folder, inference_files)
    if arrays_sha(query) != input_hash:
        raise ProtocolError("Source inputs changed")
    atomic_json(folder / "inference_sealed.json", dict(
        identity_sha256=identity_hash, scene=scene, files=inference_files,
        predictions_and_evidence_saved_before_target=True))
    inference_files["inference_sealed.json"] = sha256_file(folder / "inference_sealed.json")
    check_budget()
    # This evaluator boundary is the ONLY query label reader in the module.
    target_relative = "evaluator/targets_%s.npz" % scene
    target_path = outdir / target_relative
    target_receipt = folder / "target_receipt.json"
    if target_receipt.exists():
        receipt = read_json(target_receipt)
        if receipt.get("inference_seal_sha256") != inference_files["inference_sealed.json"]:
            raise ProtocolError("Targets do not bind the sealed inference files")
        verify_hashes(outdir, {target_relative: receipt["sha256"]})
        saved_targets = load_npz(target_path)
        target = saved_targets["target"]
        if not np.array_equal(saved_targets["point_id"], query["point_id"]):
            raise ProtocolError("Evaluator point alignment mismatch")
    else:
        target = np.asarray(extractor.load_base_labels(scene, split="train"))
        if target.shape != (n,) or not np.issubdtype(target.dtype, np.integer):
            raise ProtocolError("Base target/raw point alignment mismatch")
        target = np.where((target >= 0) & (target < NUM_BASE), target, -1).astype(np.int32)
        receipt = dict(sha256=atomic_npz(target_path, dict(point_id=query["point_id"], target=target)),
                       inference_seal_sha256=inference_files["inference_sealed.json"])
        atomic_json(target_receipt, receipt)
    if target.shape != (n,) or np.any((target < -1) | (target >= NUM_BASE)):
        raise ProtocolError("Evaluator cache contains unauthorized labels")
    counts = np.bincount(target[target >= 0], minlength=NUM_BASE)
    if counts.tolist() != row["base_counts"]:
        raise ProtocolError("Base labels differ from the frozen split counts")
    inference_files["target_receipt.json"] = sha256_file(target_receipt)
    verify_hashes(folder, inference_files)
    verify_hashes(outdir, {target_relative: receipt["sha256"]})
    check_budget()
    record = dict(format_version=1, status="committed", identity_sha256=identity_hash,
                  scene=scene, physical_room=physical_room(scene), n_points=n,
                  files=inference_files, evaluator_files={target_relative: receipt["sha256"]},
                  geometry=query_meta["geometry"], base_counts=counts.tolist(),
                  checks=dict(prediction_before_targets=True, targets_base_only=True,
                              raw_point_alignment=True, inputs_unchanged=True),
                  timings=dict(this_attempt_seconds=time.monotonic() - started),
                  resources=resource_snapshot(torch))
    atomic_json(folder / "commit.json", record)
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(str(folder), str(final))
    return record


def import_from_path(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ProtocolError("Cannot import the specified source: " + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _memory_keys(memory):
    return [(str(s), int(p), int(c)) for s, p, c in zip(
        memory["scene"], memory["point_id"], memory["label"])]


def validate_memories(memories, old_memory, old_manifest, new_manifest=None):
    old_keys = set(_memory_keys(old_memory))
    old_scenes = {str(s) for s in np.unique(old_memory["scene"])}
    if old_scenes != set(old_manifest["memory_scenes"]):
        raise ProtocolError("Full OLD memory scene list disagrees with its manifest")
    counts, scene_budgets = {}, {}
    for arm in ARMS:
        memory = memories[arm]
        if set(memory) != {"coord", "feat", "label", "scene", "point_id", "patch"}:
            raise ProtocolError("Unexpected memory fields")
        n = len(memory["label"])
        if (memory["feat"].shape != (n, 256) or memory["coord"].shape != (n, 3)
                or memory["label"].shape != (n,) or memory["patch"].shape != (n,)
                or memory["scene"].shape != (n,) or memory["scene"].dtype.kind != "U"
                or memory["point_id"].shape != (n,)
                or not np.issubdtype(memory["label"].dtype, np.integer)
                or not np.issubdtype(memory["point_id"].dtype, np.integer)
                or np.any(memory["point_id"] < 0)
                or np.any((memory["label"] < 0) | (memory["label"] >= NUM_CLASSES))
                or not np.isfinite(memory["feat"]).all() or not np.isfinite(memory["coord"]).all()):
            raise ProtocolError("Invalid memory: " + arm)
        if set(map(str, np.unique(memory["scene"]))) != old_scenes:
            raise ProtocolError("Memory does not use exactly the OLD support scans")
        for scene in old_scenes:
            physical_room(scene)
        keys = _memory_keys(memory)
        if len(set(keys)) != len(keys):
            raise ProtocolError("Duplicate original points in " + arm)
        if arm == "control" and set(keys) != old_keys:
            raise ProtocolError("Control point identities changed from deduplicated OLD memory")
        scene_budgets[arm] = {}
        for scene, _, label in keys:
            allowed = old_manifest["authorized_labels"].get(scene, {}).get("authorized_class_point_counts", {})
            if str(label) not in allowed:
                raise ProtocolError("Unauthorized support scene/class")
            by_class = scene_budgets[arm].setdefault(scene, {})
            by_class[str(label)] = by_class.get(str(label), 0) + 1
        counts[arm] = np.bincount(memory["label"], minlength=NUM_CLASSES).tolist()
        if any(c < 1 or c > 128 for c in counts[arm]):
            raise ProtocolError("Every one of 57 classes needs 1..128 real support points")
    if counts["control"] != counts["coverage"] or scene_budgets["control"] != scene_budgets["coverage"]:
        raise ProtocolError("Control/coverage per-scene/class support budgets differ")
    if new_manifest is not None:
        expected = dict(
            scene_class_unique_budgets=scene_budgets["control"],
            class_unique_budgets={str(c): n for c, n in enumerate(counts["control"])},
            physical_scene_by_scene={s: physical_room(s) for s in old_scenes},
            allowed_labels_by_scene={s: sorted(map(int, classes))
                                     for s, classes in scene_budgets["control"].items()})
        for key, value in expected.items():
            if new_manifest.get(key) != value:
                raise ProtocolError("NEW manifest budget/authorization mismatch: " + key)
    return dict(same_support_budget=True, same_scene_class_budget=True, class_point_counts=counts,
                control_points_unchanged=True, unique_point_budget=sum(counts["control"]))


def bind_extractor(extractor, old_manifest, model_hash=None):
    bindings = dict(config_sha256=extractor.config_sha256,
                    checkpoint_sha256=extractor.checkpoint_sha256,
                    source_sha256=extractor.source_sha256,
                    registration_sha256=extractor.support_manifest["sha256"],
                    class_names=extractor.class_names, num_classes=57, num_base=12,
                    regis=extractor.regis, shot=extractor.shot)
    if model_hash is not None:
        bindings.update(model_sha256_before=model_hash, model_sha256_after=model_hash)
    for key, actual in bindings.items():
        if old_manifest.get(key) != actual:
            raise ProtocolError("OLD bank/extractor mismatch: " + key)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config-file", "weight", "extractor-code", "bank-dir", "split-plan", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--old-bank-dir")
    parser.add_argument("--partition", choices=("development", "locked_validation"), required=True)
    parser.add_argument("--freeze-file")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--wall-budget-seconds", type=float, required=True)
    parser.add_argument("--parent-remaining-seconds", type=float)
    return parser.parse_args(argv)


def main(argv=None):
    started = time.monotonic()
    args = parse_args(argv)
    outdir = Path(args.out_dir).resolve()
    with output_lock(outdir):
        saved = read_json(outdir / "run.json") if (outdir / "run.json").exists() else {}
        previous = float(saved.get("elapsed_seconds", 0.0))
        # Charge an uncleanly interrupted attempt conservatively through resume
        # time; downtime must never create unaccounted GPU budget.
        if saved.get("status") == "running":
            previous = max(previous, float(saved.get("attempt_base_elapsed_seconds", previous)) +
                           max(0.0, time.time() - float(saved["attempt_started_unix"])))
        budget = WallBudget(outdir, started, previous, args.wall_budget_seconds, args.parent_remaining_seconds)
        try:
            run_cache(args, outdir, saved, budget)
        except BaseException as error:
            # A preflight identity rejection preserves the old run verbatim.
            path = outdir / "run.json"
            current = read_json(path) if path.exists() else {}
            if current.get("attempt_started_unix") == budget.started_unix:
                current.update(status="budget_exhausted" if isinstance(error, BudgetExceeded) else "failed",
                               error=str(error), elapsed_seconds=budget.elapsed())
                atomic_json(path, current)
                progress_path = outdir / "progress.json"
                progress = read_json(progress_path) if progress_path.exists() else {}
                progress.update(status=current["status"], error=str(error), elapsed_seconds=budget.elapsed())
                atomic_json(progress_path, progress)
            raise
        finally:
            budget.close()


def run_cache(args, outdir, saved, budget):
    """CLI orchestration; bank-manifest binding is deliberately strict."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "7":
        raise ProtocolError("Set CUDA_VISIBLE_DEVICES=7; this stage only uses cuda:0")
    if args.partition == "locked_validation" and not args.freeze_file:
        raise ProtocolError("Locked validation requires --freeze-file before any query access")
    old_code = Path(args.extractor_code).resolve()
    feature_path = old_code / "feature_io.py" if old_code.is_dir() else old_code
    old_code = feature_path.parent
    bank_dir = Path(args.bank_dir).resolve()
    bank_path, split_path = bank_dir / "manifest.json", Path(args.split_plan).resolve()
    bank_manifest, plan = read_json(bank_path), read_json(split_path)
    for key, expected in (("status", "completed"), ("shared_forward", True),
                          ("query_gt_used", False), ("model_unchanged", True),
                          ("same_scene_class_unique_budget", True)):
        if bank_manifest.get(key) != expected:
            raise ProtocolError("NEW bank provenance mismatch: " + key)
    old_path = (Path(args.old_bank_dir).resolve() / "manifest.json" if args.old_bank_dir else
                Path(bank_manifest["old_manifest_path"]))
    if not old_path.is_absolute():
        old_path = bank_dir / old_path
    old_path = old_path.resolve()
    old_manifest = read_json(old_path)
    if sha256_file(feature_path) != old_manifest["feature_io_sha256"]:
        raise ProtocolError("Specified OLD feature_io source differs from the audited bank")
    rows = validate_split(plan, old_manifest, args.partition)
    directory = Path(__file__).resolve().parent
    sources = current_source_hashes(feature_path)
    if args.partition == "locked_validation":
        verify_freeze(read_json(args.freeze_file), sha256_file(bank_path), sha256_file(split_path),
                      old_manifest["model_sha256_after"], [row["scene"] for row in rows],
                      args.seed, current_source_hashes(feature_path, include_selection=True))
    # No adapter import/construction or query geometry access before freeze validation.
    feature_io = import_from_path(feature_path, "_d1_old_feature_io")
    extractor = feature_io.FrozenExtractor(args.config_file, args.weight, device="cuda:0", seed=args.seed)
    bind_extractor(extractor, old_manifest)
    old_memory_path = old_path.parent / "memory.npz"
    if sha256_file(old_memory_path) != old_manifest["memory_sha256"]:
        raise ProtocolError("OLD memory hash mismatch")
    bank_files = {name: bank_dir / (name + "_memory.npz") for name in ("control", "coverage", "legacy")}
    # These flat hash fields form the coverage_memory manifest contract.
    for name, path in bank_files.items():
        if bank_manifest.get(name + "_memory_sha256") != sha256_file(path):
            raise ProtocolError("NEW bank hash mismatch: " + name)
    if bank_manifest.get("old_manifest_sha256") != sha256_file(old_path):
        raise ProtocolError("NEW bank references another OLD manifest")
    for key in ("checkpoint_sha256", "config_sha256", "feature_io_sha256", "source_sha256",
                "registration_sha256", "model_sha256_before", "model_sha256_after"):
        if bank_manifest.get(key) != old_manifest[key]:
            raise ProtocolError("NEW/OLD frozen identity mismatch: " + key)
    memories = {name: load_npz(bank_files[name]) for name in ARMS}
    old_memory = load_npz(old_memory_path)
    support_budget = validate_memories(memories, old_memory, old_manifest, bank_manifest)
    legacy = load_npz(bank_files["legacy"])
    for key in ("label", "scene", "point_id", "patch", "coord"):
        if not np.array_equal(legacy[key], old_memory[key]):
            raise ProtocolError("Legacy spatial layout changed: " + key)
    control_lookup = {key: i for i, key in enumerate(_memory_keys(memories["control"]))}
    indices = np.asarray([control_lookup[key] for key in _memory_keys(legacy)], dtype=np.int64)
    if not np.array_equal(legacy["feat"], memories["control"]["feat"][indices]):
        raise ProtocolError("Legacy/control features were not shared")
    del legacy, old_memory
    resources = {str(path): sha256_file(path) for path in (
        bank_path, split_path, old_path, old_memory_path, extractor.config_path,
        extractor.weight_path, Path(extractor.support_manifest["path"]))}
    resources.update({str(path): sha256_file(path) for path in bank_files.values()})
    resources.update({str(extractor.root / name): digest for name, digest in extractor.source_sha256.items()})
    if args.freeze_file:
        resources[str(Path(args.freeze_file).resolve())] = sha256_file(args.freeze_file)
    query_inputs = {}
    # Deliberately only selected scenes, only geometry; no segment200.npy here.
    for row in rows:
        for key in ("coord", "color", "normal"):
            path = extractor.data_root / "train" / row["scene"] / (key + ".npy")
            query_inputs[str(path)] = sha256_file(path)
    identity = dict(format_version=1, partition=args.partition, split="train", seed=args.seed,
                    scenes=rows, source_sha256=sources, resource_sha256=resources,
                    query_input_sha256=query_inputs, model_sha256=old_manifest["model_sha256_after"],
                    gpu="7", device="cuda:0", torch_threads=4,
                    bank_manifest_sha256=sha256_file(bank_path), split_plan_sha256=sha256_file(split_path))
    identity_hash = sha256_json(identity)
    if saved:
        assert_resume_identity(saved, identity)
        for row in rows:
            commit_path = outdir / "scenes" / row["scene"] / "commit.json"
            expected = saved.get("scene_commit_sha256", {}).get(row["scene"])
            if expected and (not commit_path.is_file() or sha256_file(commit_path) != expected):
                raise ProtocolError("Committed scene hash changed")
            if commit_path.exists():
                read_commit(outdir, row["scene"], identity_hash)
        if saved.get("status") == "completed":
            if len(saved.get("scene_commit_sha256", {})) != len(rows):
                raise ProtocolError("Completed run is missing scenes")
            print("[verified] completed cache; no model forward", flush=True)
            return
    run = dict(saved, identity=identity, identity_sha256=identity_hash, status="running",
               started_unix=saved.get("started_unix", budget.started_unix),
               attempt_started_unix=budget.started_unix, attempt_base_elapsed_seconds=budget.previous,
               elapsed_seconds=budget.elapsed(), support_budget=support_budget,
               wall_budget_seconds=args.wall_budget_seconds, parent_remaining_seconds=args.parent_remaining_seconds)
    run.setdefault("scene_commit_sha256", {})
    atomic_json(outdir / "run.json", run)
    atomic_json(outdir / "progress.json", dict(
        status="running", identity_sha256=identity_hash, scene=None,
        index=len(run["scene_commit_sha256"]), total=len(rows),
        elapsed_seconds=budget.elapsed(), partition=args.partition))
    budget.check()
    import torch
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    model_before = extractor.sha256_model()
    bind_extractor(extractor, old_manifest, model_before)
    solver = import_from_path(directory / "evidence_solver.py", "_d1_evidence_solver")
    memory_before = {arm: arrays_sha(memories[arm]) for arm in ARMS}
    try:
        for index, row in enumerate(rows):
            budget.check()
            atomic_json(outdir / "progress.json", dict(
                status="running", identity_sha256=identity_hash, scene=row["scene"], index=index,
                total=len(rows), elapsed_seconds=budget.elapsed(), partition=args.partition))
            cache_scene(outdir, row, identity_hash, extractor, memories, solver.compute_evidence,
                        check_budget=budget.check, torch=torch)
            run["scene_commit_sha256"][row["scene"]] = sha256_file(outdir / "scenes" / row["scene"] / "commit.json")
            run.update(elapsed_seconds=budget.elapsed(), resources=resource_snapshot(torch))
            atomic_json(outdir / "run.json", run)
            atomic_json(outdir / "progress.json", dict(
                status="running", identity_sha256=identity_hash, scene=row["scene"], index=index + 1,
                total=len(rows), elapsed_seconds=budget.elapsed(), partition=args.partition))
            print("[%s] %d/%d %s committed" % (args.partition, index + 1, len(rows), row["scene"]), flush=True)
        model_after = extractor.sha256_model()
        if model_before != model_after or any(arrays_sha(memories[a]) != memory_before[a] for a in ARMS):
            raise ProtocolError("Frozen model parameters/buffers or support inputs changed")
        for path, expected in {**sources, **resources}.items():
            if sha256_file(path) != expected:
                raise ProtocolError("Source or resource changed during caching: " + path)
        for path, expected in query_inputs.items():
            if sha256_file(path) != expected:
                raise ProtocolError("Query input changed during caching: " + path)
        budget.check()
        run.update(status="completed", completed_unix=time.time(), elapsed_seconds=budget.elapsed(),
                   model_sha256_before=model_before, model_sha256_after=model_after,
                   checks=dict(model_parameters_and_buffers_unchanged=True, all_inputs_unchanged=True),
                   resources=resource_snapshot(torch))
        atomic_json(outdir / "run.json", run)
        atomic_json(outdir / "progress.json", dict(status="completed", identity_sha256=identity_hash,
                    total=len(rows), index=len(rows), scene=rows[-1]["scene"],
                    partition=args.partition, elapsed_seconds=budget.elapsed()))
    except BaseException as error:
        run.update(status="budget_exhausted" if isinstance(error, BudgetExceeded) else "failed",
                   error=str(error), elapsed_seconds=budget.elapsed(), resources=resource_snapshot(torch))
        atomic_json(outdir / "run.json", run)
        raise


if __name__ == "__main__":
    main()
