"""Sequential official k1/k5 trials 1..5 using the immutable verify04 extractor.

No launcher, supervisor, SSH, or GPU discovery is used. --help/import are CPU-only.
Only an explicitly invoked production run may construct the lazy source. The old
trial1 specification binds FEATURE semantics; PRODUCTION_SPEC binds the ten-trial
scope. This does not certify the old adapter as official query preprocessing.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXPERIMENTS = tuple((k, t) for k in (1, 5) for t in range(1, 6))
ORDER = ((5, 1),) + tuple(x for x in EXPERIMENTS if x != (5, 1))
LEGACY_SPEC_SHA256 = "22286278ba4bdcabe99d934ba45e550d9f738df1674d3130a3f93dec753de059"
SUMMARY_SHA256 = "794efcdad7b3d9c1f9743fdd2c36bff756a7b91ba28e0dc563d02ac8a7a0b7b4"
RECIPE_SHA256 = "aca880c604aa32d995912d1c42e7775f4fe75acc6378468afb5ff22fbd90d6d5"
PROTOCOL_FILE_SHA256 = "91f7681894957bde01b464fe3e60250ae899a07caebab0f916f1f5ba953c5661"
TARGET_CONFIG_SHA256 = "00d2f3324323da4a8679f5af7fa89ad74c48eb1f8f9674cac80e8ebef11ce029"
OLD_BINDINGS = {
    "audit_registration.py": "e435a59a093405841807f6051722b46505335fe5a4f2ee086f06ff279863a2bb",
    "build_support_cache.py": "3700adca768182aac1e52ddf1ba47453bbcf21afbdde951e82f4b2396b32818b",
    "head_train.py": "3c7caa8e912d34c339387f996576286fa9bd3f8d0ae668b2abcf2d45448df58a",
    "live_model.py": "16248539729bfffd03a4f597d2aebecc2b6a92bb13f2169b857a314c2daa09e4",
    "novel_head.py": "11ec09e8c9f829b360cf5977b06677db06df36a40d75366e3e38a667507776db",
    "protocol.py": "ce153001a16e15ff6f422a958a456aeac67971ee1c4199fb20e1432d19d3f87c",
    "target_adapter.py": "e9d6816c97836d50e1a6f506f81bb04c6d81dd625e414936f82a6816af24c4dd",
    "target_data.py": "a4a3e2736dcb1e89d5a10fa1ced6b953d9bf314ee2081fc0b074f2ad4a43b2f8",
}
FEATURE_IMPLEMENTATIONS = ("target_adapter.py", "target_data.py", "novel_head.py",
                           "live_model.py", "build_support_cache.py")
PRODUCTION_SPEC = {
    "schema": "round2_ten_trial_cache_production_v1",
    "experiments": [{"shot": k, "trial": t} for k, t in EXPERIMENTS],
    "registered_entries": 540, "total_unique_pairs": 496, "existing_k5_trial1_pairs": 90,
    "feature_execution_spec_sha256": LEGACY_SPEC_SHA256,
    "feature_spec_role": "verify04 trial1 spec fixes features only; scope is now ten independent budgets",
    "cache_seed": 20261106, "cache_sampling": {"positive_limit": 4096, "unlabelled_limit": 4096},
    "max_concurrent_sources": 1, "max_concurrent_jobs": 1, "torch_memory_fraction": 0.35,
    "cuda_visible_devices": "7", "device": "cuda:0", "max_fragment_points": 102400,
    "threads": 4, "reuse_key": ["relative_path", "raw_class_id"],
    "persist_full_geometry_features": False,
}
FEATURE_FIELDS = ("protocol_sha256", "protocol_file_sha256", "train_split_sha256",
                  "val_split_sha256", "source_checkpoint_sha256", "source_config_sha256",
                  "target_config_sha256", "recipe_sha256", "target_root", "cache_seed", "cache_sampling")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_old_code(root):
    """Pin before importing; refuse already imported siblings from another tree."""
    root = Path(root).resolve()
    for name, expected in OLD_BINDINGS.items():
        require(sha256_file(root / name) == expected, "verify04 implementation changed: " + name)
        module = sys.modules.get(Path(name).stem)
        if module is not None:
            require(Path(module.__file__).resolve() == root / name, "Mixed implementation roots: " + name)
    sys.path.insert(0, str(root))
    try:
        old = importlib.import_module("build_support_cache")
        importlib.import_module("live_model")
        importlib.import_module("target_data")
    finally:
        sys.path.remove(str(root))
    return old


def pair(entry):
    return (entry.get("relative_path", entry.get("entry_id")), entry["raw_class_id"])


def trial_name(registration):
    return "k%d_trial%d" % (registration["shot"], registration["trial"])


def strict_registration(old, registration, protocol, train, val):
    """Independent exact K*18 gate, BEFORE the old require_all=False seam."""
    k, t = registration.get("shot"), registration.get("trial")
    require(type(k) is int and k in (1, 5) and type(t) is int and t in range(1, 6),
            "Invalid official shot/trial")
    require(registration.get("manifest_sha256") == digest({key: value for key, value in
            registration.items() if key != "manifest_sha256"}), "Registration canonical hash changed")
    require(len(train) == len(set(train)) and len(val) == len(set(val)) and train and val
            and "" not in train and "" not in val and not set(train) & set(val),
            "Invalid official train/val parent split")
    entries = registration["entries"]
    require(len(entries) == k * 18 and registration.get("entry_count") == k * 18,
            "Registration must contain exactly K*18 entries")
    mapping = protocol["target_novel_raw_to_internal"]
    require(len(mapping) == 18 and set(mapping.values()) == set(range(12, 30)), "Expected 18 novel classes")
    for entry in entries:
        require(all(type(entry.get(f)) is int for f in ("raw_class_id", "internal_class_id", "shot", "trial", "chunk")),
                "Integer registration fields required")
    require(Counter(e["internal_class_id"] for e in entries) == Counter({c: k for c in range(12, 30)}),
            "Every novel class must have exactly K entries")
    require(len({pair(e) for e in entries}) == k * 18, "Repeated chunk/class tuple")
    # This also rejects the same chunk with two classes INSIDE one experiment:
    # the unchanged author's filenames are sha(relative_path)[:24].
    info = old.validate_registration(registration, protocol, train, val, require_all=False)
    repeats = {}
    for raw in mapping:
        parents = {e["parent_scene"] for e in entries if e["raw_class_id"] == int(raw)}
        if len(parents) < k:
            repeats[raw] = k - len(parents)
    require(registration.get("seed") == t * 10 and registration.get("parent_scene_count") == info["parent_scenes"]
            and registration.get("train_scene_count") == len(train) and registration.get("val_scene_count") == len(val)
            and registration.get("train_val_overlap") == []
            and registration.get("within_class_parent_repeats") == repeats,
            "Official parent/budget metadata differs")
    return info


def audited_registration(old, manifest_path, text_path, train_path, val_path, protocol):
    registration = read_json(manifest_path)
    for path, key in ((text_path, "registration_sha256"), (train_path, "train_split_sha256"),
                      (val_path, "val_split_sha256")):
        require(sha256_file(path) == registration[key], "Official text/split bytes changed: " + str(path))
    require(old.parse_registration(text_path, train_path, val_path, protocol) == registration,
            "Official text does not reproduce registration manifest")
    return registration


def feature_identity(identity):
    result = {key: identity[key] for key in FEATURE_FIELDS}
    result["feature_execution_spec_sha256"] = identity.get("feature_execution_spec_sha256",
                                                           identity["execution_spec_sha256"])
    result["implementation_sha256"] = {k: identity["implementation_sha256"][k] for k in FEATURE_IMPLEMENTATIONS}
    return result


def identity_for(old, common, registration, info):
    result = deepcopy(common)
    result.update(registration_manifest_sha256=digest(registration),
                  registration_canonical_sha256=registration["manifest_sha256"],
                  registration_sha256=registration["registration_sha256"], registration_budget=info)
    return result


def entry_paths(entry):
    stem = hashlib.sha256(pair(entry)[0].encode()).hexdigest()[:24]
    return "entries/" + stem + ".npz", "entries/" + stem + ".json"


def check_meta(old, meta, entry, identity, frozen_hash):
    npz, sidecar = entry_paths(entry)
    require(meta.get("schema") == old.CACHE_SCHEMA and meta.get("cache_identity_sha256") == digest(identity),
            "Entry cache identity differs")
    require(pair(meta) == pair(entry) and meta["authorized_class_id"] == entry["internal_class_id"]
            and meta["parent_scene"] == entry["parent_scene"] and meta["shot"] == entry["shot"]
            and meta["trial"] == entry["trial"] and meta["split"] == "train"
            and meta["entry_file"] == npz and meta["metadata_file"] == sidecar,
            "Entry tuple, trial, or artifact path differs")
    statistics = meta["statistics"]
    seed = old.entry_seed(identity["cache_seed"], entry["relative_path"])
    require(statistics["frozen_before"] == statistics["frozen_after"] == frozen_hash,
            "Source frozen state differs between entries")
    require(statistics["budget"]["seed"] == statistics["preparation_metadata"]["seed"] == seed,
            "Feature/sampling seed differs")
    require(statistics["preparation_metadata"]["snapshot_sha256"] == {
        "source_phase1.py": identity["source_config_sha256"], "pp_phase2.py": identity["target_config_sha256"]},
        "Entry feature recipe snapshots differ")
    require(0 < statistics["max_fragment_points"] <= old.MAX_FRAGMENT_POINTS
            and statistics["fragment_count"] > 0 and statistics["contribution_min"] >= 1,
            "Entry feature fragments differ from the bounded recipe")
    require(set(meta["geometry_sha256"]) == {"coord", "color", "normal"}, "Missing geometry identity")
    require(all(statistics["budget"][key] == value for key, value in identity["cache_sampling"].items()),
            "Entry point sampling limits differ")


def scan_cache(old, directory, registration, expected_identity, frozen_hash, source_meta, *, exact=True):
    """Index committed sidecars, including a sidecar ahead of an interrupted manifest."""
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    identity = manifest["identity"]
    require(manifest["schema"] == old.CACHE_SCHEMA and manifest["status"] in ("building", "complete")
            and manifest.get("smoke_max_entries") is None
            and manifest["cache_identity_sha256"] == digest(identity), "Invalid cache manifest: " + str(directory))
    require(identity["registration_manifest_sha256"] == digest(registration), "Cache registration differs")
    require(digest(identity) == digest(expected_identity) if exact
            else feature_identity(identity) == feature_identity(expected_identity),
            "Cache feature/implementation identity changed: " + str(directory))
    require(digest(manifest["recipe"]) == identity["recipe_sha256"] and manifest["additional_augmentation"] is False,
            "Cache manifest recipe differs")
    require(manifest["source_head"] == source_meta and manifest["source_frozen_before"] == frozen_hash
            and manifest.get("source_frozen_after") in (None, frozen_hash), "Cache source state differs")
    require(sha256_file(old._safe_child(directory, source_meta["file"])) == source_meta["file_sha256"],
            "Copied source head bytes differ")
    lookup = {entry_paths(e)[1]: e for e in registration["entries"]}
    records = {}
    for path in sorted((directory / "entries").glob("*.json")):
        relative = path.relative_to(directory).as_posix()
        require(relative in lookup, "Unregistered committed sidecar: " + relative)
        meta = read_json(path)
        entry = lookup[relative]
        check_meta(old, meta, entry, identity, frozen_hash)
        checked = old.read_entry(directory, meta, identity)
        old.validate_entries([checked], identity["protocol_sha256"], old.SOURCE_SHA256,
                             registration, require_all_novel=False)
        del checked
        records[relative] = meta
    listed = manifest["entries"]
    require(len({m["metadata_file"] for m in listed}) == len(listed), "Duplicate manifest entries")
    require(all(records.get(m["metadata_file"]) == m for m in listed), "Manifest/sidecar disagreement")
    if manifest["status"] == "complete":
        require(set(records) == set(lookup) and len(listed) == len(lookup), "Incomplete complete-cache manifest")
        # Mandatory full class AND exact entry coverage gate, even for k1 trials.
        loaded, state, verified = old.load_cache(directory, registration, require_all=True)
        del loaded, state, verified
    candidates = [dict(directory=directory, identity=identity, meta=m) for m in records.values()]
    return manifest, candidates


def add_to_index(index, candidates):
    for candidate in candidates:
        index.setdefault(pair(candidate["meta"]), []).append(candidate)


def find_reuse(index, entry, identity):
    for candidate in index.get(pair(entry), ()):
        meta = candidate["meta"]
        if (pair(meta) == pair(entry) and meta["authorized_class_id"] == entry["internal_class_id"]
                and meta["parent_scene"] == entry["parent_scene"]
                and feature_identity(candidate["identity"]) == feature_identity(identity)):
            return candidate
    return None


def copy_atomic(old, source, destination, expected_hash):
    require(sha256_file(source) == expected_hash, "Copy source changed")
    def writer(stream):
        with Path(source).open("rb") as original:
            shutil.copyfileobj(original, stream, length=4 * 1024 * 1024)
    old._atomic(destination, writer)
    require(sha256_file(destination) == expected_hash, "Copied artifact hash differs")


def rebase_entry(old, candidate, entry, adapter, identity, output, frozen_hash):
    """Copy bytes unchanged; rebase only trial/identity/paths and provenance fields.

    Caller owns the destination directory lock. Only the currently authorized
    binary mask is read; no different-class mask is ever merged into this entry.
    """
    source_dir, source_id, meta = candidate["directory"], candidate["identity"], candidate["meta"]
    require(pair(meta) == pair(entry) and meta["authorized_class_id"] == entry["internal_class_id"]
            and meta["parent_scene"] == entry["parent_scene"], "Reuse requires the SAME chunk/class tuple")
    require(feature_identity(source_id) == feature_identity(identity), "Reuse feature identity differs")
    source_entry = dict(entry, shot=meta["shot"], trial=meta["trial"])
    check_meta(old, meta, source_entry, source_id, frozen_hash)
    require(read_json(old._safe_child(source_dir, meta["metadata_file"])) == meta, "Reuse sidecar changed")
    checked = old.read_entry(source_dir, meta, source_id)
    old.validate_entries([checked], identity["protocol_sha256"], old.SOURCE_SHA256,
                         adapter.boundary.registration, require_all_novel=False)
    geometry = adapter.boundary._path(entry["relative_path"], "train")
    require(meta["geometry_sha256"] == {k: sha256_file(geometry / (k + ".npy"))
                                       for k in ("coord", "color", "normal")}, "Reuse geometry bytes changed")
    authorized = adapter.boundary.load_support(*pair(entry))
    target = authorized["support_target"]
    ids, budget = old.sample_cache_points(target, entry["internal_class_id"],
        seed=old.entry_seed(identity["cache_seed"], entry["relative_path"]), **identity["cache_sampling"])
    require(budget == meta["statistics"]["budget"], "Reuse authorized mask/point sampling changed")
    require(old.np.array_equal(ids, checked["point_id"].numpy())
            and old.np.array_equal(target[ids], checked["support_target"].numpy()),
            "Reuse original point IDs or binary mask differ")
    del checked, authorized, target, ids
    new = deepcopy(meta)
    new.update(shot=entry["shot"], trial=entry["trial"], cache_identity_sha256=digest(identity))
    new["entry_file"], new["metadata_file"] = entry_paths(entry)
    new["reused_from"] = dict(cache_directory=str(source_dir), cache_identity_sha256=digest(source_id),
                              metadata_file=meta["metadata_file"], entry_sha256=meta["entry_sha256"],
                              metadata_canonical_sha256=digest(meta))
    new["origin_sha256"] = meta.get("origin_sha256", meta["entry_sha256"])
    output = Path(output)
    require(not (output / new["metadata_file"]).exists(), "Refuse replacing a committed destination entry")
    copy_atomic(old, old._safe_child(source_dir, meta["entry_file"]), output / new["entry_file"], meta["entry_sha256"])
    check_meta(old, new, entry, identity, frozen_hash)
    # Extra provenance fields are accepted by old read_entry/cache_entry; arrays
    # remain exactly the original three whitelisted fields.
    old.atomic_json(output / new["metadata_file"], new)
    return new


def initialize_trial(old, output, adapter, registration, identity, reference_dir, reference_manifest, args):
    output = Path(output)
    path = output / "manifest.json"
    if path.exists():
        require(digest(read_json(path)["identity"]) == digest(identity), "Trial output identity changed")
        return
    require(not list((output / "entries").glob("*.json")), "Committed entries without a manifest")
    head = deepcopy(reference_manifest["source_head"])
    copy_atomic(old, old._safe_child(reference_dir, head["file"]), output / head["file"], head["file_sha256"])
    manifest = dict(schema=old.CACHE_SCHEMA, status="building", identity=identity,
        cache_identity_sha256=digest(identity), args=args, entries=[], smoke_max_entries=None,
        budget=dict(entries=len(registration["entries"]), positive_limit=old.CACHE_POINTS,
                    unlabelled_limit=old.CACHE_POINTS, training_positive_points=1024, training_unlabelled_points=1024),
        recipe=adapter.test_recipe, additional_augmentation=False,
        calibration_identity=deepcopy(reference_manifest["calibration_identity"]),
        source_head=head, source_frozen_before=reference_manifest["source_frozen_before"], sessions=[],
        source_head_reused_from=dict(cache_directory=str(reference_dir),
                                    cache_identity_sha256=reference_manifest["cache_identity_sha256"]))
    old.atomic_json(path, manifest)


class LazySourceFactory:
    """One model for the entire job; old make_head receives an existing CPU head.

    No full model clone/state_dict snapshot is kept here. Old extract_entry still
    checks frozen states and delegates bounded infer_fragment calls unchanged.
    """
    def __init__(self, old, constructor, head_state, frozen_hash):
        require(set(head_state) == set(old.HEAD_KEYS), "Expected exactly four CPU source-head tensors")
        require(all(v.device.type == "cpu" for v in head_state.values()), "Source head must remain on CPU")
        self.old, self.constructor, self.frozen_hash = old, constructor, frozen_hash
        self.source = None
        self.head = old.CrossDomainHead.from_source_state(head_state, old.SOURCE_BASE_NAMES, seed=old.SEEDS[0]).cpu().eval()
        self.head.requires_grad_(False)

    def __call__(self):
        if self.source is None:
            self.source = self.constructor()
            self.source.assert_frozen()
            require(self.source.state_hash() == self.frozen_hash, "Live source differs from reference cache")
        return self

    def assert_frozen(self):
        return self.source.assert_frozen()

    def state_hash(self):
        return self.source.state_hash()

    def make_head(self, seed):
        require(seed == self.old.SEEDS[0], "Feature seed changed")
        return self.head

    def infer_fragment(self, inputs):
        return self.source.infer_fragment(inputs)


class Progress:
    """Reconstructed from validated committed artifacts, never from old counters."""
    def __init__(self, old, output, universe):
        self.write = old.atomic_json
        self.path = Path(output) / "progress.json"
        self.universe, self.done, self.experiments = set(universe), set(), set()
        self.seconds = {}
        self.started = time.monotonic()
        self.active = None

    def entry(self, meta):
        key = pair(meta)
        require(key in self.universe, "Progress entry outside official registrations")
        self.done.add(key)
        seconds = meta["statistics"].get("elapsed_seconds", 0)
        if isinstance(seconds, (float, int)) and seconds > 0:
            self.seconds[key] = float(seconds)

    def publish(self, status="running", error=None):
        remaining = len(self.universe - self.done)
        mean = sum(self.seconds.values()) / len(self.seconds) if self.seconds else None
        self.write(self.path, dict(schema="round2_trial_cache_progress_v1", status=status,
            active_experiment=self.active, completed_unique_pairs=len(self.done),
            total_unique_pairs=len(self.universe), completed_experiments=len(self.experiments),
            total_experiments=10, completed_experiment_names=sorted(self.experiments),
            eta_seconds=0.0 if remaining == 0 else (remaining * mean if mean is not None else None),
            eta_basis="mean committed unique-entry extraction seconds; excludes copy/validation overhead",
            elapsed_session_seconds=time.monotonic() - self.started, updated_unix=time.time(), error=error))


@contextmanager
def observe_commits(old, output, registration, identity, frozen_hash, progress):
    """One-job scoped atomic-write callback; old source files remain untouched."""
    original = old.atomic_json
    entries_dir = (Path(output) / "entries").resolve()
    lookup = {e["relative_path"]: e for e in registration["entries"]}
    def observed(path, value):
        original(path, value)
        if Path(path).resolve().parent == entries_dir and Path(path).suffix == ".json":
            check_meta(old, value, lookup[value["entry_id"]], identity, frozen_hash)
            progress.entry(value)
            progress.publish()
    old.atomic_json = observed
    try:
        yield
    finally:
        old.atomic_json = original


def build_trial(old, *, adapter, registration, identity, output, source_factory, device, progress, args):
    # Never expose require_all=False before the full K*18 and class/parent gate.
    strict_registration(old, registration, adapter.protocol, sorted(adapter.boundary.train), sorted(adapter.boundary.val))
    pending = any(not (Path(output) / entry_paths(e)[1]).exists() for e in registration["entries"])
    frozen = read_json(Path(output) / "manifest.json")["source_frozen_before"]
    with observe_commits(old, output, registration, identity, frozen, progress):
        old.build_cache(adapter=adapter, registration=registration, identity=identity, output=output,
            source_factory=source_factory, seed=old.SEEDS[0], device=device if pending else "cpu",
            args=args, require_all=False)
    # The old build's final load inherits False; this extra True is mandatory.
    entries, state, manifest = old.load_cache(output, registration, require_all=True)
    del entries, state
    progress.experiments.add(trial_name(registration))
    progress.publish()
    return manifest


def preflight(args):
    root = Path(args.code_root).resolve()
    old = load_old_code(root)
    old.torch.set_num_threads(PRODUCTION_SPEC["threads"])
    spec = read_json(root / "execution_spec_gpu.json")
    require(digest(spec) == LEGACY_SPEC_SHA256, "Legacy feature specification changed")
    old.validate_spec(spec)
    protocol_path = root / "evidence/protocol_7plus18_candidate.json"
    require(sha256_file(protocol_path) == PROTOCOL_FILE_SHA256, "Protocol file binding changed")
    protocol = read_json(protocol_path)
    require(protocol["protocol_sha256"] == spec["protocol_sha256"] == digest({
        k: v for k, v in protocol.items() if k != "protocol_sha256"}), "Protocol canonical identity changed")
    split_root = root / "evidence/remote_registration_20261106"
    train_path, val_path = split_root / "nvs_sem_train.txt", split_root / "nvs_sem_val.txt"
    train, val = (p.read_text(encoding="utf-8").splitlines() for p in (train_path, val_path))
    registrations_dir = Path(args.registrations_dir).resolve()
    summary = read_json(registrations_dir / "summary.json")
    require(digest(summary) == SUMMARY_SHA256, "Audited ten-trial registration summary changed")
    registrations, infos, counts = {}, {}, Counter()
    for k, t in EXPERIMENTS:
        filename = "scpp_regis_%d_%d.txt" % (k, t * 10)
        roots = [Path(args.registration_text_dir)] if args.registration_text_dir else [registrations_dir, split_root, Path(args.target_root)]
        text = next((p / filename for p in roots if (p / filename).is_file()), None)
        require(text is not None, "Missing official text; set --registration-text-dir: " + filename)
        reg = audited_registration(old, registrations_dir / ("k%d_trial%d.json" % (k, t)), text,
                                   train_path, val_path, protocol)
        require((reg["shot"], reg["trial"]) == (k, t), "Registration filename/budget mismatch")
        infos[k, t] = strict_registration(old, reg, protocol, train, val)
        row = next(r for r in summary["registrations"] if (r["shot"], r["trial"]) == (k, t))
        require(reg["manifest_sha256"] == row["manifest_sha256"] and reg["entry_count"] == row["entries"]
                and reg["parent_scene_count"] == row["parents"], "Registration differs from audited summary")
        registrations[k, t] = reg
        counts.update(pair(e) for e in reg["entries"])
    require(len(counts) == 496 and sum(counts.values()) == 540 and summary["protocol_sha256"] == protocol["protocol_sha256"],
            "Expected exactly 496 unique pairs / 540 registered entries")
    require(summary["pair_reuse_counts"] == [dict(relative_path=p[0], raw_class_id=p[1], appearances=n)
                                              for p, n in sorted(counts.items())], "Pair reuse summary differs")
    source_snapshot = root / "evidence/source_snapshot_20261106/source_phase1.py"
    target_snapshot = root / "evidence/source_snapshot_20261106/pp_phase2.py"
    for path, expected in ((args.weight, old.SOURCE_SHA256), (args.config, old.CONFIG_SHA256),
                           (source_snapshot, old.CONFIG_SHA256), (args.target_config, TARGET_CONFIG_SHA256),
                           (target_snapshot, TARGET_CONFIG_SHA256)):
        require(sha256_file(path) == expected, "Pinned checkpoint/config changed: " + str(path))
    recipe = old.recipes_from_snapshots(source_snapshot, target_snapshot)["test_recipe"]
    require(digest(recipe) == RECIPE_SHA256 and recipe["crop"] == dict(type="SphereCrop", point_max=102400, mode="all"),
            "Feature recipe changed")
    common = dict(protocol_sha256=protocol["protocol_sha256"], protocol_file_sha256=PROTOCOL_FILE_SHA256,
        train_split_sha256=sha256_file(train_path), val_split_sha256=sha256_file(val_path),
        source_checkpoint_sha256=old.SOURCE_SHA256, source_config_sha256=old.CONFIG_SHA256,
        target_config_sha256=TARGET_CONFIG_SHA256, recipe_sha256=RECIPE_SHA256,
        execution_spec_sha256=digest(PRODUCTION_SPEC), production_spec=deepcopy(PRODUCTION_SPEC),
        feature_execution_spec_sha256=LEGACY_SPEC_SHA256, registration_summary_sha256=SUMMARY_SHA256,
        target_root=str(Path(args.target_root).resolve()), cache_seed=old.SEEDS[0],
        cache_sampling=deepcopy(PRODUCTION_SPEC["cache_sampling"]),
        implementation_sha256=dict(OLD_BINDINGS, **{"build_trial_caches.py": sha256_file(__file__)}))
    identities = {key: identity_for(old, common, reg, infos[key]) for key, reg in registrations.items()}
    return old, protocol, registrations, identities, train, val, recipe, set(counts)


def run(args):
    old, protocol, registrations, identities, train, val, recipe, universe = preflight(args)
    output, existing = Path(args.out).resolve(), Path(args.existing_cache).resolve()
    root = Path(args.code_root).resolve()
    require(output != existing and existing not in output.parents and output != root and root not in output.parents,
            "Output must be separate from the existing cache and immutable code root")
    require(existing not in {output / ("k%d_trial%d" % key) for key in EXPERIMENTS},
            "Existing cache must not be one of the new trial directories")
    with old.directory_lock(output):
        # Validate the original 90-entry cache before it can seed progress or copies.
        loaded, head_state, reference = old.load_cache(existing, registrations[5, 1], require_all=True)
        del loaded
        frozen = reference["source_frozen_before"]
        require(reference["source_frozen_after"] == frozen, "Original source state changed")
        _, candidates = scan_cache(old, existing, registrations[5, 1], identities[5, 1], frozen,
                                    reference["source_head"], exact=False)
        require(len(candidates) == 90, "Expected all 90 original cache01 entries")
        index, progress = {}, Progress(old, output, universe)
        add_to_index(index, candidates)
        for candidate in candidates:
            progress.entry(candidate["meta"])
        progress.experiments.add("k5_trial1")
        # Scan ALL prior new caches before starting; keep metadata only, not tensors.
        for key in ORDER:
            directory = output / trial_name(registrations[key])
            if (directory / "manifest.json").exists():
                manifest, saved = scan_cache(old, directory, registrations[key], identities[key], frozen, reference["source_head"])
                add_to_index(index, saved)
                for candidate in saved:
                    progress.entry(candidate["meta"])
                if manifest["status"] == "complete":
                    progress.experiments.add(trial_name(registrations[key]))
        progress.publish()
        def constructor():
            device = old.configure_device(args.device)
            live = sys.modules["live_model"]
            live.activate_repository(args.repository_root)
            return live.FrozenSource(args.config, args.weight, old.SEEDS[0], device=str(device), memory_fraction=.35)
        factory = LazySourceFactory(old, constructor, head_state, frozen)
        del head_state
        try:
            for key in ORDER:
                reg, identity = registrations[key], identities[key]
                name = trial_name(reg)
                directory = output / name
                progress.active = name
                progress.publish()
                adapter = old.TargetSceneAdapter(args.target_root, protocol, reg, train, val, recipe)
                # Recheck the budget immediately before any destination writes.
                strict_registration(old, reg, protocol, train, val)
                with old.directory_lock(directory):
                    initialize_trial(old, directory, adapter, reg, identity, existing, reference, vars(args))
                    for entry in reg["entries"]:
                        if (directory / entry_paths(entry)[1]).exists():
                            continue
                        candidate = find_reuse(index, entry, identity)
                        if candidate is not None:
                            meta = rebase_entry(old, candidate, entry, adapter, identity, directory, frozen)
                            progress.entry(meta)
                            progress.publish()
                            print(json.dumps(dict(stage="trial_cache_reuse", experiment=name,
                                entry_id=entry["relative_path"], raw_class_id=entry["raw_class_id"],
                                completed_unique_pairs=len(progress.done), total_unique_pairs=496)), flush=True)
                manifest = build_trial(old, adapter=adapter, registration=reg, identity=identity, output=directory,
                    source_factory=factory, device=args.device, progress=progress, args=vars(args))
                add_to_index(index, [dict(directory=directory, identity=identity, meta=m) for m in manifest["entries"]])
                print(json.dumps(dict(stage="trial_cache_complete", experiment=name,
                    entries=len(manifest["entries"]), completed_experiments=len(progress.experiments),
                    total_experiments=10, completed_unique_pairs=len(progress.done), total_unique_pairs=496)), flush=True)
            require(progress.done == universe and len(progress.experiments) == 10, "Final progress/coverage mismatch")
            progress.active = None
            progress.publish("complete")
        except BaseException as exc:
            progress.publish("failed", type(exc).__name__ + ": " + str(exc))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", required=True, help="Immutable authored verify04 snapshot")
    parser.add_argument("--registrations-dir", required=True, help="Audited registrations_v1 with ten JSONs and summary.json")
    parser.add_argument("--registration-text-dir", help="Directory containing the ten official scpp_regis_K_T0.txt files")
    parser.add_argument("--existing-cache", required=True, help="Completed original k5/trial1 cache01")
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--target-config", required=True)
    parser.add_argument("--target-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0",
                        help="CPU seam is for tests; the real sparse backbone requires its audited CUDA environment")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
