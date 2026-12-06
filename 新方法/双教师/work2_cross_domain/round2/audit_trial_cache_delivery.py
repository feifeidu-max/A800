"""Read-only delivery audit for the ten completed official trial caches.

Only --out is written, exclusively and outside all input roots. No cache locks,
source models, CUDA calls, dataset arrays, or target labels are opened. The old
load_cache(require_all=True) runs one cache at a time on CPU. Compatible with
Python 3.8 / torch 2.1; use -I -B and explicit authored source directories.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
BUILD_SHA256 = "34ac7d1bfc5957c3f6b7684e92367c8f71a3b8d4b87fe07515a6812593d98d67"
LEGACY_CACHE_ID = "ef852a0b310c46b6bb6f520f207b43c81036e4c508f998b5af4f4976a94c4c36"
LEGACY_ENTRIES_SHA256 = "3a307aa59e52ceb9ff48d933fb3e2d22182af7e5594fb6c02320034a3fcc62cf"
SOURCE_STATE_SHA256 = "ebee5b2fbc12c0e09dff1ca5886b6858e4481406517b2a66057ed299f1b5ca4c"
SOURCE_HEAD = dict(file="source_head.pt",
    tensor_sha256="6e6287377b9dec80ce0d0d8c10d43a8d9e217b7da6c8b5ca0faf752d124d265b",
    file_sha256="94b9c92ab54c12dc587c2f3697643b4aed7a49a678ece32e96eb7d264992a351")
BASE_META_FIELDS = frozenset(("schema", "cache_identity_sha256", "entry_id", "parent_scene",
    "authorized_class_id", "raw_class_id", "shot", "trial", "split", "entry_file", "metadata_file",
    "entry_sha256", "geometry_sha256", "statistics"))
REBASED_FIELDS = frozenset(("shot", "trial", "cache_identity_sha256", "entry_file", "metadata_file",
                            "reused_from", "origin_sha256"))
SCHEMA = "round2_trial_cache_delivery_audit_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def read_json(path):
    def invalid(value):
        raise ValueError("Non-finite JSON constant: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=_unique_object, parse_constant=invalid)


class Checks:
    def __init__(self):
        self.rows = []

    def run(self, name, function, depends=True):
        if not depends:
            self.rows.append(dict(check=name, status="blocked", reason="prerequisite failed"))
            return None
        try:
            result = function()
        except Exception as exc:
            self.rows.append(dict(check=name, status="failed", error=type(exc).__name__ + ": " + str(exc)))
            return None
        self.rows.append(dict(check=name, status="passed"))
        return result


class Inputs:
    """Track actual bytes read; final pass rejects changed inputs or inventories."""
    def __init__(self):
        self.files = {}
        self.inventories = {}

    def record(self, path, expected=None):
        path = Path(path).resolve()
        value = sha256_file(path)
        if expected is not None:
            require(value == expected, "Artifact bytes changed: " + str(path))
        require(path not in self.files or self.files[path] == value, "Input changed during audit: " + str(path))
        self.files[path] = value
        return value

    def json(self, path):
        self.record(path)
        return read_json(path)

    def inventory(self, directory):
        directory = Path(directory).resolve()
        require(directory.is_dir(), "Missing entries directory: " + str(directory))
        names = sorted(str(p.relative_to(directory)) for p in directory.rglob("*"))
        self.inventories[directory] = names
        return names

    def finish(self):
        for path, expected in self.files.items():
            require(sha256_file(path) == expected, "Input changed during audit: " + str(path))
        for directory, expected in self.inventories.items():
            require(sorted(str(p.relative_to(directory)) for p in directory.rglob("*")) == expected,
                    "Entry inventory changed during audit: " + str(directory))
        rows = [{"path": str(p), "sha256": h} for p, h in sorted(self.files.items(), key=lambda x: str(x[0]))]
        return dict(rehashed_files=len(rows), input_ledger_sha256=digest(rows))


def load_authored(code_root, cache_code_root, inputs):
    path = Path(cache_code_root).resolve() / "build_trial_caches.py"
    inputs.record(path, BUILD_SHA256)
    spec = importlib.util.spec_from_file_location("delivery_frozen_trial_builder", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    for name, expected in builder.OLD_BINDINGS.items():
        inputs.record(Path(code_root) / name, expected)
    old = builder.load_old_code(code_root)
    old.torch.set_num_threads(2)
    return builder, old


def load_contract(builder, old, code_root, inputs):
    root = Path(code_root).resolve()
    spec = inputs.json(root / "execution_spec_gpu.json")
    require(digest(spec) == builder.LEGACY_SPEC_SHA256, "Legacy feature specification differs")
    old.validate_spec(spec)
    protocol_path = root / "evidence/protocol_7plus18_candidate.json"
    inputs.record(protocol_path, builder.PROTOCOL_FILE_SHA256)
    protocol = inputs.json(protocol_path)
    require(protocol["protocol_sha256"] == spec["protocol_sha256"] == digest({
        k: v for k, v in protocol.items() if k != "protocol_sha256"}), "Protocol canonical hash differs")
    require(tuple(protocol["source_base_names"]) == old.SOURCE_BASE_NAMES, "Source class order differs")
    split = root / "evidence/remote_registration_20261106"
    paths = {"train": split / "nvs_sem_train.txt", "val": split / "nvs_sem_val.txt"}
    split_hashes = {key: inputs.record(path) for key, path in paths.items()}
    scenes = {key: path.read_text(encoding="utf-8").splitlines() for key, path in paths.items()}
    snapshots = root / "evidence/source_snapshot_20261106"
    inputs.record(snapshots / "source_phase1.py", old.CONFIG_SHA256)
    inputs.record(snapshots / "pp_phase2.py", builder.TARGET_CONFIG_SHA256)
    recipe = old.recipes_from_snapshots(snapshots / "source_phase1.py", snapshots / "pp_phase2.py")["test_recipe"]
    require(digest(recipe) == builder.RECIPE_SHA256, "Fixed feature recipe differs")
    feature = dict(protocol_sha256=protocol["protocol_sha256"], protocol_file_sha256=builder.PROTOCOL_FILE_SHA256,
        train_split_sha256=split_hashes["train"], val_split_sha256=split_hashes["val"],
        source_checkpoint_sha256=old.SOURCE_SHA256, source_config_sha256=old.CONFIG_SHA256,
        target_config_sha256=builder.TARGET_CONFIG_SHA256, recipe_sha256=builder.RECIPE_SHA256,
        cache_seed=old.SEEDS[0], cache_sampling=deepcopy(builder.PRODUCTION_SPEC["cache_sampling"]))
    return dict(protocol=protocol, train=scenes["train"], val=scenes["val"], feature=feature,
                recipe=recipe, frozen_hash=SOURCE_STATE_SHA256, source_head=SOURCE_HEAD)


def load_registration(builder, old, directory, key, summary, contract, inputs):
    name = "k%d_trial%d" % key
    reg = inputs.json(Path(directory) / (name + ".json"))
    require((reg["shot"], reg["trial"]) == key, "Registration filename/shot/trial differs")
    info = builder.strict_registration(old, reg, contract["protocol"], contract["train"], contract["val"])
    rows = [row for row in summary["registrations"] if (row["shot"], row["trial"]) == key]
    require(len(rows) == 1, "Summary must list each trial once")
    require(rows[0] == dict(shot=key[0], trial=key[1], file=name + ".json", entries=len(reg["entries"]),
                            parents=reg["parent_scene_count"], manifest_sha256=reg["manifest_sha256"]),
            "Registration differs from pinned official summary")
    for field in ("train_split_sha256", "val_split_sha256", "protocol_sha256"):
        require(reg[field] == contract["feature"][field], "Registration split/protocol changed: " + field)
    require(valid_hash(reg["registration_sha256"]) and reg["labels_opened"] is False and reg["gpu_used"] is False,
            "Invalid registration audit provenance")
    return reg, info


def registration_totals(builder, registrations, summary):
    require(len(registrations) == 10, "All ten validated registrations are required")
    counts = Counter(builder.pair(e) for reg, _ in registrations.values() for e in reg["entries"])
    original = {builder.pair(e) for e in registrations[5, 1][0]["entries"]}
    require(sum(counts.values()) == summary["registered_entries_across_experiments"] == 540,
            "Registered entry budget must be 540")
    require(len(counts) == summary["unique_chunk_class_pairs"] == 496 and len(original) == 90
            and summary["already_extracted_k5_trial1"] == 90
            and len(set(counts) - original) == summary["remaining_unique_pairs"] == 406,
            "Unique/old/new budgets must be 496/90/406")
    require(summary["pair_reuse_counts"] == [dict(relative_path=p[0], raw_class_id=p[1], appearances=n)
                                             for p, n in sorted(counts.items())], "Summary pair counts differ")
    return dict(counts=counts, original=original)


def check_identity(builder, old, manifest, registration, info, contract, legacy):
    identity = manifest["identity"]
    require(manifest["schema"] == old.CACHE_SCHEMA and manifest["status"] == "complete"
            and manifest.get("smoke_max_entries") is None
            and manifest["cache_identity_sha256"] == digest(identity), "Cache is incomplete or identity hash differs")
    for key, expected in contract["feature"].items():
        require(identity[key] == expected, "Feature binding differs: " + key)
    require(identity["registration_manifest_sha256"] == digest(registration)
            and identity["registration_sha256"] == registration["registration_sha256"]
            and digest(identity["registration_budget"]) == digest(info), "Cache registration/budget binding differs")
    require(isinstance(identity["target_root"], str) and bool(identity["target_root"]), "Missing bound target root")
    if legacy:
        require(identity["execution_spec_sha256"] == builder.LEGACY_SPEC_SHA256, "Original feature spec differs")
        require(identity["implementation_sha256"] == {k: builder.OLD_BINDINGS[k] for k in builder.FEATURE_IMPLEMENTATIONS},
                "Original implementation bindings differ")
    else:
        require(identity["execution_spec_sha256"] == digest(builder.PRODUCTION_SPEC)
                and identity["production_spec"] == builder.PRODUCTION_SPEC
                and identity["feature_execution_spec_sha256"] == builder.LEGACY_SPEC_SHA256
                and identity["registration_summary_sha256"] == builder.SUMMARY_SHA256
                and identity["registration_canonical_sha256"] == registration["manifest_sha256"],
                "Production scope/canonical registration binding differs")
        require(identity["implementation_sha256"] == dict(builder.OLD_BINDINGS, **{"build_trial_caches.py": BUILD_SHA256}),
                "Production implementation bindings differ")
    require(digest(manifest["recipe"]) == contract["feature"]["recipe_sha256"]
            and manifest["additional_augmentation"] is False, "Cache recipe or augmentation differs")
    require(manifest["budget"] == dict(entries=len(registration["entries"]), positive_limit=4096,
        unlabelled_limit=4096, training_positive_points=1024, training_unlabelled_points=1024), "Cache budget differs")
    require(manifest["calibration_identity"] == dict(temperature=1.0, fitted=False, threshold=0.9,
        source_checkpoint_sha256=old.SOURCE_SHA256, teacher="frozen source head of cached mean features"),
        "Frozen teacher calibration differs")
    require(manifest["source_head"] == contract["source_head"]
            and manifest["source_frozen_before"] == manifest["source_frozen_after"] == contract["frozen_hash"],
            "Four-tensor source head or frozen source state differs")
    return identity


def check_arrays(old, entry, meta):
    """Checks ONLY NPZ-authorized masks; never reads any raw target labels."""
    features, target, ids = (entry[k] for k in ("features", "support_target", "point_id"))
    budget, statistics = meta["statistics"]["budget"], meta["statistics"]
    numeric = ("raw_points", "authorized_positive_points", "unlabelled_points", "cached_positive_points",
               "cached_unlabelled_points", "positive_limit", "unlabelled_limit", "seed")
    require(all(type(budget[k]) is int and budget[k] >= 0 for k in numeric), "Invalid integer point budget")
    raw, positive, unlabelled = (budget[k] for k in ("raw_points", "authorized_positive_points", "unlabelled_points"))
    require(raw > 0 and positive > 0 and positive + unlabelled == raw
            and statistics["raw_points"] == raw, "Raw/authorized/unlabelled point budgets differ")
    require(budget["cached_positive_points"] == min(positive, 4096)
            and budget["cached_unlabelled_points"] == min(unlabelled, 4096), "Cached point budget is not exact")
    require(all(t.device.type == "cpu" for t in (features, target, ids)) and features.dtype == old.torch.float32
            and target.dtype == ids.dtype == old.torch.int64, "Cache must use CPU float32/int64 tensors")
    require(features.shape == (len(ids), 256) and target.shape == ids.shape
            and len(ids) == budget["cached_positive_points"] + budget["cached_unlabelled_points"], "NPZ point shape/count differs")
    require(bool(old.torch.isfinite(features).all()) and not features.requires_grad, "Features must be finite and frozen")
    require(len(ids) > 0 and bool((ids >= 0).all()) and bool((ids < raw).all())
            and bool((ids[1:] > ids[:-1]).all()), "point_id must be unique, sorted and within original raw-point range")
    authorized = meta["authorized_class_id"]
    require(bool(((target == -1) | (target == authorized)).all())
            and int((target == authorized).sum()) == budget["cached_positive_points"]
            and int((target == -1).sum()) == budget["cached_unlabelled_points"], "NPZ exposes unauthorized labels or mask counts differ")
    hashes = {k: hashlib.sha256(entry[k].numpy().tobytes()).hexdigest()
              for k in ("features", "support_target", "point_id")}
    require(hashes["point_id"] == budget["point_id_sha256"] and valid_hash(budget["authorized_mask_sha256"]),
            "Point IDs hash/full-mask provenance hash differs")
    require(all(valid_hash(h) for h in meta["geometry_sha256"].values()), "Malformed geometry hash")
    for key in ("same_forward_logit_max_abs_error", "elapsed_seconds"):
        require(isinstance(statistics[key], (float, int)) and math.isfinite(statistics[key]) and statistics[key] >= 0,
                "Invalid extraction statistic: " + key)
    return hashes


def audit_one(builder, old, directory, registration, info, contract, inputs, *, legacy=False):
    directory = Path(directory).resolve()
    manifest = inputs.json(directory / "manifest.json")
    identity = check_identity(builder, old, manifest, registration, info, contract, legacy)
    metas = manifest["entries"]
    require(len(metas) == registration["shot"] * 18, "Wrong manifest entry count")
    lookup = {builder.pair(e): e for e in registration["entries"]}
    require(Counter(builder.pair(m) for m in metas) == Counter(lookup.keys()), "Manifest tuples differ from exact registration")
    require(Counter(m["authorized_class_id"] for m in metas) == Counter({c: registration["shot"] for c in range(12, 30)}),
            "Each cached class must have exactly K entries")
    expected_files = set()
    for meta in metas:
        extra = {"reused_from", "origin_sha256"} if "reused_from" in meta else set()
        require(set(meta) == BASE_META_FIELDS | extra, "Unexpected cache metadata fields")
        builder.check_meta(old, meta, lookup[builder.pair(meta)], identity, contract["frozen_hash"])
        require(meta["schema"] == old.CACHE_SCHEMA and valid_hash(meta["entry_sha256"]), "Invalid committed entry schema/hash")
        sidecar = old._safe_child(directory, meta["metadata_file"])
        require(inputs.json(sidecar) == meta, "Manifest and sidecar differ")
        artifact = old._safe_child(directory, meta["entry_file"])
        inputs.record(artifact, meta["entry_sha256"])
        expected_files.update((Path(meta["metadata_file"]).name, Path(meta["entry_file"]).name))
        # Reject duplicate ZIP member names that dict comprehensions might hide.
        with old.np.load(artifact, allow_pickle=False) as stored:
            require(len(stored.files) == 3 and set(stored.files) == old.CACHE_KEYS, "NPZ must have exactly three unique authorized fields")
    require(set(inputs.inventory(directory / "entries")) == expected_files, "Unexpected/missing entries or orphan artifacts")
    inputs.record(old._safe_child(directory, manifest["source_head"]["file"]), manifest["source_head"]["file_sha256"])
    # Required author's loader validates every NPZ, exact full registration, 18
    # novel classes and CPU weights_only four-tensor head loading.
    loaded, state, reread = old.load_cache(directory, registration, require_all=True)
    require(reread == manifest, "Manifest changed during restricted loading")
    arrays = {entry["entry_id"]: entry for entry in loaded}
    records = []
    for meta in metas:
        try:
            hashes = check_arrays(old, arrays[meta["entry_id"]], meta)
        except Exception as exc:
            raise ValueError("Entry %s (raw_class=%s): %s" %
                             (meta["entry_id"], meta["raw_class_id"], str(exc))) from exc
        records.append(dict(directory=str(directory), identity=identity, meta=meta, array_sha256=hashes))
    del arrays, loaded, state
    require(manifest["source_frozen_before"] == manifest["source_frozen_after"], "Source changed during extraction")
    return dict(directory=str(directory), manifest=manifest, records=records,
                manifest_file_sha256=inputs.files[(directory / "manifest.json").resolve()])


def check_legacy_binding(builder, bundle):
    manifest = bundle["manifest"]
    require(manifest["cache_identity_sha256"] == LEGACY_CACHE_ID, "Not the audited cache01 identity")
    require(digest(sorted(manifest["entries"], key=builder.pair)) == LEGACY_ENTRIES_SHA256,
            "The original 90-entry metadata ledger changed")
    require(len(bundle["records"]) == 90 and all("reused_from" not in r["meta"] for r in bundle["records"]),
            "Expected 90 original extraction roots")
    return dict(entries=90, cache_identity_sha256=LEGACY_CACHE_ID, original_entry_ledger_sha256=LEGACY_ENTRIES_SHA256)


def _node(record):
    return record["directory"], record["meta"]["metadata_file"]


def check_origins(builder, original, trials):
    """Resolve only validated in-scope metadata; no arbitrary origin path reads."""
    records = original["records"] + [r for bundle in trials for r in bundle["records"]]
    nodes = {_node(r): r for r in records}
    require(len(nodes) == len(records), "Origin nodes overlap")
    old_nodes = {_node(r) for r in original["records"]}
    old_pairs = {builder.pair(r["meta"]) for r in original["records"]}
    outgoing, resolved, visiting = {}, {}, set()
    for record in records:
        meta, node = record["meta"], _node(record)
        link = meta.get("reused_from")
        if link is None:
            require("origin_sha256" not in meta, "Unlinked origin hash")
            continue
        require(set(link) == {"cache_directory", "cache_identity_sha256", "metadata_file", "entry_sha256", "metadata_canonical_sha256"},
                "Malformed origin link")
        source_node = (link["cache_directory"], link["metadata_file"])
        require(source_node in nodes and source_node != node, "Origin is outside validated cache roots or self-references")
        source = nodes[source_node]
        parent = source["meta"]
        require(builder.pair(meta) == builder.pair(parent), "Origin reuse changed chunk/raw_class tuple")
        require(builder.feature_identity(record["identity"]) == builder.feature_identity(source["identity"]),
                "Origin feature/source/recipe/seed binding differs")
        require(link["cache_identity_sha256"] == digest(source["identity"])
                and link["metadata_canonical_sha256"] == digest(parent)
                and meta["entry_sha256"] == link["entry_sha256"] == parent["entry_sha256"]
                and meta["origin_sha256"] == parent.get("origin_sha256", parent["entry_sha256"]),
                "Origin metadata or NPZ byte hash differs")
        require(record["array_sha256"] == source["array_sha256"], "Origin arrays changed")
        require({k: v for k, v in meta.items() if k not in REBASED_FIELDS}
                == {k: v for k, v in parent.items() if k not in REBASED_FIELDS},
                "Reuse changed geometry, authorized mask, point seed or extraction statistics")
        outgoing[node] = source_node

    def root(node):
        if node in resolved:
            return resolved[node]
        require(node not in visiting, "Origin ledger contains a cycle")
        visiting.add(node)
        result = root(outgoing[node]) if node in outgoing else node
        visiting.remove(node)
        resolved[node] = result
        return result

    per_pair, hash_pair, ledger = {}, {}, []
    for record in records:
        node, meta = _node(record), record["meta"]
        key, origin = builder.pair(meta), root(node)
        require(key not in per_pair or per_pair[key] == origin, "Same tuple has multiple extraction roots")
        require(meta["entry_sha256"] not in hash_pair or hash_pair[meta["entry_sha256"]] == key,
                "One NPZ byte hash was reused across different chunk/class tuples")
        per_pair[key], hash_pair[meta["entry_sha256"]] = origin, key
        require((origin in old_nodes) == (key in old_pairs), "Existing tuple lost its audited cache01 origin")
        ledger.append(dict(cache=record["directory"], metadata_file=meta["metadata_file"],
            relative_path=key[0], raw_class_id=key[1], npz_sha256=meta["entry_sha256"],
            root_cache=origin[0], root_metadata_file=origin[1], root_npz_sha256=nodes[origin]["meta"]["entry_sha256"]))
    new_roots = {origin for origin in per_pair.values() if origin not in old_nodes}
    return dict(registered_entries=sum(len(b["records"]) for b in trials), unique_pairs=len(per_pair),
        existing_pairs=len(old_pairs), new_pairs=len(set(per_pair) - old_pairs),
        new_extraction_roots=len(new_roots), reused_entries=len(outgoing),
        ledger_records=len(ledger), origin_ledger_sha256=digest(sorted(ledger, key=lambda r: (r["cache"], r["metadata_file"]))),
        all_reuse_same_tuple_and_bytes=True)


def delivery_totals(builder, original, trials, registration_info):
    require(len(trials) == 10, "All ten completed caches must pass before origin acceptance")
    original_path = original["directory"]
    require(len({b["directory"] for b in trials}) == 10 and original_path not in {b["directory"] for b in trials},
            "Ten trial cache directories must be distinct from each other and cache01")
    original_id = original["manifest"]["cache_identity_sha256"]
    original_feature = builder.feature_identity(original["manifest"]["identity"])
    for bundle in trials:
        require(builder.feature_identity(bundle["manifest"]["identity"]) == original_feature, "Trial feature/target root differs from cache01")
        require(bundle["manifest"]["source_head_reused_from"] == dict(cache_directory=original_path, cache_identity_sha256=original_id),
                "Copied source head origin differs")
    counts = Counter(builder.pair(r["meta"]) for b in trials for r in b["records"])
    require(counts == registration_info["counts"], "Delivered pair multiplicities differ from official registrations")
    require({builder.pair(r["meta"]) for r in original["records"]} == registration_info["original"], "Old cache tuples differ")
    result = check_origins(builder, original, trials)
    expected = dict(registered_entries=540, unique_pairs=496, existing_pairs=90, new_pairs=406,
                    new_extraction_roots=406, reused_entries=134, ledger_records=630)
    require(all(result[k] == value for k, value in expected.items()), "Delivery origin totals differ from 540/496/90/406")
    return result


def check_progress(path, inputs, names):
    progress = inputs.json(path)
    expected = dict(schema="round2_trial_cache_progress_v1", status="complete", active_experiment=None,
        completed_unique_pairs=496, total_unique_pairs=496, completed_experiments=10, total_experiments=10,
        completed_experiment_names=sorted(names), eta_seconds=0.0, error=None)
    require(all(progress.get(k) == v for k, v in expected.items()), "Final progress does not agree with independently audited delivery")
    return dict(progress_sha256=digest(progress))


def validate_output(args):
    output = Path(args.out).resolve()
    protected = [Path(getattr(args, field)).resolve() for field in
                 ("code_root", "cache_code_root", "cache_root", "registrations_dir", "existing_cache")]
    protected.append(Path(__file__).resolve().parent)
    require(all(output != p and p not in output.parents for p in protected), "--out must be outside every read-only input/source root")
    require(not output.exists() and not Path(args.out).is_symlink(), "--out must be a new evidence file")
    cache_root, existing = Path(args.cache_root).resolve(), Path(args.existing_cache).resolve()
    require(existing != cache_root and existing not in cache_root.parents and cache_root not in existing.parents,
            "Existing cache and trial cache root must be separate")
    return output


def audit(args):
    started, checks, inputs = time.time(), Checks(), Inputs()
    report = dict(schema=SCHEMA, status="failed", read_only_inputs=True, dataset_labels_opened=False,
        model_forward_performed=False, cuda_called=False, arguments=vars(args),
        runtime=dict(python=sys.version.split()[0]), running_source_sha256={}, checks=checks.rows,
        limitations=["No raw dataset geometry or annotations opened; full-mask and geometry hashes are provenance bindings.",
                     "No live checkpoint loading or new source forward; validates the pinned source hashes and four-tensor CPU head.",
                     "No GPU execution or certification of official preprocessing equivalence."])
    output = checks.run("output_path", lambda: validate_output(args))
    if output is None:
        return report, None
    own_hash = inputs.record(__file__)
    report["running_source_sha256"]["audit_trial_cache_delivery.py"] = own_hash
    loaded = checks.run("authored_source_hashes_and_imports", lambda: load_authored(args.code_root, args.cache_code_root, inputs))
    if loaded is None:
        report["finished_unix"] = time.time()
        return report, output
    builder, old = loaded
    report["runtime"]["torch"] = str(old.torch.__version__)
    report["running_source_sha256"].update(builder.OLD_BINDINGS)
    report["running_source_sha256"]["build_trial_caches.py"] = BUILD_SHA256
    contract = checks.run("protocol_splits_source_recipe_spec", lambda: load_contract(builder, old, args.code_root, inputs))
    def summary_check():
        value = inputs.json(Path(args.registrations_dir) / "summary.json")
        require(digest(value) == builder.SUMMARY_SHA256, "Official registration summary canonical hash changed")
        return value
    summary = checks.run("official_registration_summary", summary_check)
    registrations = {}
    for key in builder.EXPERIMENTS:
        name = "k%d_trial%d" % key
        result = checks.run("registration/" + name,
            lambda key=key: load_registration(builder, old, args.registrations_dir, key, summary, contract, inputs),
            depends=contract is not None and summary is not None)
        if result is not None:
            registrations[key] = result
    reg_totals = checks.run("official_540_496_90_406_budgets", lambda: registration_totals(builder, registrations, summary),
                            depends=len(registrations) == 10)
    def read_cache(path, key, legacy=False):
        reg, info = registrations[key]
        return audit_one(builder, old, path, reg, info, contract, inputs, legacy=legacy)
    original = checks.run("existing_cache/full_cpu_load", lambda: read_cache(args.existing_cache, (5, 1), True),
                          depends=contract is not None and (5, 1) in registrations)
    baseline = checks.run("existing_cache/pinned_90_origin_ledger", lambda: check_legacy_binding(builder, original),
                          depends=original is not None)
    trials, trial_rows = [], []
    for key in builder.EXPERIMENTS:
        name = "k%d_trial%d" % key
        bundle = checks.run("cache/" + name + "/full_cpu_load", lambda key=key, name=name:
                            read_cache(Path(args.cache_root) / name, key),
                            depends=contract is not None and key in registrations)
        if bundle is not None:
            trials.append(bundle)
            trial_rows.append(dict(experiment=name, entries=len(bundle["records"]), classes=18, per_class=key[0],
                cache_identity_sha256=bundle["manifest"]["cache_identity_sha256"],
                manifest_file_sha256=bundle["manifest_file_sha256"]))
    totals = checks.run("delivery_origin_tuple_bytes_540_496_90_406", lambda:
                       delivery_totals(builder, original, trials, reg_totals),
                       depends=baseline is not None and len(trials) == 10 and reg_totals is not None)
    checks.run("final_progress_matches_artifacts", lambda: check_progress(Path(args.cache_root) / "progress.json", inputs,
        ["k%d_trial%d" % key for key in builder.EXPERIMENTS]), depends=totals is not None)
    stable = checks.run("input_bytes_unchanged_during_audit", inputs.finish)
    report.update(trials=trial_rows, statistics=totals, input_snapshot=stable,
                  started_unix=started, finished_unix=time.time(), elapsed_seconds=time.time() - started)
    report["status"] = "passed" if all(row["status"] == "passed" for row in checks.rows) else "failed"
    return report, output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, help_text in (("code-root", "Immutable old verify04 authored directory"),
        ("cache-code-root", "Frozen directory containing build_trial_caches.py"),
        ("cache-root", "Completed ten-trial output root, including progress.json"),
        ("registrations-dir", "Audited registrations_v1 directory"),
        ("existing-cache", "Original completed k5/trial1 cache01"),
        ("out", "New compact JSON evidence file, outside all input roots")):
        parser.add_argument("--" + flag, required=True, help=help_text)
    args = parser.parse_args(argv)
    report, output = audit(args)
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
        except Exception as exc:
            report["status"] = "failed"
            report["checks"].append(dict(check="write_evidence", status="failed", error=type(exc).__name__ + ": " + str(exc)))
    print(json.dumps(report, ensure_ascii=True, separators=(",", ":"), allow_nan=False), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
