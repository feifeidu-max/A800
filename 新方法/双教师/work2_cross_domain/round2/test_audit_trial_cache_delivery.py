"""Small CPU-only delivery-audit boundary tests; no real datasets or forwards.

python -I -B test_audit_trial_cache_delivery.py --code-root /absolute/verify04
All written inputs live in a new TemporaryDirectory. Existing frozen files are
read only. Synthetic source heads and three-field NPZ artifacts stay on CPU.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import io
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("delivery_audit_under_test", HERE / "audit_trial_cache_delivery.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--code-root", default=str(HERE.parent / "run_snapshots/verify04"))
parser.add_argument("--cache-code-root", default=str(HERE))
parser.add_argument("--registrations-dir", default=str(HERE / "registrations_v1"))
args, remaining = parser.parse_known_args()
BUILDER, OLD = audit.load_authored(args.code_root, args.cache_code_root, audit.Inputs())
np, torch = OLD.np, OLD.torch


def resign(registration):
    registration["manifest_sha256"] = audit.digest({k: v for k, v in registration.items() if k != "manifest_sha256"})
    return registration


def fixture(root):
    root = Path(root)
    protocol = dict(protocol_sha256="a" * 64, target_novel_raw_to_internal={str(c + 50): c for c in range(12, 30)})
    train, val = ["%010x" % c for c in range(12, 30)], ["000000ffff"]
    registered = [dict(scene=p + "_0", parent_scene=p, chunk=0,
        relative_path="train_grid1mm_chunk6x6_stride3x3/" + p + "_0", raw_class_id=c + 50,
        internal_class_id=c, shot=1, trial=1) for c, p in zip(range(12, 30), train)]
    reg = resign(dict(shot=1, trial=1, seed=10, entries=registered, entry_count=18, parent_scene_count=18,
        train_scene_count=18, val_scene_count=1, train_val_overlap=[], within_class_parent_repeats={},
        registration_sha256="b" * 64, train_split_sha256="c" * 64, val_split_sha256="d" * 64,
        protocol_sha256=protocol["protocol_sha256"], labels_opened=False, gpu_used=False))
    info = BUILDER.strict_registration(OLD, reg, protocol, train, val)
    snapshots = Path(args.code_root) / "evidence/source_snapshot_20261106"
    recipe = OLD.recipes_from_snapshots(snapshots / "source_phase1.py", snapshots / "pp_phase2.py")["test_recipe"]
    feature = dict(protocol_sha256=protocol["protocol_sha256"], protocol_file_sha256="e" * 64,
        train_split_sha256=reg["train_split_sha256"], val_split_sha256=reg["val_split_sha256"],
        source_checkpoint_sha256=OLD.SOURCE_SHA256, source_config_sha256=OLD.CONFIG_SHA256,
        target_config_sha256=BUILDER.TARGET_CONFIG_SHA256, recipe_sha256=BUILDER.RECIPE_SHA256,
        cache_seed=OLD.SEEDS[0], cache_sampling=dict(positive_limit=4096, unlabelled_limit=4096))
    common = dict(feature, target_root="/never/open/this/dataset", execution_spec_sha256=audit.digest(BUILDER.PRODUCTION_SPEC),
        production_spec=deepcopy(BUILDER.PRODUCTION_SPEC), feature_execution_spec_sha256=BUILDER.LEGACY_SPEC_SHA256,
        registration_summary_sha256=BUILDER.SUMMARY_SHA256,
        implementation_sha256=dict(BUILDER.OLD_BINDINGS, **{"build_trial_caches.py": audit.BUILD_SHA256}))
    identity = BUILDER.identity_for(OLD, common, reg, info)
    directory = root / "input_cache"
    state = {"base_proto": torch.eye(256)[:12].clone(), "classifier.0.weight": torch.eye(256),
             "classifier.2.weight": torch.eye(256), "classifier.4.weight": torch.ones((1, 256)) / 256}
    head = OLD.CrossDomainHead.from_source_state(state, OLD.SOURCE_BASE_NAMES).eval()
    OLD.atomic_torch(directory / "source_head.pt", state)
    source_meta = dict(file="source_head.pt", file_sha256=audit.sha256_file(directory / "source_head.pt"),
                       tensor_sha256=OLD.tensor_state_hash(head, ("base_proto", "classifier")))
    contract = dict(protocol=protocol, train=train, val=val, feature=feature, recipe=recipe,
                    source_head=source_meta, frozen_hash="f" * 64)
    metas = []
    for entry in registered:
        target = np.array([entry["internal_class_id"], entry["internal_class_id"], -1, -1], dtype=np.int64)
        seed = OLD.entry_seed(OLD.SEEDS[0], entry["relative_path"])
        ids, budget = OLD.sample_cache_points(target, entry["internal_class_id"], seed=seed)
        npz, sidecar = BUILDER.entry_paths(entry)
        arrays = dict(features=np.full((4, 256), entry["internal_class_id"], dtype=np.float32), support_target=target, point_id=ids)
        OLD._atomic(directory / npz, lambda stream, arrays=arrays: np.savez(stream, **arrays))
        meta = dict(schema=OLD.CACHE_SCHEMA, cache_identity_sha256=audit.digest(identity),
            entry_id=entry["relative_path"], parent_scene=entry["parent_scene"], authorized_class_id=entry["internal_class_id"],
            raw_class_id=entry["raw_class_id"], shot=1, trial=1, split="train", entry_file=npz, metadata_file=sidecar,
            entry_sha256=audit.sha256_file(directory / npz), geometry_sha256={k: "0" * 64 for k in ("coord", "color", "normal")},
            statistics=dict(budget=budget, frozen_before="f" * 64, frozen_after="f" * 64, raw_points=4,
                fragment_count=1, max_fragment_points=4, contribution_min=1, elapsed_seconds=.01,
                same_forward_logit_max_abs_error=0., preparation_metadata=dict(seed=seed, snapshot_sha256=recipe["snapshot_sha256"])))
        OLD.atomic_json(directory / sidecar, meta)
        metas.append(meta)
    manifest = dict(schema=OLD.CACHE_SCHEMA, status="complete", identity=identity, cache_identity_sha256=audit.digest(identity),
        entries=metas, smoke_max_entries=None, recipe=recipe, additional_augmentation=False,
        budget=dict(entries=18, positive_limit=4096, unlabelled_limit=4096, training_positive_points=1024, training_unlabelled_points=1024),
        calibration_identity=dict(temperature=1., fitted=False, threshold=.9, source_checkpoint_sha256=OLD.SOURCE_SHA256,
                                  teacher="frozen source head of cached mean features"),
        source_head=source_meta, source_frozen_before="f" * 64, source_frozen_after="f" * 64,
        source_head_reused_from=dict(cache_directory="/synthetic/original", cache_identity_sha256="0" * 64))
    OLD.atomic_json(directory / "manifest.json", manifest)
    return dict(directory=directory, registration=reg, info=info, contract=contract, manifest=manifest)


def inspect(f):
    return audit.audit_one(BUILDER, OLD, f["directory"], f["registration"], f["info"], f["contract"], audit.Inputs())


def save(f):
    for meta in f["manifest"]["entries"]:
        OLD.atomic_json(f["directory"] / meta["metadata_file"], meta)
    OLD.atomic_json(f["directory"] / "manifest.json", f["manifest"])


def copied_bundle(bundle):
    destination = deepcopy(bundle)
    destination["directory"] = str(Path(bundle["directory"]).parent / "copy_cache")
    identity = deepcopy(bundle["manifest"]["identity"])
    identity["registration_canonical_sha256"] = "9" * 64
    for new, old in zip(destination["records"], bundle["records"]):
        new["directory"], new["identity"] = destination["directory"], identity
        new["meta"].update(trial=2, cache_identity_sha256=audit.digest(identity), origin_sha256=old["meta"]["entry_sha256"],
            reused_from=dict(cache_directory=old["directory"], metadata_file=old["meta"]["metadata_file"],
                cache_identity_sha256=audit.digest(old["identity"]), entry_sha256=old["meta"]["entry_sha256"],
                metadata_canonical_sha256=audit.digest(old["meta"])))
    return destination


class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.f = fixture(self.root)

    def test_full_old_cpu_load_no_input_writes_and_no_cuda(self):
        before = {str(p): audit.sha256_file(p) for p in self.root.rglob("*") if p.is_file()}
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA used")), \
             patch.object(torch.cuda, "set_device", side_effect=AssertionError("CUDA used")), \
             patch.object(OLD, "load_cache", wraps=OLD.load_cache) as loader:
            inputs = audit.Inputs()
            result = audit.audit_one(BUILDER, OLD, self.f["directory"], self.f["registration"], self.f["info"],
                                     self.f["contract"], inputs)
            self.assertEqual(loader.call_args.kwargs, {"require_all": True})
            self.assertEqual(len(result["records"]), 18)
            self.assertEqual(inputs.finish()["rehashed_files"], 38)
        self.assertEqual(before, {str(p): audit.sha256_file(p) for p in self.root.rglob("*") if p.is_file()})
        self.assertFalse((self.f["directory"] / ".writer.lock").exists())

    def test_reject_missing_entry_bad_registration_recipe_or_source(self):
        original = deepcopy(self.f["manifest"])
        mutations = [lambda m: m.update(status="building"), lambda m: m["entries"].pop(),
            lambda m: m["identity"].update(recipe_sha256="0" * 64),
            lambda m: m["identity"].update(registration_manifest_sha256="0" * 64),
            lambda m: m.update(source_frozen_after="0" * 64)]
        for mutation in mutations:
            self.f["manifest"] = deepcopy(original)
            mutation(self.f["manifest"])
            self.f["manifest"]["cache_identity_sha256"] = audit.digest(self.f["manifest"]["identity"])
            save(self.f)
            with self.assertRaises(ValueError):
                inspect(self.f)
        self.f["manifest"] = original; save(self.f)
        reg = deepcopy(self.f["registration"])
        reg["entries"][0]["internal_class_id"] = 13
        with self.assertRaises(ValueError):
            BUILDER.strict_registration(OLD, resign(reg), self.f["contract"]["protocol"], self.f["contract"]["train"], self.f["contract"]["val"])
        (self.f["directory"] / self.f["manifest"]["entries"][0]["entry_file"]).unlink()
        with self.assertRaises(FileNotFoundError):
            inspect(self.f)

    def test_reject_unauthorized_mask_and_point_ids_even_with_recomputed_hashes(self):
        meta = self.f["manifest"]["entries"][0]
        path = self.f["directory"] / meta["entry_file"]
        with np.load(path, allow_pickle=False) as stored:
            clean = {key: stored[key] for key in stored.files}
        mutations = [lambda a: a["support_target"].__setitem__(2, 13),
                     lambda a: a["point_id"].__setitem__(3, 4),
                     lambda a: a["point_id"].__setitem__(slice(None), [1, 0, 2, 3]),
                     lambda a: a["point_id"].__setitem__(3, 2)]
        for mutation in mutations:
            arrays = {k: v.copy() for k, v in clean.items()}
            mutation(arrays)
            OLD._atomic(path, lambda stream: np.savez(stream, **arrays))
            meta["entry_sha256"] = audit.sha256_file(path)
            meta["statistics"]["budget"]["point_id_sha256"] = hashlib.sha256(arrays["point_id"].tobytes()).hexdigest()
            save(self.f)
            with self.assertRaises(ValueError):
                inspect(self.f)

    def test_origin_ledger_rejects_wrong_tuple_changed_statistics_and_external_origin(self):
        original = inspect(self.f)
        copied = copied_bundle(original)
        result = audit.check_origins(BUILDER, original, [copied])
        self.assertEqual((result["existing_pairs"], result["new_extraction_roots"], result["reused_entries"]), (18, 0, 18))
        for kind in ("raw_class", "statistics", "external", "hash", "lost_link", "two_roots"):
            bad = deepcopy(copied)
            record = bad["records"][0]
            if kind == "raw_class": record["meta"]["raw_class_id"] += 1
            if kind == "statistics": record["meta"]["statistics"]["elapsed_seconds"] += 1
            if kind == "external": record["meta"]["reused_from"]["cache_directory"] = "/untrusted/origin"
            if kind == "hash": record["meta"]["entry_sha256"] = "0" * 64
            if kind == "lost_link": del record["meta"]["reused_from"]
            if kind == "two_roots":
                del record["meta"]["reused_from"]; del record["meta"]["origin_sha256"]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                audit.check_origins(BUILDER, original, [bad])

    def test_real_registration_counts_and_full_540_origin_ledger(self):
        root = Path(args.code_root)
        contract = audit.load_contract(BUILDER, OLD, root, audit.Inputs())
        registrations_dir = Path(args.registrations_dir)
        summary = audit.read_json(registrations_dir / "summary.json")
        self.assertEqual(audit.digest(summary), BUILDER.SUMMARY_SHA256)
        registrations = {key: audit.load_registration(BUILDER, OLD, registrations_dir, key, summary,
            contract, audit.Inputs()) for key in BUILDER.EXPERIMENTS}
        official = audit.registration_totals(BUILDER, registrations, summary)
        sample = inspect(self.f)
        sample_identity = sample["manifest"]["identity"]
        sample_meta = sample["records"][0]["meta"]
        by_pair = {}
        original = dict(directory=str(self.root / "old90"), manifest=dict(identity=sample_identity,
            cache_identity_sha256=audit.digest(sample_identity)), records=[])
        def fresh(entry, directory, identity):
            meta = deepcopy(sample_meta)
            payload = audit.digest([entry["relative_path"], entry["raw_class_id"]])
            meta.update(entry_id=entry["relative_path"], raw_class_id=entry["raw_class_id"],
                parent_scene=entry["parent_scene"], authorized_class_id=entry["internal_class_id"],
                shot=entry["shot"], trial=entry["trial"], cache_identity_sha256=audit.digest(identity), entry_sha256=payload)
            meta["entry_file"], meta["metadata_file"] = BUILDER.entry_paths(entry)
            return dict(directory=directory, identity=identity, meta=meta,
                        array_sha256={k: payload for k in ("features", "support_target", "point_id")})
        for entry in registrations[5, 1][0]["entries"]:
            row = fresh(entry, original["directory"], sample_identity)
            original["records"].append(row)
            by_pair[BUILDER.pair(entry)] = row
        trials = []
        for key in BUILDER.ORDER:
            directory = str(self.root / ("k%d_trial%d" % key))
            identity = dict(sample_identity, registration_canonical_sha256=registrations[key][0]["manifest_sha256"])
            bundle = dict(directory=directory, records=[], manifest=dict(identity=identity,
                source_head_reused_from=dict(cache_directory=original["directory"],
                                             cache_identity_sha256=original["manifest"]["cache_identity_sha256"])))
            for entry in registrations[key][0]["entries"]:
                pair = BUILDER.pair(entry)
                if pair in by_pair:
                    source = by_pair[pair]
                    row = deepcopy(source)
                    row["directory"], row["identity"] = directory, identity
                    row["meta"].update(shot=key[0], trial=key[1], cache_identity_sha256=audit.digest(identity),
                        origin_sha256=source["meta"].get("origin_sha256", source["meta"]["entry_sha256"]),
                        reused_from=dict(cache_directory=source["directory"], metadata_file=source["meta"]["metadata_file"],
                            cache_identity_sha256=audit.digest(source["identity"]), entry_sha256=source["meta"]["entry_sha256"],
                            metadata_canonical_sha256=audit.digest(source["meta"])))
                else:
                    row = fresh(entry, directory, identity)
                    by_pair[pair] = row
                bundle["records"].append(row)
            trials.append(bundle)
        totals = audit.delivery_totals(BUILDER, original, trials, official)
        self.assertEqual({k: totals[k] for k in ("registered_entries", "unique_pairs", "existing_pairs", "new_pairs", "reused_entries")},
            dict(registered_entries=540, unique_pairs=496, existing_pairs=90, new_pairs=406, reused_entries=134))
        bad = deepcopy(trials); bad[-1]["records"].pop()
        with self.assertRaises(ValueError): audit.delivery_totals(BUILDER, original, bad, official)

    def test_failed_cli_is_nonzero_reports_checks_and_rejects_input_output_path(self):
        roots = {key: self.root / key for key in ("code_root", "cache_code_root", "cache_root", "registrations_dir", "existing_cache")}
        cli = [part for key, value in roots.items() for part in ("--" + key.replace("_", "-"), str(value))]
        out = self.root / "evidence" / "failed.json"
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            result = audit.main(cli + ["--out", str(out)])
        self.assertEqual(result, 1)
        report = audit.read_json(out)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any(row["status"] == "failed" and row["check"] == "authored_source_hashes_and_imports" for row in report["checks"]))
        self.assertIn("audit_trial_cache_delivery.py", report["running_source_sha256"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(cli + ["--out", str(self.f["directory"] / "manifest.json")]), 1)
        self.assertEqual(audit.digest(audit.read_json(self.f["directory"] / "manifest.json")), audit.digest(self.f["manifest"]))
        tracker = audit.Inputs()
        tracker.record(out)
        out.write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError): tracker.finish()


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)
