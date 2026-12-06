"""Five CPU tests for exact trial budgets, pair reuse, byte preservation and resume.

Run: python -I -B test_trial_caches.py [--code-root /absolute/verify04]
Uses tiny synthetic geometry and a CPU fake source; no SSH, CUDA, real checkpoint,
production dataset, or claim of a real-GPU integration test.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("round2_trial_caches", HERE / "build_trial_caches.py")
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--code-root", default=str(HERE.parent / "run_snapshots/verify04"))
args, remaining = parser.parse_known_args()
OLD = cache.load_old_code(args.code_root)
np, torch = OLD.np, OLD.torch
FROZEN = "f" * 64


def resign(reg):
    reg["manifest_sha256"] = cache.digest({k: v for k, v in reg.items() if k != "manifest_sha256"})
    return reg


class Fixture:
    def __init__(self, path):
        self.path = Path(path)
        self.data = self.path / "data"
        self.protocol = dict(protocol_sha256="synthetic-cpu-only",
                             target_novel_raw_to_internal={str(c + 50): c for c in range(12, 30)})
        self.train = ["%010x" % p for p in range(1, 64)]
        self.val = ["%010x" % 999]
        self.train_path, self.val_path = self.path / "train.txt", self.path / "val.txt"
        self.train_path.write_text("\n".join(self.train) + "\n", encoding="utf-8")
        self.val_path.write_text("\n".join(self.val) + "\n", encoding="utf-8")
        root = Path(args.code_root)
        self.recipe = OLD.recipes_from_snapshots(root / "evidence/source_snapshot_20261106/source_phase1.py",
            root / "evidence/source_snapshot_20261106/pp_phase2.py")["test_recipe"]
        self.state = {"base_proto": torch.eye(256)[:12].clone(),
                      "classifier.0.weight": torch.eye(256), "classifier.2.weight": torch.eye(256),
                      "classifier.4.weight": torch.ones((1, 256)) / 256}
        self.common = dict(protocol_sha256=self.protocol["protocol_sha256"],
            protocol_file_sha256="synthetic", train_split_sha256=cache.sha256_file(self.train_path),
            val_split_sha256=cache.sha256_file(self.val_path), source_checkpoint_sha256=OLD.SOURCE_SHA256,
            source_config_sha256=OLD.CONFIG_SHA256, target_config_sha256=cache.TARGET_CONFIG_SHA256,
            recipe_sha256=cache.digest(self.recipe), execution_spec_sha256=cache.digest(cache.PRODUCTION_SPEC),
            feature_execution_spec_sha256=cache.LEGACY_SPEC_SHA256, target_root=str(self.data.resolve()),
            cache_seed=OLD.SEEDS[0], cache_sampling=dict(positive_limit=4096, unlabelled_limit=4096),
            implementation_sha256=deepcopy(cache.OLD_BINDINGS))

    def registration(self, shot=1, trial=1, last_chunk=0):
        lines = []
        for c in range(12, 30):
            for j in range(shot):
                chunk = last_chunk if c == 29 and shot == 1 else j
                rel = "train_grid1mm_chunk6x6_stride3x3/%010x_%d" % (c - 11, chunk)
                directory = self.data / rel
                directory.mkdir(parents=True, exist_ok=True)
                np.save(directory / "coord.npy", np.array([[0, 0, 0], [.1, .2, .3], [.4, .5, .6], [.7, .8, .9]], dtype=np.float32))
                np.save(directory / "color.npy", np.full((4, 3), 100, dtype=np.float32))
                np.save(directory / "normal.npy", np.tile(np.array([[0, 0, 1]], dtype=np.float32), (4, 1)))
                np.save(directory / "segment.npy", np.array([c + 50, c + 50, 999, 999], dtype=np.int64))
                lines.append(str(c + 50) + "\t" + rel)
        text = self.path / ("scpp_regis_%d_%d.txt" % (shot, trial * 10))
        text.write_text("\n".join(lines) + "\n", encoding="utf-8")
        reg = OLD.parse_registration(text, self.train_path, self.val_path, self.protocol)
        info = cache.strict_registration(OLD, reg, self.protocol, self.train, self.val)
        identity = cache.identity_for(OLD, self.common, reg, info)
        adapter = OLD.TargetSceneAdapter(self.data, self.protocol, reg, self.train, self.val, self.recipe)
        return reg, identity, adapter, text

    def single_candidate(self, directory, reg, identity, adapter):
        entry = reg["entries"][0]
        loaded = adapter.boundary.load_support(*cache.pair(entry))
        seed = OLD.entry_seed(OLD.SEEDS[0], entry["relative_path"])
        ids, budget = OLD.sample_cache_points(loaded["support_target"], entry["internal_class_id"], seed=seed)
        arrays = dict(features=np.arange(len(ids) * 256, dtype=np.float32).reshape(len(ids), 256) / 10,
                      support_target=loaded["support_target"][ids], point_id=ids)
        npz, sidecar = cache.entry_paths(entry)
        directory = Path(directory)
        OLD._atomic(directory / npz, lambda stream: np.savez(stream, **arrays))
        geometry = adapter.boundary._path(entry["relative_path"], "train")
        meta = dict(schema=OLD.CACHE_SCHEMA, cache_identity_sha256=cache.digest(identity),
            entry_id=entry["relative_path"], parent_scene=entry["parent_scene"],
            raw_class_id=entry["raw_class_id"], authorized_class_id=entry["internal_class_id"],
            shot=reg["shot"], trial=reg["trial"], split="train", entry_file=npz, metadata_file=sidecar,
            entry_sha256=cache.sha256_file(directory / npz),
            geometry_sha256={k: cache.sha256_file(geometry / (k + ".npy")) for k in ("coord", "color", "normal")},
            statistics=dict(budget=budget, frozen_before=FROZEN, frozen_after=FROZEN,
                fragment_count=1, max_fragment_points=4, contribution_min=1, elapsed_seconds=.01,
                preparation_metadata=dict(seed=seed, snapshot_sha256=self.recipe["snapshot_sha256"])))
        OLD.atomic_json(directory / sidecar, meta)
        return dict(directory=directory, identity=identity, meta=meta), arrays


class FakeSource:
    def __init__(self, state):
        self.calls = 0
        self.head = OLD.CrossDomainHead.from_source_state(state, OLD.SOURCE_BASE_NAMES, seed=OLD.SEEDS[0]).eval()
        self.head.requires_grad_(False)

    def assert_frozen(self):
        if any(p.requires_grad for p in self.head.parameters()):
            raise AssertionError("Fake source is not frozen")
        return True

    def state_hash(self):
        return FROZEN

    def infer_fragment(self, inputs):
        self.calls += 1
        n = len(inputs["coord"])
        features = torch.zeros((n, 256), dtype=torch.float32)
        features[:, :6] = torch.from_numpy(inputs["feat"].copy())
        with torch.inference_mode():
            logits = self.head.source_logits(features)
        return dict(features=features, base_logits=logits)


class TrialCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = Fixture(self.tmp.name)

    def test_exact_shot_count_class_tuple_and_parent_gate(self):
        f = self.fixture
        reg, _, _, _ = f.registration(5, 2)
        self.assertEqual(cache.strict_registration(OLD, reg, f.protocol, f.train, f.val)["entries"], 90)
        self.assertTrue(reg["within_class_parent_repeats"])  # Official repeated parents are retained.
        invalid = []
        bad = deepcopy(reg); bad["entries"].pop(); invalid.append(bad)
        bad = deepcopy(reg); bad["shot"] = 1; invalid.append(bad)
        bad = deepcopy(reg); bad["entry_count"] = 89; invalid.append(bad)
        bad = deepcopy(reg); bad["entries"][0]["internal_class_id"] = 13; bad["entries"][0]["raw_class_id"] = 63; invalid.append(bad)
        bad = deepcopy(reg); bad["entries"][0] = deepcopy(bad["entries"][1]); invalid.append(bad)
        bad = deepcopy(reg); bad["entries"][0]["parent_scene"] = f.val[0]; invalid.append(bad)
        bad = deepcopy(reg); bad["entries"][0]["trial"] = 1; invalid.append(bad)
        for bad in invalid:
            with self.subTest(change=bad["entries"][0]), self.assertRaises(ValueError):
                cache.strict_registration(OLD, resign(bad), f.protocol, f.train, f.val)
        with self.assertRaises(ValueError):
            cache.strict_registration(OLD, reg, f.protocol, f.train, f.val + [f.train[0]])

    def test_reuse_is_exact_pair_and_feature_identity_only(self):
        f = self.fixture
        reg, identity, adapter, _ = f.registration()
        candidate, _ = f.single_candidate(f.path / "source", reg, identity, adapter)
        index = {}; cache.add_to_index(index, [candidate])
        entry = reg["entries"][0]
        self.assertIs(cache.find_reuse(index, entry, identity), candidate)
        different = dict(entry, raw_class_id=63, internal_class_id=13)
        self.assertIsNone(cache.find_reuse(index, different, identity))
        with self.assertRaises(ValueError):
            cache.rebase_entry(OLD, candidate, different, adapter, identity, f.path / "bad", FROZEN)
        for field in ("cache_seed", "recipe_sha256", "source_checkpoint_sha256", "source_config_sha256",
                      "feature_execution_spec_sha256"):
            changed = deepcopy(identity); changed[field] = "changed"
            self.assertIsNone(cache.find_reuse(index, entry, changed))
        changed = deepcopy(identity); changed["implementation_sha256"]["target_data.py"] = "changed"
        self.assertIsNone(cache.find_reuse(index, entry, changed))
        changed = deepcopy(candidate); changed["meta"]["statistics"]["budget"]["seed"] += 1
        with self.assertRaises(ValueError):
            cache.rebase_entry(OLD, changed, entry, adapter, identity, f.path / "badseed", FROZEN)

    def test_rebase_preserves_npz_array_hashes_mask_point_ids_and_extra_meta(self):
        f = self.fixture
        reg, identity, adapter, _ = f.registration()
        candidate, arrays = f.single_candidate(f.path / "source", reg, identity, adapter)
        reg2, id2, adapter2, _ = f.registration(trial=2)
        output = f.path / "rebase"
        before = deepcopy(candidate["meta"])
        with OLD.directory_lock(output):
            new = cache.rebase_entry(OLD, candidate, reg2["entries"][0], adapter2, id2, output, FROZEN)
        self.assertEqual(candidate["meta"], before)
        self.assertEqual(new["statistics"], before["statistics"])
        self.assertEqual(new["entry_sha256"], before["entry_sha256"])
        self.assertEqual(new["origin_sha256"], before["entry_sha256"])
        self.assertEqual((new["shot"], new["trial"]), (1, 2))
        self.assertEqual(new["cache_identity_sha256"], cache.digest(id2))
        checked = OLD.read_entry(output, new, id2)
        OLD.validate_entries([checked], id2["protocol_sha256"], OLD.SOURCE_SHA256, reg2, require_all_novel=False)
        with np.load(output / new["entry_file"], allow_pickle=False) as copied:
            for key, array in arrays.items():
                self.assertEqual(hashlib.sha256(copied[key].tobytes()).hexdigest(), hashlib.sha256(array.tobytes()).hexdigest())
        geometry = adapter.boundary._path(reg["entries"][0]["relative_path"], "train")
        # Point sampling/mask and geometry both fail closed without touching dest.
        np.save(geometry / "segment.npy", np.array([62, 999, 999, 999], dtype=np.int64))
        with self.assertRaises(ValueError):
            cache.rebase_entry(OLD, candidate, reg2["entries"][0], adapter2, id2, f.path / "badmask", FROZEN)
        np.save(geometry / "color.npy", np.zeros((4, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            cache.rebase_entry(OLD, candidate, reg2["entries"][0], adapter2, id2, f.path / "badgeom", FROZEN)

    def test_canonical_hash_and_official_text_hash_changes_are_rejected(self):
        f = self.fixture
        reg, identity, _, text = f.registration()
        manifest = f.path / "registration.json"
        OLD.atomic_json(manifest, reg)
        self.assertEqual(cache.audited_registration(OLD, manifest, text, f.train_path, f.val_path, f.protocol), reg)
        changed = deepcopy(reg); changed["entries"][0]["chunk"] += 1
        self.assertNotEqual(cache.digest(changed), cache.digest(reg))
        self.assertEqual(cache.digest(dict(reversed(list(reg.items())))), cache.digest(reg))
        with self.assertRaises(ValueError):
            cache.strict_registration(OLD, changed, f.protocol, f.train, f.val)
        text.write_text(text.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            cache.audited_registration(OLD, manifest, text, f.train_path, f.val_path, f.protocol)
        changed_identity = deepcopy(identity); changed_identity["registration_canonical_sha256"] = "changed"
        self.assertNotEqual(cache.digest(identity), cache.digest(changed_identity))

    def test_old_extractor_full_load_resume_singleton_and_sidecar_progress_on_cpu(self):
        f = self.fixture
        reg1, id1, adapter1, _ = f.registration()
        reg2, id2, adapter2, _ = f.registration(trial=2, last_chunk=1)
        reg3, id3, adapter3, _ = f.registration(trial=3, last_chunk=2)
        universe = {cache.pair(e) for reg in (reg1, reg2, reg3) for e in reg["entries"]}
        progress = cache.Progress(OLD, f.path / "job", universe)
        constructions = []
        def constructor():
            source = FakeSource(f.state); constructions.append(source); return source
        factory = cache.LazySourceFactory(OLD, constructor, f.state, FROZEN)
        self.assertEqual(constructions, [])
        reference_dir = f.path / "reference"
        # Any accidental CUDA probe fails this CPU integration test.
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA touched")), \
             patch.object(torch.cuda, "set_device", side_effect=AssertionError("CUDA touched")), \
             patch.object(torch.cuda, "max_memory_allocated", side_effect=AssertionError("CUDA touched")):
            # Bootstrap the tiny synthetic reference through the unmodified author builder.
            OLD.build_cache(adapter=adapter1, registration=reg1, identity=id1, output=reference_dir,
                            source_factory=factory, device="cpu", require_all=False)
            loaded, state, reference = OLD.load_cache(reference_dir, reg1, require_all=True)
            self.assertEqual(len(loaded), 18); del loaded, state
            _, saved = cache.scan_cache(OLD, reference_dir, reg1, id1, FROZEN, reference["source_head"])
            index = {}; cache.add_to_index(index, saved)
            for candidate in saved:
                progress.entry(candidate["meta"])
            progress.publish()
            self.assertEqual(cache.read_json(progress.path)["completed_unique_pairs"], 18)
            calls = constructions[0].calls
            for reg, identity, adapter in ((reg2, id2, adapter2), (reg3, id3, adapter3)):
                destination = f.path / cache.trial_name(reg)
                with OLD.directory_lock(destination):
                    cache.initialize_trial(OLD, destination, adapter, reg, identity, reference_dir, reference, {})
                    reused = 0
                    for entry in reg["entries"]:
                        candidate = cache.find_reuse(index, entry, identity)
                        if candidate:
                            cache.rebase_entry(OLD, candidate, entry, adapter, identity, destination, FROZEN)
                            reused += 1
                self.assertEqual(reused, 17)
                # All 17 sidecars survive despite manifest.entries still being empty.
                _, partial = cache.scan_cache(OLD, destination, reg, identity, FROZEN, reference["source_head"])
                self.assertEqual(len(partial), 17)
                cache.build_trial(OLD, adapter=adapter, registration=reg, identity=identity, output=destination,
                    source_factory=factory, device="cpu", progress=progress, args={})
                self.assertEqual(constructions[0].calls, calls + 1); calls += 1
                complete, saved = cache.scan_cache(OLD, destination, reg, identity, FROZEN, reference["source_head"])
                self.assertEqual(complete["status"], "complete")
                self.assertEqual(complete["source_head"], reference["source_head"])
                cache.add_to_index(index, saved)
                def must_not_forward():
                    raise AssertionError("Resume constructed a source")
                cache.build_trial(OLD, adapter=adapter, registration=reg, identity=identity, output=destination,
                    source_factory=must_not_forward, device="cpu", progress=progress, args={})
                self.assertEqual(constructions[0].calls, calls)
        self.assertEqual(len(constructions), 1)
        self.assertEqual(cache.read_json(progress.path)["completed_unique_pairs"], 20)
        self.assertEqual(cache.read_json(progress.path)["eta_seconds"], 0)
        self.assertTrue(all(t.device.type == "cpu" for t in factory.head.parameters()))
        self.assertEqual(OLD.atomic_json, progress.write)  # Scoped observer was restored.


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)
