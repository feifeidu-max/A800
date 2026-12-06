"""Small CPU-only synthetic checks. No live model, dataset, CUDA or SSH is used."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from build_support_cache import (CACHE_SCHEMA, HEAD_KEYS, SOURCE_SHA256, CacheBoundaryError,
    accumulate_features, build_cache, entry_seed, extract_entry, load_cache, read_json,
    sample_cache_points, validate_registration, validate_spec)
from head_train import tensor_state_hash, train_on_entries
from novel_head import CrossDomainHead, SOURCE_BASE_NAMES
from protocol import digest_json
from run_head_training import HEAD_SCHEMA, paired_checks, save_initialization, train_one
from target_adapter import GEOMETRY_KEYS, TargetSceneAdapter, build_query_geometry


def source_head(seed=20261106):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(117)
        base = torch.randn(12, 256)
        classifier = nn.Sequential(nn.Linear(256, 256, bias=False), nn.ReLU(),
            nn.Linear(256, 256, bias=False), nn.ReLU(), nn.Linear(256, 1, bias=False))
    return CrossDomainHead(base, classifier, seed=seed)


class MockSource:
    def __init__(self):
        self.head = source_head().eval().requires_grad_(False)
        self.calls = 0
        self.inputs = []

    def make_head(self, seed):
        return source_head(seed)

    def state_hash(self):
        return tensor_state_hash(self.head)

    def backbone_hash(self):
        return "synthetic_backbone"

    def assert_frozen(self, check_hash=True):
        assert all(not p.requires_grad and p.grad is None for p in self.head.parameters())
        assert not self.head.training

    def infer_fragment(self, model_input):
        assert set(model_input) == {"coord", "grid_coord", "feat", "offset"}
        assert len(model_input["coord"]) <= 32
        self.calls += 1
        self.inputs.append({k: v.copy() for k, v in model_input.items()})
        features = torch.from_numpy(model_input["feat"].copy()).repeat(1, 43)[:, :256].contiguous()
        return dict(features=features, base_logits=self.head.source_logits(features))


def fixture(root, count=2):
    protocol = dict(protocol_sha256="synthetic_protocol", num_internal_classes=30,
        internal_class_names=list(SOURCE_BASE_NAMES) + [f"novel{i}" for i in range(18)],
        target_novel_raw_to_internal={"17": 12, "13": 13})
    entries = []
    for number in range(count):
        parent = "aaaaaaaaaa" if number == 0 else "bbbbbbbbbb"
        relative = "train_grid1mm_chunk6x6_stride3x3/" + parent + "_0"
        entry = dict(relative_path=relative, scene=parent + "_0", parent_scene=parent, chunk=0,
            raw_class_id=(17 if number == 0 else 13), internal_class_id=12 + number, shot=5, trial=1)
        entries.append(entry)
        directory = Path(root) / relative
        directory.mkdir(parents=True)
        # Pairs collapse at the first voxel stage. All 16 original IDs must survive inverse mapping.
        coord = np.zeros((16, 3), dtype=np.float32)
        coord[:, 0] = np.repeat(np.arange(8), 2) * 0.12 + 0.003
        coord[1::2, 0] += 0.001
        rng = np.random.RandomState(31 + number)
        np.save(directory / "coord.npy", coord)
        np.save(directory / "color.npy", rng.randint(0, 256, (16, 3)).astype(np.float32))
        np.save(directory / "normal.npy", rng.rand(16, 3).astype(np.float32))
        np.save(directory / "segment.npy", np.array([entry["raw_class_id"]] * 6 + [0, 1, 13, 2, 17, 3, 4, 5, 6, 7], dtype=np.int64))
    registration = dict(protocol_sha256=protocol["protocol_sha256"], shot=5, trial=1, entries=entries)
    recipe = dict(transform=[dict(type="NormalizeColor"), dict(type="GridSample", grid_size=0.01,
        hash_type="fnv", mode="train", keys=GEOMETRY_KEYS, return_inverse=True)],
        voxelize=dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="test",
                      keys=GEOMETRY_KEYS, return_grid_coord=True),
        crop=dict(type="SphereCrop", point_max=4, mode="all"), post_transform=[],
        aug_transform=[[]], source_in_channels=6, feature_keys=("color", "normal"), snapshot_sha256={})
    adapter = TargetSceneAdapter(root, protocol, registration, [e["parent_scene"] for e in entries],
                                 ["cccccccccc"], recipe)
    identity = dict(protocol_sha256=protocol["protocol_sha256"], source_checkpoint_sha256=SOURCE_SHA256,
        registration_manifest_sha256=digest_json(registration), recipe_sha256=digest_json(recipe),
        execution_spec_sha256="synthetic_execution", source_config_sha256="synthetic_config")
    return adapter, registration, identity


class CacheTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter, self.registration, self.identity = fixture(self.root / "data")
        self.output = io.StringIO()
        self.quiet = contextlib.redirect_stdout(self.output)
        self.quiet.__enter__()

    def tearDown(self):
        self.quiet.__exit__(None, None, None)
        self.temp.cleanup()

    def make_cache(self, folder="cache", **kwargs):
        source = MockSource()
        result = build_cache(adapter=self.adapter, registration=self.registration, identity=self.identity,
            output=self.root / folder, source_factory=lambda: source, require_all=False, **kwargs)
        return source, result

    def training_args(self, output, arm="B1", **kwargs):
        return dict(output=self.root / output, arm=arm, seed=20261106,
            cache_identity=digest_json(self.identity), protocol_hash=self.identity["protocol_sha256"],
            source_head_file_sha256="synthetic_source_file", device="cpu", passes=2, positive_points=3,
            unlabelled_points=3, log_every=2, require_all=False, **kwargs)

    def test_raw_inverse_and_authorized_labels_only_after_all_forwards(self):
        source = MockSource()
        original = self.adapter.boundary.load_support
        seen_calls = []

        def load_support(*args):
            self.assertGreater(source.calls, 0)
            seen_calls.append(source.calls)
            return original(*args)

        with mock.patch.object(self.adapter.boundary, "load_support", side_effect=load_support), \
                mock.patch.object(self.adapter.boundary, "load_evaluation_gt", side_effect=AssertionError("GT read")):
            arrays, statistics = extract_entry(self.adapter, self.registration["entries"][0],
                source, source.make_head(20261106).eval(), seed=11)
        self.assertEqual(seen_calls, [source.calls])
        np.testing.assert_array_equal(arrays["point_id"], np.arange(16))
        self.assertEqual(set(arrays), {"features", "support_target", "point_id"})
        self.assertEqual(set(arrays["support_target"].tolist()), {-1, 12})
        self.assertEqual(statistics["raw_points"], 16)
        self.assertEqual(statistics["prepared_points"], 8)
        self.assertGreater(statistics["fragment_count"], 1)
        self.assertLessEqual(statistics["max_fragment_points"], 4)
        self.assertEqual(statistics["frozen_before"], statistics["frozen_after"])
        # Alter only unpermitted labels. Geometry and all forward inputs remain identical.
        path = self.root / "data" / self.registration["entries"][0]["relative_path"] / "segment.npy"
        labels = np.load(path)
        labels[labels != 17] = 9
        np.save(path, labels)
        other = MockSource()
        second, _ = extract_entry(self.adapter, self.registration["entries"][0], other,
                                   other.make_head(20261106).eval(), seed=11)
        for first_input, second_input in zip(source.inputs, other.inputs):
            for key in first_input:
                np.testing.assert_array_equal(first_input[key], second_input[key])
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], second[key])

    def test_cache_sampling_deterministic_unique_budget(self):
        target = np.array([12] * 12 + [-1] * 12, dtype=np.int64)
        first, budget = sample_cache_points(target, 12, seed=12, positive_limit=4, unlabelled_limit=5)
        again, repeated = sample_cache_points(target, 12, seed=12, positive_limit=4, unlabelled_limit=5)
        np.testing.assert_array_equal(first, again)
        self.assertEqual(budget, repeated)
        self.assertEqual(len(np.unique(first)), 9)
        self.assertEqual(int((target[first] == 12).sum()), 4)
        self.assertEqual(int((target[first] == -1).sum()), 5)
        target[0] = 5
        with self.assertRaises(CacheBoundaryError):
            sample_cache_points(target, 12, seed=12)

    def test_unregistered_duplicate_wrong_parent_and_oversized_fragment_rejected(self):
        entry = copy.deepcopy(self.registration["entries"][0])
        entry["raw_class_id"] = 99
        source = MockSource()
        with self.assertRaises(CacheBoundaryError):
            extract_entry(self.adapter, entry, source, source.make_head(1), seed=2)
        self.assertEqual(source.calls, 0)
        reg = copy.deepcopy(self.registration)
        reg["entries"].append(copy.deepcopy(reg["entries"][0]))
        with self.assertRaises(CacheBoundaryError):
            validate_registration(reg, self.adapter.protocol, self.adapter.boundary.train,
                                  self.adapter.boundary.val, require_all=False)
        reg = copy.deepcopy(self.registration)
        reg["entries"][0]["parent_scene"] = "bbbbbbbbbb"
        with self.assertRaises(CacheBoundaryError):
            validate_registration(reg, self.adapter.protocol, self.adapter.boundary.train,
                                  self.adapter.boundary.val, require_all=False)
        geometry = self.adapter.boundary.load_unlabelled_train(self.registration["entries"][0]["relative_path"])
        query = build_query_geometry(geometry, self.adapter.test_recipe, seed=4)
        with self.assertRaises(CacheBoundaryError):
            accumulate_features(query, source, source.make_head(1), maximum_points=3)
        self.assertEqual(source.calls, 0)

    def test_complete_cache_resume_does_not_construct_or_forward_model(self):
        source, first = self.make_cache()
        self.assertGreater(source.calls, 0)
        self.assertEqual(first["schema"], CACHE_SCHEMA)
        self.assertEqual(first["status"], "complete")
        with mock.patch("torch.cuda.is_available", side_effect=AssertionError("CUDA probe")):
            second = build_cache(adapter=self.adapter, registration=self.registration, identity=self.identity,
                output=self.root / "cache", source_factory=lambda: self.fail("completed cache loaded model"), require_all=False)
        self.assertEqual(second["sessions"][-1]["reused_entries"], 2)
        self.assertEqual(second["sessions"][-1]["forwarded_entries"], 0)
        entries, state, manifest = load_cache(self.root / "cache", self.registration, require_all=False)
        self.assertEqual(set(state), set(HEAD_KEYS))
        self.assertTrue(all(e["features"].device.type == "cpu" for e in entries))
        self.assertEqual(manifest["source_frozen_before"], manifest["source_frozen_after"])
        path = self.root / "cache" / first["entries"][0]["entry_file"]
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(CacheBoundaryError):
            load_cache(self.root / "cache", self.registration, require_all=False)

    def test_smoke_is_partial_and_cannot_be_used_as_complete_cache(self):
        _, manifest = self.make_cache(folder="smoke", max_entries=1)
        self.assertEqual(manifest["status"], "smoke_partial")
        self.assertEqual(len(manifest["entries"]), 1)
        with self.assertRaises(CacheBoundaryError):
            load_cache(self.root / "smoke", self.registration, require_all=False)
        with self.assertRaises(CacheBoundaryError):
            build_cache(adapter=self.adapter, registration=self.registration, identity=self.identity,
                output=self.root / "smoke", source_factory=MockSource, require_all=False)

    def test_paired_training_source_freeze_and_cpu_reference_equivalence(self):
        self.make_cache()
        entries, state, _ = load_cache(self.root / "cache", self.registration, require_all=False)
        initial = save_initialization(state, self.root / "trained", seed=20261106,
            cache_identity=digest_json(self.identity), protocol_hash=self.identity["protocol_sha256"],
            source_head_file_sha256="synthetic_source_file")
        before = source_head()
        b = train_one(copy.deepcopy(before), entries, self.registration, **self.training_args("trained"))
        a = train_one(copy.deepcopy(before), entries, self.registration,
            **self.training_args("trained", "A1", anchor_weight=0.1))
        self.assertTrue(all(v for k, v in paired_checks([b, a], [20261106])[0].items() if k != "seed"))
        self.assertEqual(b["initial_head_sha256"], initial["initial_head_sha256"])
        self.assertNotEqual(b["initial_head_sha256"], b["final_head_sha256"])
        self.assertEqual(set(b["exposure"].values()), {2})
        self.assertEqual(b["steps"], 4)
        self.assertFalse(b["parameter_counts"]["backbone_loaded"])
        self.assertFalse(b["source_gradients"])
        reference = train_on_entries(copy.deepcopy(before), entries,
            protocol_sha256=self.identity["protocol_sha256"], source_sha256=SOURCE_SHA256,
            registration=self.registration, seed=20261106, steps_per_entry=2,
            positive_points=3, unlabelled_points=3, require_all_novel=False)
        self.assertEqual(b["final_head_sha256"], reference["final_head_sha256"])
        checkpoint = torch.load(self.root / "trained" / b["checkpoint"], map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["schema"], HEAD_SCHEMA)
        self.assertEqual(len(checkpoint["state_dict"]), 8)
        self.assertFalse(any("backbone" in name for name in checkpoint["state_dict"]))
        self.assertEqual(checkpoint["source_base_names"], list(SOURCE_BASE_NAMES))

    def test_interrupted_training_resumes_exact_sampling_optimizer_and_state(self):
        self.make_cache()
        entries, _, _ = load_cache(self.root / "cache", self.registration, require_all=False)
        whole = train_one(source_head(), entries, self.registration, **self.training_args("whole"))
        partial = train_one(source_head(), entries, self.registration,
                           **self.training_args("resumed", interrupt_after=1))
        self.assertEqual(partial["status"], "interrupted_cpu_test")
        resumed = train_one(source_head(), entries, self.registration, **self.training_args("resumed"))
        for key in ("final_head_sha256", "sampling_fingerprint", "exposure", "training_metrics"):
            self.assertEqual(whole[key], resumed[key], key)
        completed = train_one(source_head(), entries, self.registration, **self.training_args("resumed"))
        self.assertEqual(resumed["checkpoint_sha256"], completed["checkpoint_sha256"])
        with self.assertRaises(ValueError):
            train_one(source_head(), entries, self.registration,
                      **self.training_args("resumed", learning_rate=0.002))

    def test_production_spec_preserves_all_predeclared_settings(self):
        root = Path(__file__).parent
        cpu = read_json(root / "execution_spec.json")
        with self.assertRaises(CacheBoundaryError):
            validate_spec(cpu)
        gpu = copy.deepcopy(cpu)
        gpu["gpu_execution_allowed"] = True
        validate_spec(gpu)
        gpu["head_training"]["positive_points_per_entry"] = 32
        with self.assertRaises(CacheBoundaryError):
            validate_spec(gpu)


if __name__ == "__main__":
    unittest.main(verbosity=2)
