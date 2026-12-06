"""CPU-only D1 semantic tests. Run: python -B test_coverage_memory.py -v.

Temporary fixtures never use Torch, a server, or the real dataset/checkpoint.
"""
import copy
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    from . import coverage_memory as cm
except ImportError:
    import coverage_memory as cm


class FakeExtractor:
    """Permuted raw rows; repeated IDs across scenes must not mix their labels."""
    def __init__(self, fixture):
        self.fixture = fixture
        self.root = fixture.root
        self.config_path, self.weight_path = fixture.config, fixture.weight
        old = fixture.manifest
        for key in ("checkpoint_sha256", "config_sha256", "source_sha256", "class_names",
                    "num_classes", "num_base", "shot", "regis", "seed"):
            setattr(self, key, copy.deepcopy(old[key]))
        self.raw_class_ids = [8, 9, 10]
        self.support_manifest = copy.deepcopy(old["registration"])
        self.calls, self.hash_calls, self.label_reads = [], 0, []
        self.fail_scene, self.change_model = None, False
        self.after_extract = None

    def load_authorized_support_labels(self, scene, allowed_class_ids, allow_base=True):
        self.label_reads.append(scene)
        registered = {e["class_id"] for e in self.support_manifest["entries"] if e["scene"] == scene}
        if not set(allowed_class_ids).issubset(registered) or not allow_base:
            raise AssertionError("unexpected label permission")
        allowed = set(range(self.num_base)) | set(allowed_class_ids)
        labels = self.fixture.labels[scene]
        return np.where(np.isin(labels, list(allowed)), labels, -1)

    def sha256_model(self):
        self.hash_calls += 1
        return ("b" if self.change_model and self.calls else "a") * 64

    def extract_scene(self, scene, split="train"):
        if split != "train":
            raise AssertionError("query/dev access")
        if scene == self.fail_scene:
            raise RuntimeError("interrupted before forward")
        self.calls.append(scene)
        ids = np.array([6, 2, 0, 7, 3, 1, 5, 4], dtype=np.int64)
        if self.after_extract:
            self.after_extract(scene)
        return dict(coord=self.fixture.coords[scene][ids], feat=self.fixture.features[scene][ids],
                    point_id=ids, timings=dict(total_s=0.01),
                    checks=dict(query_gt_loaded=False, same_forward=True, point_id_is_raw_row=True))


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.old = self.root / "old"
        self.out = self.root / "new"
        self.old.mkdir()
        self.config, self.weight = (self.root / name for name in ("cfg.py", "regis1.pth"))
        code_dir = self.root / "old_code"
        code_dir.mkdir()
        self.code = code_dir / "feature_io.py"
        self.config.write_bytes(b"frozen config")
        self.weight.write_bytes(b"frozen checkpoint")
        self.code.write_bytes(b"CONSTANT = 23\n")
        registration_path = self.root / "registration.txt"
        registration_path.write_bytes(b"frozen registered support")
        (self.root / "source.py").write_bytes(b"frozen model source")
        self.scenes = ["scene0001_00", "scene0001_01", "scene0002_00"]
        a, b, c = self.scenes
        self.labels = {
            a: np.array([0, 1, 0, 1, -1, 0, 1, -1], dtype=np.int32),
            b: np.array([2, 0, 2, 0, -1, 2, 0, -1], dtype=np.int32),
            c: np.array([1, 2, 1, 2, -1, 1, 2, -1], dtype=np.int32),
        }
        rng = np.random.RandomState(11)
        self.features = {s: rng.randn(8, 256).astype(np.float32) * 2 for s in self.scenes}
        self.coords = {s: np.arange(24, dtype=np.float32).reshape(8, 3) + i for i, s in enumerate(self.scenes)}
        selections = {a: [(0, 0), (2, 0), (0, 0), (1, 1)],
                      b: [(1, 0), (0, 2), (2, 2), (0, 2)],
                      c: [(0, 1), (2, 1), (1, 2)]}
        blocks = []
        for i, s in enumerate(self.scenes):
            pairs = selections[s]
            ids = np.array([p for p, _ in pairs], dtype=np.int64)
            labels = np.array([c for _, c in pairs], dtype=np.int32)
            # Old features differ deliberately: all new banks must use shared fresh values.
            blocks.append(dict(coord=self.coords[s][ids], feat=self.features[s][ids] + np.float32(0.25),
                               scene=np.full(len(ids), s), label=labels, point_id=ids,
                               patch=np.arange(len(ids), dtype=np.int32) + i * 10))
        self.memory = {k: np.concatenate([b[k] for b in blocks]) for k in cm.FIELDS}
        cm.atomic_npz(self.old / "memory.npz", self.memory)
        entries = [dict(scene=s, class_id=2, shot=2, regis=1) for s in (b, c)]
        registration = dict(path=str(registration_path), shot=2, regis=1, entries=entries,
                            sha256=cm.sha256_file(registration_path), entries_sha256=cm.sha256_json(entries))
        quotas = cm.unique_budgets(cm.deduplicate_memory(self.memory))
        self.manifest = dict(
            format_version=1, dataset="ScanNet200", seed=20261106, regis=1, shot=2,
            checkpoint_sha256=cm.sha256_file(self.weight), config_sha256=cm.sha256_file(self.config),
            feature_io_sha256=cm.sha256_file(self.code), build_memory_sha256="d" * 64,
            source_sha256={"source.py": cm.sha256_file(self.root / "source.py")},
            class_names=["base0", "base1", "novel0"], num_classes=3, num_base=2,
            classes=[dict(class_id=i, name=n, raw_class_id=8+i, is_base=i < 2)
                     for i, n in enumerate(["base0", "base1", "novel0"])],
            registration=registration, registration_sha256=registration["sha256"],
            registration_entries_sha256=registration["entries_sha256"],
            selection=dict(base_by_class={"0": [a, b], "1": [a, c]}),
            memory_scenes=self.scenes, nodes=len(self.memory["label"]),
            class_scene_patch_budgets={str(i): {s: 1 for s, qs in quotas.items() if str(i) in qs}
                                      for i in range(3)},
            authorized_labels={s: dict(raw_points=8,
                masked_labels_sha256=__import__("hashlib").sha256(labels.astype("<i4").tobytes()).hexdigest(),
                authorized_class_point_counts={c: int(np.count_nonzero(labels == int(c))) for c in quotas[s]})
                for s, labels in self.labels.items()},
            all_classes_covered=True, query_gt_used=False, budget=dict(max_patches_per_class=8),
            model_sha256_before="a" * 64, model_sha256_after="a" * 64,
            feature_space=dict(dimension=256, normalization="none"),
            memory_sha256=cm.sha256_file(self.old / "memory.npz"))
        self.commit_manifest()
        self.extractor = FakeExtractor(self)

    def commit_manifest(self):
        self.manifest["identity_sha256"] = cm.sha256_json({k: self.manifest[k] for k in cm.OLD_IDENTITY_FIELDS})
        cm.atomic_json(self.old / "manifest.json", self.manifest)

    def build(self, **kwargs):
        factory = mock.Mock(return_value=self.extractor)
        module = types.SimpleNamespace(FrozenExtractor=factory)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}), \
                mock.patch.object(cm, "load_frozen_module", return_value=module):
            return cm.build_memories(str(self.config), str(self.weight), str(self.old),
                                     str(self.out), str(self.code), **kwargs)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fx = Fixture(self.temp.name)

    def test_dedup_exact_scene_and_class_budgets_preserve_values(self):
        _, original, control, budgets = cm.load_old_bank(self.fx.old)
        self.assertEqual(len(original["label"]), 11)
        self.assertEqual(len(control["label"]), 9)
        a, b, c = self.fx.scenes
        self.assertEqual(budgets, {a: {"0": 2, "1": 1}, b: {"0": 1, "2": 2}, c: {"1": 2, "2": 1}})
        for cls in range(3):
            self.assertEqual(sum(qs.get(str(cls), 0) for qs in budgets.values()), 3)
        for row in range(len(control["label"])):
            found = (original["scene"] == control["scene"][row]) & (original["point_id"] == control["point_id"][row])
            found &= original["label"] == control["label"][row]
            first = np.flatnonzero(found)[0]
            for field in cm.FIELDS:
                np.testing.assert_array_equal(control[field][row], original[field][first])
        self.assertEqual(cm.physical_scene(a), cm.physical_scene(b))
        self.assertNotEqual(cm.physical_scene(b), cm.physical_scene(c))

    def test_same_scene_point_different_class_not_collapsed_or_remapped(self):
        arrays = {k: v[:2].copy() for k, v in self.fx.memory.items()}
        arrays["point_id"][:] = 0
        arrays["label"][:] = [0, 1]
        unique = cm.deduplicate_memory(arrays)
        self.assertEqual(len(unique["label"]), 2)
        self.assertEqual(cm.unique_budgets(unique), {self.fx.scenes[0]: {"0": 1, "1": 1}})
        with self.assertRaisesRegex(cm.ProtocolError, "authorized class label"):
            cm.verify_point_labels(unique, self.fx.labels[self.fx.scenes[0]], self.fx.scenes[0])

    def test_feature_fps_real_independent_ties_and_row_order(self):
        features = np.array([[2, 0], [0, 3], [-4, 0], [0, -5]], dtype=np.float32)
        ids = np.array([40, 10, 30, 20])
        before = features.copy()
        picked = cm.select_feature_fps(features, ids, 4)
        np.testing.assert_array_equal(ids[picked], [10, 20, 30, 40])
        np.testing.assert_array_equal(features, before)
        for seed in (20261106, 20261107):
            permutation = np.random.RandomState(seed).permutation(4)
            sampled = cm.select_feature_fps(features[permutation], ids[permutation], 4)
            np.testing.assert_array_equal(ids[permutation][sampled], [10, 20, 30, 40])
        identical = np.zeros((4, 3), dtype=np.float32)
        np.testing.assert_array_equal(ids[cm.select_feature_fps(identical, ids, 4)], [10, 20, 30, 40])
        with self.assertRaises(cm.ProtocolError):
            cm.select_feature_fps(features, ids, 5)
        with self.assertRaises(cm.ProtocolError):
            cm.select_feature_fps(features, np.array([1, 1, 2, 3]), 2)

    def test_fps_start_is_nearest_mean_real_point(self):
        features = np.array([[10, 0], [20, 0], [0, 1]], dtype=np.float32)
        ids = np.array([7, 2, 0])
        picked = cm.select_feature_fps(features, ids, 2)
        np.testing.assert_array_equal(ids[picked], [2, 0])

    def test_ignore_remains_ignore_and_cannot_supply_quota(self):
        scene = self.fx.scenes[0]
        old = self.fx.manifest
        quotas = {"0": 2, "1": 1}
        before = self.fx.labels[scene].copy()
        masked = cm.load_masked_labels(self.fx.extractor, old, scene, quotas)
        np.testing.assert_array_equal(masked[[4, 7]], [-1, -1])
        np.testing.assert_array_equal(self.fx.labels[scene], before)
        # Even attractive ignored points must never enter either class's pool.
        self.fx.features[scene][[4, 7]] = 999
        extracted = self.fx.extractor.extract_scene(scene)
        control = cm._take_scene(cm.deduplicate_memory(self.fx.memory), scene)
        banks = cm.build_scene_memories(scene, extracted, masked, control,
            cm._take_scene(self.fx.memory, scene), quotas, {(scene, "0"): 0, (scene, "1"): 1})
        self.assertTrue(set(banks["coverage"]["point_id"]).isdisjoint({4, 7}))
        with self.assertRaises(cm.ProtocolError):
            cm.build_scene_memories(scene, extracted, masked, control,
                cm._take_scene(self.fx.memory, scene), {"0": 4, "1": 1}, {(scene, "0"): 0, (scene, "1"): 1})
        self.fx.labels[scene][0] = -1
        with self.assertRaisesRegex(cm.ProtocolError, "masked labels changed"):
            cm.load_masked_labels(self.fx.extractor, old, scene, quotas)

    def test_three_banks_share_forward_exact_raw_mapping_and_old_unchanged(self):
        original_hashes = {p.name: cm.sha256_file(p) for p in self.fx.old.iterdir()}
        result = self.fx.build()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.fx.extractor.calls, self.fx.scenes)
        self.assertTrue(result["model_unchanged"])
        self.assertEqual(result["control_nodes"], result["coverage_nodes"])
        self.assertEqual((result["legacy_occurrences"], result["legacy_unique_nodes"]), (11, 9))
        self.assertGreater(result["old_vs_fresh_control"]["max_abs"], 0.2)
        for kind in cm.BANKS:
            path = self.fx.out / (kind + "_memory.npz")
            self.assertEqual(cm.sha256_file(path), result[kind + "_memory_sha256"])
            memory = cm.read_npz(path)
            self.assertEqual(cm.unique_budgets(memory), result["scene_class_unique_budgets"])
            for s, p, c, f, xyz in zip(memory["scene"], memory["point_id"], memory["label"], memory["feat"], memory["coord"]):
                self.assertEqual(c, self.fx.labels[s][p])
                np.testing.assert_array_equal(f, self.fx.features[s][p])
                np.testing.assert_array_equal(xyz, self.fx.coords[s][p])
            if kind == "legacy":
                for key in cm.FIELDS:
                    if key != "feat":
                        np.testing.assert_array_equal(memory[key], self.fx.memory[key])
            elif kind == "coverage":
                for patch in np.unique(memory["patch"]):
                    mask = memory["patch"] == patch
                    self.assertEqual(len(set(memory["scene"][mask])), 1)
                    self.assertEqual(len(set(memory["label"][mask])), 1)
        self.assertEqual({p.name: cm.sha256_file(p) for p in self.fx.old.iterdir()}, original_hashes)
        hash_calls = self.fx.extractor.hash_calls
        result2 = self.fx.build()
        self.assertEqual(result, result2)
        self.assertEqual(self.fx.extractor.calls, self.fx.scenes)
        self.assertEqual(self.fx.extractor.hash_calls, hash_calls)
        self.assertEqual(cm.read_json(self.fx.out / "progress.json")["phase"], "already_complete")

    def test_hash_mismatch_refused_before_model(self):
        for path in (self.fx.code, self.fx.config, self.fx.weight, self.fx.old / "memory.npz"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"tampered")
                try:
                    with self.assertRaisesRegex(cm.ProtocolError, "SHA256 mismatch"):
                        self.fx.build()
                    self.assertEqual(self.fx.extractor.calls, [])
                    self.assertEqual(self.fx.extractor.hash_calls, 0)
                finally:
                    path.write_bytes(original)
        self.assertEqual(cm.read_json(self.fx.out / "run.json")["status"], "failed")
        with self.assertRaisesRegex(cm.ProtocolError, "feature_io SHA256 mismatch"):
            cm.load_frozen_module(self.fx.code, "0" * 64)
        module = cm.load_frozen_module(self.fx.code, self.fx.manifest["feature_io_sha256"])
        self.assertEqual(module.CONSTANT, 23)
        self.assertFalse((self.fx.root / "__pycache__").exists())

    def test_checkpoint_or_model_mutation_fails(self):
        self.fx.extractor.change_model = True
        with self.assertRaisesRegex(cm.ProtocolError, "parameters/buffers changed"):
            self.fx.build()
        self.assertFalse((self.fx.out / "manifest.json").exists())
        self.assertEqual(cm.read_json(self.fx.out / "run.json")["status"], "failed")
        self.assertEqual(self.fx.extractor.calls, self.fx.scenes[:1])

    def test_checkpoint_change_during_forward_is_rejected(self):
        self.fx.extractor.after_extract = lambda scene: self.fx.weight.write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(cm.ProtocolError, "SHA256 mismatch"):
            self.fx.build()
        self.assertFalse((self.fx.out / "manifest.json").exists())
        self.assertFalse(cm.read_json(self.fx.out / "run.json")["inputs_unchanged"])

    def test_resume_and_orphan_atomic_shard_do_not_repeat_forward(self):
        self.fx.extractor.fail_scene = self.fx.scenes[1]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.fx.build()
        self.assertEqual(self.fx.extractor.calls, self.fx.scenes[:1])
        state = cm.read_json(self.fx.out / "run.json")
        state["completed"] = {}  # Crash after shard rename but before journal commit.
        cm.atomic_json(self.fx.out / "run.json", state)
        self.fx.extractor.fail_scene = None
        self.fx.build()
        self.assertEqual(self.fx.extractor.calls, self.fx.scenes)
        self.assertEqual(cm.read_json(self.fx.out / "progress.json")["completed_scenes"], 3)

    def test_budget_preserves_scene_stops_next_and_does_not_reset_on_retry(self):
        clock = [0.0]
        self.fx.extractor.after_extract = lambda scene: clock.__setitem__(0, clock[0] + 11.0)
        with mock.patch.object(cm.time, "monotonic", side_effect=lambda: clock[0]):
            with self.assertRaises(cm.BudgetExhausted):
                self.fx.build(wall_budget_seconds=10)
            self.assertEqual(self.fx.extractor.calls, self.fx.scenes[:1])
            state = cm.read_json(self.fx.out / "run.json")
            progress = cm.read_json(self.fx.out / "progress.json")
            self.assertEqual(state["status"], "budget_exhausted")
            self.assertEqual(progress["status"], "budget_exhausted")
            self.assertEqual((progress["index"], progress["total"], progress["scene"]), (1, 3, self.fx.scenes[0]))
            self.assertEqual(len(state["completed"]), 1)
            self.assertTrue((self.fx.out / "scene_shards" / (self.fx.scenes[0] + ".npz")).exists())
            self.assertFalse((self.fx.out / "manifest.json").exists())
            with self.assertRaises(cm.BudgetExhausted):
                self.fx.build(wall_budget_seconds=10)
            self.assertEqual(self.fx.extractor.calls, self.fx.scenes[:1])
            self.fx.extractor.after_extract = None
            self.fx.build(wall_budget_seconds=100)
        self.assertEqual(self.fx.extractor.calls, self.fx.scenes)

    def test_old_output_and_wrong_gpu_are_rejected(self):
        self.fx.out = self.fx.old
        with self.assertRaises(cm.ProtocolError):
            self.fx.build()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,7"}):
            with self.assertRaisesRegex(cm.ProtocolError, "CUDA_VISIBLE_DEVICES=7"):
                cm.build_memories(self.fx.config, self.fx.weight, self.fx.old,
                                  self.fx.root / "new", self.fx.code)
        self.assertFalse((self.fx.old / ".coverage_memory.lock").exists())


if __name__ == "__main__":
    unittest.main()
