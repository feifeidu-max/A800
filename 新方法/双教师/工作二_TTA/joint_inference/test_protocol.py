"""CPU-only protocol regressions; run with python -m unittest ...test_protocol.

These tests do not import/build a Pointcept model, run a GPU, or touch a server.
Native-transform/real-checkpoint equivalence is a separate integration check.
"""
import copy
import hashlib
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    from . import feature_io as fio
    from . import build_memory as bank
except ImportError:
    import feature_io as fio
    import build_memory as bank


def official_recipe():
    return dict(type="ScanNet200Dataset_TEST", test_mode=True,
                transform=[dict(type="CenterShift", apply_z=True), dict(type="NormalizeColor")],
                test_cfg=dict(
                    voxelize=dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="test",
                                  keys=("coord", "color", "normal"), return_grid_coord=True),
                    crop=dict(type="SphereCrop", point_max=102400, mode="all"),
                    post_transform=[dict(type="CenterShift", apply_z=False), dict(type="ToTensor"),
                                    dict(type="Collect", keys=("coord", "grid_coord", "index", "color"),
                                         feat_keys=("color", "normal"))],
                    aug_transform=[[dict(type="RandomRotateTargetAngle", angle=[0], axis="z",
                                         center=[0, 0, 0], p=1)]]))


class MockExtractor:
    """Small four-class scene fixture exercising the real memory builder."""
    num_base, num_classes, regis, shot, seed = 2, 4, 1, 5, 20261106
    class_names = ["base0", "base1", "novel0", "novel1"]
    raw_class_ids = [0, 1, 2, 3]
    checkpoint_sha256, config_sha256 = "c" * 64, "d" * 64
    source_sha256 = {"mock": "e" * 64}
    weight_path, config_path = Path("mock_regis1.pth"), Path("mock_cfg.py")

    def __init__(self, fail_after=None):
        self.fail_after, self.calls, self.hash_calls = fail_after, [], 0
        self.timings = {"model_load_s": 0.0}
        self.scenes = ["scene%04d_00" % i for i in range(40)]
        entries = []
        for c in range(2, 4):
            for i in range(5):
                entries.append(dict(scene=self.scenes[20 + 5 * (c - 2) + i],
                                    class_id=c, shot=5, regis=1))
        self.support_manifest = dict(entries=entries, path="mock_support.txt",
                                     sha256="f" * 64, entries_sha256=fio.sha256_json(entries))
        self.labels = np.repeat(np.arange(4, dtype=np.int32), 24)
        self.coord = np.column_stack((np.arange(96) * 0.025, np.zeros(96), np.zeros(96))).astype(np.float32)

    def list_scenes(self, split):
        if split != "train":
            raise AssertionError("builder tried to inspect validation scenes")
        return list(self.scenes)

    def load_base_labels(self, scene):
        return np.where(self.labels < self.num_base, self.labels, -1)

    def load_authorized_support_labels(self, scene, allowed_class_ids, allow_base=True):
        registered = {e["class_id"] for e in self.support_manifest["entries"] if e["scene"] == scene}
        if not set(allowed_class_ids).issubset(registered):
            raise AssertionError("unauthorized labels requested")
        allowed = set(allowed_class_ids) | (set(range(self.num_base)) if allow_base else set())
        return np.where(np.isin(self.labels, list(allowed)), self.labels, -1)

    def extract_scene(self, scene, split="train"):
        if split != "train":
            raise AssertionError("builder inferred a validation scene")
        if self.fail_after is not None and len(self.calls) == self.fail_after:
            raise RuntimeError("simulated interruption")
        self.calls.append(scene)
        # Deliberately permute rows to verify that labels follow point_id.
        ids = np.arange(len(self.labels), dtype=np.int64)[::-1]
        feat = np.zeros((len(ids), 256), dtype=np.float32)
        feat[:, 0] = ids
        return dict(coord=self.coord[ids], feat=feat, point_id=ids,
                    timings=dict(total_s=0.01), checks=dict(query_gt_loaded=False))

    def sha256_model(self):
        self.hash_calls += 1
        return "a" * 64


class ProtocolTests(unittest.TestCase):
    def test_unauthorized_novel_is_ignore_not_background(self):
        raw = np.asarray(list(fio.RAW_CLASS_IDS) + [-1, 199], dtype=np.int64)
        allowed = list(range(12)) + [14]
        masked = fio.mask_raw_labels(raw, allowed)
        np.testing.assert_array_equal(masked[:12], np.arange(12))
        self.assertEqual(masked[14], 14)
        unauthorized = [i for i in range(12, 57) if i != 14]
        self.assertTrue(np.all(masked[unauthorized] == -1))
        self.assertTrue(np.all(masked[-2:] == -1))
        for wrong in ([57], [-1], [12.0], [True]):
            with self.assertRaises(fio.ProtocolError):
                fio.mask_raw_labels(raw, wrong)

    def test_authorization_checked_before_raw_read(self):
        ex = fio.FrozenExtractor.__new__(fio.FrozenExtractor)
        ex.num_base, ex.raw_class_ids = 12, list(fio.RAW_CLASS_IDS)
        ex._support_classes = {"scene0000_00": {12}}
        ex._read_labels = mock.Mock(return_value=np.array([-1]))
        with self.assertRaises(fio.ProtocolError):
            ex.load_authorized_support_labels("scene0000_00", [13])
        ex._read_labels.assert_not_called()
        ex.load_authorized_support_labels("scene0000_00", [12], allow_base=False)
        self.assertEqual(ex._read_labels.call_args.args[2], {12})
        with self.assertRaises(fio.ProtocolError):
            ex.load_authorized_support_labels("scene0000_00", [0], allow_base=False)

    def test_query_model_input_rejects_gt_and_unknown_fields(self):
        good = dict(coord=np.zeros((2, 3)), grid_coord=np.zeros((2, 3)),
                    feat=np.zeros((2, 6)), offset=np.array([2]), index=np.arange(2))
        self.assertEqual(set(fio.query_model_input(good)), set(good))
        for name in ("segment", "origin_segment", "segment200", "instance", "label", "anchor_mask"):
            with self.assertRaises(fio.ProtocolError):
                fio.query_model_input(dict(good, **{name: np.array([12, 13])}))
        with self.assertRaises(fio.ProtocolError):
            fio.query_model_input({"coord": good["coord"]})

    def test_query_geometry_loader_does_not_read_labels(self):
        class FakeDefaultDataset:
            def __init__(self, **kwargs):
                self.data_list = self.get_data_list()
        module = types.ModuleType("pointcept.datasets.defaults")
        module.DefaultDataset = FakeDefaultDataset
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_path = root / "train" / "scene0000_00"
            scene_path.mkdir(parents=True)
            for name in ("coord", "color", "normal"):
                np.save(scene_path / (name + ".npy"), np.arange(12).reshape(4, 3))
            np.save(scene_path / "segment200.npy", np.array([1, 2, 3, 4]))
            ex = fio.FrozenExtractor.__new__(fio.FrozenExtractor)
            ex.data_root, ex._datasets = root, {}
            ex.cfg = types.SimpleNamespace(data=types.SimpleNamespace(test=official_recipe()))
            with mock.patch.dict("sys.modules", {"pointcept.datasets.defaults": module}):
                ds = ex._dataset("train")
                real_load = np.load
                read_paths = []
                def guarded_load(path, *args, **kwargs):
                    read_paths.append(str(path))
                    self.assertNotIn("segment", str(path))
                    return real_load(path, *args, **kwargs)
                with mock.patch.object(fio.np, "load", side_effect=guarded_load):
                    before = ds.get_data(0)
                    np.save(scene_path / "segment200.npy", np.array([54, 99, 80, 30]))
                    after = ds.get_data(0)
                for key in before:
                    np.testing.assert_array_equal(before[key], after[key])
                self.assertTrue(np.all(before["segment"] == -1))
                self.assertEqual(len(read_paths), 6)

    def test_recipe_rejects_label_dependent_transform(self):
        fio._validate_test_recipe(official_recipe())
        bad = official_recipe()
        bad["test_cfg"]["post_transform"][-1]["feat_keys"] = ("segment", "normal")
        with self.assertRaises(fio.ProtocolError):
            fio._validate_test_recipe(bad)
        bad = official_recipe()
        bad["transform"].append(dict(type="CropByLabel"))
        with self.assertRaises(fio.ProtocolError):
            fio._validate_test_recipe(bad)

    def test_manifest_rejects_shot_regis_class_and_scene(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sc200_regis_5_10.txt"
            lines = []
            for i, raw_class in enumerate(fio.RAW_CLASS_IDS[12:]):
                for shot in range(5):
                    lines.append("%d\ttrain/scene%04d_00" % (raw_class, 5 * i + shot))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            parsed = fio.parse_support_manifest(path, 5, 1)
            self.assertEqual(len(parsed["entries"]), 225)
            self.assertEqual(parsed["sha256"], fio.sha256_file(path))
            for shot, regis in ((1, 1), (5, 2)):
                with self.assertRaises(fio.ProtocolError):
                    fio.parse_support_manifest(path, shot, regis)
            for replacement in (
                lines[1:], ["23\ttrain/scene0000_00"] + lines[1:],
                [lines[1]] + lines[1:], [lines[0].replace("train/", "val/")] + lines[1:],
            ):
                path.write_text("\n".join(replacement), encoding="utf-8")
                with self.assertRaises(fio.ProtocolError):
                    fio.parse_support_manifest(path, 5, 1)

    def test_parent_grouping_is_not_chunk_split(self):
        self.assertEqual(fio.parent_scene("train/abc123_chunk_004"), "abc123")
        self.assertEqual(fio.parent_scene("abc123__chunk7"), "abc123")
        self.assertEqual(fio.parent_scene("scene0000_01"), "scene0000_01")
        with self.assertRaises(fio.ProtocolError):
            fio.assert_scene_disjoint(["abc123_chunk_004"], ["abc123_chunk_009"])
        fio.assert_scene_disjoint(["abc123_chunk_004"], ["xyz_chunk1"])

    def test_sha_and_seed_stability(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bytes"
            path.write_bytes(b"abc")
            self.assertEqual(fio.sha256_file(path), hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(fio.sha256_json({"a": 1, "b": 2}), fio.sha256_json({"b": 2, "a": 1}))
        self.assertEqual(fio.stable_seed(3, "train", "scene"), fio.stable_seed(3, "train", "scene"))
        self.assertNotEqual(fio.stable_seed(3, "train", "scene"), fio.stable_seed(4, "train", "scene"))

    def test_fragment_sum_and_rawpoint_inverse(self):
        acc = fio.FragmentAccumulator(3, 2, feature_dim=2)
        acc.add(np.array([2, 0]), np.array([[0.2, 0.8], [0.9, 0.1]]),
                np.array([[20, 21], [0, 1]]))
        acc.add(np.array([1, 2]), np.array([[0.7, 0.3], [0.4, 0.6]]),
                np.array([[10, 11], [22, 23]]))
        prob, feat = acc.finish(np.array([2, 0, 1, 2]), raw_count=4)
        np.testing.assert_allclose(prob, [[0.3, 0.7], [0.9, 0.1], [0.7, 0.3], [0.3, 0.7]])
        np.testing.assert_allclose(feat, [[21, 22], [0, 1], [10, 11], [21, 22]])
        np.testing.assert_array_equal(prob.argmax(1), [1, 0, 0, 1])
        with self.assertRaises(fio.ProtocolError):
            fio.restore_raw(np.zeros((3, 2)), np.array([3]), 1)
        with self.assertRaises(fio.ProtocolError):
            fio.restore_raw(np.zeros((3, 2)), None, 4)
        with self.assertRaises(fio.ProtocolError):
            fio.FragmentAccumulator(3, 2).finish()

    def test_patch_budget_preserves_each_shot(self):
        budget = bank.patch_budget(["a", "b", "c", "d", "e"], 42, 12)
        self.assertEqual(sum(budget.values()), 8)
        self.assertEqual(sorted(budget.values()), [1, 1, 2, 2, 2])
        with self.assertRaises(fio.ProtocolError):
            bank.patch_budget([str(i) for i in range(9)], 42, 12)

    def test_patch_nodes_cover_radius_and_no_padding(self):
        coord = np.column_stack((np.linspace(0, 0.49, 1000), np.zeros(1000), np.zeros(1000))).astype(np.float32)
        patches = bank.select_local_patches(coord, np.arange(1000), 1, seed=13)
        self.assertEqual(len(patches[0]), 16)
        self.assertGreater(float(np.ptp(coord[patches[0], 0])), 0.45)
        repeat = bank.select_local_patches(coord, np.arange(1000), 1, seed=13)
        np.testing.assert_array_equal(patches[0], repeat[0])
        singleton = bank.select_local_patches(coord[:1], np.array([99]), 8, seed=13)
        self.assertEqual(len(singleton), 1)
        self.assertEqual(len(singleton[0]), 1)

    def test_train_only_selection_and_scene_disjoint(self):
        ex = MockExtractor()
        novel = [e["scene"] for e in ex.support_manifest["entries"]]
        selected = bank.select_base_and_dev(ex, novel, ex.seed)
        self.assertEqual(len(selected["dev_scenes"]), 12)
        self.assertTrue(all(1 <= len(v) <= 2 for v in selected["base_by_class"].values()))
        fio.assert_scene_disjoint(novel + selected["base_scenes"], selected["dev_scenes"])
        self.assertFalse(selected["dev_is_encoder_unseen"])

    def test_resumable_memory_checks_point_ids_and_skips_completed_gpu_tasks(self):
        with tempfile.TemporaryDirectory() as temp:
            interrupted = MockExtractor(fail_after=2)
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                bank.build_memory(interrupted, temp)
            completed_before = set(interrupted.calls)
            self.assertEqual(len(completed_before), 2)
            # Simulate a crash in the narrow shard-rename/state-commit interval.
            state_path = Path(temp) / "build_state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["completed"].pop(interrupted.calls[-1])
            bank.atomic_json(state_path, state)
            resumed = MockExtractor()
            manifest = bank.build_memory(resumed, temp)
            self.assertFalse(completed_before & set(resumed.calls))
            memory = bank.read_npz(Path(temp) / "memory.npz")
            self.assertEqual(set(memory), set(bank.MEMORY_FIELDS))
            self.assertEqual(memory["patch"].dtype, np.int32)
            np.testing.assert_array_equal(memory["label"], resumed.labels[memory["point_id"]])
            np.testing.assert_array_equal(memory["feat"][:, 0], memory["point_id"])
            self.assertTrue(manifest["every_registered_scene_represented"])
            self.assertEqual(manifest["model_sha256_before"], manifest["model_sha256_after"])
            self.assertEqual(manifest["memory_sha256"], fio.sha256_file(Path(temp) / "memory.npz"))
            self.assertEqual(len(manifest["dev_scenes"]), 12)
            complete = MockExtractor()
            bank.build_memory(complete, temp)
            self.assertFalse(complete.calls)
            self.assertEqual(complete.hash_calls, 0)
            # Reusing an out-dir with another checkpoint must fail before any model load.
            wrong = MockExtractor()
            wrong.checkpoint_sha256 = "0" * 64
            with self.assertRaises(fio.ProtocolError):
                bank.build_memory(wrong, temp)
            self.assertEqual(wrong.hash_calls, 0)

    def test_output_lock_prevents_concurrent_builder(self):
        with tempfile.TemporaryDirectory() as temp:
            with bank._output_lock(temp):
                with self.assertRaises(fio.ProtocolError):
                    with bank._output_lock(temp):
                        pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
