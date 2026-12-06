"""CPU-only isolated tests: python -I -B -X utf8 test_strict_datasets.py."""

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Registry:
    def __init__(self):
        self.items = {}

    def register_module(self):
        def register(cls):
            self.items[cls.__name__] = cls
            return cls
        return register


class DefaultDataset:
    def __init__(self, split, data_root, transform, test_mode, test_cfg,
                 cache, ignore_index, loop):
        self.split, self.data_root, self.loop = split, data_root, loop
        self.transform = types.SimpleNamespace(transforms=transform or [])
        self.data_list = self.get_data_list()

    def __len__(self):
        return len(self.data_list) * self.loop

    def __getitem__(self, index):
        return self.prepare_train_data(index)


def load_dataset_module():
    registry = Registry()
    for name in ("pointcept", "pointcept.datasets"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    builder = types.ModuleType("pointcept.datasets.builder")
    builder.DATASETS = registry
    defaults = types.ModuleType("pointcept.datasets.defaults")
    defaults.DefaultDataset = DefaultDataset
    sys.modules[builder.__name__] = builder
    sys.modules[defaults.__name__] = defaults
    name = "pointcept.datasets.strict_datasets"
    spec = importlib.util.spec_from_file_location(name, HERE / "strict_datasets.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, registry


strict, registry = load_dataset_module()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def save_array(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), value, allow_pickle=False)


class Fixture:
    def __init__(self, folder, dataset="sc200"):
        self.root = Path(folder) / "adapter"
        self.geom = Path(folder) / "geometry"
        self.root.mkdir()
        self.geom.mkdir()
        self.dataset = dataset
        self.prefix = "train" if dataset == "sc200" else "train_grid1mm_chunk6x6_stride3x3"
        self.registration = dataset + "_k1_r2"
        self.support_hash = "a" * 64
        self.base_rel = self.prefix + "/base"
        self.support_rel = [self.prefix + "/support%d" % i for i in range(3)]
        self.coords = np.array([[-4, -4, 0], [4, 4, 0], [0, 0, 1],
                                [0.5, 0.5, 2], [-0.5, -0.5, 2]], dtype=np.float32)
        for source, rel in enumerate([self.base_rel] + self.support_rel):
            directory = self.geom / rel
            ids = np.arange(len(self.coords), dtype=np.float32)
            color = np.stack([ids + 100 * source, ids + 10, ids + 20], axis=1)
            normal = np.stack([ids + 30, ids + 40, ids + 50], axis=1)
            save_array(directory / "coord.npy", self.coords + [0, 0, source])
            save_array(directory / "color.npy", color)
            save_array(directory / "normal.npy", normal)
            # These are deliberately forbidden raw GT files, never inputs to the reader.
            save_array(directory / "segment200.npy", np.arange(5, dtype=np.int32) + 70)
            save_array(directory / "segment.npy", np.arange(5, dtype=np.int32) + 80)
        self.base = np.array([0, -1, 11, -1, -1], dtype=np.int32)
        save_array(self.root / "labels/base.npy", self.base)
        base_record = dict(path="labels/base.npy", n_points=5,
                           coord_sha256=digest(self.geom / self.base_rel / "coord.npy"),
                           sha256=digest(self.root / "labels/base.npy"),
                           scene="base", relative_chunk=None if dataset == "sc200" else self.base_rel)
        self.masks = []
        records = []
        for i, rel in enumerate(self.support_rel):
            mask = np.array([False, False, True, False, False], dtype=np.bool_)
            self.masks.append(mask)
            mask_path = "masks/m%d.npy" % i
            save_array(self.root / mask_path, mask)
            records.append(dict(raw_id=100 + i, basefirst_id=12 + i, relative_path=rel,
                                mask_path=mask_path, line=i + 1, n_points=5,
                                positive_count=1, mask_sha256=digest(self.root / mask_path),
                                coord_sha256=digest(self.geom / rel / "coord.npy"),
                                scene="support%d" % i, relative_chunk=None if dataset == "sc200" else rel))
        self.reg = dict(schema="pdcat_budget_registration_v1", dataset=dataset,
                        shot=1, fold=2, support_sha256=self.support_hash, records=records)
        bases = ["base%d" % i for i in range(12)]
        novels = ["novel%d" % i for i in range(3)]
        self.adapter = dict(schema="pdcat_budget_adapter_v1", datasets={dataset: dict(
            original_geometry_root=str(self.geom.resolve()), classes=bases + novels,
            base_names=bases, novel_names=novels,
            raw_id_to_basefirst={str(100 + i): 12 + i for i in range(3)},
            geometry_filenames=dict(coord="coord.npy", color="color.npy", normal="normal.npy"),
            allowed_train_prefixes=[self.prefix], base_labels={self.base_rel: base_record})},
            registrations={self.registration: dict(path="registrations/r.json", dataset=dataset,
                            shot=1, fold=2, support_sha256=self.support_hash, sha256="")})
        self.flush()

    @property
    def spec(self):
        return self.adapter["datasets"][self.dataset]

    def flush(self):
        write_json(self.root / "registrations/r.json", self.reg)
        self.adapter["registrations"][self.registration]["sha256"] = digest(self.root / "registrations/r.json")
        write_json(self.root / "adapter.json", self.adapter)

    def kwargs(self):
        return dict(adapter_root=str(self.root), dataset=self.dataset,
                    registration=self.registration, split=self.prefix, k_shot=1, seed=20)

    def plan(self, samples=None, epoch=4):
        if samples is None:
            samples = [[0, 1, 2]]
        write_json(self.root / "plan.json", dict(schema="pdcat_support_plan_v1",
                                                  epoch=epoch, samples=samples))
        return "plan.json"

    def bank(self):
        root = self.root / "bank"
        root.mkdir()
        labels = np.array([14, 13, 14, -1, 12], dtype=np.int32)
        confidence = np.array([0.8, 0.9, 0.9, 0.1, 0.6], dtype=np.float32)
        np.savez(str(root / "base.npz"), segment=labels, confidence=confidence)
        base = self.spec["base_labels"][self.base_rel]
        manifest = dict(schema="pdcat_budget_anchor_bank_v1", complete=True,
                        adapter_sha256=digest(self.root / "adapter.json"),
                        dataset=self.dataset, registration=self.registration, shot=1, fold=2,
                        support_sha256=self.support_hash, records={self.base_rel: dict(
                            path="base.npz", sha256=digest(root / "base.npz"),
                            n_points=5, coord_sha256=base["coord_sha256"], base_sha256=base["sha256"])})
        write_json(root / "manifest.json", manifest)
        return manifest

    def instance_evidence(self):
        root = self.root.parent / "instance_evidence"
        root.mkdir()
        records = {}
        for source, rel in enumerate([self.base_rel] + self.support_rel):
            ids = np.arange(5, dtype=np.int16)
            labels = ((ids + source * 3) % len(self.spec["classes"])).astype(np.int16)
            confidence = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
            valid = (ids % 2 == 0)
            path = "source%d.npz" % source
            np.savez(str(root / path), instance_label=labels,
                     instance_conf=confidence, instance_valid=valid)
            records[rel] = dict(path=path, sha256=digest(root / path), n_points=5,
                                coord_sha256=digest(self.geom / rel / "coord.npy"),
                                valid_count=int(valid.sum()))
        manifest = dict(schema="pdcat_instance_evidence_v1", complete=True,
                        adapter_sha256=digest(self.root / "adapter.json"), dataset=self.dataset,
                        registration=self.registration, shot=1, fold=2,
                        support_sha256=self.support_hash, classes=self.spec["classes"], records=records)
        write_json(root / "manifest.json", manifest)
        return root, manifest


class StrictTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.f = Fixture(self.tmp.name)

    def support(self, **kwargs):
        return strict.PDCATStrictSupportDataset(**dict(self.f.kwargs(), **kwargs))

    def train(self, **kwargs):
        return strict.PDCATStrictTrainDataset(**dict(self.f.kwargs(), **kwargs))

    def assert_no_raw_open(self):
        original = Path.open
        accesses = []
        geom = self.f.geom.resolve()

        def checked(path, *args, **kwargs):
            resolved = path.resolve()
            if geom in resolved.parents:
                accesses.append(resolved)
                if resolved.name not in ("coord.npy", "color.npy", "normal.npy"):
                    raise AssertionError("raw GT accessed: %s" % resolved)
            return original(path, *args, **kwargs)
        return accesses, mock.patch.object(Path, "open", checked)

    def test_registry_and_support_unknown_only_selected_geometry(self):
        self.assertIs(registry.items["PDCATStrictSupportDataset"], strict.PDCATStrictSupportDataset)
        self.assertIs(registry.items["PDCATStrictTrainDataset"], strict.PDCATStrictTrainDataset)
        ds = self.support()
        accesses, guard = self.assert_no_raw_open()
        with guard:
            data = ds.get_data(0)
        np.testing.assert_array_equal(data["segment"], [-1, -1, 12, -1, -1])
        np.testing.assert_array_equal(data["ext_source_kind"], [0, 0, 2, 0, 0])
        np.testing.assert_array_equal(data["ext_point_id"], np.arange(5))
        self.assertEqual({p.parent.name for p in accesses}, {"support0"})
        self.assertEqual(len(ds.base_class_names), 12)
        self.assertEqual(ds.novel_class_names, ["novel0", "novel1", "novel2"])
        self.assertEqual(ds.source_table[int(data["ext_source_id"][0])]["point_offset"], 5)

    def test_raw_novel_file_changes_do_not_affect_train_output(self):
        ds = self.train(support_plan=self.f.plan())
        accesses, guard = self.assert_no_raw_open()
        random.seed(23)
        np.random.seed(23)
        with guard:
            before = ds.get_data(0)
        for rel in [self.f.base_rel] + self.f.support_rel:
            save_array(self.f.geom / rel / "segment200.npy", np.full(5, 9999))
            save_array(self.f.geom / rel / "segment.npy", np.full(5, 12345))
        random.seed(23)
        np.random.seed(23)
        with guard:
            after = ds.get_data(0)
        for key in before:
            if isinstance(before[key], np.ndarray):
                np.testing.assert_array_equal(before[key], after[key], err_msg=key)
            else:
                self.assertEqual(before[key], after[key])
        self.assertTrue(accesses)
        self.assertEqual(len(before["coord"]), 14)
        self.assertTrue(np.all(before["mask"][:5] == 1))
        self.assertTrue(np.all(before["mask"][5:] == 0))
        self.assertTrue(np.any(before["segment"][5:] == -1))
        np.testing.assert_array_equal(before["ext_epoch"], np.full(14, 4))
        for i in range(len(before["coord"])):
            sid, pid = int(before["ext_source_id"][i]), int(before["ext_point_id"][i])
            entry = ds.source_table[sid]
            source = 0 if entry["kind"] == "base" else entry["record_index"] + 1
            self.assertEqual(before["color"][i, 0], 100 * source + pid)
            self.assertEqual(before["normal"][i, 0], 30 + pid)
            self.assertEqual(entry["point_offset"] + pid, 5 * sid + pid)
            expected = self.f.base[pid] if source == 0 else (11 + source if pid == 2 else -1)
            self.assertEqual(before["segment"][i], expected)

    def test_scpp_and_split_filter(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        f = Fixture(tmp.name, "scpp")
        f.spec["allowed_train_prefixes"].insert(0, "train")
        whole = dict(f.spec["base_labels"][f.base_rel])
        whole.update(scene="whole", relative_chunk=None)
        f.spec["base_labels"]["train/whole"] = whole
        f.flush()
        ds = strict.PDCATStrictTrainDataset(**f.kwargs(), nb_mix_blks=1)
        self.assertEqual(ds.data_list, [f.base_rel])
        with self.assertRaisesRegex(ValueError, "chunktrain split"):
            strict.PDCATStrictTrainDataset(**dict(f.kwargs(), split="train"))
        strict.PDCATStrictSupportDataset(**dict(f.kwargs(), split="train"))
        with self.assertRaisesRegex(ValueError, "split"):
            strict.PDCATStrictTrainDataset(**dict(f.kwargs(), split="val"))
        self.assertEqual(ds.get_data(0)["segment"][0], 0)

    def test_manifest_can_list_but_never_reads_other_splits(self):
        other = dict(self.f.spec["base_labels"][self.f.base_rel])
        other.update(scene="other", relative_chunk="other")
        self.f.spec["base_labels"]["val/other"] = other
        self.f.flush()
        ds = self.train(nb_mix_blks=0)
        self.assertEqual(ds.data_list, [self.f.base_rel])
        accesses, guard = self.assert_no_raw_open()
        with guard:
            ds.get_data(0)
        self.assertTrue(accesses)
        self.assertTrue(all("val" not in p.parts for p in accesses))
        with self.assertRaisesRegex(ValueError, "split"):
            self.train(split="val", nb_mix_blks=0)

    def test_lengths_and_label_range_rejected(self):
        save_array(self.f.geom / self.f.base_rel / "color.npy", np.zeros((4, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "color"):
            self.train(nb_mix_blks=0).get_data(0)
        save_array(self.f.geom / self.f.base_rel / "color.npy", np.zeros((5, 3), dtype=np.float32))
        for labels in (np.array([0, -1, 1]), np.array([0, -1, 12, -1, -1])):
            save_array(self.f.root / "labels/base.npy", labels)
            self.f.spec["base_labels"][self.f.base_rel]["sha256"] = digest(self.f.root / "labels/base.npy")
            self.f.flush()
            with self.assertRaisesRegex(ValueError, "projected labels"):
                self.train(nb_mix_blks=0).get_data(0)
        save_array(self.f.root / "masks/m0.npy", np.array([True, False], dtype=bool))
        self.f.reg["records"][0]["mask_sha256"] = digest(self.f.root / "masks/m0.npy")
        self.f.flush()
        with self.assertRaisesRegex(ValueError, "support mask"):
            self.support().get_data(0)

    def test_wrong_hash_and_conflicting_hash_rejected(self):
        self.f.reg["records"][0]["mask_sha256"] = "0" * 64
        self.f.flush()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.support().get_data(0)
        self.f.reg["records"][0]["mask_sha256"] = digest(self.f.root / "masks/m0.npy")
        self.f.reg["records"][1]["relative_path"] = self.f.support_rel[0]
        self.f.reg["records"][1]["coord_sha256"] = "0" * 64
        self.f.flush()
        ds = self.support()
        ds.get_data(0)
        with self.assertRaisesRegex(ValueError, "conflicting SHA-256"):
            ds.get_data(1)

    def test_path_traversal_and_raw_geometry_mapping_rejected(self):
        for bad in ("../outside.npy", "/absolute.npy", "C:/outside.npy", "x/../../outside.npy", "x\\outside.npy"):
            with self.subTest(path=bad):
                old = self.f.reg["records"][0]["mask_path"]
                self.f.reg["records"][0]["mask_path"] = bad
                self.f.flush()
                with self.assertRaises(ValueError):
                    self.support()
                self.f.reg["records"][0]["mask_path"] = old
        self.f.spec["geometry_filenames"]["coord"] = "segment200.npy"
        self.f.flush()
        with self.assertRaisesRegex(ValueError, "geometry_filenames"):
            self.support()
        self.f.spec["geometry_filenames"]["coord"] = "coord.npy"
        self.f.reg["records"][0]["relative_path"] = "train/../../outside"
        self.f.flush()
        with self.assertRaises(ValueError):
            self.support()

    def test_support_plan_validation_and_snapshot(self):
        plan = self.f.plan([[0, 1, 2], [2, 1, 0]], epoch=7)
        ds = self.train(loop=2, support_plan=plan)
        self.assertEqual(ds.support_plan, ((0, 1, 2), (2, 1, 0)))
        self.assertEqual(ds.epoch, 7)
        self.f.plan([[2, 1, 0], [0, 1, 2]], epoch=8)
        self.assertEqual(ds.support_plan[0], (0, 1, 2))
        self.assertTrue(np.all(ds.get_data(1)["ext_epoch"] == 7))
        for samples in ([[0, 1]], [[0, 0, 2]], [[0, 1, 3]], [[0, -1, 2]], [[0, True, 2]]):
            with self.subTest(samples=samples):
                self.f.plan(samples)
                with self.assertRaises(ValueError):
                    self.train(support_plan="plan.json")
        self.f.plan()
        with self.assertRaisesRegex(ValueError, "epoch disagrees"):
            self.train(support_plan="plan.json", epoch=9)
        with self.assertRaises(ValueError):
            self.train(support_plan="../plan.json")

    def test_random_sampling_is_two_level_and_no_epoch_mutation(self):
        ds = self.train(nb_mix_blks=2)
        calls = []
        original = random.sample
        def traced(population, count):
            calls.append((list(population), count))
            return original(population, count)
        with mock.patch.object(strict.random, "sample", side_effect=traced):
            ds.get_data(0)
        self.assertEqual([x[1] for x in calls], [2, 1, 1])
        self.assertEqual(ds.epoch, -1)

    def test_anchor_only_unknown_and_budget_binding(self):
        manifest = self.f.bank()
        evidence, _ = self.f.instance_evidence()
        ds = self.train(anchor_bank="bank", instance_evidence_dir=str(evidence),
                        require_bank=True, support_plan=self.f.plan())
        data = ds.get_data(0)
        np.testing.assert_array_equal(data["segment"][:5], [0, 13, 11, -1, 12])
        np.testing.assert_array_equal(data["ext_source_kind"][:5], [1, 3, 1, 0, 3])
        np.testing.assert_array_equal(data["anchor_mask"][:5], [False, True, False, False, True])
        self.assertTrue(np.all(~data["anchor_mask"][5:]))
        self.assertTrue(np.all(data["anchor_conf"][5:] == 0))
        self.assertEqual(set(data["segment"][5:]), {-1, 12, 13, 14})
        with self.assertRaisesRegex(ValueError, "required budget"):
            self.train(require_bank=True)
        manifest["support_sha256"] = "f" * 64
        write_json(self.f.root / "bank/manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "support_sha256 mismatch"):
            self.train(anchor_bank="bank")
        manifest["schema"] = "old_bank"
        write_json(self.f.root / "bank/manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "budget attestation"):
            self.train(anchor_bank="bank")

    def test_anchor_missing_scene_and_tampered_file_rejected(self):
        manifest = self.f.bank()
        entry = manifest["records"].pop(self.f.base_rel)
        write_json(self.f.root / "bank/manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "missing selected"):
            self.train(anchor_bank="bank")
        manifest["records"][self.f.base_rel] = entry
        write_json(self.f.root / "bank/manifest.json", manifest)
        np.savez(str(self.f.root / "bank/base.npz"), segment=np.zeros(5), confidence=np.zeros(5))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.train(anchor_bank="bank").get_data(0)

    def test_instance_defaults_invalid_and_evidence_tracks_all_sources(self):
        random.seed(125)
        np.random.seed(125)
        plain = self.train(support_plan=self.f.plan()).get_data(0)
        self.assertTrue(np.all(plain["ext_instance_label"] == -1))
        self.assertTrue(np.all(plain["ext_instance_conf"] == 0))
        self.assertTrue(np.all(~plain["ext_instance_valid"]))
        support = self.support().get_data(0)
        self.assertTrue(np.all(~support["ext_instance_valid"]))
        evidence, _ = self.f.instance_evidence()
        ds = self.train(support_plan="plan.json", instance_evidence_dir=str(evidence))
        random.seed(125)
        np.random.seed(125)
        data = ds.get_data(0)
        for field in ("coord", "color", "normal", "segment", "mask"):
            np.testing.assert_array_equal(data[field], plain[field], err_msg=field)
        self.assertEqual(data["ext_instance_label"].dtype, np.int16)
        self.assertEqual(data["ext_instance_conf"].dtype, np.float32)
        self.assertEqual(data["ext_instance_valid"].dtype, np.bool_)
        self.assertTrue(np.any(data["ext_instance_valid"][5:]))
        for sid, pid, label, conf, valid in zip(data["ext_source_id"], data["ext_point_id"],
                                                  data["ext_instance_label"], data["ext_instance_conf"],
                                                  data["ext_instance_valid"]):
            entry = ds.source_table[int(sid)]
            source = 0 if entry["kind"] == "base" else entry["record_index"] + 1
            pid = int(pid)
            self.assertEqual(bool(valid), pid % 2 == 0)
            self.assertEqual(int(label), (pid + 3 * source) % 15 if valid else -1)
            self.assertAlmostEqual(float(conf), (pid + 1) / 5 if valid else 0.0, places=6)

    def test_instance_manifest_binding_missing_and_no_valid_fail_closed(self):
        self.f.bank()
        with self.assertRaisesRegex(ValueError, "instance evidence"):
            self.train(anchor_bank="bank", require_bank=True)
        root, original = self.f.instance_evidence()
        for field, value in (("complete", False), ("schema", "old"),
                             ("adapter_sha256", "0" * 64), ("dataset", "scpp"),
                             ("registration", "other"), ("shot", 5), ("fold", 1),
                             ("support_sha256", "f" * 64), ("classes", list(reversed(self.f.spec["classes"])) )):
            with self.subTest(field=field):
                modified = copy.deepcopy(original)
                modified[field] = value
                write_json(root / "manifest.json", modified)
                with self.assertRaises(ValueError):
                    self.train(instance_evidence_dir=str(root))
        modified = copy.deepcopy(original)
        del modified["records"][self.f.support_rel[0]]
        write_json(root / "manifest.json", modified)
        with self.assertRaisesRegex(ValueError, "missing selected scene"):
            self.train(instance_evidence_dir=str(root))
        modified = copy.deepcopy(original)
        modified["records"][self.f.base_rel]["path"] = "../escape.npz"
        write_json(root / "manifest.json", modified)
        with self.assertRaises(ValueError):
            self.train(instance_evidence_dir=str(root))
        modified = copy.deepcopy(original)
        for item in modified["records"].values():
            item["valid_count"] = 0
        write_json(root / "manifest.json", modified)
        with self.assertRaisesRegex(ValueError, "globally invalid"):
            self.train(anchor_bank="bank", instance_evidence_dir=str(root), require_bank=True)

    def test_instance_payload_hash_dtype_length_and_count_rejected(self):
        root, manifest = self.f.instance_evidence()
        path = root / "source0.npz"
        labels = np.arange(5, dtype=np.int16)
        conf = np.ones(5, dtype=np.float32)
        valid = np.array([True, False, True, False, True])
        for bad_labels, bad_conf, bad_valid in (
                (labels.astype(np.int32), conf, valid),
                (labels, conf.astype(np.float64), valid),
                (labels[:4], conf, valid),
                (np.full(5, 15, dtype=np.int16), conf, valid),
                (labels, conf, np.ones(5, dtype=bool))):
            with self.subTest(dtype=str(bad_labels.dtype), size=bad_labels.shape,
                              conf_dtype=str(bad_conf.dtype), count=int(bad_valid.sum())):
                np.savez(str(path), instance_label=bad_labels, instance_conf=bad_conf, instance_valid=bad_valid)
                manifest["records"][self.f.base_rel]["sha256"] = digest(path)
                write_json(root / "manifest.json", manifest)
                with self.assertRaises(ValueError):
                    self.train(nb_mix_blks=0, instance_evidence_dir=str(root)).get_data(0)
        np.savez(str(path), instance_label=labels, instance_conf=conf, instance_valid=valid)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.train(nb_mix_blks=0, instance_evidence_dir=str(root)).get_data(0)

    def test_instance_evidence_symlink_escape_rejected(self):
        root, manifest = self.f.instance_evidence()
        outside = root.parent / "outside.npz"
        outside.write_bytes((root / "source0.npz").read_bytes())
        try:
            (root / "escape.npz").symlink_to(outside)
        except OSError:
            self.skipTest("symlink creation is not permitted")
        manifest["records"][self.f.base_rel]["path"] = "escape.npz"
        write_json(root / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "escapes its root"):
            self.train(instance_evidence_dir=str(root))

    def test_source_records_are_stable_for_both_datasets(self):
        support = self.support()
        train = self.train(nb_mix_blks=0)
        self.assertEqual(support.source_table, train.source_table)
        self.assertEqual([x["point_offset"] for x in train.source_table.values()], [0, 5, 10, 15])
        self.assertEqual(self.train(nb_mix_blks=0, epoch=9).get_data(0)["ext_epoch"].tolist(), [9] * 5)

    def test_unsupported_transform_fails_closed(self):
        class ShufflePoint:
            def __call__(self, data):
                return data
        with self.assertRaisesRegex(ValueError, "unsupported point transform"):
            self.train(nb_mix_blks=0, transform=[ShufflePoint()])[0]

    def test_original_numpy_samplers_and_torch_collect_preserve_point_ids(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU torch not installed")
        from collections.abc import Mapping, Sequence
        transform_source = HERE / "transform.py"
        if not transform_source.exists():
            transform_source = HERE.parent / "pointcept/datasets/transform.py"
        nodes = {node.name: node for node in ast.parse(
            transform_source.read_text(encoding="utf-8")).body if isinstance(node, ast.ClassDef)}
        names = ("RandomDropout", "GridSample", "SphereCrop", "ToTensor", "Collect")
        selected = [copy.deepcopy(nodes[name]) for name in names]
        for node in selected:
            node.decorator_list = []
        scope = dict(np=np, random=random, torch=torch, Mapping=Mapping, Sequence=Sequence)
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(transform_source), "exec"), scope)
        transforms = [scope["RandomDropout"](dropout_ratio=0.2, dropout_application_ratio=1),
                      scope["GridSample"](grid_size=0.01, mode="train", return_grid_coord=True),
                      scope["SphereCrop"](point_max=7, mode="random"),
                      scope["ToTensor"](),
                      scope["Collect"](keys=("coord", "grid_coord", "segment", "color", "mask"),
                                       feat_keys=("color", "normal"))]
        evidence, _ = self.f.instance_evidence()
        ds = self.train(transform=transforms, support_plan=self.f.plan(),
                        instance_evidence_dir=str(evidence))
        random.seed(77)
        np.random.seed(77)
        result = ds[0]
        self.assertEqual(len(result["coord"]), 7)
        for key in strict._EXT + strict._AUX:
            self.assertIsInstance(result[key], torch.Tensor)
            self.assertEqual(len(result[key]), 7)
        for sid, pid, color, seg, kind, ilabel, iconf, ivalid in zip(
                result["ext_source_id"], result["ext_point_id"], result["color"],
                result["segment"], result["ext_source_kind"], result["ext_instance_label"],
                result["ext_instance_conf"], result["ext_instance_valid"]):
            entry = ds.source_table[int(sid)]
            source = 0 if entry["kind"] == "base" else entry["record_index"] + 1
            pid = int(pid)
            self.assertEqual(float(color[0]), 100 * source + pid)
            expected = int(self.f.base[pid]) if source == 0 else (11 + source if pid == 2 else -1)
            self.assertEqual(int(seg), expected)
            self.assertEqual(int(kind), 0 if expected == -1 else (1 if source == 0 else 2))
            self.assertEqual(bool(ivalid), pid % 2 == 0)
            self.assertEqual(int(ilabel), (pid + 3 * source) % 15 if ivalid else -1)
            self.assertAlmostEqual(float(iconf), (pid + 1) / 5 if ivalid else 0.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
