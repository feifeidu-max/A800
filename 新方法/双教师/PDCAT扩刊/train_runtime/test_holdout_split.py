"""CPU-only tests for paired, support-disjoint training holdouts."""

import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import holdout_split as hs
from test_strict_datasets import strict, registry, save_array, write_json, digest
from test_prepare_experiment_config import CFG, original


class HoldoutFixture:
    def __init__(self, directory, dataset="sc200", scenes=27):
        self.root = Path(directory) / "adapter"
        self.geometry = Path(directory) / "geometry"
        self.root.mkdir()
        self.geometry.mkdir()
        self.dataset = dataset
        self.split = hs.TRAIN_SPLITS[dataset]
        bases = ["base%d" % i for i in range(12)]
        novels = ["novel%d" % i for i in range(3)]
        self.labels = {}
        coords = np.array([[-4, -4, 0], [4, 4, 0], [0, 0, 1],
                           [0.5, 0.5, 2], [-0.5, -0.5, 2]], dtype=np.float32)
        for i in range(scenes):
            scene = "scene%02d" % i
            paths = ["train/" + scene]
            if dataset == "scpp":
                paths += [self.split + "/" + scene + "_%d" % j for j in range(2)]
            for rel in paths:
                directory = self.geometry / rel
                ids = np.arange(5, dtype=np.float32)
                save_array(directory / "coord.npy", coords)
                save_array(directory / "color.npy", np.stack([ids + 100 * i, ids, ids], axis=1))
                save_array(directory / "normal.npy", np.stack([ids + 30, ids, ids], axis=1))
                save_array(directory / "segment.npy", np.full(5, 999, dtype=np.int32))
                label = "base/" + rel + ".npy"
                save_array(self.root / label, np.array([0, -1, 11, -1, 2], dtype=np.int16))
                self.labels[rel] = dict(path=label, sha256=digest(self.root / label),
                                        coord_sha256=digest(directory / "coord.npy"), n_points=5,
                                        scene=scene, relative_chunk=rel if rel != paths[0] else None)
        self.adapter = dict(schema="pdcat_budget_adapter_v1", complete=True,
                            datasets={dataset: dict(original_geometry_root=str(self.geometry.resolve()),
                                classes=bases + novels, base_names=bases, novel_names=novels,
                                raw_id_to_basefirst={str(100 + i): 12 + i for i in range(3)},
                                geometry_filenames={"coord": "coord.npy", "color": "color.npy", "normal": "normal.npy"},
                                allowed_train_prefixes=["train"] if dataset == "sc200" else ["train", self.split],
                                base_labels=self.labels)}, registrations={})
        self.registries = {}
        for shot in (1, 5):
            name = "%s_k%d_r2" % (dataset, shot)
            support_sha = ("a" if shot == 1 else "b") * 64
            records = []
            for cls in range(3):
                scene = "scene%02d" % (cls + (0 if shot == 1 else 3))
                rel = "train/" + scene if dataset == "sc200" else self.split + "/" + scene + "_0"
                base = self.labels[rel]
                mask_path = "masks/%d_%d.npy" % (shot, cls)
                save_array(self.root / mask_path, np.array([False, False, True, False, False]))
                records.append(dict(raw_id=100 + cls, basefirst_id=12 + cls, relative_path=rel,
                                    mask_path=mask_path, mask_sha256=digest(self.root / mask_path),
                                    positive_count=1, line=cls + 1, n_points=5,
                                    coord_sha256=base["coord_sha256"], scene=scene,
                                    relative_chunk=base["relative_chunk"]))
            self.registries[name] = dict(schema="pdcat_budget_registration_v1", dataset=dataset,
                                         shot=shot, fold=2, support_sha256=support_sha, records=records)
            self.adapter["registrations"][name] = dict(path="registrations/" + name + ".json",
                                                       dataset=dataset, shot=shot, fold=2,
                                                       support_sha256=support_sha, sha256="")
        self.flush()

    def flush(self):
        for name, value in self.registries.items():
            entry = self.adapter["registrations"][name]
            path = self.root / entry["path"]
            write_json(path, value)
            entry["sha256"] = digest(path)
        write_json(self.root / "adapter.json", self.adapter)

    def create(self):
        manifest = hs.create_holdout_manifest(self.root / "adapter.json", self.dataset)
        path = self.root.parent / "holdout.json"
        write_json(path, manifest)
        return path, manifest

    def kwargs(self, shot=1):
        return dict(adapter_root=str(self.root), dataset=self.dataset,
                    registration="%s_k%d_r2" % (self.dataset, shot), split=self.split,
                    k_shot=shot, seed=20)


class HoldoutTests(unittest.TestCase):
    def fixture(self, dataset="sc200", scenes=27):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return HoldoutFixture(tmp.name, dataset, scenes)

    def test_both_datasets_split_pairing_sources_and_labels(self):
        for dataset in ("sc200", "scpp"):
            with self.subTest(dataset=dataset):
                f = self.fixture(dataset)
                path, m = f.create()
                self.assertEqual(m, hs.create_holdout_manifest(f.root / "adapter.json", dataset))
                self.assertEqual(len(m["heldout_scenes"]), 16)
                self.assertEqual(m["sample_multiple"], 8)
                self.assertEqual(len(m["train_samples"]) % 8, 0)
                self.assertGreater(len(m["truncated_samples"]), 0)
                self.assertEqual(len(m["all_train_scenes"]), 27)
                held = set(m["heldout_scenes"])
                self.assertFalse(held & set(m["support_scenes"]))
                self.assertFalse(held & set(m["train_scenes_before_truncation"]))
                self.assertEqual([r["scene"] for r in m["heldout_samples"]], m["heldout_scenes"])
                self.assertTrue(all(r["relative_path"] == "train/" + r["scene"] for r in m["heldout_samples"]))
                self.assertEqual(set(m["train_samples"]) | set(m["truncated_samples"]),
                                 {rel for rel, row in f.labels.items()
                                  if rel.startswith(f.split + "/") and row["scene"] not in held})
                datasets = [strict.PDCATStrictTrainDataset(**f.kwargs(shot),
                            nb_mix_blks=0, holdout_manifest=str(path)) for shot in (1, 5)]
                self.assertEqual(datasets[0].data_list, datasets[1].data_list)
                self.assertEqual(datasets[0].data_list, m["train_samples"])
                for ds in datasets:
                    base_sources = [x["relative_path"] for x in ds.source_table.values() if x["kind"] == "base"]
                    self.assertEqual(base_sources, m["train_samples"])
                    self.assertFalse(set(base_sources) & set(m["truncated_samples"]))
                    item = ds.get_data(0)
                    sid = int(item["ext_source_id"][0])
                    self.assertEqual(ds.source_table[sid]["relative_path"], m["train_samples"][0])
                    np.testing.assert_array_equal(item["ext_point_id"], np.arange(5))
                hold = strict.PDCATTrainingHoldoutDataset(**f.kwargs(), holdout_manifest=str(path))
                self.assertIs(registry.items["PDCATTrainingHoldoutDataset"], type(hold))
                self.assertEqual(hold.num_base_classes, 12)
                self.assertEqual(hold.class_names, f.adapter["datasets"][dataset]["base_names"])
                self.assertTrue(all(row["kind"] == "base" for row in hold.source_table.values()))
                raw = hold.get_data(0)
                self.assertEqual(set(raw), {"coord", "color", "normal", "name", "segment", "ext_point_id", "ext_source_id"})
                np.testing.assert_array_equal(raw["segment"], [0, -1, 11, -1, 2])
                self.assertEqual(hold.source_table[int(raw["ext_source_id"][0])]["relative_path"], hold.data_list[0])

    def test_raw_geometry_gt_never_opened_and_sampler_replays_ids(self):
        import ast
        from collections.abc import Mapping, Sequence
        import torch
        f = self.fixture("scpp")
        original_open = Path.open
        def checked(path, *args, **kwargs):
            resolved = path.resolve()
            if f.geometry.resolve() in resolved.parents and resolved.name not in ("coord.npy", "color.npy", "normal.npy"):
                raise AssertionError("raw ground truth read")
            return original_open(path, *args, **kwargs)
        nodes = {n.name: n for n in ast.parse((HERE / "transform.py").read_text(encoding="utf-8")).body
                 if isinstance(n, ast.ClassDef)}
        classes = [copy.deepcopy(nodes[n]) for n in ("RandomDropout", "GridSample", "SphereCrop", "ToTensor", "Collect")]
        for node in classes:
            node.decorator_list = []
        scope = dict(np=np, random=random, torch=torch, Mapping=Mapping, Sequence=Sequence)
        exec(compile(ast.Module(body=classes, type_ignores=[]), "transform.py", "exec"), scope)
        transforms = [scope["RandomDropout"](dropout_ratio=0.2, dropout_application_ratio=1),
                      scope["GridSample"](grid_size=0.01, mode="train", return_grid_coord=True),
                      scope["SphereCrop"](point_max=3, mode="random"), scope["ToTensor"](),
                      scope["Collect"](keys=("coord", "grid_coord", "segment", "color", "normal"),
                                       feat_keys=("color", "normal"))]
        with mock.patch.object(Path, "open", checked):
            path, m = f.create()
            ds = strict.PDCATTrainingHoldoutDataset(**f.kwargs(), holdout_manifest=str(path), transform=transforms)
            random.seed(77)
            np.random.seed(77)
            first = ds[0]
            random.seed(77)
            np.random.seed(77)
            second = ds[0]
        self.assertTrue({"coord", "grid_coord", "segment", "color", "normal", "feat", "offset",
                         "ext_point_id", "ext_source_id"} <= set(first))
        self.assertFalse({"mask", "anchor_mask", "anchor_conf", "ext_instance_label"} & set(first))
        for key in first:
            torch.testing.assert_close(first[key], second[key])
        scene = m["heldout_scenes"][0]
        scene_number = int(scene.replace("scene", ""))
        for pid, color, label in zip(first["ext_point_id"], first["color"], first["segment"]):
            self.assertEqual(int(color[0]), 100 * scene_number + int(pid))
            self.assertEqual(int(label), [0, -1, 11, -1, 2][int(pid)])

    def test_manifest_cli_is_exclusive_and_reusable_for_both_shots(self):
        f = self.fixture()
        output = f.root.parent / "manifest.json"
        argv = ["holdout_split.py", "--adapter", str(f.root / "adapter.json"), "--dataset", f.dataset,
                "--fold", "2", "--output", str(output)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            hs.main()
        for shot in (1, 5):
            m = hs.load_holdout_manifest(f.root / "adapter.json", output, f.dataset,
                                         "%s_k%d_r2" % (f.dataset, shot), f.split)
            self.assertEqual(m["split_sha256"], hs.create_holdout_manifest(f.root / "adapter.json", f.dataset)["split_sha256"])
        with mock.patch.object(sys, "argv", argv), self.assertRaises(FileExistsError):
            hs.main()

    def test_fail_closed_tampering_shortage_and_wrong_registration(self):
        f = self.fixture()
        path, m = f.create()
        modified = copy.deepcopy(m)
        modified["train_samples"].reverse()
        modified["split_sha256"] = hs._canonical_digest({k: v for k, v in modified.items() if k != "split_sha256"})
        write_json(path, modified)
        with self.assertRaisesRegex(ValueError, "does not match"):
            strict.PDCATStrictTrainDataset(**f.kwargs(), holdout_manifest=str(path), nb_mix_blks=0)
        write_json(path, m)
        with self.assertRaisesRegex(ValueError, "not bound"):
            hs.load_holdout_manifest(f.root / "adapter.json", path, "sc200", "sc200_k1_r1")
        with self.assertRaisesRegex(ValueError, "loop=1"):
            strict.PDCATTrainingHoldoutDataset(**f.kwargs(), holdout_manifest=str(path), loop=2)
        f.registries["sc200_k5_r2"]["records"][0]["scene"] = m["heldout_scenes"][0]
        f.flush()
        with self.assertRaisesRegex(ValueError, "support/base geometry mismatch"):
            hs.create_holdout_manifest(f.root / "adapter.json", "sc200")
        short = self.fixture(scenes=9)
        with self.assertRaisesRegex(ValueError, "fewer than four"):
            short.create()

    def test_holdout_config_and_class_weights_are_isolated(self):
        for dataset in ("sc200", "scpp"):
            nclasses = 57 if dataset == "sc200" else 30
            classes = list(range(nclasses))
            kwargs = dict(adapter_root="/budget", dataset=dataset, registration=dataset + "_k1_r2",
                          shot=1, fold=2, anchor_bank="/bank", instance_dir="/instances", n_train=16,
                          class_names=classes, base_names=classes[:12], class_weights=[1.0] * nclasses,
                          phase1="/phase", vlm="/vlm", save_path="/run", pilot_epochs=8,
                          holdout_manifest="/holdout.json")
            source = original(nclasses - 12)
            source["data"]["train"]["transform"][0]["keys"] += ("mask", "anchor_conf", "anchor_mask")
            source["data"]["train"]["transform"][0]["feat_keys"] = ("color", "normal")
            c = CFG.transform_config(source, variant="C", **kwargs)
            b = CFG.transform_config(source, variant="B", **kwargs)
            self.assertEqual(c["data"], b["data"])
            self.assertEqual((c["epoch"], c["eval_epoch"], c["pdcat_pilot_epochs"],
                              c["pilot_optimizer_steps"], c["pdcat_holdout_every"]), (80, 80, 8, 0, 1))
            self.assertEqual(c["scheduler"], source["scheduler"])
            self.assertIsNone(c["data"]["val"])
            hold = c["data"]["pdcat_holdout"]
            self.assertEqual(hold["type"], "PDCATTrainingHoldoutDataset")
            self.assertEqual(hold["holdout_manifest"], c["data"]["train"]["holdout_manifest"])
            collect = hold["transform"][0]
            self.assertTrue({"coord", "grid_coord", "segment", "color", "normal"} <= set(collect["keys"]))
            self.assertFalse({"mask", "anchor_conf", "anchor_teacher", "anchor_mask"} & set(collect["keys"]))
            self.assertEqual(collect["feat_keys"], ("color", "normal"))
            with self.assertRaisesRegex(ValueError, "divisible by eight"):
                CFG.transform_config(source, variant="C", **dict(kwargs, n_train=17))
            formal = CFG.transform_config(source, variant="C", **dict(kwargs, pilot_epochs=0))
            self.assertEqual((formal["epoch"], formal["pdcat_pilot_epochs"], formal["pilot_optimizer_steps"]), (80, 0, 0))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = {}
            for name, labels in (("keep", [12, 12]), ("heldout", [13, 13, 13])):
                file = root / (name + ".npz")
                np.savez(file, segment=np.array(labels, dtype=np.int16))
                records[name] = dict(path=file.name, sha256=digest(file))
            _, counts = CFG.static_class_weights(root, {"records": records}, 15, ["keep"])
            self.assertEqual((counts[12], counts[13]), (2, 0))
            with self.assertRaisesRegex(ValueError, "does not cover"):
                CFG.static_class_weights(root, {"records": records}, 15, ["missing"])


    def test_config_cli_binds_manifest_and_reuses_cell_weights(self):
        f = self.fixture()
        holdout_path, holdout = f.create()
        root = f.root.parent / "experiment"
        (root / "p0").mkdir(parents=True)
        source = original(3)
        source["data"]["train"]["transform"][0]["feat_keys"] = ("color", "normal")
        original_path = root / "original.py"
        original_path.write_text("\n".join(k + " = " + repr(v) for k, v in source.items()) + "\n", encoding="utf-8")
        name = f.dataset + "_k1_r2"
        write_json(root / "p0/original_configs_manifest.json",
                   {"entries": {name: {"path": str(original_path), "sha256": digest(original_path)}}})
        bank = f.root / "bank"
        bank.mkdir()
        rows = {}
        for i, rel in enumerate(sorted(f.labels)):
            path = bank / (str(i) + ".npz")
            if rel in holdout["train_samples"]:
                np.savez(path, segment=np.array([-1, 12, 13], dtype=np.int16))
            else:
                path.write_bytes(b"must not load heldout or truncated bank arrays")
            rows[rel] = {"path": path.name, "sha256": digest(path)}
        shared = dict(complete=True, adapter_sha256=digest(f.root / "adapter.json"),
                      dataset=f.dataset, registration=name, shot=1, fold=2, support_sha256="a" * 64)
        write_json(bank / "manifest.json", dict(shared, schema="pdcat_budget_anchor_bank_v1", records=rows))
        instances = f.root.parent / "instances"
        instances.mkdir()
        write_json(instances / "manifest.json", dict(shared, schema="pdcat_instance_evidence_v1",
                   classes=f.adapter["datasets"][f.dataset]["classes"], records={"x": {"valid_count": 1}}))
        configs, protocols = [], []
        with mock.patch.object(CFG, "BASE", root):
            for variant in ("C", "B"):
                out = root / (variant + ".py")
                argv = ["prepare_experiment_config.py", "--adapter", str(f.root / "adapter.json"),
                        "--registration", name, "--variant", variant, "--bank", str(bank),
                        "--instance-dir", str(instances), "--holdout-manifest", str(holdout_path),
                        "--output", str(out)]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    CFG.main()
                configs.append(CFG.load_original(out))
                protocols.append(json.loads(out.with_suffix(".protocol.json").read_text(encoding="utf-8")))
        self.assertEqual(configs[0]["data"], configs[1]["data"])
        self.assertEqual(configs[0]["class_weight"], configs[1]["class_weight"])
        self.assertIn("p1b_holdout_r1", configs[0]["save_path"])
        for protocol in protocols:
            self.assertEqual(protocol["inputs"]["holdout"],
                             {"path": str(holdout_path.resolve()), "sha256": digest(holdout_path)})
            self.assertEqual(protocol["holdout_split_sha256"], holdout["split_sha256"])
            self.assertEqual(protocol["train_sample_count"], len(holdout["train_samples"]))
            self.assertEqual(protocol["truncated_samples"], holdout["truncated_samples"])
            self.assertEqual(protocol["pilot_optimizer_steps"], 0)
            self.assertEqual(protocol["anchor_counts"][12], len(holdout["train_samples"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
