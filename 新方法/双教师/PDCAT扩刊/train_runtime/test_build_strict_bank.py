#!/usr/bin/env python3
"""CPU-only synthetic tests: python -I -B -X utf8 test_build_strict_bank.py."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("strict_bank", HERE / "build_strict_bank.py")
bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), array, allow_pickle=False)


class Fixture:
    def __init__(self, temp, dataset="sc200", shot=1):
        self.project = Path(temp) / "pdcat_ext_train_v1"
        self.project.mkdir()
        self.root = self.project / "budget" / "full_20261125T110940Z"
        self.geom = self.project / "raw_geometry"
        self.teacher = self.project / "teacher"
        self.instance = self.project / "instance"
        for p in (self.root, self.geom, self.teacher, self.instance):
            p.mkdir(parents=True)
        self.dataset = dataset
        self.registration = dataset + "_k%d_r1" % shot
        self.prefix = "train" if dataset == "sc200" else "train_grid1mm_chunk6x6_stride3x3"
        self.paths = ([self.prefix + "/sample_a", self.prefix + "/sample_b"] if shot == 1 else
                      [self.prefix + "/sample_%d" % i for i in range(5)])
        self.count = 110 if shot == 1 else 160
        novel_count = 45 if dataset == "sc200" else 18
        base_names = ["base%d" % i for i in range(12)]
        novel_names = ["novel%d" % i for i in range(novel_count)]
        self.classes = base_names + novel_names
        base_records = {}
        for number, rel in enumerate(self.paths):
            folder = self.geom / rel
            coord = np.column_stack((np.arange(self.count), np.full(self.count, number),
                                     np.zeros(self.count))).astype(np.float32)
            for name, values in (("coord", coord), ("color", coord), ("normal", coord)):
                save(folder / (name + ".npy"), values)
            save(folder / "segment.npy", np.full(self.count, 999, dtype=np.int16))
            labels = np.full(self.count, -1, dtype=np.int16)
            if shot == 1:
                labels[:2] = [0, 11]
            else:
                labels[:20] = 0
            label_path = "base/%s/%s.npy" % (dataset, rel)
            save(self.root / label_path, labels)
            base_records[rel] = dict(path=label_path, n_points=self.count,
                                     sha256=digest(self.root / label_path),
                                     coord_sha256=digest(folder / "coord.npy"),
                                     scene="scene_" + str(number),
                                     relative_chunk=None if dataset == "sc200" else rel)
        support_hash = "a" * 64
        records = []
        for i in range(novel_count):
            for j in range(shot):
                rel = self.paths[(i + j) % len(self.paths)]
                mask = np.zeros(self.count, dtype=np.bool_)
                if shot == 1:
                    mask[10 + i] = True
                elif i == 0:
                    mask[40:60] = True
                else:
                    mask[70 + i] = True
                mask_path = "masks/%s/%d/%s.npy" % (dataset, 100 + i, rel)
                save(self.root / mask_path, mask)
                base = base_records[rel]
                records.append(dict(raw_id=100 + i, basefirst_id=12 + i, relative_path=rel,
                                    line=len(records) + 1, mask_path=mask_path, positive_count=int(mask.sum()),
                                    mask_sha256=digest(self.root / mask_path),
                                    n_points=base["n_points"], coord_sha256=base["coord_sha256"],
                                    scene=base["scene"], relative_chunk=base["relative_chunk"]))
        reg_path = "registrations/%s.json" % self.registration
        registry = dict(schema="pdcat_budget_registration_v1", dataset=dataset, shot=shot, fold=1,
                        support_sha256=support_hash, records=records)
        dump(self.root / reg_path, registry)
        self.adapter = dict(schema="pdcat_budget_adapter_v1", complete=True,
                            datasets={dataset: dict(original_geometry_root=str(self.geom),
                                      classes=self.classes, base_names=base_names, novel_names=novel_names,
                                      official_class_table_sha256="c" * 64,
                                      raw_id_to_basefirst={str(100 + i): 12 + i for i in range(novel_count)},
                                      geometry_filenames=["coord.npy", "color.npy", "normal.npy"],
                                      allowed_train_prefixes=[self.prefix], base_labels=base_records)},
                            registrations={self.registration: dict(dataset=dataset, shot=shot, fold=1,
                                           path=reg_path, sha256=digest(self.root / reg_path),
                                           support_sha256=support_hash)})
        dump(self.root / "adapter.json", self.adapter)
        self.adapter_sha = digest(self.root / "adapter.json")
        support_evidence = [dict(relative_path=r["relative_path"], raw_id=r["raw_id"],
                                 basefirst_id=r["basefirst_id"], mask_sha256=r["mask_sha256"],
                                 base_sha256=base_records[r["relative_path"]]["sha256"],
                                 geometry={"coord.npy": r["coord_sha256"]}) for r in records]
        identity = dict(schema="pdcat_strict_regionplc_v1", dataset=dataset, shot=shot, fold=1,
                        adapter_sha256=self.adapter_sha, registration_sha256=digest(self.root / reg_path),
                        support_sha256=support_hash, support_evidence=support_evidence, prefix=self.prefix,
                        scene_inventory_sha256=bank.digest_json(sorted(self.paths)), scene_count=len(self.paths))
        self.identity = identity
        self.identity_sha = bank.digest_json(identity)
        proto = self.teacher / "prototypes.npz"
        np.savez_compressed(str(proto), prototypes=np.zeros((novel_count, 512), dtype=np.float32),
                            identity_sha256=np.array(self.identity_sha), support_sha256=np.array(support_hash))
        self.proto_sha = digest(proto)
        scene_rows, instance_rows = {}, {}
        for number, rel in enumerate(self.paths):
            labels = np.full(self.count, -1, dtype=np.int16)
            confidence = np.zeros(self.count, dtype=np.float32)
            valid = np.zeros(self.count, dtype=np.bool_)
            if shot == 1:
                ids = np.array([0, 2, 3, 5, 10 + number], dtype=np.int64)
                cls = 12 + number
                confidence[ids] = [.9, .9, .79, .95, .95]
            else:
                ids = np.arange(60, dtype=np.int64)
                cls = 12
                confidence[ids] = np.where(ids < 20, .2, .9)
            labels[ids] = cls
            valid[ids] = True
            instance_path = "payloads/%s.npz" % rel
            p = self.instance / instance_path
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(p), instance_label=labels, instance_conf=confidence, instance_valid=valid)
            base = base_records[rel]
            instance_rows[rel] = dict(path=instance_path, sha256=digest(p), n_points=self.count,
                                      coord_sha256=base["coord_sha256"], valid_count=int(valid.sum()),
                                      source_status="derived_raw_prediction", source_sha256="d" * 64,
                                      parent="train/" + base["scene"])
            name = Path(rel).name
            r = self.teacher / (name + ".npz")
            np.savez_compressed(str(r), scene_id=np.array(name), relative_path=np.array(rel),
                                point_index=ids, n_vertices=np.array(self.count, dtype=np.int64),
                                raw_pred=np.full(len(ids), cls, dtype=np.int32),
                                ps_pred=np.full(len(ids), cls, dtype=np.int32),
                                orig_ai=np.full(len(ids), cls, dtype=np.int32),
                                vlm_top1_prob=np.full(len(ids), .95, dtype=np.float32),
                                vlm_margin=np.full(len(ids), .90, dtype=np.float32),
                                region_label_space=np.array("basefirst"),
                                identity_sha256=np.array(self.identity_sha),
                                prototype_sha256=np.array(self.proto_sha))
            scene_rows[rel] = dict(relative_path=rel, sha256=digest(r), n_vertices=self.count,
                                   n_exported=len(ids), n_uncovered=self.count-len(ids),
                                   prototype_sha256=self.proto_sha,
                                   input=dict(relative_path=rel, n_points=self.count,
                                              base_sha256=base["sha256"],
                                              geometry={"coord.npy": base["coord_sha256"]}))
        self.tm = dict(schema="pdcat_strict_regionplc_v1", complete=True, identity=identity,
                       prototypes=dict(sha256=self.proto_sha, support_sha256=support_hash), scenes=scene_rows)
        names = [base_records[rel]["scene"] for rel in self.paths]
        ref = dict(path="/derived/producer.py", sha256="e" * 64)
        self.source = dict(schema="pdcat_instance_source_manifest_v1", complete=True, dataset=dataset,
                           source_kind="derived_raw_prediction", class_space="basefirst", class_names=self.classes,
                           official_class_table_sha256="c" * 64, adapter_sha256=self.adapter_sha,
                           producer_path="/derived/reproject.py", producer_sha256="f" * 64,
                           source_provenance=dict(artifact_kind="CPU_reprojection_of_annotation_free_predictions",
                                support_inputs_used=False, gt_inputs_used=False, scope="this CPU reprojection",
                                producer_source_hashes=[ref], map_hash=ref, candidate_config_hash=ref,
                                historical_run_config=None, limitation="historical configuration is not bound"),
                           files={name: "d" * 64 for name in names},
                           predictions={name: dict(path="/derived/" + name + ".pth", sha256="9" * 64)
                                        for name in names},
                           source_status={name: "derived_raw_prediction" for name in names},
                           unavailable_parent_scenes=[])
        self.source_path = self.instance / "source_manifest.json"
        dump(self.source_path, self.source)
        self.im = dict(schema="pdcat_instance_evidence_v1", complete=True, adapter_sha256=self.adapter_sha,
                       dataset=dataset, registration=self.registration, shot=shot, fold=1,
                       support_sha256=support_hash, classes=self.classes, records=instance_rows,
                       source_manifest=str(self.source_path), source_manifest_sha256=digest(self.source_path),
                       source_provenance=self.source, source_class_names=self.classes,
                       source_to_basefirst=list(range(len(self.classes))),
                       missing_teacher_policy="explicit_abstention", artifact_inventory_complete=True,
                       prediction_coverage_complete=True, unavailable_scenes=[])
        self.write_manifests()

    def write_manifests(self):
        dump(self.teacher / "manifest.json", self.tm)
        dump(self.instance / "manifest.json", self.im)

    def run(self):
        args = SimpleNamespace(adapter=str(self.root / "adapter.json"), registration=self.registration,
                               teacher_dir=str(self.teacher), instance_dir=str(self.instance))
        return bank.run(args)

    @property
    def out(self):
        return self.root / "derived_banks" / self.registration

    def set_source_status(self, rel, status):
        row = self.im["records"][rel]
        name = self.adapter["datasets"][self.dataset]["base_labels"][rel]["scene"]
        row["source_status"] = status
        self.source["source_status"][name] = status
        if name in self.source["unavailable_parent_scenes"]:
            self.source["unavailable_parent_scenes"].remove(name)
        if status != "derived_raw_prediction":
            self.source["unavailable_parent_scenes"].append(name)
            self.source["predictions"].pop(name, None)
        else:
            self.source["predictions"][name] = dict(path="/derived/" + name + ".pth", sha256="9" * 64)
        if status == "unavailable_original_prediction":
            row["source_sha256"] = None
            self.source["files"].pop(name, None)
        else:
            row["source_sha256"] = "d" * 64
            self.source["files"][name] = "d" * 64
        missing = [p for p, r in self.im["records"].items()
                   if r["source_status"] in ("unavailable_original_prediction", "original_all_invalid")]
        self.im["unavailable_scenes"] = missing
        self.im["prediction_coverage_complete"] = not missing
        dump(self.source_path, self.source)
        self.im["source_manifest_sha256"] = digest(self.source_path)
        self.im["source_provenance"] = self.source
        self.write_manifests()

    def set_unavailable(self, rel, *, bad=False):
        row = self.im["records"][rel]
        path = self.instance / row["path"]
        label = np.full(self.count, -1, dtype=np.int16)
        confidence = np.zeros(self.count, dtype=np.float32)
        if bad:
            label[0] = 12
        np.savez_compressed(str(path), instance_label=label, instance_conf=confidence,
                            instance_valid=np.zeros(self.count, dtype=np.bool_))
        row.update(valid_count=0, sha256=digest(path))
        self.set_source_status(rel, "unavailable_original_prediction")

    def change_teacher(self, rel, **changes):
        p = self.teacher / (Path(rel).name + ".npz")
        with np.load(str(p), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays.update(changes)
        np.savez_compressed(str(p), **arrays)
        self.tm["scenes"][rel]["sha256"] = digest(p)
        self.write_manifests()


class StrictBankTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_unknown_is_excluded_and_masks_never_overwrite_base(self):
        base = np.array([0, -1, -1, -1, 11], dtype=np.int16)
        a = np.array([False, True, False, False, False])
        b = np.array([False, False, True, False, False])
        known = bank.assemble_known_gt(base, [(12, a), (13, b)])
        np.testing.assert_array_equal(known, [0, 12, 13, -1, 11])
        with self.assertRaisesRegex(ValueError, "overlap"):
            bank.assemble_known_gt(base, [(12, np.array([True, False, False, False, False]))])
        with self.assertRaisesRegex(ValueError, "overlap"):
            bank.assemble_known_gt(base, [(12, a), (13, a)])

    def test_pava_and_oof_use_calibrated_domain_only(self):
        model = bank.pava_fit(np.array([.1, .2, .3, .4]), np.array([0, 1, 0, 1]))
        np.testing.assert_allclose(bank.pava_apply(model, np.array([.1, .2, .3, .4])), [0, .5, .5, 1])
        scores = np.tile(np.r_[np.full(15, .2), np.full(15, .8)], 3)
        labels = np.tile(np.r_[np.zeros(15), np.ones(15)], 3).astype(bool)
        scenes = np.repeat(np.arange(3), 30)
        result = bank.fit_class(scores, labels, scenes)
        self.assertEqual(result["domain"], "calibrated")
        self.assertEqual(result["threshold"], .05)
        np.testing.assert_allclose(bank.pava_apply(result["model"], [.2, .8]), [0, 1])
        self.assertEqual(result["oof"]["selected_count"], 45)
        self.assertEqual(result["oof"]["selected_precision"], 1.)
        self.assertTrue(bank.pava_apply(result["model"], [.8])[0] >= result["threshold"])
        self.assertFalse(bank.pava_apply(result["model"], [.2])[0] >= result["threshold"])

    def test_fit_fallback_reasons_and_no_mixed_oof_domains(self):
        x = np.linspace(.1, .9, 60)
        scene = np.repeat([0, 1, 2], 20)
        for y, groups, reason in ((np.ones(60, dtype=bool), scene, "missing_positive_or_negative"),
                                  (np.arange(60) < 20, scene, "insufficient_independent_scenes"),
                                  (np.arange(60) % 2 == 0, np.zeros(60), "insufficient_independent_scenes")):
            with self.subTest(reason=reason):
                result = bank.fit_class(x, y, groups)
                self.assertEqual(result["domain"], "raw")
                self.assertEqual(result["threshold"], .8)
                self.assertEqual(result["fallback_reason"], reason)
                self.assertIsNone(result["model"])
        self.assertEqual(bank.fit_class(x[:49], np.arange(49) % 2 == 0, scene[:49])["fallback_reason"],
                         "fewer_than_50_known")
        y = np.tile(np.r_[np.zeros(29), np.ones(1)], 3).astype(bool)
        failed = bank.fit_class(np.full(90, .5), y, np.repeat([0, 1, 2], 30))
        self.assertEqual(failed["fallback_reason"], "no_oof_grid_point_qualifies")
        self.assertEqual(failed["domain"], "raw")

    def test_scene_class_cap_across_chunks_is_score_ranked(self):
        labels = np.full(6000, 12, dtype=np.int16)
        scores = np.arange(6000, dtype=float)
        selected = bank.scene_class_topk(labels, scores)
        self.assertEqual(int(selected.sum()), 4096)
        self.assertTrue(selected[-4096:].all())
        self.assertFalse(selected[:-4096].any())

    def test_complete_both_domains_and_strict_dataset_load(self):
        for dataset in ("sc200", "scpp"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp, dataset)
                original = Path.open
                def checked(path, *args, **kwargs):
                    resolved = path.resolve()
                    if f.geom.resolve() in resolved.parents:
                        raise AssertionError("builder touched original geometry or GT")
                    return original(path, *args, **kwargs)
                with mock.patch.object(Path, "open", checked):
                    result = f.run()
                self.assertEqual(Path(result), f.out)
                manifest = json.loads((f.out / "manifest.json").read_text(encoding="utf-8"))
                calibration = json.loads((f.out / "calibration.json").read_text(encoding="utf-8"))
                self.assertTrue(manifest["complete"])
                self.assertEqual(manifest["schema"], "pdcat_budget_anchor_bank_v1")
                self.assertEqual(set(manifest["records"]), set(f.paths))
                self.assertEqual(manifest["calibration_sha256"], digest(f.out / "calibration.json"))
                self.assertEqual(calibration["semantic_gates"]["source"], "correct_agreement_q10")
                self.assertEqual(calibration["classes"]["12"]["domain"], "raw")
                self.assertEqual(calibration["classes"]["12"]["fallback_reason"], "fewer_than_50_known")
                self.assertEqual(calibration["classes"]["12"]["known_count"], 2)
                self.assertEqual(calibration["classes"]["12"]["positive_count"], 1)
                self.assertEqual(calibration["classes"]["12"]["negative_count"], 1)
                self.assertEqual(calibration["classes"]["12"]["unknown_excluded"], 3)
                self.assertEqual(len(calibration["gt_budget"]["support_masks"]), len(f.classes) - 12)
                for rel in f.paths:
                    row = manifest["records"][rel]
                    with np.load(str(f.out / row["path"]), allow_pickle=False) as a:
                        self.assertEqual(set(a.files), {"segment", "confidence"})
                        self.assertEqual(a["segment"].dtype, np.int16)
                        self.assertEqual(a["confidence"].dtype, np.float32)
                        self.assertEqual(a["segment"][0], -1)
                        self.assertEqual(a["segment"][2], 12 if rel == f.paths[0] else 13)
                        self.assertEqual(a["segment"][3], -1)
                        self.assertEqual(a["segment"][4], -1)
                        self.assertTrue(np.all(a["confidence"][a["segment"] == -1] == 0))
                    self.assertEqual(digest(f.out / row["path"]), row["sha256"])
                loader_spec = importlib.util.spec_from_file_location("strict_tests_fixture", HERE / "test_strict_datasets.py")
                loader = importlib.util.module_from_spec(loader_spec)
                loader_spec.loader.exec_module(loader)
                ds = loader.strict.PDCATStrictTrainDataset(adapter_root=str(f.root), dataset=dataset,
                        registration=f.registration, split=f.prefix, nb_mix_blks=0,
                        anchor_bank="derived_banks/" + f.registration,
                        instance_evidence_dir=str(f.instance), require_bank=True)
                data = ds.get_data(0)
                self.assertEqual(data["segment"][0], 0)
                self.assertEqual(data["segment"][2], 12)
                self.assertTrue(data["anchor_mask"][2])
                with self.assertRaises((ValueError, FileExistsError)):
                    f.run()

    def test_incomplete_or_mismatched_manifests_never_complete(self):
        mutations = [("teacher", "complete", False), ("teacher", "schema", "old"),
                     ("instance", "complete", False), ("instance", "classes", ["wrong"]),
                     ("instance", "support_sha256", "0" * 64), ("instance", "registration", "wrong")]
        for role, key, value in mutations:
            with self.subTest(role=role, key=key), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp)
                (f.tm if role == "teacher" else f.im)[key] = value
                f.write_manifests()
                with self.assertRaises((ValueError, OSError)):
                    f.run()
                self.assertFalse((f.out / "manifest.json").exists())

    def test_scene_coordinate_counts_and_point_ids_fail_closed(self):
        for kind in ("duplicate", "out_of_range", "reversed", "coord", "n_points", "scene", "sha", "missing"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp)
                rel = f.paths[0]
                if kind == "duplicate":
                    f.change_teacher(rel, point_index=np.array([0, 2, 2, 5, 10]))
                elif kind == "out_of_range":
                    f.change_teacher(rel, point_index=np.array([0, 2, 3, 5, f.count]))
                elif kind == "reversed":
                    f.change_teacher(rel, point_index=np.array([10, 5, 3, 2, 0]))
                elif kind == "coord":
                    f.im["records"][rel]["coord_sha256"] = "f" * 64
                elif kind == "n_points":
                    f.tm["scenes"][rel]["n_vertices"] += 1
                elif kind == "scene":
                    f.change_teacher(rel, scene_id=np.array("other"))
                elif kind == "sha":
                    f.im["records"][rel]["sha256"] = "0" * 64
                else:
                    del f.tm["scenes"][rel]
                f.write_manifests()
                with self.assertRaises((ValueError, OSError, KeyError)):
                    f.run()
                self.assertFalse((f.out / "manifest.json").exists())

    def test_support_chunks_share_original_scene_for_crossfit(self):
        paths = ["train/a_0", "train/a_1", "train/b_0"]
        ctx = dict(support={rel: [] for rel in paths},
                   bases={paths[0]: {"scene": "a"}, paths[1]: {"scene": "a"},
                          paths[2]: {"scene": "b"}}, classes=["b%d" % i for i in range(12)] + ["n"],
                   dataset="scpp", registration="scpp_k5_r1", adapter_sha256="a" * 64,
                   entry={"support_sha256": "b" * 64}, records=[])
        values = dict(ids=np.arange(60), label=np.full(60, 12), conf=np.full(60, .9),
                      prob=np.full(60, .9), margin=np.full(60, .8), agree=np.ones(60, dtype=bool))
        def known(context, inputs, rel, base):
            return np.full(60, 0 if rel == paths[2] else 12, dtype=np.int16)
        with mock.patch.object(bank, "load_base", return_value=np.full(60, -1, dtype=np.int16)), \
             mock.patch.object(bank, "load_known", side_effect=known), \
             mock.patch.object(bank, "load_scene", return_value=values):
            calibration = bank.collect_calibration(ctx, None)
        fit = calibration["classes"]["12"]
        self.assertEqual(fit["positive_scene_count"], 1)
        self.assertEqual(fit["scene_count"], 2)
        self.assertEqual(fit["fallback_reason"], "insufficient_independent_scenes")

    def test_cap_is_shared_across_chunks_of_one_scene(self):
        with tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
            out = Path(temp) / "pdcat_ext_train_v1"
            out.mkdir()
            paths = ["train/a_0", "train/a_1"]
            n = 3000
            base = np.full(n, -1, dtype=np.int16)
            def get_scene(context, inputs, rel):
                return dict(ids=np.arange(n), label=np.full(n, 12), conf=np.full(n, .9),
                            prob=np.full(n, .9), margin=np.full(n, .1 if rel == paths[0] else .8),
                            agree=np.ones(n, dtype=bool), instance_valid_count=n)
            ctx = dict(bases={rel: dict(coord_sha256="c" * 64, sha256="b" * 64) for rel in paths},
                       teacher={"scenes": {rel: {"sha256": "t" * 64} for rel in paths}},
                       instance={"records": {rel: {"sha256": "i" * 64,
                                                     "source_status": "derived_raw_prediction"} for rel in paths}})
            calibration = dict(semantic_gates=dict(min_prob=.5, min_margin=.1),
                               classes={"12": dict(domain="raw", threshold=.8, model=None)})
            from collections import Counter
            totals = dict(teacher_points=0, instance_valid_points=0, instance_total_points=0, zero_valid_samples=[],
                          agreement_points=0, base_protected_agreements=0, eligible_before_scene_cap=0,
                          anchor_points=0, scene_class_cap_skipped=0, class_counts=Counter())
            records = {}
            with mock.patch.object(bank, "load_base", return_value=base), \
                 mock.patch.object(bank, "load_scene", side_effect=get_scene):
                bank.build_group(ctx, None, paths, calibration, out, records, totals)
            self.assertEqual(records[paths[0]]["anchor_count"], 1096)
            self.assertEqual(records[paths[1]]["anchor_count"], 3000)
            self.assertEqual(totals["anchor_points"], 4096)
            self.assertEqual(totals["scene_class_cap_skipped"], 1904)

    def test_five_shot_fitted_calibration_and_bank_end_to_end(self):
        f = Fixture(self.temp.name, shot=5)
        f.run()
        manifest = json.loads((f.out / "manifest.json").read_text(encoding="utf-8"))
        calibration = json.loads((f.out / "calibration.json").read_text(encoding="utf-8"))
        fitted = calibration["classes"]["12"]
        self.assertEqual(fitted["domain"], "calibrated")
        self.assertEqual(fitted["known_count"], 200)
        self.assertEqual(fitted["positive_count"], 100)
        self.assertEqual(fitted["negative_count"], 100)
        self.assertEqual(fitted["unknown_excluded"], 100)
        self.assertEqual(len(fitted["oof"]["folds"]), 5)
        self.assertEqual({v["scene"] for v in fitted["oof"]["folds"]},
                         {"scene_%d" % i for i in range(5)})
        self.assertEqual(fitted["oof"]["selected_count"], 100)
        self.assertEqual(fitted["threshold"], .05)
        self.assertEqual(manifest["candidate_statistics"]["anchor_points"], 200)
        for rel in f.paths:
            row = manifest["records"][rel]
            with np.load(str(f.out / row["path"]), allow_pickle=False) as a:
                self.assertTrue(np.all(a["segment"][:20] == -1))
                self.assertTrue(np.all(a["segment"][20:60] == 12))
                np.testing.assert_allclose(a["confidence"][20:60], 1.)
                self.assertTrue(np.all(a["segment"][60:] == -1))

    def test_pava_matches_optional_sklearn_reference(self):
        try:
            from sklearn.isotonic import IsotonicRegression
        except ImportError:
            self.skipTest("optional sklearn unavailable")
        rng = np.random.RandomState(13)
        for _ in range(25):
            scores = rng.randint(0, 15, 150) / 14.0
            labels = rng.randint(0, 2, 150)
            points = np.linspace(0, 1, 101)
            expected = IsotonicRegression(out_of_bounds="clip").fit(scores, labels).predict(points)
            actual = bank.pava_apply(bank.pava_fit(scores, labels), points)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_build_applies_each_class_score_in_its_own_domain(self):
        with tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
            out = Path(temp) / "pdcat_ext_train_v1"
            out.mkdir()
            rel = "train/a"
            base = np.array([-1, -1, -1, -1, 0], dtype=np.int16)
            scene = dict(ids=np.arange(5), label=np.array([12, 12, 13, 13, 12]),
                         conf=np.array([.2, .8, .85, .7, .8], dtype=np.float32),
                         prob=np.full(5, .9), margin=np.full(5, .8), agree=np.ones(5, dtype=bool),
                         instance_valid_count=5)
            model = {"x": [.2, .8], "y": [0., 1.], "interpolation": "linear_clip"}
            calibration = dict(semantic_gates=dict(min_prob=.5, min_margin=.1),
                               classes={"12": dict(domain="calibrated", threshold=.7, model=model),
                                        "13": dict(domain="raw", threshold=.8, model=None)})
            ctx = dict(bases={rel: dict(coord_sha256="c" * 64, sha256="b" * 64)},
                       teacher={"scenes": {rel: {"sha256": "t" * 64}}},
                       instance={"records": {rel: {"sha256": "i" * 64,
                                                    "source_status": "derived_raw_prediction"}}})
            from collections import Counter
            totals = dict(teacher_points=0, instance_valid_points=0, instance_total_points=0, zero_valid_samples=[],
                          agreement_points=0, base_protected_agreements=0, eligible_before_scene_cap=0,
                          anchor_points=0, scene_class_cap_skipped=0, class_counts=Counter())
            records = {}
            with mock.patch.object(bank, "load_base", return_value=base), \
                 mock.patch.object(bank, "load_scene", return_value=scene):
                bank.build_group(ctx, None, [rel], calibration, out, records, totals)
            with np.load(str(out / records[rel]["path"]), allow_pickle=False) as z:
                np.testing.assert_array_equal(z["segment"], [-1, 12, 13, -1, -1])
                np.testing.assert_allclose(z["confidence"], [0, 1, .85, 0, 0], rtol=1e-6)
            self.assertEqual(totals["base_protected_agreements"], 1)

    def test_input_change_before_commit_does_not_write_complete_manifest(self):
        f = Fixture(self.temp.name)
        with mock.patch.object(bank.Inputs, "recheck", side_effect=ValueError("changed")):
            with self.assertRaisesRegex(ValueError, "changed"):
                f.run()
        self.assertTrue((f.out / "calibration.json").is_file())
        self.assertFalse((f.out / "manifest.json").exists())

    def test_unavailable_scene_is_kept_and_does_not_create_negative_examples(self):
        f = Fixture(self.temp.name, "scpp")
        rel = f.paths[0]
        f.set_unavailable(rel)
        f.run()
        manifest = json.loads((f.out / "manifest.json").read_text(encoding="utf-8"))
        calibration = json.loads((f.out / "calibration.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["complete"])
        self.assertTrue(manifest["artifact_inventory_complete"])
        self.assertFalse(manifest["prediction_coverage_complete"])
        self.assertEqual(manifest["unavailable_scenes"], [rel])
        self.assertEqual(manifest["candidate_statistics"]["zero_valid_samples"], [rel])
        row = manifest["records"][rel]
        self.assertEqual(row["instance_source_status"], "unavailable_original_prediction")
        self.assertEqual(row["candidate_count"], 0)
        self.assertEqual(row["anchor_count"], 0)
        self.assertEqual(calibration["classes"]["12"]["negative_count"], 0)
        self.assertEqual(calibration["classes"]["12"]["known_count"], 0)
        with np.load(str(f.out / row["path"]), allow_pickle=False) as z:
            self.assertTrue(np.all(z["segment"] == -1))
            self.assertTrue(np.all(z["confidence"] == 0))
        loader_spec = importlib.util.spec_from_file_location("strict_test_abstention", HERE / "test_strict_datasets.py")
        loader = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(loader)
        ds = loader.strict.PDCATStrictTrainDataset(adapter_root=str(f.root), dataset="scpp",
                registration=f.registration, split=f.prefix, nb_mix_blks=0,
                anchor_bank="derived_banks/" + f.registration,
                instance_evidence_dir=str(f.instance), require_bank=True)
        data = ds.get_data(0)
        self.assertFalse(data["ext_instance_valid"].any())
        self.assertFalse(data["anchor_mask"].any())

    def test_all_invalid_original_and_existing_zero_valid_are_distinguished(self):
        for status in ("original_all_invalid", "derived_raw_prediction"):
            with self.subTest(status=status), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp)
                rel = f.paths[0]
                f.set_unavailable(rel)
                f.set_source_status(rel, status)
                f.run()
                manifest = json.loads((f.out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["prediction_coverage_complete"], status == "derived_raw_prediction")
                self.assertEqual(manifest["candidate_statistics"]["zero_valid_samples"], [rel])
                self.assertEqual(manifest["records"][rel]["candidate_count"], 0)

    def test_false_abstention_claim_and_coverage_inconsistency_fail(self):
        for kind in ("bad_payload", "missing_list", "coverage_flag", "missing_policy"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp, "scpp")
                f.set_unavailable(f.paths[0], bad=(kind == "bad_payload"))
                if kind == "missing_list":
                    f.im["unavailable_scenes"] = []
                elif kind == "coverage_flag":
                    f.im["prediction_coverage_complete"] = True
                elif kind == "missing_policy":
                    del f.im["missing_teacher_policy"]
                f.write_manifests()
                with self.assertRaises((ValueError, OSError, KeyError)):
                    f.run()
                self.assertFalse((f.out / "manifest.json").exists())

    def test_source_provenance_and_prediction_hash_fail_closed(self):
        cases = ("unknown_version", "support_used", "gt_used", "missing_limitation", "source_hash",
                 "source_scene_hash", "missing_prediction_sha", "missing_producer_ref")
        for kind in cases:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp)
                proof = f.source["source_provenance"]
                scene = f.adapter["datasets"][f.dataset]["base_labels"][f.paths[0]]["scene"]
                if kind == "unknown_version":
                    proof["artifact_kind"] = "old_or_unknown"
                elif kind == "support_used":
                    proof["support_inputs_used"] = True
                elif kind == "gt_used":
                    proof["gt_inputs_used"] = True
                elif kind == "missing_limitation":
                    del proof["limitation"]
                elif kind == "source_scene_hash":
                    f.im["records"][f.paths[0]]["source_sha256"] = "0" * 64
                elif kind == "missing_prediction_sha":
                    del f.source["predictions"][scene]["sha256"]
                elif kind == "missing_producer_ref":
                    proof["producer_source_hashes"] = []
                dump(f.source_path, f.source)
                f.im["source_provenance"] = f.source
                f.im["source_manifest_sha256"] = "0" * 64 if kind == "source_hash" else digest(f.source_path)
                f.write_manifests()
                with self.assertRaises((ValueError, OSError, KeyError)):
                    f.run()
                self.assertFalse((f.out / "manifest.json").exists())

    def test_zero_instance_evidence_never_completes(self):
        f = Fixture(self.temp.name)
        for row in f.im["records"].values():
            row["valid_count"] = 0
        f.write_manifests()
        with self.assertRaisesRegex(ValueError, "globally invalid"):
            f.run()
        self.assertFalse((f.out / "manifest.json").exists())

    def test_semantic_fallback_and_no_unregistered_gt(self):
        self.assertEqual(bank.semantic_thresholds([], []),
                         dict(min_prob=.5, min_margin=.1, source="historical_fallback", correct_count=0))
        result = bank.semantic_thresholds([.4, .9], [.2, .8])
        self.assertEqual(result["source"], "correct_agreement_q10")
        self.assertAlmostEqual(result["min_prob"], .45)
        self.assertAlmostEqual(result["min_margin"], .26)


if __name__ == "__main__":
    unittest.main(verbosity=2)
