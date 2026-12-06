#!/usr/bin/env python3
"""CPU-only synthetic fixtures for training reliability fitting."""

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_training_reliability as fit
import reliability_sampling as rs
import pdcat_trainer as trainer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def save_npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), value, allow_pickle=False)


class Fixture:
    def __init__(self, root, n_scenes=25):
        root = Path(root)
        self.adapter = root / "adapter"
        self.teacher = root / "teacher"
        self.instance = root / "instance"
        self.predictions = root / "predictions"
        self.geometry = root / "raw_geometry_must_not_be_opened"
        for path in (self.adapter, self.teacher, self.instance, self.predictions):
            path.mkdir(parents=True)
        self.output = root / "output"
        self.classes = ["base%d" % i for i in range(12)] + ["novel"]
        self.key = "sc200_k1_r1"
        self.n = 16
        self.paths = ["train/scene%03d" % i for i in range(n_scenes)]
        bases = {}
        for rel in self.paths:
            base = np.array(list(range(12)) + [-1, -1, -1, -1], dtype=np.int16)
            path = "base/sc200/{}.npy".format(rel)
            save_npy(self.adapter / path, base)
            bases[rel] = dict(path=path, n_points=self.n, sha256=sha(self.adapter / path),
                              coord_sha256="c" * 64, scene=rel.split("/")[1], relative_chunk=None)
        support_hash = "a" * 64
        mask = np.zeros(self.n, dtype=np.bool_)
        mask[14] = True
        mask_path = "masks/sc200/100/{}.npy".format(self.paths[0])
        save_npy(self.adapter / mask_path, mask)
        support = dict(relative_path=self.paths[0], raw_id=100, basefirst_id=12,
                       scene=bases[self.paths[0]]["scene"], relative_chunk=None, n_points=self.n,
                       coord_sha256="c" * 64, mask_path=mask_path,
                       mask_sha256=sha(self.adapter / mask_path), positive_count=1)
        reg_path = "registrations/{}.json".format(self.key)
        write_json(self.adapter / reg_path, dict(schema="pdcat_budget_registration_v1", dataset="sc200",
                   shot=1, fold=1, support_sha256=support_hash, records=[support]))
        self.adapter_json = dict(schema="pdcat_budget_adapter_v1", complete=True,
            datasets=dict(sc200=dict(base_names=self.classes[:12], novel_names=self.classes[12:],
                classes=self.classes, original_geometry_root=str(self.geometry),
                allowed_train_prefixes=["train"], base_labels=bases,
                raw_id_to_basefirst={str(i): i for i in range(12)},
                official_class_table_sha256="d" * 64)),
            registrations={self.key: dict(dataset="sc200", shot=1, fold=1, path=reg_path,
                                          sha256=sha(self.adapter / reg_path), support_sha256=support_hash)})
        self.adapter_json["datasets"]["sc200"]["raw_id_to_basefirst"]["100"] = 12
        write_json(self.adapter / "adapter.json", self.adapter_json)
        adapter_sha = sha(self.adapter / "adapter.json")
        evidence = [dict(relative_path=support["relative_path"], raw_id=100, basefirst_id=12,
                         mask_sha256=support["mask_sha256"],
                         base_sha256=bases[self.paths[0]]["sha256"],
                         geometry={"coord.npy": "c" * 64, "color.npy": "b" * 64, "normal.npy": "a" * 64})]
        identity = dict(schema=fit.ex.SCHEMA, dataset="sc200", shot=1, fold=1,
            adapter_sha256=adapter_sha, registration_sha256=sha(self.adapter / reg_path),
            support_sha256=support_hash, support_evidence=evidence, prefix="train",
            scene_inventory_sha256=fit.ex.digest_json(sorted(self.paths)), scene_count=len(self.paths),
            save_features=True, config_sha256="e" * 64,
            teacher_weight_sha256=fit.ex.WEIGHT_SHA256, clip_sha256=fit.ex.CLIP_SHA256,
            teacher_code_sha256="f" * 64, exporter_sha256="1" * 64, grid_size=.02,
            voxel_cap=1000, partition="deterministic_longest_axis_median", seed_policy="sha256_relative_path_v1",
            config=dict(ps=.6, ai=.9, enable_ai=True))
        identity_sha = fit.ex.digest_json(identity)
        proto_path = self.teacher / "prototypes.npz"
        np.savez_compressed(str(proto_path), prototypes=np.zeros((1, 512), dtype=np.float32),
                            identity_sha256=np.array(identity_sha), support_sha256=np.array(support_hash))
        proto_sha = sha(proto_path)
        semantic, instance, source_files, source_predictions, statuses = {}, {}, {}, {}, {}
        for number, rel in enumerate(self.paths):
            name = rel.split("/")[1]
            raw = np.arange(self.n, dtype=np.int32) % 12
            raw[14] = 12
            features = np.zeros((self.n, 512), dtype=np.float16)
            features[np.arange(self.n), np.arange(self.n) % 12] = 1
            if number % 3 == 0:
                features[1, :] = 0
                features[1, 0] = 1
            ids = np.arange(self.n, dtype=np.int64)
            sem_path = self.teacher / (name + ".npz")
            np.savez_compressed(str(sem_path), scene_id=np.array(name), relative_path=np.array(rel),
                point_index=ids, n_vertices=np.array(self.n, dtype=np.int64), raw_pred=raw,
                ps_pred=np.full(self.n, -1, dtype=np.int32), orig_ai=np.full(self.n, 12, dtype=np.int32),
                vlm_top1_prob=np.linspace(.6, .9, self.n, dtype=np.float32),
                vlm_margin=np.linspace(.1, .5, self.n, dtype=np.float32),
                region_label_space=np.array("basefirst"), identity_sha256=np.array(identity_sha),
                prototype_sha256=np.array(proto_sha), all_feats=features)
            semantic[rel] = dict(relative_path=rel, n_vertices=self.n, n_exported=self.n,
                n_uncovered=0, coverage=1.0, prototype_sha256=proto_sha, sha256=sha(sem_path),
                input=dict(relative_path=rel, n_points=self.n, base_sha256=bases[rel]["sha256"],
                           geometry={"coord.npy": "c" * 64, "color.npy": "b" * 64, "normal.npy": "a" * 64}))
            label = raw.astype(np.int16)
            confidence = np.linspace(.2, .9, self.n, dtype=np.float32)
            valid = np.ones(self.n, dtype=np.bool_)
            valid[2] = False
            inst_rel = "payloads/{}.npz".format(rel)
            inst_path = self.instance / inst_rel
            inst_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(inst_path), instance_label=label, instance_conf=confidence, instance_valid=valid)
            source_sha = hashlib.sha256(("cache-" + name).encode()).hexdigest()
            instance[rel] = dict(path=inst_rel, sha256=sha(inst_path), n_points=self.n,
                coord_sha256="c" * 64, valid_count=int(valid.sum()), source_status="derived_raw_prediction",
                source_sha256=source_sha, parent="train/" + name)
            pred_path = self.predictions / (name + ".pth")
            pred_path.write_bytes(b"not a torch file; hash verification only")
            source_files[name] = source_sha
            source_predictions[name] = dict(path=str(pred_path), sha256=sha(pred_path))
            statuses[name] = "derived_raw_prediction"
        self.manifest = dict(schema=fit.ex.SCHEMA, complete=True, identity=identity,
                             prototypes=dict(sha256=proto_sha, support_sha256=support_hash), scenes=semantic)
        write_json(self.teacher / "manifest.json", self.manifest)
        self.source = dict(schema="pdcat_instance_source_manifest_v1", complete=True,
            source_kind="derived_raw_prediction", dataset="sc200", adapter_sha256=adapter_sha,
            class_space="basefirst", class_names=self.classes, official_class_table_sha256="d" * 64,
            source_provenance=dict(artifact_kind="CPU_reprojection_of_annotation_free_predictions",
                support_inputs_used=False, gt_inputs_used=False, scope="fixture", limitation="synthetic"),
            source_status=statuses, unavailable_parent_scenes=[], files=source_files, predictions=source_predictions)
        source_path = self.instance / "source.json"
        write_json(source_path, self.source)
        self.inst_manifest = dict(schema="pdcat_instance_evidence_v1", complete=True,
            adapter_sha256=adapter_sha, dataset="sc200", registration=self.key, shot=1, fold=1,
            support_sha256=support_hash, classes=self.classes, source_class_names=self.classes,
            source_class_space="basefirst", source_to_basefirst=list(range(len(self.classes))),
            support_independent=True, missing_teacher_policy="explicit_abstention",
            artifact_inventory_complete=True, prediction_coverage_complete=True, unavailable_scenes=[],
            source_manifest=str(source_path), source_manifest_sha256=sha(source_path),
            source_provenance=self.source, records=instance)
        write_json(self.instance / "manifest.json", self.inst_manifest)
        self.args = SimpleNamespace(adapter=str(self.adapter / "adapter.json"),
            prior_teacher_dir=str(self.teacher), teacher_dir=str(self.teacher), instance_dir=str(self.instance),
            registration=self.key, out_dir=str(self.output), max_fit_scenes=15, max_dev_scenes=6)


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="reliability_test_")
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)

    def test_end_to_end_payload_trainer_and_dev(self):
        path, payload = fit.run(self.f.args)
        self.assertTrue(path.is_file())
        saved = json.loads(path.read_text(encoding="utf-8"))
        model, q = trainer.reliability_from_payload(saved, "a" * 64, self.f.classes)
        self.assertGreater(model.prior_records_used, 0)
        self.assertEqual(model.class_records_used, 1)
        self.assertEqual(payload["counts"]["class_candidates"], 4)
        self.assertEqual(payload["counts"]["class_unknown_gt_excluded"], 3)
        self.assertEqual(set(q), {"semantic_margin", "instance_conf"})
        prov = payload["provenance"]
        self.assertIn("native base points excluded", prov["mask_semantics"]["class_evidence"])
        self.assertIn("simulated-novel ground truth", prov["mask_semantics"]["prior"])
        self.assertFalse(set(prov["fit_scene_ids"]) & set(prov["dev_scene_ids"]))
        self.assertFalse(set(prov["fit_query_scene_ids"]) &
                         {x["scene"] for rows in prov["meta_support"].values() for x in rows})
        self.assertGreater(payload["counts"]["prior_unknown_gt_excluded"], 0)
        self.assertGreater(payload["counts"]["prior_known_instance_unknown"], 0)
        for k in ("1", "5"):
            self.assertEqual(set(payload["development"][k]["precision"]), {"25", "50", "75"})
            self.assertGreater(payload["development"][k]["instance_unknown_global_fallback"], 0)

    def test_current_teacher_can_be_distinct_and_without_features(self):
        current = Path(self.temp.name) / "current_teacher"
        current.mkdir()
        manifest = json.loads(json.dumps(self.f.manifest))
        manifest["identity"]["save_features"] = False
        identity_sha = fit.ex.digest_json(manifest["identity"])
        proto = current / "prototypes.npz"
        np.savez_compressed(str(proto), prototypes=np.zeros((1, 512), dtype=np.float32),
                            identity_sha256=np.array(identity_sha), support_sha256=np.array("a" * 64))
        proto_sha = sha(proto)
        manifest["prototypes"]["sha256"] = proto_sha
        keep = np.arange(0, self.f.n, 2)
        per_point = {"point_index", "raw_pred", "ps_pred", "orig_ai", "vlm_top1_prob", "vlm_margin"}
        for rel, row in manifest["scenes"].items():
            name = rel.split("/")[1] + ".npz"
            with np.load(str(self.f.teacher / name), allow_pickle=False) as original:
                fields = {key: original[key] for key in original.files if key != "all_feats"}
            for key in per_point:
                fields[key] = fields[key][keep]
            fields["identity_sha256"] = np.array(identity_sha)
            fields["prototype_sha256"] = np.array(proto_sha)
            np.savez_compressed(str(current / name), **fields)
            row.update(sha256=sha(current / name), prototype_sha256=proto_sha,
                       n_exported=len(keep), n_uncovered=self.f.n - len(keep), coverage=.5)
        write_json(current / "manifest.json", manifest)
        self.f.args.teacher_dir = str(current)
        _, payload = fit.run(self.f.args)
        self.assertGreater(payload["model"]["class_records_used"], 0)
        trainer.reliability_from_payload(payload, "a" * 64, self.f.classes)

    def test_real_ps_ai_labels_and_unknown_exclusion(self):
        proto = np.zeros((12, 512), dtype=np.float32)
        proto[np.arange(12), np.arange(12)] = 1
        feats = np.zeros((5, 512), dtype=np.float16)
        feats[0, 0] = feats[1, 0] = feats[2, 0] = feats[3, 1] = 1
        feats[4, 0] = -1
        result = fit.simulate_ps_ai(np.array([0, 0, 1, 12, 12]), feats, proto, .6, .9)
        np.testing.assert_array_equal(result, [0, 0, 0, 1, -1])
        records = np.zeros(5, dtype=fit.RECORD_DTYPE)
        records["target"] = result
        records["known"] = [0, 1, 0, -1, -1]
        records["raw"] = [0, 0, 1, 12, 12]
        records["instance"] = [0, 0, 1, 12, 12]
        records["valid"] = True
        records["margin"] = records["confidence"] = .8
        acc = fit.GroupEvidence()
        acc.add("s", records, {"semantic_margin": .5, "instance_conf": .5})
        self.assertEqual(acc.unknown, 1)
        self.assertEqual(sum(v[0] for v in acc.groups.values()), 3)
        self.assertEqual(sum(v[1] for v in acc.groups.values()), 2)

    def test_native_base_excluded_only_from_actual_class_evidence(self):
        scene = dict(point_index=np.array([0, 2, 3, 4, 5]),
                     raw_pred=np.array([12, 12, 12, 12, 12]),
                     orig_ai=np.array([12, 12, 12, 12, 12]),
                     vlm_top1_prob=np.full(5, .9), vlm_margin=np.full(5, .8))
        base = np.array([0, -1, 11, -1, -1, -1], dtype=np.int16)
        known = np.array([0, -1, 11, 12, 13, -1], dtype=np.int16)
        inst = (np.full(5, 12, dtype=np.int16), np.full(5, .8, dtype=np.float32),
                np.ones(5, dtype=np.bool_))
        q = {"semantic_margin": .5, "instance_conf": .5}
        records = fit.make_class_records(scene, base, known, inst)
        np.testing.assert_array_equal(records["target"], [-1, -1, 12, 12, 12])
        np.testing.assert_array_equal(records["known"], [-1, -1, 12, 13, -1])
        actual = fit.GroupEvidence()
        actual.add("scene", records, q)
        self.assertEqual(list(actual.groups.values()), [[2, 1]])
        self.assertEqual(actual.unknown, 1)

        changed_base = base.copy()
        changed_known = known.copy()
        changed_base[[0, 2]] = [7, 0]
        changed_known[[0, 2]] = [7, 0]
        changed_scene = dict(scene)
        changed_scene["raw_pred"] = np.array([0, 1, 12, 12, 12])
        changed_scene["orig_ai"] = np.array([13, 13, 12, 12, 12])
        changed = fit.GroupEvidence()
        changed.add("scene", fit.make_class_records(changed_scene, changed_base, changed_known, inst), q)
        self.assertEqual(actual.groups, changed.groups)
        self.assertEqual((actual.candidates, actual.unknown, actual.invalid),
                         (changed.candidates, changed.unknown, changed.invalid))

        # Simulated novel targets must still be judged on hidden base ground truth.
        simulated = np.zeros(5, dtype=np.int16)
        prior = fit.GroupEvidence()
        prior.add("scene", fit.make_records(scene, simulated, base, inst), q)
        self.assertEqual(list(prior.groups.values()), [[2, 1]])
        changed_prior = fit.GroupEvidence()
        changed_prior.add("scene", fit.make_records(scene, simulated, changed_base, inst), q)
        self.assertEqual(list(changed_prior.groups.values()), [[2, 1]])
        changed_base[2] = 1
        changed_prior = fit.GroupEvidence()
        changed_prior.add("scene", fit.make_records(scene, simulated, changed_base, inst), q)
        self.assertEqual(list(changed_prior.groups.values()), [[2, 0]])

    def test_split_original_scene_is_deterministic_and_disjoint(self):
        groups = {"scene%d" % i: ["chunk_a", "chunk_b"] for i in range(100)}
        forced = {"scene0", "scene7"}
        a = fit.split_groups("scpp", groups, forced, 20, 10)
        b = fit.split_groups("scpp", dict(reversed(list(groups.items()))), forced, 20, 10)
        self.assertEqual(a, b)
        self.assertTrue(forced <= a[0])
        self.assertFalse(a[0] & a[1])
        self.assertFalse(a[2] & a[1])

    def test_support_prefix_is_five_distinct_fit_scenes(self):
        inputs = fit.Inputs()
        ctx = fit.load_context(self.f.args, inputs)
        _, dev, eligible = fit.split_groups("sc200", ctx["groups"], ctx["support_groups"], 15, 6)
        selected, protos = fit.choose_meta_support(ctx, inputs, eligible)
        for cls, rows in selected.items():
            self.assertEqual(len({r[0] for r in rows}), 5)
            self.assertFalse({r[0] for r in rows} & dev)
            np.testing.assert_allclose(protos[1][cls], rows[0][2])
            expected = np.average([r[2] for r in rows], axis=0, weights=[r[3] for r in rows])
            np.testing.assert_allclose(protos[5][cls], expected)

    def test_schema_hash_and_missing_features_fail_without_output(self):
        manifest_path = self.f.teacher / "manifest.json"
        self.f.manifest["schema"] = "wrong"
        write_json(manifest_path, self.f.manifest)
        with self.assertRaises(ValueError):
            fit.run(self.f.args)
        self.assertFalse((self.f.output / "reliability.json").exists())
        self.f.manifest["schema"] = fit.ex.SCHEMA
        write_json(manifest_path, self.f.manifest)
        rel = self.f.paths[0]
        scene_path = self.f.teacher / (rel.split("/")[1] + ".npz")
        with scene_path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fit.run(self.f.args)
        self.assertFalse((self.f.output / "reliability.json").exists())

    def test_missing_features_and_source_prediction_hash_fail(self):
        rel = self.f.paths[0]
        scene_path = self.f.teacher / (rel.split("/")[1] + ".npz")
        with np.load(str(scene_path), allow_pickle=False) as data:
            fields = {key: data[key] for key in data.files if key != "all_feats"}
        np.savez_compressed(str(scene_path), **fields)
        self.f.manifest["scenes"][rel]["sha256"] = sha(scene_path)
        write_json(self.f.teacher / "manifest.json", self.f.manifest)
        with self.assertRaisesRegex(ValueError, "missing all_feats"):
            fit.run(self.f.args)
        self.assertFalse((self.f.output / "reliability.json").exists())
        another = Fixture(Path(self.temp.name) / "another")
        (another.predictions / "scene000.pth").write_bytes(b"changed source prediction")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fit.run(another.args)
        self.assertFalse((another.output / "reliability.json").exists())

    def test_not_fittable_with_fewer_than_five_support_scenes(self):
        inputs = fit.Inputs()
        ctx = fit.load_context(self.f.args, inputs)
        eligible = set(sorted(ctx["groups"])[:4])
        with self.assertRaisesRegex(ValueError, "fewer than five"):
            fit.choose_meta_support(ctx, inputs, eligible)
        self.assertFalse((self.f.output / "reliability.json").exists())

    def test_python38_grammar(self):
        for filename in ("fit_training_reliability.py", "test_fit_training_reliability.py"):
            ast.parse((HERE / filename).read_text(encoding="utf-8"), feature_version=(3, 8))

    def test_fp16_features_and_instance_point_index(self):
        inputs = fit.Inputs()
        ctx = fit.load_context(self.f.args, inputs)
        scene = fit.load_scene(ctx, inputs, ctx["prior"], self.f.paths[0], features=True)
        self.assertEqual(scene["all_feats"].dtype, np.float16)
        self.assertEqual(scene["all_feats"].shape, (16, 512))
        labels, conf, valid = fit.load_instance(ctx, inputs, self.f.paths[0], np.array([14, 2, 0]))
        np.testing.assert_array_equal(labels, [12, 2, 0])
        np.testing.assert_array_equal(valid, [True, False, True])
        self.assertGreater(conf[0], conf[2])

    def test_unknown_instance_is_not_false_agreement(self):
        records = np.zeros(3, dtype=fit.RECORD_DTYPE)
        records["target"] = [0, 0, 0]
        records["known"] = [0, 1, 1]
        records["raw"] = [0, 0, 0]
        records["instance"] = [0, 1, -1]
        records["valid"] = [True, True, False]
        records["margin"] = records["confidence"] = .8
        acc = fit.GroupEvidence()
        acc.add("s", records, {"semantic_margin": .5, "instance_conf": .5})
        self.assertEqual(acc.invalid, 1)
        self.assertEqual(sum(v[0] for v in acc.groups.values()), 2)
        self.assertEqual({key[2] for key in acc.groups}, {3, 7})

    def test_grouped_fit_equals_reference(self):
        q = {"semantic_margin": .5, "instance_conf": .5}
        arrays = []
        prior, classes = fit.GroupEvidence(), fit.GroupEvidence()
        for scene, group in (("a", prior), ("b", prior), ("a", classes)):
            data = np.zeros(9, dtype=fit.RECORD_DTYPE)
            data["target"] = np.arange(9) % 2 + (12 if group is classes else 0)
            data["known"] = np.where(np.arange(9) % 3, data["target"], 11)
            data["raw"] = np.arange(9) % 2
            data["instance"] = np.arange(9) % 3
            data["margin"] = np.linspace(.1, .9, 9)
            data["confidence"] = np.linspace(.9, .1, 9)
            data["valid"] = True
            group.add(scene, data, q)
            arrays.append((scene, group, data))
        def evidence(group):
            matching = [(s, d) for s, g, d in arrays if g is group]
            return rs.CorrectnessEvidence(
                np.concatenate([np.full(len(d), s) for s, d in matching]),
                np.concatenate([d["target"] for _, d in matching]),
                np.concatenate([fit.bins_for(d, q) for _, d in matching]),
                np.concatenate([d["target"] == d["known"] for _, d in matching]),
                np.ones(sum(len(d) for _, d in matching), dtype=bool))
        expected = rs.fit_reliability(evidence(prior), evidence(classes))
        actual = fit.fit_grouped(prior, classes)
        for field in rs.ReliabilityModel.__slots__:
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field))

    def test_exact_fit_median_and_conflicting_masks(self):
        median = fit.ExactMedian()
        values = np.array([0, .2, .4, .9, 1, .6], dtype=np.float32)
        median.add(values[:3]); median.add(values[3:]); median.prepare()
        median.add_low(values[:3]); median.add_low(values[3:])
        self.assertEqual(median.value(), float(np.median(values.astype(np.float64))))
        inputs = fit.Inputs()
        ctx = fit.load_context(self.f.args, inputs)
        base = fit.load_base(ctx, inputs, self.f.paths[0]).copy()
        base[14] = 0
        with self.assertRaisesRegex(ValueError, "conflicting"):
            fit.known_gt(ctx, inputs, self.f.paths[0], base)


if __name__ == "__main__":
    unittest.main()
