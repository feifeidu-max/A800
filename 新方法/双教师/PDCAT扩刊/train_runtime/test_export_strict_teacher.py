#!/usr/bin/env python3
"""CPU-only, in-memory tests for the strict RegionPLC exporter."""

import importlib.util
import io
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch


MODULE_PATH = Path(__file__).resolve().with_name("export_strict_teacher.py")
SPEC = importlib.util.spec_from_file_location("export_strict_teacher", str(MODULE_PATH))
export = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(export)


class FakeTrainer:
    def __init__(self):
        self.vlm_novel_proto = torch.ones((2, 512), dtype=torch.float32)
        self.seen = []

    def construct_3D_vlm_input(self, data):
        self.seen.append((data["color"].clone(), data["segment"].clone()))
        return dict(data=data, spatial_shape=torch.tensor([32, 32, 32]))

    def VLM_3D(self, data):
        rgb = data["data"]["color"][:, 0]
        classes = torch.round((rgb + 1) * 127.5 / 10).long() % 4
        logits = torch.full((len(classes), 4), -2.0)
        logits[torch.arange(len(classes)), classes] = 3.0
        return dict(seg_preds=classes, seg_scores=logits, all_feats=torch.ones((len(classes), 512)))

    def pseudo_label_selection(self, predictions, features, offset, ps_thresh):
        result = predictions.clone()
        result[result < 2] = -1
        return result


class FakePath:
    def __init__(self, path, existing=None):
        self.path = str(path)
        self.existing = existing or {}

    def __truediv__(self, other):
        return FakePath(self.path + "/" + str(other), self.existing)

    def exists(self):
        return self.path in self.existing

    def is_file(self):
        return self.exists()

    def read_bytes(self):
        return self.existing[self.path]

    def __str__(self):
        return self.path


class StrictTeacherTests(unittest.TestCase):
    def test_top1_is_maximum_not_class_zero_and_margin_is_top_two(self):
        logits = torch.tensor([[0., 2., 1.], [2., 1., 0.], [0., 0., 0.]])
        first, margin = export.top1_and_margin(logits)
        expected = torch.softmax(logits, dim=1)
        sorted_values = torch.sort(expected, dim=1, descending=True).values
        torch.testing.assert_close(first, sorted_values[:, 0])
        torch.testing.assert_close(margin, sorted_values[:, 0] - sorted_values[:, 1])
        self.assertGreater(float(first[0]), float(expected[0, 0]))
        self.assertAlmostEqual(float(margin[2]), 0.0)

    def test_top1_rejects_missing_or_nonfinite_evidence(self):
        for tensor in (torch.tensor([[0.]]), torch.tensor([[float("nan"), 1.]]), torch.tensor([1., 2.])):
            with self.subTest(tensor=tensor), self.assertRaises(ValueError):
                export.top1_and_margin(tensor)

    def test_voxel_original_ids_are_stable_and_one_per_voxel(self):
        coord = np.array([[0., 0., 0.], [0.001, 0., 0.], [0.04, 0., 0.],
                          [0.085, 0., 0.], [0.086, 0., 0.], [0.12, 0., 0.]], dtype=np.float32)
        first = export.voxel_pick(coord, 123)
        np.testing.assert_array_equal(first, export.voxel_pick(coord.copy(), 123))
        self.assertEqual(len(first), 4)
        self.assertEqual(len(set(first.tolist())), 4)
        self.assertTrue(np.all(first[1:] > first[:-1]))
        original_labels = np.array([17, 23, 41, 59, 61, 83])
        self.assertEqual(original_labels[first].tolist(), [original_labels[i] for i in first])

    def test_partitions_enforce_cap_and_cover_selected_ids_once(self):
        coord = np.random.RandomState(7).rand(103, 3).astype(np.float32)
        pieces = export.spatial_partitions(coord, 11)
        self.assertTrue(all(0 < len(piece) <= 11 for piece in pieces))
        np.testing.assert_array_equal(np.sort(np.concatenate(pieces)), np.arange(len(coord)))
        second = export.spatial_partitions(coord, 11)
        self.assertEqual([x.tolist() for x in pieces], [x.tolist() for x in second])

    def test_scene_output_keeps_original_ids_labels_and_confidence_aligned(self):
        coord = np.array([[0., 0., 0.], [0.001, 0., 0.], [0.04, 0., 0.],
                          [0.085, 0., 0.], [0.086, 0., 0.], [0.12, 0., 0.]], dtype=np.float32)
        color = np.repeat((np.arange(len(coord), dtype=np.float32) * 10)[:, None], 3, axis=1)
        labels = np.array([-1, 0, 1, -1, -1, 0], dtype=np.int32)
        adapter = dict(geometry_root=Path("/unused"), spec=dict(
            base_labels={"train/scene": dict(n_points=len(coord))},
            base_names=["b0", "b1"], classes=["b0", "b1", "n0", "n1"]))
        trainer = FakeTrainer()
        geometry = dict(coord=coord, color=color, normal=np.zeros_like(coord), name="scene")
        with mock.patch.object(export, "load_geometry", return_value=geometry), \
             mock.patch.object(export, "load_base", return_value=labels), \
             mock.patch.object(export, "check_gpu_deadline"), \
             mock.patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self):
            result = export.scene_arrays(adapter, "train/scene", {"geometry": {}}, trainer, torch,
                                         {"ps": 0.6, "ai": 0.9, "enable_ai": True}, 2, False,
                                         {"x": 1}, "proto-sha")
        ids = result["point_index"]
        np.testing.assert_array_equal(result["raw_pred"], ids % 4)
        for colors, segments in trainer.seen:
            original_ids = torch.round((colors[:, 0] + 1) * 127.5 / 10).long().numpy()
            np.testing.assert_array_equal(segments.numpy(), labels[original_ids])
        self.assertEqual(int(result["n_vertices"]), len(coord))
        self.assertNotIn("all_feats", result)
        self.assertTrue(np.all(result["vlm_top1_prob"] > 0.9))
        self.assertTrue(np.all(result["vlm_margin"] > 0.9))

    def test_refinement_does_not_fill_base_labels(self):
        trainer = FakeTrainer()
        pred = torch.tensor([0, 0, 2])
        feats = torch.ones((3, 512))
        labels = torch.tensor([0, -1, -1])
        ps, ai = export.refine_predictions(torch, trainer, pred, feats, labels, 2, 4, .6, .9, True)
        self.assertEqual(ps.tolist(), [-1, -1, 2])
        self.assertEqual(ai.tolist(), [-1, 2, 2])
        _, disabled = export.refine_predictions(torch, trainer, pred, feats, labels, 2, 4, .6, .9, False)
        self.assertEqual(disabled.tolist(), ps.tolist())

    def test_different_support_sha_rejects_resume(self):
        previous = {"adapter_sha256": "a", "support_sha256": "support-1", "config_sha256": "c"}
        current = dict(previous, support_sha256="support-2")
        export.check_resume_identity(previous, dict(previous))
        with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
            export.check_resume_identity(previous, current)

    def test_original_gt_read_is_rejected_before_any_path_open(self):
        with mock.patch.object(export, "inside", side_effect=AssertionError("file access")) as access:
            for name in ("segment.npy", "segment200.npy", "instance.npy", "../coord.npy"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "forbidden"):
                    export.geometry_path(Path("/data"), "train/scene", name)
            access.assert_not_called()

    def test_incomplete_adapter_fails_before_other_reads(self):
        payload = json.dumps({"schema": "pdcat_budget_adapter_v1", "complete": False}).encode()
        with mock.patch.object(Path, "resolve", lambda path, strict=False: path), \
             mock.patch.object(Path, "read_bytes", return_value=payload), \
             mock.patch.object(export, "inside", side_effect=AssertionError("unexpected access")) as access:
            with self.assertRaisesRegex(ValueError, "not complete"):
                export.load_adapter("adapter.json", "sc200", 1, 1)
            access.assert_not_called()

    def test_archive_resume_checks_hash_identity_and_point_order(self):
        identity = {"support_sha256": "support-a"}
        content = dict(scene_id=np.array("scene"), relative_path=np.array("train/scene"),
                       point_index=np.array([0, 3], dtype=np.int64), n_vertices=np.array(4),
                       raw_pred=np.array([1, 2]), ps_pred=np.array([-1, 2]), orig_ai=np.array([-1, 2]),
                       vlm_top1_prob=np.array([.9, .8]), vlm_margin=np.array([.8, .6]),
                       region_label_space=np.array("basefirst"), identity_sha256=np.array(export.digest_json(identity)),
                       prototype_sha256=np.array("proto-a"))
        row = {"sha256": "correct", "relative_path": "train/scene", "n_vertices": 4, "n_exported": 2,
               "n_uncovered": 2, "coverage": .5, "prototype_sha256": "proto-a"}
        original_load = np.load

        def validate(values, digest="correct", expected_identity=identity):
            stream = io.BytesIO()
            np.savez_compressed(stream, **values)
            payload = stream.getvalue()
            with mock.patch.object(Path, "is_file", return_value=True), \
                 mock.patch.object(export, "sha_file", return_value=digest), \
                 mock.patch.object(export.np, "load", side_effect=lambda path, **kw: original_load(io.BytesIO(payload), **kw)):
                export.validate_scene_archive(Path("scene.npz"), row, expected_identity, 4, False)

        validate(content)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate(content, digest="changed")
        with self.assertRaisesRegex(ValueError, "identity"):
            validate(content, expected_identity={"support_sha256": "support-b"})
        with self.assertRaisesRegex(ValueError, "identity"):
            validate(dict(content, prototype_sha256=np.array("proto-b")))
        with self.assertRaisesRegex(ValueError, "point IDs"):
            validate(dict(content, point_index=np.array([3, 0])))

    def test_oom_does_not_write_complete_manifest(self):
        args = SimpleNamespace(scene_limit=0, repo=".", save_features=False)
        adapter = {"spec": {"classes": ["a"]}}
        writes = []
        with mock.patch.object(export, "write_json_atomic", side_effect=lambda path, data: writes.append((str(path), data))), \
             mock.patch.object(export, "scene_input_identity", return_value={"geometry": {}}), \
             mock.patch.object(export, "check_gpu_deadline"), \
             mock.patch.object(export, "init_teacher", side_effect=RuntimeError("simulated OOM")):
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                export.run_locked(args, adapter, {}, {"support_sha256": "a"}, ["train/scene"],
                                  Path("/weight"), Path("/clip"), FakePath("out"))
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0][0], "out/progress.json")
        self.assertIs(writes[0][1]["complete"], False)

    def test_config_is_parsed_without_executing_custom_imports(self):
        transforms = [dict(type="CenterShift", apply_z=True),
                      dict(type="GridSample", grid_size=0.02, mode="train", hash_type="fnv"),
                      dict(type="CenterShift", apply_z=False), dict(type="NormalizeColor"),
                      dict(type="ToTensor"), dict(type="Collect", keys=("coord", "color", "segment"))]
        data = dict(num_bases=12, num_base_novels=57,
                    train=dict(type="ScanNet200Dataset_REGISTrain", split="train"),
                    regis1=dict(type="ScanNet200Dataset_REGIS", k_shot=1, seed=10, transform=transforms))
        source = ("custom_imports = __import__('os').system('must-not-run')\n"
                  "data = {!r}\nk_shot = 1\nps_thresh = 0.6\nai_thresh = 0.9\n".format(data)).encode()
        adapter = {"spec": {"base_names": list(range(12)), "classes": list(range(57))}}
        with mock.patch.object(Path, "read_bytes", return_value=source), \
             mock.patch("os.system", side_effect=AssertionError("config executed")) as system:
            result = export.parse_config(Path("ignored.py"), "sc200", 1, 1, adapter)
            system.assert_not_called()
        self.assertEqual(result["train_split"], "train")
        self.assertEqual(result["transforms"], transforms)
        source = source.replace(b"ps_thresh = 0.6", b"ps_thresh = __import__('os').system('bad')")
        with mock.patch.object(Path, "read_bytes", return_value=source), self.assertRaisesRegex(ValueError, "nonliteral"):
            export.parse_config(Path("ignored.py"), "sc200", 1, 1, adapter)

    def test_short_test_does_not_commit_a_complete_manifest(self):
        identity = {"support_sha256": "a"}
        binding = {"geometry": {}, "n_points": 4}
        row = {"input": binding, "relative_path": "train/scene", "prototype_sha256": "p", "n_vertices": 4}
        progress = dict(schema=export.SCHEMA, complete=False, status="short_probe", identity=identity,
                        prototypes={"sha256": "p"}, scenes={"train/scene": row})
        archive = io.BytesIO()
        np.savez_compressed(archive, prototypes=np.ones((2, 512), dtype=np.float32),
                            identity_sha256=np.array(export.digest_json(identity)), support_sha256=np.array("a"))
        existing = {"out/progress.json": json.dumps(progress).encode(), "out/prototypes.npz": archive.getvalue()}
        args = SimpleNamespace(scene_limit=1, repo=".", save_features=False)
        adapter = {"entry": {"support_sha256": "a"}, "spec": {"classes": list(range(4)),
                                                                 "novel_names": ["n0", "n1"]}}
        original_load = np.load
        with mock.patch.object(export, "sha_file", return_value="p"), \
             mock.patch.object(export, "scene_input_identity", return_value=binding), \
             mock.patch.object(export, "validate_scene_archive"), \
             mock.patch.object(export, "init_teacher", side_effect=AssertionError("unexpected GPU")), \
             mock.patch.object(export, "write_json_atomic", side_effect=AssertionError("unexpected write")), \
             mock.patch.object(export.np, "load", side_effect=lambda path, **kw: original_load(io.BytesIO(archive.getvalue()), **kw)):
            export.run_locked(args, adapter, {}, identity, ["train/scene"], Path("/weight"),
                              Path("/clip"), FakePath("out", existing))

    def test_gpu_deadline_supports_utc8_and_fails_closed(self):
        end = datetime(2026, 11, 28, 0, 0, tzinfo=timezone(timedelta(hours=8)))
        for value in ("2026-11-28T00:00:00+08:00", "2026-11-28 00:00", "2026-11-27T16:00:00Z"):
            with self.subTest(value=value), mock.patch.dict(export.os.environ, {"PDCAT_GPU_DEADLINE_UTC8": value}):
                self.assertEqual(export.check_gpu_deadline(end - timedelta(seconds=300)), 300)
                with self.assertRaises(export.DeadlineReached):
                    export.check_gpu_deadline(end - timedelta(seconds=299))
        with mock.patch.dict(export.os.environ, {"PDCAT_GPU_DEADLINE_UTC8": ""}):
            with self.assertRaisesRegex(ValueError, "required"):
                export.check_gpu_deadline(end)
        with mock.patch.dict(export.os.environ, {"PDCAT_GPU_DEADLINE_UTC8": "bad"}):
            with self.assertRaisesRegex(ValueError, "invalid"):
                export.check_gpu_deadline(end)

    def test_deadline_exit_is_partial_and_nonzero(self):
        args = ["--adapter", "adapter.json", "--dataset", "sc200", "--shot", "1", "--fold", "1",
                "--config", "config.py", "--repo", "repo", "--out-dir", "output"]
        with mock.patch.object(export, "run", side_effect=export.DeadlineReached("deadline")), \
             mock.patch("sys.stderr", new_callable=io.StringIO) as error:
            self.assertEqual(export.main(args), 75)
        self.assertIn("STRICT_TEACHER_PARTIAL", error.getvalue())
        self.assertIn("complete=false", error.getvalue())

    def test_escaping_paths_are_rejected(self):
        for value in ("../train/a", "train/../a", "train//a", "/train/a", "C:/train/a", "train\\a"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                export.checked_relative(value)
        self.assertEqual(export.checked_relative("train/scene_0"), "train/scene_0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
