#!/usr/bin/env python3
"""CPU-only synthetic checks; no third-party module substitution or model/GT."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("standard_views", Path(__file__).with_name("cache_views.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
np = p.np
source_spec = importlib.util.spec_from_file_location("source_feature_io", Path(__file__).parent.parent / "joint_inference" / "feature_io.py")
source = importlib.util.module_from_spec(source_spec)
source_spec.loader.exec_module(source)


class RandomRotateTargetAngle:
    """A synthetic geometry fixture, not installed as a Pointcept module."""
    def __init__(self, recipe):
        self.recipe = recipe

    def __call__(self, data):
        angle = self.recipe["angle"][0] * np.pi
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        result = dict(data)
        result["coord"] = data["coord"] @ rot.T
        result["normal"] = data["normal"] @ rot.T
        return result


class SyntheticCompose:
    def __init__(self, cfg):
        self.cfg = cfg
        self.transforms = [RandomRotateTargetAngle(cfg[0])]

    def __call__(self, data):
        return self.transforms[0](data)


def make_plan(root):
    data_root = Path(root) / "data"
    scenes = []
    for i in range(12):
        scene = "scene%04d_00" % (100 + i)
        folder = data_root / "val" / scene
        folder.mkdir(parents=True)
        geom = {}
        arrays = dict(coord=np.array([[1, 0, 0], [0, 2, 0], [-1, 0, 3], [1, 0, 0]], np.float32) + i,
                      normal=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32),
                      color=np.arange(12, dtype=np.float32).reshape(4, 3))
        for key, value in arrays.items():
            path = folder / (key + ".npy")
            np.save(path, value)
            geom[key] = dict(path=str(path), sha256=p.sha(path))
        scenes.append(dict(scene=scene, physical_room=scene[:9], geometry=geom))
    return dict(schema_version=1, partition="validation_development", split="val", source_seed=p.PLAN_SEED,
                num_classes=57, num_base=12, data_root=str(data_root), bank_manifest_sha256=p.BANK_MANIFEST_SHA,
                excluded_support_room_count=191, excluded_locked_rooms=["scene0020"], scenes=scenes,
                labels_read=False, selection_used_labels=False, selection_used_predictions=False)


def args_for(root, plan):
    root = Path(root)
    files = {}
    for name in ("extractor", "config", "checkpoint", "protocol", "helper"):
        files[name] = root / (name + ".txt")
        files[name].write_text("synthetic " + name, encoding="utf-8")
    files["registration"] = Path(plan["data_root"]) / "sc200_regis_5_10.txt"
    files["registration"].write_text("synthetic registration", encoding="utf-8")
    plan_path = root / "plan.json"
    p.write_json(plan_path, plan, exclusive=True)
    args = mock.Mock(scene_plan=str(plan_path), scene_plan_sha256=p.sha(plan_path),
                     extractor=str(files["extractor"]), extractor_sha256=p.sha(files["extractor"]),
                     config=str(files["config"]), config_sha256=p.sha(files["config"]),
                     checkpoint=str(files["checkpoint"]), checkpoint_sha256=p.sha(files["checkpoint"]),
                     protocol=str(files["protocol"]), protocol_sha256=p.sha(files["protocol"]),
                     worker_sha256=p.sha(p.__file__))
    patches = dict(ROOT=root, EXTRACTOR_SHA=args.extractor_sha256, CONFIG_SHA=args.config_sha256,
                   CHECKPOINT_SHA=args.checkpoint_sha256, HELPER=files["helper"], HELPER_SHA=p.sha(files["helper"]),
                   REGISTRATION_SHA=p.sha(files["registration"]), SOURCE_SHA={})
    return args, patches, files


class SyntheticExtractor:
    def __init__(self, plan, registration):
        self.data_root = Path(plan["data_root"])
        self.support_manifest = {"path": str(registration)}
        self.items = {item["scene"]: item for item in plan["scenes"]}
        self.dataset = mock.Mock()
        self.dataset.aug_transform = [object()]
        self.calls = []

    @contextlib.contextmanager
    def _rng(self, seed):
        old_random, old_numpy = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            yield
        finally:
            random.setstate(old_random)
            np.random.set_state(old_numpy)

    def _dataset(self, split):
        assert split == "val"
        return self.dataset

    def sha256_model(self):
        return p.MODEL_SHA

    def extract_scene(self, scene, split):
        assert split == "val"
        item = self.items[scene]
        geom = {key: np.load(item["geometry"][key]["path"], allow_pickle=False) for key in p.GEOMETRY}
        raw = geom["coord"].copy()
        with self._rng(p.scene_seed(scene)):
            aug = self.dataset.aug_transform
            assert len(aug) == 1
            recipe = aug[0].cfg[0]
            transformed = aug[0]({key: value.copy() for key, value in geom.items()})
            self.calls.append((scene, recipe, transformed, random.random(), np.random.random()))
            angle = recipe["angle"][0]
            # Repeated raw coordinates make a nearest-neighbor restoration ambiguous.
            # Deliberately use the source accumulator's exact index/inverse path.
            inverse = np.array([2, 0, 1, 2], dtype=np.int64)
            accumulator = source.FragmentAccumulator(3, 57)
            pieces = [(0.8, 0.2), (0.2, 0.8)] if angle == 0 else [(0.1, 0.9)]
            for first, second in pieces:
                frag = np.zeros((3, 57), dtype=np.float32)
                frag[:, :2] = (first, second)
                frag[0, :2] = (0.3, 0.7)
                frag[1, :2] = (0.6, 0.4)
                accumulator.add(np.arange(3, dtype=np.int64), frag, np.ones((3, 256), np.float32))
            prob, feat = accumulator.finish(inverse, len(raw))
        return dict(point_id=np.arange(len(raw), dtype=np.int64), coord=raw, feat=feat, prob=prob,
                    timings=dict(fragments=len(pieces), prepare_s=.1, forward_s=.2, aggregate_s=.3, total_s=.6),
                    checks=dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True, amp=False,
                                scene_seed=source.stable_seed(p.SEED, "val", scene), raw_points=len(raw),
                                min_point_visits=len(pieces), max_point_visits=len(pieces), original_mapping="inverse"))


def fake_runtime(plan, registration):
    extractor = SyntheticExtractor(plan, registration)
    torch = mock.Mock()
    torch.cuda.max_memory_allocated.return_value = 100
    torch.cuda.max_memory_reserved.return_value = 200
    helper = mock.Mock()
    helper.state_snapshot.return_value = {"rng": {"fixture": "stable"}, "backend": {"fixture": "stable"}}
    return extractor, torch, helper, SyntheticCompose, {"fixture": True, "labels_read": False}


def argv_for(out):
    return ["--scene-plan", "plan", "--scene-plan-sha256", p.PLAN_SHA,
            "--extractor", "extractor", "--extractor-sha256", p.EXTRACTOR_SHA,
            "--config", "config", "--config-sha256", p.CONFIG_SHA,
            "--checkpoint", "checkpoint", "--checkpoint-sha256", p.CHECKPOINT_SHA,
            "--protocol", "protocol", "--protocol-sha256", "0" * 64,
            "--worker-sha256", "1" * 64, "--out-dir", str(out)]


class CacheViewsTests(unittest.TestCase):
    def test_imported_source_namespace_paths(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular = SimpleNamespace(__file__=str(root / "pointcept/datasets/transform.py"))
            namespace = SimpleNamespace(__file__=None, __path__=[str(root / "pointcept/models")])
            with mock.patch.object(p, "ROOT", root):
                paths = p.imported_source_paths([("pointcept.datasets.transform", regular),
                                                 ("pointcept.models", namespace)])
                self.assertEqual(paths["pointcept.models"]["namespace_paths"],
                                 [str((root / "pointcept/models").resolve())])
                with self.assertRaises(ValueError):
                    p.imported_source_paths([("pointcept.bad", SimpleNamespace(__file__=None, __path__=[]))])
                with self.assertRaises(ValueError):
                    p.imported_source_paths([("pointcept.bad", SimpleNamespace(__file__=None,
                                             __path__=[str(root.parent / "outside")]))])

    def test_plan_rejects_wrong_seed_labels_rooms_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = make_plan(tmp)
            self.assertEqual(len(p.validate_plan(plan)), 12)
            self.assertEqual(p.scene_seed("scene0100_00"), source.stable_seed(20261107, "val", "scene0100_00"))
            for change in (lambda x: x.update(source_seed=20261107),
                           lambda x: x.update(selection_used_labels=True),
                           lambda x: x["scenes"].__setitem__(1, x["scenes"][0]),
                           lambda x: x.update(excluded_locked_rooms=[x["scenes"][0]["physical_room"]]),
                           lambda x: x["scenes"][0]["geometry"]["coord"].update(path="wrong")):
                bad = json.loads(json.dumps(plan))
                change(bad)
                with self.assertRaises(ValueError):
                    p.validate_plan(bad)

    def test_view_angle_geometry_color_and_exception_restore(self):
        dataset = mock.Mock()
        original = [object()]
        dataset.aug_transform = original
        data = dict(coord=np.array([[1., 0., 3.]]), normal=np.array([[0., 1., 0.]]), color=np.array([[1, 2, 3]]))
        with p.one_view(dataset, SyntheticCompose, 0.5):
            self.assertEqual(dataset.aug_transform[0].cfg,
                             [dict(type="RandomRotateTargetAngle", angle=[0.5], axis="z", center=[0, 0, 0], p=1)])
            result = dataset.aug_transform[0](data)
            np.testing.assert_allclose(result["coord"], [[0, 1, 3]], atol=1e-14)
            np.testing.assert_allclose(result["normal"], [[-1, 0, 0]], atol=1e-14)
            np.testing.assert_array_equal(result["color"], data["color"])
        self.assertIs(dataset.aug_transform, original)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with p.one_view(dataset, SyntheticCompose, 0):
                raise RuntimeError("failed")
        self.assertIs(dataset.aug_transform, original)
        with self.assertRaises(ValueError):
            with p.one_view(dataset, SyntheticCompose, 1):
                pass
        self.assertIs(dataset.aug_transform, original)

    def test_complete_two_views_independent_normalization_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan(root)
            args, patches, files = args_for(root, plan)
            out = root / "out"
            out.mkdir()
            fake = fake_runtime(plan, files["registration"])
            original = fake[0].dataset.aug_transform
            progress = []
            load = np.load
            def no_labels(path, *args, **kwargs):
                self.assertNotIn("segment", str(path))
                return load(path, *args, **kwargs)
            with mock.patch.multiple(p, **patches), mock.patch.object(p, "load_source", return_value=fake), \
                    mock.patch.object(np, "load", side_effect=no_labels):
                result = p.execute(args, out, lambda *a, **k: progress.append((a, k)), lambda: None)
            self.assertEqual(result["scene_count"], 12)
            self.assertEqual(result["view_count"], 2)
            self.assertIs(fake[0].dataset.aug_transform, original)
            self.assertEqual(len(fake[0].calls), 24)
            seal = p.read_json(out / "cache_seal.json")
            self.assertEqual(seal["cache_kind"], "standard_two_view_source")
            self.assertEqual(seal["views"], ["repeat0", "rotate90"])
            self.assertEqual(len(seal["files"]), 25)
            self.assertEqual(seal["input_identity"]["source_seed"], 20261107)
            self.assertEqual(seal["input_identity"]["scene_plan_source_seed"], 20261106)
            self.assertEqual(seal["input_identity_sha256"], p.json_sha(seal["input_identity"]))
            self.assertFalse(seal["labels_read"] or seal["query_gt_loaded"] or seal["formal_eligible"])
            self.assertEqual(seal["scene_count"], len(seal["scene_records"]))
            for i, record in enumerate(seal["scene_records"]):
                first, second = fake[0].calls[2*i:2*i+2]
                self.assertEqual(first[0], record["scene"])
                self.assertEqual(second[0], record["scene"])
                self.assertEqual(first[1]["angle"], [0])
                self.assertEqual(second[1]["angle"], [0.5])
                self.assertEqual(first[3:], second[3:])
                np.testing.assert_array_equal(first[2]["color"], second[2]["color"])
                self.assertEqual(record["sha256"], p.sha(out / record["path"]))
                self.assertEqual(record["commit_sha256"], p.sha(out / record["commit_path"]))
                commit = p.read_json(out / record["commit_path"])
                self.assertEqual(commit["views"]["repeat0"]["extractor_timings"]["fragments"], 2)
                self.assertEqual(commit["views"]["rotate90"]["extractor_timings"]["fragments"], 1)
                with np.load(out / record["path"], allow_pickle=False) as f:
                    self.assertEqual(set(f.files), {"scene", "point_id", "prob", "views"})
                    self.assertEqual(f["scene"].shape, ())
                    self.assertEqual(f["scene"].dtype.kind, "U")
                    self.assertEqual(str(f["scene"]), record["scene"])
                    self.assertEqual(f["views"].dtype.kind, "U")
                    self.assertEqual(f["views"].tolist(), ["repeat0", "rotate90"])
                    self.assertEqual(f["point_id"].dtype, np.int64)
                    np.testing.assert_array_equal(f["point_id"], np.arange(4))
                    self.assertEqual(f["prob"].dtype, np.float32)
                    self.assertEqual(f["prob"].shape, (2, 4, 57))
                    np.testing.assert_allclose(f["prob"][0, :, :2], [[.5, .5], [.3, .7], [.6, .4], [.5, .5]])
                    np.testing.assert_allclose(f["prob"][1, :, :2], [[.1, .9], [.3, .7], [.6, .4], [.1, .9]])
                    self.assertTrue(np.all(f["prob"][:, :, 2:] == 0))

    def test_source_payload_rejects_id_coord_prob_or_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = make_plan(tmp)
            extractor = SyntheticExtractor(plan, "registration")
            item = plan["scenes"][0]
            with p.one_view(extractor.dataset, SyntheticCompose, 0):
                obj = extractor.extract_scene(item["scene"], "val")
            raw = obj["coord"].copy()
            p.validate_scene(obj, raw, item["scene"])
            bad_coord = raw.copy()
            bad_coord[0, 0] = -0.0
            for invalid in (dict(obj, point_id=obj["point_id"][::-1]), dict(obj, coord=bad_coord),
                            dict(obj, prob=np.zeros_like(obj["prob"])),
                            dict(obj, checks=dict(obj["checks"], scene_seed=0)),
                            dict(obj, checks=dict(obj["checks"], query_gt_loaded=True))):
                with self.assertRaises(ValueError):
                    p.validate_scene(invalid, raw, item["scene"])

    def test_failure_restores_view_and_does_not_commit_or_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan(root)
            args, patches, files = args_for(root, plan)
            out = root / "out"
            out.mkdir()
            fake = fake_runtime(plan, files["registration"])
            original = fake[0].dataset.aug_transform
            def fail(*_args, **_kwargs):
                raise RuntimeError("fixture failure")
            fake[0].extract_scene = fail
            with mock.patch.multiple(p, **patches), mock.patch.object(p, "load_source", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    p.execute(args, out, lambda *a, **k: None, lambda: None)
            self.assertIs(fake[0].dataset.aug_transform, original)
            self.assertFalse((out / "cache_seal.json").exists())
            self.assertFalse((out / "commits").exists())

    def test_input_tamper_and_changed_state_fail_before_seal(self):
        for case in ("input", "geometry_after", "rng", "model"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = make_plan(root)
                args, patches, files = args_for(root, plan)
                out = root / "out"
                out.mkdir()
                fake = fake_runtime(plan, files["registration"])
                if case == "input":
                    files["protocol"].write_text("altered", encoding="utf-8")
                elif case == "geometry_after":
                    extract = fake[0].extract_scene
                    def tamper(*args, **kwargs):
                        value = extract(*args, **kwargs)
                        Path(plan["scenes"][0]["geometry"]["normal"]["path"]).write_bytes(b"changed")
                        return value
                    fake[0].extract_scene = tamper
                elif case == "rng":
                    fake[2].state_snapshot.side_effect = [{"v": 0}, {"v": 0}, {"v": 0}, {"v": 1}]
                else:
                    fake[0].sha256_model = lambda: "changed"
                with mock.patch.multiple(p, **patches), mock.patch.object(p, "load_source", return_value=fake):
                    with self.assertRaises(ValueError):
                        p.execute(args, out, lambda *a, **k: None, lambda: None)
                self.assertFalse((out / "cache_seal.json").exists())

    def test_fresh_and_terminal_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = argv_for(out)
            with mock.patch.object(p, "execute", side_effect=ValueError("synthetic failure")), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(p.main(args), 1)
            for name in ("run.json", "progress.json", "summary.json"):
                self.assertEqual(p.read_json(out / name)["status"], "failed")
                self.assertFalse(p.read_json(out / name)["completed"])
            with self.assertRaisesRegex(ValueError, "nonempty"):
                p.main(args)

    def test_deadline_during_terminal_write_is_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            write = p.write_json
            def delayed(path, value, exclusive=False):
                if Path(path).name == "progress.json" and value.get("status") == "completed":
                    time.sleep(.1)
                return write(path, value, exclusive)
            with mock.patch.object(p, "WALL", .04), mock.patch.object(p, "write_json", side_effect=delayed), \
                    mock.patch.object(p, "execute", return_value=dict(scene_count=12, view_count=2)), \
                    mock.patch.object(p.threading, "Thread"), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(argv_for(out)), 2)
            for name in ("run.json", "progress.json", "summary.json"):
                self.assertEqual(p.read_json(out / name)["status"], "budget_exhausted")
                self.assertFalse(p.read_json(out / name)["completed"])

    def test_watchdog_terminates_hung_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            code = ("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('worker',sys.argv[1]); "
                    "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.WALL=.15; "
                    "p.execute=lambda *a:time.sleep(3); sys.exit(p.main(sys.argv[2:]))")
            result = subprocess.run([sys.executable, "-I", "-B", "-c", code, p.__file__] + argv_for(out),
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stderr.decode(errors="replace"))
            for name in ("run.json", "progress.json", "summary.json"):
                self.assertEqual(p.read_json(out / name)["status"], "budget_exhausted")
                self.assertFalse(p.read_json(out / name)["completed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
