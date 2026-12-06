"""Focused CPU tests; no model import or GPU initialization. Python 3.8+."""
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

try:
    from . import cache_development as cache
    from . import diagnose_candidates as diagnose
except ImportError:
    import cache_development as cache
    import diagnose_candidates as diagnose


ROOT = Path(__file__).resolve().parent.parent


def split_fixtures():
    plan_path = Path(os.environ.get("SELECTIVE_SPLIT_PLAN", str(
        ROOT / "实验记录/20261106_failure_redesign/redesign_base_split.json")))
    old_dir = Path(os.environ.get("SELECTIVE_OLD_BANK_DIR", str(
        ROOT / "实验记录/20261106_joint_p2/formal_snapshot")))
    for label, path in (("SELECTIVE_SPLIT_PLAN", plan_path),
                        ("SELECTIVE_OLD_BANK_DIR/manifest.json", old_dir / "manifest.json")):
        if not path.is_file():
            raise AssertionError("Required fixture missing (%s): %s; set the fixture environment path" %
                                 (label, path))
    return cache.read_json(plan_path), cache.read_json(old_dir / "manifest.json")


def query_fixture(n=12):
    prob = np.zeros((n, 57), dtype=np.float32)
    prob[np.arange(n), np.arange(n) % 12] = 1
    return dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32),
                feat=np.ones((n, 256), np.float32), prob=prob)


def evidence_fixture(feature, prob, memory, device="cuda:0"):
    baseline = prob.argmax(1).astype(np.int64)
    candidates = (baseline[:, None] + np.arange(6)[None, :]) % 57
    n = len(baseline)
    arrays = dict(candidate_classes=candidates.astype(np.int64), baseline=baseline,
                  bilateral=np.zeros((n, 6), np.float32), unilateral=np.ones((n, 6), np.float32),
                  mean_margin=np.zeros((n, 6), np.float32), available=np.ones((n, 6), bool),
                  candidate_room_counts=np.full((n, 6), 2, np.int32),
                  class_scores=np.ones((n, 57), np.float32))
    return dict(arrays=arrays, metadata=dict(format_version=1, num_classes=57, missing_classes=[]))


def budget_fixture():
    return dict(same_support_budget=True, class_point_counts={a: [2] * 57 for a in cache.ARMS})


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.scene = "scene0392_00"
        self.row = dict(scene=self.scene, physical_room="scene0392", base_counts=[1] * 12)
        self.memories = {a: {"feat": np.ones((2, 256), np.float32)} for a in cache.ARMS}
        self.identity = dict(seed=20261106, source_sha256={"solver.py": "source-a"})
        self.identity_hash = cache.sha256_json(self.identity)

    def tearDown(self):
        self.temp.cleanup()

    def extractor(self, labels=None):
        obj = mock.Mock()
        obj.extract_scene.return_value = query_fixture()
        obj.load_base_labels.return_value = np.arange(12, dtype=np.int32) if labels is None else labels
        return obj

    def commit(self, extractor=None, solver=evidence_fixture):
        return cache.cache_scene(self.out, self.row, self.identity_hash, extractor or self.extractor(),
                                 self.memories, solver)

    def test_real_fixed_split_and_physical_rescan_rejection(self):
        plan, old = split_fixtures()
        self.assertEqual(len(cache.validate_split(plan, old, "development")), 7)
        altered = copy.deepcopy(plan)
        row = altered["partitions"]["development"]["selected"][0]
        row["scene"], row["physical_room"] = "scene0055_99", "scene0055"
        with self.assertRaisesRegex(cache.ProtocolError, "overlaps"):
            cache.validate_split(altered, old, "development")
        altered = copy.deepcopy(plan)
        row = altered["partitions"]["locked_validation"]["selected"][0]
        row["scene"], row["physical_room"] = "scene0392_01", "scene0392"
        with self.assertRaisesRegex(cache.ProtocolError, "Physical overlap"):
            cache.validate_split(altered, old, "development")

    def test_all_classes_require_true_three_room_coverage(self):
        plan, old = split_fixtures()
        for row in plan["partitions"]["development"]["selected"]:
            row["base_counts"][0] = 0
            row["eligible_classes"][0] = False
        plan["partitions"]["development"]["coverage"][0] = 0
        with self.assertRaisesRegex(cache.ProtocolError, "All 12 classes"):
            cache.validate_split(plan, old, "development")

    def test_predictions_and_both_evidence_are_hashed_before_label_reader(self):
        extractor = self.extractor()

        def load_labels(scene, split):
            self.assertEqual((scene, split), (self.scene, "train"))
            folder = self.out / ".partial" / scene
            seal = cache.read_json(folder / "inference_sealed.json")
            self.assertTrue(seal["predictions_and_evidence_saved_before_target"])
            self.assertIn("predictions.npz", seal["files"])
            for arm in cache.ARMS:
                self.assertIn("evidence_%s.npz" % arm, seal["files"])
            cache.verify_hashes(folder, seal["files"])
            return np.arange(12, dtype=np.int32)

        extractor.load_base_labels.side_effect = load_labels
        self.commit(extractor)
        self.commit(extractor)
        self.assertEqual(extractor.extract_scene.call_count, 1)
        self.assertEqual(extractor.load_base_labels.call_count, 1)
        stored = cache.load_npz(self.out / "scenes" / self.scene / "query.npz")
        np.testing.assert_array_equal(stored["feat"], query_fixture()["feat"])

    def test_partial_query_resumes_without_second_forward(self):
        extractor = self.extractor()
        with self.assertRaisesRegex(RuntimeError, "solver interrupted"):
            self.commit(extractor, mock.Mock(side_effect=RuntimeError("solver interrupted")))
        extractor.load_base_labels.assert_not_called()
        self.commit(extractor)
        self.assertEqual(extractor.extract_scene.call_count, 1)

    def test_corrupt_hash_and_source_or_seed_resume_rejected(self):
        self.commit()
        path = self.out / "scenes" / self.scene / "evidence_control.npz"
        with path.open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaisesRegex(cache.ProtocolError, "hash mismatch"):
            cache.read_commit(self.out, self.scene, self.identity_hash)
        saved = dict(identity=self.identity, identity_sha256=self.identity_hash)
        for changed in (dict(self.identity, seed=20261107),
                        dict(self.identity, source_sha256={"solver.py": "source-b"})):
            with self.assertRaisesRegex(cache.ProtocolError, "identity changed"):
                cache.assert_resume_identity(saved, changed)

    def test_original_point_order_and_target_count_are_enforced(self):
        query = query_fixture()
        query["point_id"] = query["point_id"][::-1]
        with self.assertRaisesRegex(cache.ProtocolError, "original point order"):
            cache.validate_query(query)
        with self.assertRaisesRegex(cache.ProtocolError, "point alignment"):
            self.commit(self.extractor(np.arange(11)))
        self.assertFalse((self.out / "scenes" / self.scene).exists())

    def test_novel_gt_ignored_and_confusion_accumulates_points_not_scenes(self):
        baseline = np.asarray([0] * 100 + [1, 12, 13], dtype=np.int64)
        target = np.asarray([0] * 101 + [12, 13], dtype=np.int64)
        arrays = evidence_fixture(None, np.eye(57, dtype=np.float32)[baseline], {})["arrays"]
        rows = []
        for scene, sl in (("scene0001_00", slice(0, 100)), ("scene0002_00", slice(100, 103))):
            rows.append(diagnose.scene_statistics(scene, baseline[sl], target[sl],
                        {a: arrays["candidate_classes"][sl] for a in cache.ARMS}))
        result = diagnose.aggregate_statistics(rows, budget_fixture())
        self.assertEqual(result["baseline"]["evaluated_points"], 101)
        self.assertAlmostEqual(result["baseline"]["base_accuracy"], 100 / 101)
        self.assertEqual(np.asarray(result["baseline"]["confusion"])[12:].sum(), 0)
        self.assertIsNone(result["arms"]["control"]["top6_true_class_coverage"]["macro_all12"])
        self.assertEqual(result["status"], "insufficient_class_support_for_all12_macro")

    def test_target_cache_never_saves_novel_class_ids(self):
        labels = np.arange(12, dtype=np.int32)
        labels[-1] = 57
        self.row["base_counts"][-1] = 0
        self.commit(self.extractor(labels))
        target = cache.load_npz(self.out / ("evaluator/targets_%s.npz" % self.scene))["target"]
        self.assertEqual(target[-1], -1)
        self.assertTrue(np.all(target < 12))

    def test_d1_strict_improvement_and_source_candidate_invariant(self):
        target, baseline = np.arange(12), np.full(12, 20, dtype=np.int64)
        control = np.tile(np.arange(20, 26), (12, 1)).astype(np.int64)
        coverage = control.copy()
        coverage[:, 5] = target
        row = diagnose.scene_statistics(self.scene, baseline, target,
                                        dict(control=control, coverage=coverage))
        result = diagnose.aggregate_statistics([row], budget_fixture())
        self.assertEqual(result["status"], "candidate_recall_improved_can_proceed_d2")
        self.assertEqual(result["arms"]["coverage"]["true_alt_candidate_recall"]["macro_all12"], 1)
        row = diagnose.scene_statistics(self.scene, baseline, target,
                                        dict(control=control, coverage=control))
        result = diagnose.aggregate_statistics([row], budget_fixture())
        self.assertEqual(result["status"], "candidate_recall_not_improved_requires_dev_safe_curve")
        control[:, 0] = 30
        with self.assertRaisesRegex(cache.ProtocolError, "top1"):
            diagnose.scene_statistics(self.scene, baseline, target, dict(control=control, coverage=coverage))

    def test_real_cpu_solver_cache_and_diagnostic_roundtrip(self):
        solver = cache.import_from_path(Path(cache.__file__).parent / "evidence_solver.py", "_cpu_contract_solver")
        labels = np.tile(np.arange(57), 2).astype(np.int64)
        memory = dict(label=labels, feat=np.ones((114, 256), np.float32),
                      coord=np.zeros((114, 3), np.float32), point_id=np.arange(114),
                      scene=np.asarray(["scene0001_00"] * 57 + ["scene0002_00"] * 57),
                      patch=np.arange(114))
        self.memories = {arm: {k: v.copy() for k, v in memory.items()} for arm in cache.ARMS}
        self.identity.update(partition="development", split="train", scenes=[self.row], model_sha256="fixed")
        self.identity_hash = cache.sha256_json(self.identity)

        def cpu_compute(feature, prob, memory, device):
            self.assertEqual(device, "cuda:0")  # production runner contract
            return solver.compute_evidence(feature, prob, memory, device="cpu", batch_size=16)

        record = self.commit(solver=cpu_compute)
        commit_hash = cache.sha256_file(self.out / "scenes" / self.scene / "commit.json")
        cache.atomic_json(self.out / "run.json", dict(
            status="completed", identity=self.identity, identity_sha256=self.identity_hash,
            scene_commit_sha256={self.scene: commit_hash}, support_budget=budget_fixture()))
        report = diagnose.diagnose(self.out)
        self.assertTrue(record["checks"]["prediction_before_targets"])
        self.assertEqual(report["baseline"]["base_accuracy"], 1)
        self.assertEqual(report["geometry"]["scene_count"], 1)
        self.assertEqual(report["status"], "insufficient_class_support_for_all12_macro")
        self.assertNotIn("torch", __import__("sys").modules)

    def test_memory_budget_and_all57_coverage_checks(self):
        labels = np.arange(57, dtype=np.int64)
        memory = dict(label=labels, feat=np.ones((57, 256), np.float32),
                      coord=np.zeros((57, 3), np.float32), point_id=np.arange(57),
                      scene=np.asarray(["scene0001_00"] * 57), patch=np.arange(57))
        old = dict(memory_scenes=["scene0001_00"], authorized_labels={
            "scene0001_00": {"authorized_class_point_counts": {str(c): 1 for c in range(57)}}})
        memories = {arm: {k: v.copy() for k, v in memory.items()} for arm in cache.ARMS}
        self.assertTrue(cache.validate_memories(memories, memory, old)["same_scene_class_budget"])
        memories["coverage"] = {k: v[:-1] for k, v in memory.items()}
        with self.assertRaisesRegex(cache.ProtocolError, "57 classes"):
            cache.validate_memories(memories, memory, old)

    def test_output_lock_and_budget_include_parent_remaining(self):
        with cache.output_lock(self.out):
            with self.assertRaisesRegex(cache.ProtocolError, "locked"):
                with cache.output_lock(self.out):
                    pass
        with mock.patch.object(cache.time, "monotonic", return_value=100), mock.patch.object(cache.threading, "Timer"):
            budget = cache.WallBudget(self.out, started=90, previous=40, limit=100, parent_remaining=30)
            self.assertEqual(budget.deadline, 120)
            self.assertEqual(budget.elapsed(), 50)
            budget.close()
            with self.assertRaises(cache.BudgetExceeded):
                cache.WallBudget(self.out, started=90, previous=95, limit=100)

    def freeze_fixture(self):
        sources = {}
        for name in ("cache_development.py", "evidence_solver.py", "feature_io.py", "select_development.py"):
            path = self.out / name
            path.write_text("# frozen source\n", encoding="utf-8")
            sources[str(path.resolve())] = cache.sha256_file(path)
        freeze = dict(status="frozen", unlock_locked_validation=True, eligible=True,
                      decision="qualified_for_locked_validation_only", seed=20261106, seeds=[20261106],
                      bank_manifest_sha256="bank", split_plan_sha256="split", model_sha256="model",
                      locked_validation_scenes=[self.scene], source_sha256=dict(sources), code_sha256=dict(sources))
        return freeze, sources

    def test_freeze_requires_resource_scene_model_bindings(self):
        freeze, sources = self.freeze_fixture()
        cache.verify_freeze(freeze, "bank", "split", "model", [self.scene], 20261106, sources)
        for key in freeze:
            broken = dict(freeze)
            broken.pop(key)
            with self.subTest(missing=key), self.assertRaises(cache.ProtocolError):
                cache.verify_freeze(broken, "bank", "split", "model", [self.scene], 20261106, sources)

    def test_freeze_rejects_changed_seed_code_missing_tables_and_qualification(self):
        freeze, sources = self.freeze_fixture()
        with self.assertRaisesRegex(cache.ProtocolError, "seed"):
            cache.verify_freeze(freeze, "bank", "split", "model", [self.scene], 20261107, sources)
        for key, value in (("eligible", False), ("eligible", 1), ("decision", "stop"),
                           ("seed", "20261106"), ("seeds", [20261107]),
                           ("source_sha256", {}), ("code_sha256", {})):
            with self.subTest(field=key, value=value), self.assertRaises(cache.ProtocolError):
                cache.verify_freeze(dict(freeze, **{key: value}), "bank", "split", "model",
                                    [self.scene], 20261106, sources)
        for name in sources:
            path = Path(name)
            path.write_text("# changed after D2\n", encoding="utf-8")
            changed = dict(sources, **{name: cache.sha256_file(path)})
            with self.subTest(changed=path.name), self.assertRaisesRegex(cache.ProtocolError, "hash mismatch"):
                cache.verify_freeze(freeze, "bank", "split", "model", [self.scene], 20261106, changed)
            path.write_text("# frozen source\n", encoding="utf-8")
        alternate = self.out / "other" / "feature_io.py"
        alternate.parent.mkdir()
        alternate.write_text("# frozen source\n", encoding="utf-8")
        changed = dict(sources)
        changed.pop(str((self.out / "feature_io.py").resolve()))
        changed[str(alternate.resolve())] = cache.sha256_file(alternate)
        with self.assertRaisesRegex(cache.ProtocolError, "does not bind current source"):
            cache.verify_freeze(freeze, "bank", "split", "model", [self.scene], 20261106, changed)

    def test_bad_freeze_rejected_before_extractor_or_query_access(self):
        freeze, sources = self.freeze_fixture()
        feature = self.out / "feature_io.py"
        bank = dict(status="completed", shared_forward=True, query_gt_used=False,
                    model_unchanged=True, same_scene_class_unique_budget=True,
                    old_manifest_path=str(self.out / "old.json"))
        old = dict(feature_io_sha256=cache.sha256_file(feature), model_sha256_after="model")
        args = SimpleNamespace(partition="locked_validation", freeze_file=str(self.out / "freeze.json"),
                               extractor_code=str(feature), bank_dir=str(self.out / "bank"),
                               split_plan=str(self.out / "split.json"), old_bank_dir=None, seed=20261107)
        read_values = {"manifest.json": bank, "split.json": {}, "old.json": old, "freeze.json": freeze}
        real_sha = cache.sha256_file

        def no_query_hash(path):
            self.assertNotEqual(Path(path).suffix, ".npy", "locked query read before freeze rejection")
            return {"manifest.json": "bank", "split.json": "split"}.get(Path(path).name) or real_sha(path)

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}), \
                mock.patch.object(cache, "read_json", side_effect=lambda p: read_values[Path(p).name]), \
                mock.patch.object(cache, "validate_split", return_value=[self.row]), \
                mock.patch.object(cache, "current_source_hashes", return_value=sources), \
                mock.patch.object(cache, "sha256_file", side_effect=no_query_hash), \
                mock.patch.object(cache, "import_from_path") as factory:
            with self.assertRaisesRegex(cache.ProtocolError, "seed"):
                cache.run_cache(args, self.out, {}, mock.Mock())
            factory.assert_not_called()

    def test_fixture_environment_override_and_missing_path_fails(self):
        split_path = self.out / "split.json"
        old_dir = self.out / "old_bank"
        cache.atomic_json(split_path, {"selected_fixture": True})
        cache.atomic_json(old_dir / "manifest.json", {"old_fixture": True})
        with mock.patch.dict(os.environ, {"SELECTIVE_SPLIT_PLAN": str(split_path),
                                          "SELECTIVE_OLD_BANK_DIR": str(old_dir)}):
            self.assertEqual(split_fixtures(), ({"selected_fixture": True}, {"old_fixture": True}))
            split_path.unlink()
            with self.assertRaisesRegex(AssertionError, "Required fixture missing.*SELECTIVE_SPLIT_PLAN"):
                split_fixtures()


if __name__ == "__main__":
    unittest.main()
