"""Small CPU tests only. No SSH, real target arrays, checkpoint, or CUDA execution."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch

import run_query_predictions as prediction
import score_predictions as scoring
from protocol import digest_json, evaluation_confusion, metrics

torch.set_num_threads(2)


def read_local(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def query_for(n=3, inverse=None, point_id=None):
    return dict(num_points=n, num_raw_points=n if inverse is None else len(inverse),
                point_id=np.arange(n, dtype=np.int64) if point_id is None else np.asarray(point_id, dtype=np.int64),
                inverse=None if inverse is None else np.asarray(inverse, dtype=np.int64))


def dummy_statistics():
    return dict(backbone_forwards=1, total_seconds=1., source_forward_seconds=.25,
                head_softmax_accumulation_seconds={a: .01 for a in prediction.ARMS})


def make_predictions(root, protocol, *, gt_points=3):
    """Full 50x7 synthetic artifacts, only a few points each; no GT file is needed."""
    scenes = ["%010x" % i for i in range(50)]
    gate = dict(passed=True, report_sha256="a" * 64)
    identity = dict(scenes=scenes, arms=list(prediction.ARMS), numerics=prediction.NUMERICS,
                    protocol_sha256=protocol["protocol_sha256"], training=dict(training_costs=[]))
    token = digest_json(identity)
    records = []
    for index, scene in enumerate(scenes):
        artifacts = {}
        for arm in prediction.ARMS:
            values = np.resize(np.array([5, 12, 0], dtype=np.uint8), gt_points)
            if arm == "S0":
                values = np.minimum(values, 11).astype(np.uint8)
            relative = prediction.prediction_relative(scene, arm)
            arrays = dict(point_id=np.arange(gt_points, dtype=np.int64), pred_internal=values)
            artifacts[arm] = dict(file=relative, **prediction.save_prediction(root / relative, arrays))
        marker = dict(schema=prediction.SCENE_SCHEMA, complete=True, scene=scene, scene_index=index,
            run_identity_sha256=token, arms=list(prediction.ARMS), predictions=artifacts,
            geometry_sha256={k: "1" * 64 for k in ("coord", "color", "normal")},
            num_raw_points=gt_points, num_prepared_points=gt_points, coverage_complete=True,
            query_gt_loaded=False, gate_verified=gate, preparation_metadata=dict(formal_eval_ready=False),
            statistics=dummy_statistics(), peak_memory=dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0,
                                                          process_peak_rss_bytes=0))
        marker["marker_sha256"] = digest_json(marker)
        relative = "scenes/" + scene + ".complete.json"
        prediction.atomic_json(root / relative, marker)
        records.append(dict(scene=scene, scene_index=index, file=relative, sha256=prediction.sha256_file(root / relative)))
    manifest = dict(schema=prediction.RUN_SCHEMA, status="complete", identity=identity,
        run_identity_sha256=token, scenes=records, gate_verified=gate, query_gt_loaded=False, sessions=[])
    prediction._commit_manifest(root / "manifest.json", manifest)
    return scenes, manifest


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = read_local("evidence/protocol_7plus18_candidate.json")
        cls.spec = read_local("execution_spec_gpu.json")

    def test_private_predictions_are_errors_and_outside_gt_is_ignored(self):
        pred = np.array([0, 5, 12, 12, 5, 0, 29], dtype=np.uint8)
        raw = np.array([3, 3, 17, 3, 17, 1, -1], dtype=np.int64)
        cm, counts = scoring.vector_confusion(pred, raw, self.protocol)
        np.testing.assert_array_equal(cm, evaluation_confusion(pred.tolist(), raw.tolist(), self.protocol))
        self.assertEqual(cm.shape, (25, 26))
        self.assertEqual(cm[0, 25], 1)
        self.assertEqual(cm[0, 7], 1)
        self.assertEqual(cm[7, 0], 1)
        self.assertEqual(counts, dict(raw_points=7, valid_gt_points=5, ignored_gt_points=2))
        result = scoring.summarize_confusion(cm, self.protocol)
        self.assertEqual(result["error_counts"]["errors_on_valid_gt"], 3)
        self.assertEqual(result["error_counts"]["base_to_novel"], 1)
        self.assertEqual(result["error_counts"]["novel_to_base"], 1)
        self.assertEqual(result["per_class"][0]["union"], 4)
        self.assertEqual(result["per_class"][0]["iou_percent"], 25.)
        self.assertAlmostEqual(result["metrics_percent"]["hm"], metrics(cm.tolist(), 7)["hm"] * 100)

    def test_private_novel_error_is_inclusive_source12_only(self):
        cm, _ = scoring.vector_confusion(np.array([4, 5, 13]), np.array([17, 17, 17]), self.protocol)
        e = scoring.summarize_confusion(cm, self.protocol)["error_counts"]
        self.assertEqual(e["novel_to_base"], 1)
        self.assertEqual(e["novel_to_source_base_including_private"], 2)
        self.assertEqual(e["novel_to_source_private"], 1)
        self.assertEqual(e["within_novel_wrong"], 1)

    def test_invalid_predictions_rejected_even_on_ignored_gt(self):
        for pred in ([-1], [30], [255], [1.0], [True]):
            with self.subTest(pred=pred), self.assertRaises(ValueError):
                scoring.vector_confusion(np.asarray(pred), np.array([-1]), self.protocol)
        for raw in (np.array([3.0]), np.array([True]), np.array([[3]])):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                scoring.vector_confusion(np.array([5]), raw, self.protocol)
        cm, counts = scoring.vector_confusion(np.array([29, 0]), np.array([2**40, -100]), self.protocol)
        self.assertEqual(int(cm.sum()), 0)
        self.assertEqual(counts["ignored_gt_points"], 2)
        self.assertEqual(scoring.summarize_confusion(cm, self.protocol)["metrics_percent"]["hm"], 0.)

    def test_total_confusion_not_mean_scene_hm(self):
        first = np.zeros((25, 26), dtype=np.int64)
        second = first.copy()
        first[0, 0] = 100
        first[7, 25] = 1
        second[0, 25] = 1
        second[7, 7] = 100
        total = scoring.summarize_confusion(first + second, self.protocol)
        mean_hm = np.mean([scoring.summarize_confusion(c, self.protocol)["metrics_percent"]["hm"] for c in (first, second)])
        self.assertEqual(mean_hm, 0.)
        self.assertGreater(total["metrics_percent"]["hm"], 0.)

    def test_predeclared_gate_requires_both_seeds_full50(self):
        cm = np.zeros((25, 26), dtype=np.int64)
        baseline = scoring.summarize_confusion(cm, self.protocol)
        arms = {arm: deepcopy(baseline) for arm in prediction.ARMS}
        for seed in prediction.SEEDS:
            arms["B1_%d" % seed]["metrics_percent"].update(base=40., novel=30., all=33., hm=34.)
            arms["A1_%d" % seed]["metrics_percent"].update(base=39.8, novel=31., all=33.5, hm=34.4)
        self.assertTrue(scoring.paired_gate(arms, self.spec, complete_scenes=50)["passed"])
        self.assertFalse(scoring.paired_gate(arms, self.spec, complete_scenes=49)["passed"])
        arms["A1_20261107"]["metrics_percent"]["base"] = 39.6
        gate = scoring.paired_gate(arms, self.spec, complete_scenes=50)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["decision"], "stop_no_trial_expansion")
        arms["A1_20261107"]["metrics_percent"]["base"] = 40.
        arms["A1_20261107"]["metrics_percent"]["hm"] = 33.9
        self.assertFalse(scoring.paired_gate(arms, self.spec, complete_scenes=50)["both_seeds_HM_positive"])


class Float32Tests(unittest.TestCase):
    def test_numpy_float32_vs_torch_float32_softmax_small_arrays(self):
        x = np.array([[1., -2., .5], [80., -80., 0.], [-11., -11., -11.], [.00001, .00002, -.00003]], dtype=np.float32)
        p = np.exp(x - x.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True, dtype=np.float32)
        q = torch.nn.functional.softmax(torch.from_numpy(x), -1).numpy()
        self.assertEqual(p.dtype, np.float32)
        np.testing.assert_allclose(p, q, rtol=2e-7, atol=5e-8)
        np.testing.assert_array_equal(p.argmax(1), q.argmax(1))

    def test_sum_softmax_not_softmax_sum_and_full30_argmax(self):
        acc = prediction.Float32Accumulator(query_for(1))
        first = torch.full((1, 30), -50., dtype=torch.float32)
        second = first.clone()
        first[0, :2], second[0, :2] = torch.tensor([3., 0.]), torch.tensor([0., 1.])
        acc.add_logits([0], first)
        acc.add_logits([0], second)
        expected = first.softmax(-1) + second.softmax(-1)
        self.assertEqual(acc.total.dtype, torch.float32)
        self.assertTrue(torch.equal(acc.total, expected))
        self.assertFalse(torch.allclose(acc.total / 2, (first + second).softmax(-1)))
        self.assertEqual(acc.finalize()["pred_internal"].tolist(), [0])

    def test_s0_padding_is_zero_probability_not_zero_logits(self):
        acc = prediction.Float32Accumulator(query_for(2))
        logits = torch.full((2, 12), -100., dtype=torch.float32)
        logits[0, 0] = -99.
        logits[1, 11] = -99.
        acc.add_logits([0, 1], logits, source_only=True)
        self.assertTrue(torch.equal(acc.total[:, 12:], torch.zeros(2, 18)))
        self.assertTrue(torch.allclose(acc.total.sum(1), torch.ones(2)))
        self.assertEqual(acc.finalize()["pred_internal"].tolist(), [0, 11])

    def test_raw_inverse_and_all_columns_coverage(self):
        query = query_for(3, point_id=[2, 0, 4], inverse=[1, 1, 0, 0, 2, 2])
        acc = prediction.Float32Accumulator(query)
        logits = torch.full((3, 30), -50., dtype=torch.float32)
        logits[torch.arange(3), [0, 5, 29]] = 50.
        acc.add_logits([0, 1, 2], logits)
        arrays = acc.finalize()
        self.assertEqual(arrays["point_id"].dtype, np.int64)
        self.assertEqual(arrays["pred_internal"].tolist(), [5, 5, 0, 0, 29, 29])

    def test_missing_duplicate_invalid_coverage_fails_closed(self):
        acc = prediction.Float32Accumulator(query_for(2))
        with self.assertRaises(ValueError):
            acc.finalize()
        for ids, logits in (([0, 0], torch.zeros(2, 30)), ([2], torch.zeros(1, 30)),
                            ([0], torch.zeros(1, 25)), ([0], torch.full((1, 30), float("nan"))),
                            ([0], torch.zeros(1, 30, dtype=torch.float64))):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                acc.add_logits(ids, logits)
        self.assertEqual(acc.count.tolist(), [0, 0])
        acc.add_logits([0], torch.zeros(1, 30))
        with self.assertRaises(ValueError):
            acc.finalize()
        with self.assertRaises(ValueError):
            prediction.Float32Accumulator(query_for(2, point_id=[0, 1], inverse=[0, 0, 1]))

    def test_seven_arms_share_one_forward_per_fragment(self):
        class Source:
            def __init__(self):
                self.calls = 0
            def assert_frozen(self, check_hash=False):
                return True
            def infer_fragment(self, values):
                self.calls += 1
                f = torch.zeros(len(values["coord"]), 256)
                f[:, 0] = torch.from_numpy(values["coord"][:, 0])
                return dict(features=f, base_logits=torch.zeros(len(f), 12))
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seen = []
            def forward(self, features):
                self.seen.append(features.clone())
                logits = torch.zeros(len(features), 30)
                logits[:, 12] = features[:, 0] ** 2
                return logits
        source = Source()
        heads = {arm: Head().eval() for arm in prediction.ARMS[1:]}
        query = query_for(2)
        query["fragment_list"] = []
        for shift in (1., 3.):
            inputs = dict(coord=np.full((2, 3), shift, dtype=np.float32), grid_coord=np.zeros((2, 3), dtype=np.int64),
                          feat=np.zeros((2, 6), dtype=np.float32), offset=np.array([2], dtype=np.int64))
            query["fragment_list"].append(dict(model_input=inputs, index=np.arange(2), point_id=np.arange(2)))
        with redirect_stdout(io.StringIO()):
            accumulators, stats = prediction.infer_scene(query, source, heads, scene="0000000000")
        self.assertEqual(source.calls, 2)
        self.assertEqual(stats["backbone_forwards"], 2)
        for head in heads.values():
            self.assertEqual([float(v[0, 0]) for v in head.seen], [1., 3.])
        for arm in prediction.ARMS[1:]:
            self.assertEqual(accumulators[arm].finalize()["pred_internal"].tolist(), [12, 12])


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = read_local("evidence/protocol_7plus18_candidate.json")
        cls.spec = read_local("execution_spec_gpu.json")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic_prediction_tests_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_atomic_save_hash_int64_ids_and_range(self):
        arrays = dict(point_id=np.arange(3, dtype=np.int64), pred_internal=np.array([0, 12, 29], dtype=np.uint8))
        path = self.root / "artifact.npz"
        meta = prediction.save_prediction(path, arrays)
        np.testing.assert_array_equal(prediction.read_prediction(path, meta, 3), arrays["pred_internal"])
        self.assertFalse(list(self.root.glob("*.tmp")))
        with path.open("ab") as stream:
            stream.write(b"modified")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            prediction.read_prediction(path, meta, 3)
        for ids in (np.array([0, 1, 1], dtype=np.int64), np.arange(3, dtype=np.int32), np.array([1, 0, 2], dtype=np.int64)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                prediction.save_prediction(path, dict(arrays, point_id=ids))
        with self.assertRaises(ValueError):
            prediction.save_prediction(path, dict(arrays, pred_internal=np.array([0, 30, 255], dtype=np.uint8)))

    def test_failed_atomic_write_does_not_replace_previous_artifact(self):
        path = self.root / "old.bin"
        path.write_bytes(b"original")
        def interrupted(stream):
            stream.write(b"partial")
            raise RuntimeError("interruption")
        with self.assertRaises(RuntimeError):
            prediction.atomic_write(path, interrupted)
        self.assertEqual(path.read_bytes(), b"original")
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_complete_350_before_first_gt_and_total_metrics(self):
        scenes, _ = make_predictions(self.root, self.protocol)
        events = []
        original = prediction.read_prediction
        def observed(*args, **kwargs):
            events.append("prediction")
            return original(*args, **kwargs)
        def load_gt(scene):
            if "gt" not in events:
                self.assertEqual(events.count("prediction"), 350)
            events.append("gt")
            return np.array([3, 17, -1], dtype=np.int64)
        with patch.object(prediction, "read_prediction", side_effect=observed), redirect_stdout(io.StringIO()):
            report = scoring.score_prediction_set(self.root, self.protocol, self.spec, scenes=scenes, gt_loader=load_gt)
        self.assertEqual(events.count("gt"), 50)
        self.assertEqual(report["predictions_prevalidated"], 350)
        self.assertEqual(report["valid_gt_points"], 100)
        self.assertEqual(report["ignored_gt_points"], 50)
        self.assertFalse(report["continuation"]["passed"])
        self.assertEqual(report["arms"]["B1_20261106"]["per_class"][7]["union"], 50)
        self.assertIn("停止", scoring.chinese_report(report))

    def test_missing_last_file_prevents_any_gt_read(self):
        scenes, _ = make_predictions(self.root, self.protocol)
        (self.root / prediction.prediction_relative(scenes[-1], prediction.ARMS[-1])).unlink()
        with self.assertRaises(ValueError), patch.object(scoring, "print"):
            scoring.score_prediction_set(self.root, self.protocol, self.spec, scenes=scenes,
                gt_loader=lambda _: self.fail("GT must remain unopened"))

    def test_corrupt_last_file_prevents_any_gt_read(self):
        scenes, _ = make_predictions(self.root, self.protocol)
        path = self.root / prediction.prediction_relative(scenes[-1], prediction.ARMS[-1])
        with path.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            scoring.score_prediction_set(self.root, self.protocol, self.spec, scenes=scenes,
                gt_loader=lambda _: self.fail("GT must remain unopened"))

    def test_scene_count_order_identity_and_marker_hash_are_required(self):
        scenes, manifest = make_predictions(self.root, self.protocol)
        checked, markers = prediction.validate_complete_predictions(self.root, expected_scenes=scenes)
        self.assertEqual(len(markers), 50)
        self.assertEqual(checked["run_identity_sha256"], manifest["run_identity_sha256"])
        for expected in (scenes[:49], list(reversed(scenes))):
            with self.subTest(expected=len(expected)), self.assertRaises(ValueError):
                prediction.validate_complete_predictions(self.root, expected_scenes=expected)
        with self.assertRaises(ValueError):
            prediction.validate_scene(self.root, scenes[0], 0, "0" * 64)
        path = self.root / "scenes" / (scenes[-1] + ".complete.json")
        marker = prediction.read_json(path)
        marker["num_raw_points"] += 1
        prediction.atomic_json(path, marker)
        with self.assertRaisesRegex(ValueError, "marker SHA256"):
            prediction.validate_complete_predictions(self.root, expected_scenes=scenes)

    def test_prediction_script_has_no_gt_reader_and_strict_tensor_keys(self):
        tree = ast.parse((HERE / "run_query_predictions.py").read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(node, ast.Attribute) and node.attr == "load_evaluation_gt" for node in ast.walk(tree)))
        state = {k: torch.zeros(shape, dtype=torch.float32) for k, shape in prediction.HEAD_SHAPES.items()}
        prediction.validate_tensor_state(state, prediction.HEAD_SHAPES)
        for invalid in (dict(state, **{"backbone.weight": torch.zeros(1)}), {k: v for k, v in state.items() if k != "novel_proto"},
                        dict(state, novel_proto=torch.zeros(18, 256, dtype=torch.float64))):
            with self.assertRaises(ValueError):
                prediction.validate_tensor_state(invalid, prediction.HEAD_SHAPES)

    def test_reject_failed_or_hashless_live_gate_before_any_runtime_access(self):
        from types import SimpleNamespace
        path = self.root / "gate.json"
        for report in ({"gate_pass": True}, {"gate_pass": False, "report_sha256": "0" * 64}):
            prediction.atomic_json(path, report)
            with self.assertRaises(ValueError):
                prediction.validate_live_report(path, SimpleNamespace(), self.protocol, {}, self.spec, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
