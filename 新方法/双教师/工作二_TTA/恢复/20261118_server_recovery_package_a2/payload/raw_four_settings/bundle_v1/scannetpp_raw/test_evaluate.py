import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from scannetpp_raw import evaluate as ev


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeCommon:
    def __init__(self, root):
        self.root = Path(root)
        self.identity = {"key": "synthetic", "dataset": "scpp"}
        self.ctx = {"key": "synthetic", "out": self.root / "out", "entry": {
            "dataset": "scpp", "num_classes": 30, "num_base": 12,
            "data_root": str(self.root / "dataset"), "query_scenes": ["abc", "def"],
            "query_geometry": {"abc": {}, "def": {}}}}
        self.verified = []

    def load_context(self, args):
        return self.ctx

    def input_identity(self, ctx):
        return self.identity

    def verify_seal(self, folder, expectedsha):
        path = Path(folder) / "seal.json"
        if sha(path) != expectedsha:
            raise ev.EvaluationError("seal SHA mismatch")
        seal = json.loads(path.read_text(encoding="utf-8"))
        for name, digest in seal["files"].items():
            if sha(Path(folder) / name) != digest:
                raise ev.EvaluationError("member SHA mismatch")
        self.verified.append(folder)
        return seal

    def seal_result(self, ctx, files, extra):
        self.result = {"files": {f: sha(ctx["out"] / f) for f in files}, "extra": extra}
        (ctx["out"] / "seal.json").write_text(json.dumps(self.result), encoding="utf-8")
        return self.result


def make_data(root):
    root = Path(root)
    common = FakeCommon(root)
    # ScanNet++ raw class IDs for base-first class 0 and novel class 12.
    for scene in ("abc", "def"):
        directory = root / "dataset" / "val" / scene
        directory.mkdir(parents=True)
        np.save(directory / "segment.npy", np.array([0, 17, -1, 0], dtype=np.int32))
    roots, seals = [], []
    for index, seed in enumerate((20261106, 20261107)):
        pred_root = root / ("pred%d" % index)
        (pred_root / "predictions").mkdir(parents=True)
        files = {}
        for scene in ("abc", "def"):
            source = np.array([0, 12, 1, 0], dtype=np.int16)
            raw = np.array([0, 12 if index == 0 else 0, 1, 0], dtype=np.int16)
            path = pred_root / "predictions" / (scene + ".npz")
            np.savez(path, pred=np.stack([source, source, raw]), point_id=np.arange(4, dtype=np.int64))
            files["predictions/" + scene + ".npz"] = sha(path)
        seal = {"schema_version": 1, "status": "complete", "stage": "query", "key": "synthetic",
                "seed": seed, "inputs": common.identity, "files": files, "extra": {}}
        (pred_root / "seal.json").write_text(json.dumps(seal), encoding="utf-8")
        roots.append(str(pred_root))
        seals.append(sha(pred_root / "seal.json"))
    args = argparse.Namespace(prediction_dir_a=roots[0], prediction_dir_b=roots[1],
                              prediction_seal_a=seals[0], prediction_seal_b=seals[1])
    return common, args


class EvaluationTests(unittest.TestCase):
    def test_full_synthetic_evaluation_and_recompute(self):
        with tempfile.TemporaryDirectory() as directory:
            common, args = make_data(directory)
            result = ev.evaluate(args, common)
            self.assertEqual(len(common.verified), 2)
            out = common.ctx["out"]
            metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            with np.load(out / "confusion.npz", allow_pickle=False) as stored:
                cm = stored["confusion"]
                self.assertEqual(cm.shape, (2, 3, 30, 30))
                self.assertEqual(cm[0, 0].sum(), 6)
                self.assertEqual(cm[0, 0, 0, 0], 4)
                self.assertEqual(cm[0, 0, 12, 12], 2)
            raw = metrics["per_seed"]
            self.assertEqual(metrics["equal_seed_mean"]["raw"]["hm"],
                             (raw[0]["raw"]["hm"] + raw[1]["raw"]["hm"]) / 2)
            self.assertTrue(json.loads((out / "audit.json").read_text())["metric_recomputation_match"])
            self.assertEqual(set(result["files"]), {"confusion.npz", "metrics.json", "gt_identity.json", "input_identity.json", "audit.json"})
            self.assertEqual(len(json.loads((out / "gt_identity.json").read_text())), 2)

    def test_all_seals_verified_before_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            common, args = make_data(directory)
            args.prediction_seal_b = "0" * 64
            with mock.patch.object(ev, "evaluate_arrays", side_effect=AssertionError("GT accessed")):
                with self.assertRaisesRegex(ev.EvaluationError, "seal SHA"):
                    ev.evaluate(args, common)
            self.assertFalse(common.ctx["out"].exists())

    def test_bad_prediction_before_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            common, args = make_data(directory)
            path = Path(args.prediction_dir_b) / "predictions" / "abc.npz"
            np.savez(path, pred=np.array([[0], [1], [0]], dtype=np.int16), point_id=np.array([0], dtype=np.int64))
            seal_path = Path(args.prediction_dir_b) / "seal.json"
            seal = json.loads(seal_path.read_text())
            seal["files"]["predictions/abc.npz"] = sha(path)
            seal_path.write_text(json.dumps(seal))
            args.prediction_seal_b = sha(seal_path)
            with mock.patch.object(ev, "evaluate_arrays", side_effect=AssertionError("GT accessed")):
                with self.assertRaisesRegex(ev.EvaluationError, "source and zero"):
                    ev.evaluate(args, common)

    def test_confusion_ignore_and_zero_union(self):
        cm = ev.confusion(np.array([0, 1, -1]), np.array([0, 0, 1]), 30)
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[1, 0], 1)
        self.assertEqual(cm.sum(), 2)
        metrics = ev.summarize(cm)
        self.assertEqual(metrics["class_iou"][0], 50.0)
        self.assertEqual(metrics["class_iou"][1], 0.0)
        self.assertEqual(metrics["novel_iou"], 0.0)
        self.assertEqual(metrics["hm"], 0.0)

    def test_sc200_and_scpp_mask_mapping(self):
        a = ev._map_target("sc200", np.array([23, 48, -1, 199], dtype=np.int32))
        b = ev._map_target("scpp", np.array([0, 17, -1, 99], dtype=np.int32))
        np.testing.assert_array_equal(a[:3], [0, 12, -1])
        np.testing.assert_array_equal(b[:3], [0, 12, -1])


if __name__ == "__main__":
    unittest.main()
