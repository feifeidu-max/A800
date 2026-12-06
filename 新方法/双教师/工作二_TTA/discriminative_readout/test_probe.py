#!/usr/bin/env python3
"""Small CPU scientific checks; no real query/GT, deployment, or torch import."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("n1_probe", Path(__file__).with_name("run_probe.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
np = p.np


def support():
    rng = np.random.default_rng(8)
    x, y, rooms = [], [], []
    for room in range(3):
        for cls in range(3):
            for _ in range(2 + room + cls):
                x.append(rng.normal(size=4) + np.eye(3, 4)[cls] * 3 + room * .2)
                y.append(cls); rooms.append(f"scene{room:04d}")
    return np.array(x), np.array(y), np.array(rooms)


class ProbeTests(unittest.TestCase):
    def test_class_room_balance_and_rescans(self):
        y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        scans = ["scene0000_00", "scene0000_01", "scene0001_00", "scene0000_00", "scene0000_01", "scene0001_00", "scene0001_01", "scene0001_02"]
        rooms = np.array([p.physical_room(s) for s in scans])
        w = p.weights(y, rooms, 2)
        np.testing.assert_allclose(w, [1/8, 1/8, 1/4, 1/8, 1/8, 1/12, 1/12, 1/12])
        for cls in range(2):
            self.assertAlmostEqual(w[y == cls].sum(), .5)
            for room in np.unique(rooms):
                self.assertAlmostEqual(w[(y == cls) & (rooms == room)].sum(), .25)
        with self.assertRaisesRegex(ValueError, "missing"):
            p.weights(np.zeros(3, dtype=int), np.array(["a"] * 3), 2)

    def test_ridge_normal_equations_and_weighted_scaler(self):
        x, y, rooms = support()
        x[:, -1] = 7  # A zero-variance feature exercises the prescribed scale floor.
        original = x.copy()
        models = p.fit_models(x, y, rooms, 3)
        w = p.weights(y, rooms, 3)
        mean = np.average(x, axis=0, weights=w)
        scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)), 1e-6)
        a = np.column_stack(((x - mean) / scale, np.ones(len(x))))
        gram = a.T @ (w[:, None] * a)
        rhs = a.T @ (w[:, None] * np.eye(3)[y])
        for model, config in zip(models[:3], p.CONFIGS[:3]):
            penalty = config[2] * np.trace(gram[:-1, :-1]) / 4
            coef = np.vstack((model["coef"], model["intercept"]))
            np.testing.assert_allclose((gram + np.diag([penalty]*4 + [0])) @ coef, rhs, atol=1e-13)
            np.testing.assert_allclose(model["center"], mean, atol=1e-13)
            np.testing.assert_allclose(model["scale"], scale)
            np.testing.assert_allclose(model["intercept"], [1/3]*3, atol=1e-13)
        np.testing.assert_array_equal(x, original)

    def test_lda_shared_covariance_uniform_priors_and_cosine(self):
        x, y, rooms = support()
        models = p.fit_models(x, y, rooms, 3)
        w = p.weights(y, rooms, 3)
        for model, config in zip(models[3:6], p.CONFIGS[3:6]):
            z = (x - model["center"]) / model["scale"]
            means = np.vstack([np.average(z[y == c], axis=0, weights=w[y == c]) for c in range(3)])
            residual = z - means[y]
            within = residual.T @ (w[:, None] * residual)
            covariance = (1 - config[2]) * within + config[2] * np.trace(within) / 4 * np.eye(4)
            np.testing.assert_allclose(model["covariance"], covariance, atol=1e-13)
            np.testing.assert_allclose(covariance, covariance.T, atol=1e-13)
            np.testing.assert_allclose(model["priors"], [1/3]*3)
            inv = np.linalg.inv(covariance)
            expected = z @ inv @ means.T - .5 * np.einsum("ij,jk,ik->i", means, inv, means)
            np.testing.assert_allclose(p.scores(model, x), expected, atol=1e-12)
            self.assertTrue(np.isfinite(expected).all())
        raw_means = np.vstack([np.average(x[y == c], axis=0, weights=w[y == c]) for c in range(3)])
        expected = (x / np.linalg.norm(x, axis=1)[:, None]) @ (raw_means / np.linalg.norm(raw_means, axis=1)[:, None]).T
        np.testing.assert_allclose(p.scores(models[-1], x), expected, atol=1e-13)

    def test_oof_excludes_every_held_room_statistic_and_missing_class_fails(self):
        x, y, rooms = support()
        oof, folds = p.leave_room_out(x, y, rooms, 3)
        held = rooms == "scene0000"
        changed = x.copy(); changed[held] += 1000
        oof_changed, changed_folds = p.leave_room_out(changed, y, rooms, 3)
        np.testing.assert_array_equal(folds["center"][0], changed_folds["center"][0])
        np.testing.assert_array_equal(folds["scale"][0], changed_folds["scale"][0])
        models = p.fit_models(x[~held], y[~held], rooms[~held], 3)
        for i, model in enumerate(models):
            np.testing.assert_allclose(oof[i, held], p.scores(model, x[held]))
            np.testing.assert_allclose(oof_changed[i, held], p.scores(model, changed[held]))
        keep = (y != 2) | held
        with self.assertRaisesRegex(ValueError, "not_valid.*missing"):
            p.leave_room_out(x[keep], y[keep], rooms[keep], 3)

    def test_support_temperature_and_conservative_selection(self):
        x, y, rooms = support()
        oof, _ = p.leave_room_out(x, y, rooms, 3)
        cal = p.calibrate(oof, y, rooms, 3)
        w = p.weights(y, rooms, 3)
        expected = [np.sum(w * -np.log(p.softmax(oof[0] / t, axis=1)[np.arange(len(y)), y])) for t in p.TEMPERATURES]
        np.testing.assert_allclose(cal[0]["nll"], expected)
        self.assertEqual(cal[0]["T"], p.TEMPERATURES[np.argmin(expected)])
        tied = p.calibrate(np.zeros_like(oof), y, rooms, 3)
        self.assertEqual(tied[0]["T"], .25)
        self.assertEqual(len(p.CONFIGS), 7)
        self.assertEqual(len(p.CONFIGS) * len(p.BETAS), 28)
        rows = [dict(index=i, kind="ridge", delta_macro_iou=1., macro_iou=80., net_corrected=0,
                     classes_present=True, beta=b, parameter=l) for i, (b, l) in enumerate(((.2, 1), (.1, .1), (.1, 1)))]
        self.assertEqual(p.choose(rows)["index"], 2)
        cosine = dict(rows[0], kind="cosine", macro_iou=90.)
        self.assertEqual(p.choose(rows + [cosine])["kind"], "cosine")
        self.assertEqual(p.choose(rows + [cosine], new_only=True)["index"], 2)
        self.assertIsNone(p.choose([cosine], new_only=True))
        self.assertIsNone(p.choose([dict(rows[0], delta_macro_iou=0)]))

    def test_ignore_full57_cm_and_correction_accounting(self):
        y = np.array([0, 0, 1, 1, 1, -1])
        b = np.array([1, 0, 1, 2, 0, 0])
        pred = np.array([[0, 56, 1, 56, 0, 56]])
        cms, changes = p.confusion_and_changes(y, b, pred)
        self.assertEqual(cms.shape, (2, 57, 57))
        self.assertEqual(int(cms[1].sum()), 5)
        self.assertEqual(cms[1, 0, 56], 1)
        np.testing.assert_array_equal(changes[0, :, :2], [[1, 0], [1, 0], [0, 1]])
        np.testing.assert_allclose(p.metrics(cms[1])["class_iou"][:2], [100/3, 100/3])
        with self.assertRaisesRegex(ValueError, "unauthorized"):
            p.confusion_and_changes(np.array([12]), np.array([0]), np.array([[0]]))

    def test_all_predictions_saved_before_gt_and_pure_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root / "out"; dev = root / "dev"
            out.mkdir(); (dev / "evaluator").mkdir(parents=True)
            scene = "scene0000_00"; n = 13
            rng = np.random.default_rng(5)
            query = dict(point_id=np.arange(n), feat=rng.normal(size=(n, 4)), prob=p.softmax(rng.normal(size=(n, 57)), axis=1))
            model = dict(kind=np.asarray("cosine"), coef=rng.normal(size=(4, 57)), intercept=np.zeros(57))
            artifacts = {}
            def put(name, **arrays):
                artifacts[name] = p.save_npz(out / name, **arrays)
            p.predict_scene(out, scene, query, [model]*7, [dict(T=1.)]*7, put, lambda *a: None)
            pred = p.load_npz(out / f"scenes/{scene}/predictions.npz")
            self.assertEqual(pred["predictions"].shape, (35, n))
            s = p.scores(model, query["feat"])
            for i in range(7):
                np.testing.assert_array_equal(pred["predictions"][28+i], s.argmax(1))
                for k, beta in enumerate(p.BETAS):
                    np.testing.assert_array_equal(pred["predictions"][i*4+k], ((1-beta)*query["prob"]+beta*p.softmax(s,axis=1)).argmax(1))
            target_path = f"evaluator/targets_{scene}.npz"
            digest = p.save_npz(dev / target_path, point_id=query["point_id"], target=np.r_[np.arange(12), -1])
            rows = [dict(scene=scene, base_counts=[1]*12)]
            commits = {scene: dict(evaluator_files={target_path:digest}, base_counts=[1]*12)}
            check = lambda path, expected: self.assertEqual(p.sha(path), expected)
            with mock.patch.object(p, "load_npz", side_effect=AssertionError("GT accessed before seal")):
                with self.assertRaisesRegex(ValueError, "sealed"):
                    p.evaluate_saved(out, dev, rows, commits, check, artifacts, lambda *a: None)
            p.write_json(out / "prediction_seal.json", dict(predictions_before_GT=True, artifacts=artifacts))
            cms, changes = p.evaluate_saved(out, dev, rows, commits, check, artifacts, lambda *a: None)
            self.assertEqual(cms.shape, (1, 36, 57, 57))
            self.assertEqual(changes.shape, (1, 35, 3, 12))
            with self.assertRaisesRegex(ValueError, "nonempty"):
                p.main(["--bank-dir", str(root/"bank"), "--dev-dir", str(dev), "--out-dir", str(out)])

    def test_cpu_only_and_child_wall_budget(self):
        self.assertNotIn("torch", sys.modules)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key], "4")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root / "out"
            code = ("import importlib.util,sys,time; from pathlib import Path; "
                    "s=importlib.util.spec_from_file_location('probe',sys.argv[1]); "
                    "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); "
                    "p.execute=lambda *a: time.sleep(10); "
                    "sys.exit(p.main(['--bank-dir',sys.argv[2],'--dev-dir',sys.argv[3],"
                    "'--out-dir',sys.argv[4],'--wall-seconds','0.05']))")
            done = subprocess.run([sys.executable, "-I", "-B", "-c", code, p.__file__, str(root/"bank"), str(root/"dev"), str(out)], capture_output=True, timeout=15)
            self.assertEqual(done.returncode, 2, done.stderr.decode(errors="replace"))
            for name in ("run.json", "progress.json"):
                status = p.read_json(out / name)
                self.assertEqual(status["status"], "budget_exhausted")
                self.assertTrue({"status", "index", "total", "phase"} <= set(status))
                self.assertFalse(status["next_task"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
