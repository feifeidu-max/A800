#!/usr/bin/env python3
"""Synthetic CPU checks for fixed B2; no real B1/source data or GPU."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("b2_readout", Path(__file__).with_name("readout_probe.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np = p.np


def support(d=6):
    rng = np.random.RandomState(7)
    x, y, rooms = [], [], []
    for r in range(3):
        for c in range(3):
            for _ in range(2 + r + c):
                x.append(rng.normal(size=d) + np.eye(3, d)[c] * 2)
                y.append(c); rooms.append("scene%04d" % r)
    return p.row_l2(x), np.array(y), np.array(rooms)


def small_query():
    # Two raw points per cell; non-representative inverse swaps must also fail.
    coord = np.repeat(np.array([[0, 0, 0], [.1, 0, 0], [.2, .1, .1]], dtype=np.float32), 2, axis=0)
    rng = np.random.RandomState(13); n = len(coord)
    query = dict(point_id=np.arange(n), coord=coord, feat=rng.normal(size=(n, 256)).astype(np.float32),
                 prob=p.softmax(rng.normal(size=(n, 57)), axis=1))
    shifted = coord.copy(); lo, hi = shifted.min(0), shifted.max(0)
    shifted -= [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]]
    grid = np.floor(shifted/np.array(.02)).astype(np.int64); grid -= grid.min(0)
    representative = np.array([0, 2, 4])
    cache = dict(point_id=np.arange(n), inverse=np.repeat(np.arange(3), 2), representative_point_id=representative,
                 grid_coord=grid[representative], grid_feat=rng.normal(size=(3, 1088)).astype(np.float32))
    return query, cache


def selection_rows():
    rows = []
    for j, (representation, readout) in enumerate(p.MODELS):
        for k, beta in enumerate(p.BETAS):
            rows.append(dict(index=j*3+k, representation=representation, readout=readout, beta=beta,
                             macro_iou=90., delta_macro_iou=1., net_corrected=1, classes_present=True))
    return rows


class ReadoutTests(unittest.TestCase):
    def test_fixed_qr_block_normalization_and_zero_rows(self):
        for d in (1088, 256):
            q = p.projection(d)
            np.testing.assert_allclose(q.T @ q, np.eye(256), atol=2e-15)
            a = np.random.RandomState(20261107).normal(size=(d, 256))
            q0, r = np.linalg.qr(a, mode="reduced")
            np.testing.assert_array_equal(q, q0 * np.where(np.diag(r) < 0, -1., 1.))
            np.testing.assert_array_equal(q, p.projection(d))
        x = np.random.RandomState(3).normal(size=(4, 1088)); x[0] = 0
        q = p.projection(1088)
        expected = p.row_l2(np.concatenate([p.row_l2(x[:, :192]), p.row_l2(x[:, 192:576]), p.row_l2(x[:, 576:])], axis=1) @ q)
        np.testing.assert_allclose(p.transform(x, q, (192, 384, 512)), expected)
        np.testing.assert_array_equal(p.row_l2(np.array([[1e-13, 0], [0, 0]])), np.zeros((2, 2)))

    def test_class_physical_room_weights_and_ridge_equations(self):
        z, y, rooms = support()
        w = p.weights(y, rooms, 3)
        for c in range(3):
            self.assertAlmostEqual(w[y == c].sum(), 1/3)
            for r in np.unique(rooms):
                self.assertAlmostEqual(w[(y == c) & (rooms == r)].sum(), 1/9)
        ncc, ridge = p.fit_readouts(z, y, rooms, 3)
        means = np.vstack([np.average(z[y == c], axis=0, weights=w[y == c]) for c in range(3)])
        np.testing.assert_allclose(ncc["coef"], p.row_l2(means).T, atol=1e-15)
        center = w @ z
        scale = np.sqrt(w @ np.sum((z-center)**2, axis=1)/z.shape[1])
        self.assertAlmostEqual(float(ridge["scale"]), scale)
        a = np.column_stack(((z-center)/scale, np.ones(len(z))))
        gram, rhs = a.T @ (w[:, None]*a), a.T @ (w[:, None]*np.eye(3)[y])
        penalty = .1*np.trace(gram[:-1, :-1])/z.shape[1]
        coefficients = np.vstack((ridge["coef"], ridge["intercept"]))
        np.testing.assert_allclose((gram+np.diag([penalty]*z.shape[1]+[0]))@coefficients, rhs, atol=1e-13)
        np.testing.assert_allclose(ridge["intercept"], [1/3]*3, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "trace"):
            p.fit_readouts(np.zeros_like(z), y, rooms, 3)
        # Zero NCC mean stays zero while the other class makes ridge nondegenerate.
        models = p.fit_readouts(np.array([[1.,0],[-1,0],[0,1],[0,1]]), np.array([0,0,1,1]), np.array(["a","b","a","b"]), 2)
        np.testing.assert_array_equal(models[0]["coef"][:,0], [0,0])

    def test_source_orthogonal_rotation_equivariance(self):
        z, y, rooms = support(d=8)
        q = p.projection(8, 8)
        original = p.fit_readouts(z, y, rooms, 3)
        rotated = p.fit_readouts(p.row_l2(z @ q), y, rooms, 3)
        query = p.row_l2(np.random.RandomState(9).normal(size=(10, 8)))
        for a, b in zip(original, rotated):
            np.testing.assert_allclose(p.scores(a, query), p.scores(b, p.row_l2(query @ q)), atol=2e-14)
        self.assertAlmostEqual(float(original[1]["scale"]), float(rotated[1]["scale"]))

    def test_full_room_oof_refits_and_pooled_temperature(self):
        z, y, rooms = support()
        features = [z, p.row_l2(z + .1)]
        oof, folds = p.leave_room_out(features, y, rooms, 3)
        held = rooms == "scene0000"
        changed = [x.copy() for x in features]
        for x in changed:
            x[held] += 100
        other, second = p.leave_room_out(changed, y, rooms, 3)
        np.testing.assert_array_equal(folds["center"][0], second["center"][0])
        np.testing.assert_array_equal(folds["scale"][0], second["scale"][0])
        for rep in range(2):
            models = p.fit_readouts(features[rep][~held], y[~held], rooms[~held], 3)
            for j, model in enumerate(models):
                np.testing.assert_allclose(oof[2*rep+j, held], p.scores(model, features[rep][held]))
                np.testing.assert_allclose(other[2*rep+j, held], p.scores(model, changed[rep][held]))
        keep = (y != 2) | held
        with self.assertRaisesRegex(ValueError, "missing"):
            p.leave_room_out([x[keep] for x in features], y[keep], rooms[keep], 3)
        cal = p.calibrate(oof, y, rooms, 3)
        w = p.weights(y, rooms, 3)
        expected = [float(w @ (p.logsumexp(oof[0]/t, axis=1)-oof[0, np.arange(len(y)), y]/t)) for t in p.TEMPERATURES]
        np.testing.assert_allclose(cal[0]["balanced_nll"], expected)
        self.assertEqual(cal[0]["T"], p.TEMPERATURES[np.argmin(expected)])
        self.assertEqual(p.calibrate(np.zeros_like(oof), y, rooms, 3)[0]["T"], .25)

    def test_point_and_inverse_shuffles_rejected(self):
        query, cache = small_query()
        p.validate_query(query, cache)
        with self.assertRaisesRegex(ValueError, "point_id"):
            p.validate_query(dict(query, point_id=query["point_id"][::-1]), cache)
        with self.assertRaisesRegex(ValueError, "point_id"):
            p.validate_query(query, dict(cache, point_id=cache["point_id"][::-1]))
        inverse = cache["inverse"].copy(); inverse[1], inverse[3] = inverse[3], inverse[1]
        with self.assertRaisesRegex(ValueError, "raw-grid"):
            p.validate_query(query, dict(cache, inverse=inverse))
        with self.assertRaisesRegex(ValueError, "representative"):
            p.validate_query(query, dict(cache, representative_point_id=cache["representative_point_id"][::-1]))

    def test_grid_scoring_equals_raw_expansion_all_sixteen_predictions(self):
        query, cache = small_query()
        projections = [p.projection(1088), p.projection(256)]
        rng = np.random.RandomState(2)
        y = np.tile(np.arange(57), 4); rooms = np.repeat(np.array(["a", "b", "c", "d"]), 57)
        z = p.row_l2(rng.normal(size=(len(y), 256)))
        models = list(p.fit_readouts(z, y, rooms)) + list(p.fit_readouts(p.row_l2(z + .01), y, rooms))
        calibration = [dict(T=.5)]*4
        saved = {}
        p.predict_scene("synthetic", query, cache, projections, models, calibration,
                        lambda name, **a: saved.update({name:a}), lambda *a: None, chunk=2)
        pred = saved["predictions/synthetic.npz"]["predictions"]
        self.assertEqual(pred.shape, (16, 6))
        for rep, raw in enumerate((cache["grid_feat"][cache["inverse"]], query["feat"])):
            z = p.transform(raw, projections[rep], p.BLOCKS[("external","source")[rep]])
            for j in range(2):
                i = rep*2+j; s = p.scores(models[i], z); q = p.softmax(s/.5, axis=1)
                grid_scores = saved[f"scores/synthetic/{p.MODELS[i][0]}_{p.MODELS[i][1]}.npz"]["scores"]
                expanded_scores = grid_scores[cache["inverse"]] if rep == 0 else grid_scores
                np.testing.assert_allclose(expanded_scores, s, atol=1e-12)
                for k, beta in enumerate(p.BETAS):
                    np.testing.assert_array_equal(pred[i*3+k], ((1-beta)*query["prob"]+beta*q).argmax(1))
                np.testing.assert_array_equal(pred[12+i], s.argmax(1))

    def test_safe_selection_fallback_and_old_control_not_selecting(self):
        rows = selection_rows()
        self.assertEqual(p.choose(rows, "external")["index"], 0)
        rows[0].update(delta_macro_iou=-1, macro_iou=89)
        self.assertEqual(p.choose(rows, "external")["index"], 3)  # Same beta, next safe NCC .3 loses to ridge .1.
        for r in rows[6:]:
            r.update(delta_macro_iou=-1, net_corrected=-1, macro_iou=80+r["index"])
        self.assertEqual(p.choose(rows,"source")["index"], 11)
        pure = [dict(index=12+i, macro_iou=85.) for i in range(4)]
        counts = np.zeros((7,17), dtype=int); counts[:,4] = [2,2,2,2,2,0,0]
        a = p.decision(rows,pure,0.,counts); b = p.decision(rows,pure,100.,counts)
        self.assertEqual(a["external_index"], b["external_index"])
        self.assertEqual(a["matched_control_index"], 11)
        self.assertFalse(a["matched_control_safe"])
        self.assertFalse(a["method_success"] or a["formal_eligible"] or a["unlock_locked_validation"])
        self.assertEqual(a["decision"], "stop_B2")
        self.assertEqual(a["pure_relation"], "fusion above pure external on reused development set")
        self.assertEqual(a["complementarity_interpretation"], "not established")
        higher_pure = [dict(row, macro_iou=100.) for row in pure]
        stopped = p.decision(rows, higher_pure, 100., counts)
        self.assertEqual(stopped["pure_relation"], "fusion not above pure external on reused development set")
        self.assertEqual(stopped["complementarity_interpretation"], "not established")
        for r in rows[:6]:
            r.update(delta_macro_iou=0)
        self.assertIsNone(p.choose(rows,"external"))
        self.assertEqual(p.decision(rows,pure,0.,counts)["decision"], "stop_B2")

    def test_evaluation_requires_global_seal_and_ignores_minus_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"; dev=root/"dev"; out.mkdir(); dev.mkdir()
            with mock.patch.object(p,"npz",side_effect=AssertionError("GT read before seal")):
                with self.assertRaisesRegex(ValueError,"sealed"):
                    p.evaluate_saved(out,dev,[],{},p.InputHashes(),lambda *a,**k:None,lambda *a:None)
        target=np.array([0,0,1,1,-1]); baseline=np.array([1,0,1,2,0]); pred=np.array([[0,56,1,56,56]])
        cm, change=p.evaluate_arrays(target,baseline,pred)
        self.assertEqual(cm.shape,(2,57,57)); self.assertEqual(cm[1].sum(),4)
        np.testing.assert_array_equal(change[0,:,:2],[[1,0],[1,0],[0,1]])
        with self.assertRaisesRegex(ValueError,"unauthorized"):
            p.evaluate_arrays(np.array([12]),np.array([0]),np.array([[0]]))

    def test_all_seven_prediction_seal_then_base_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"out"; dev = root/"dev"; olddir = root/"selection"
            out.mkdir(); dev.mkdir(); olddir.mkdir()
            rows, commits, artifacts = [], {}, {}
            truth = np.arange(12, dtype=np.int64); baseline = truth.copy(); baseline[0] = 1
            pred = np.tile(baseline, (16, 1)); pred[:6, 0] = 0
            def put(name, **arrays):
                artifacts[name] = p.save_npz(out/name, **arrays)
            for scene in p.SCENES:
                put(f"predictions/{scene}.npz", point_id=np.arange(12), baseline=baseline, predictions=pred)
                target_path = f"evaluator/targets_{scene}.npz"
                digest = p.save_npz(dev/target_path, point_id=np.arange(12), target=truth)
                rows.append(dict(scene=scene, base_counts=[1]*12))
                commits[scene] = dict(evaluator_files={target_path:digest}, base_counts=[1]*12)
            cm, _ = p.evaluate_arrays(truth, baseline, pred)
            old = dict(cache_run_sha256=p.DEV_SHA, bank_manifest_sha256=p.BANK_SHA, best_strong_simple="control_mean_margin",
                       frozen_outputs={"control_mean_margin":dict(base12=dict(macro_iou=95., baseline=dict(cm=(7*cm[0,:12]).tolist())))})
            p.write_json(olddir/"summary.json",old)
            for name in sorted(p.REQUIRED_ARTIFACTS - set(artifacts)):
                put(name, synthetic_placeholder=np.asarray(0))
            p.write_json(out/"prediction_seal.json",dict(predictions_before_GT=True, scenes=list(p.SCENES), predictions_per_scene=16, artifact_sha256=dict(artifacts)))
            seen=[]; original=p.npz
            def observed(path, keys=None):
                if "evaluator" in str(path):
                    self.assertEqual(len(list((out/"predictions").glob("*.npz"))),7)
                    seen.append(str(path))
                return original(path,keys)
            with mock.patch.object(p,"OLD_SHA",p.sha(olddir/"summary.json")), mock.patch.object(p,"npz",side_effect=observed):
                result=p.evaluate_saved(out,dev,rows,commits,p.InputHashes(),put,lambda *a:None)
            self.assertEqual(len(seen),7)
            self.assertEqual(len(result["results"]),12)
            self.assertEqual(len(result["pure_diagnostics"]),4)
            self.assertEqual(result["external_index"],0)
            self.assertEqual(result["matched_control_index"],6)
            self.assertFalse(result["matched_control_safe"])
            self.assertEqual(result["scenes_positive_vs_matched_control"],7)
            self.assertEqual(result["decision"],"continue_information_research_not_success")
            self.assertFalse(result["old_strong_control"]["used_for_parameter_selection"])
            self.assertTrue(result["fusion_above_best_external_pure"])
            self.assertEqual(result["complementarity_interpretation"], "conditional signal on reused development set; not formal success")

    def test_seal_empty_or_missing_any_required_artifact_rejected_before_gt(self):
        self.assertEqual(len(p.REQUIRED_ARTIFACTS), 42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"out"; dev = root/"dev"; out.mkdir(); dev.mkdir()
            all_hashes = {name: "a"*64 for name in p.REQUIRED_ARTIFACTS}
            cases = [dict()] + [{name: digest for name, digest in all_hashes.items() if name != omitted} for omitted in p.REQUIRED_ARTIFACTS]
            for mapping in cases:
                p.write_json(out/"prediction_seal.json", dict(predictions_before_GT=True, scenes=list(p.SCENES), predictions_per_scene=16, artifact_sha256=mapping))
                with mock.patch.object(p, "npz", side_effect=AssertionError("GT/NPZ reader must not run")) as reader:
                    with self.assertRaisesRegex(ValueError, "required artifact set"):
                        p.evaluate_saved(out,dev,[],{},p.InputHashes(),lambda *a,**k:None,lambda *a:None)
                    reader.assert_not_called()

    def test_missing_manifest_binding_cpu_only_and_budget(self):
        self.assertNotIn("torch",sys.modules)
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key],"4")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=["--feature-dir",str(root/"features"),"--bank-dir",str(root/"bank"),"--dev-dir",str(root/"dev"),"--out-dir",str(root/"out")]
            with mock.patch.dict(os.environ,{"B1_MANIFEST_SHA256":""}):
                with self.assertRaisesRegex(ValueError,"B1_MANIFEST"):
                    p.main(args)
            code=("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('readout',sys.argv[1]); "
                  "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a:time.sleep(10); "
                  "sys.exit(p.main(sys.argv[2:]))")
            env=dict(os.environ,B1_MANIFEST_SHA256="a"*64)
            done=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+args+["--wall-seconds",".05"],env=env,capture_output=True,timeout=15)
            self.assertEqual(done.returncode,2,done.stderr.decode(errors="replace"))
            for name in ("run.json","progress.json","summary.json"):
                state=p.read_json(root/"out"/name)
                self.assertEqual(state["status"],"budget_exhausted")
                self.assertFalse(state["formal_eligible"])


if __name__=="__main__":
    unittest.main(verbosity=2)
