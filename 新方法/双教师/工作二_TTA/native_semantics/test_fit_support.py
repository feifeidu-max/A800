#!/usr/bin/env python3
"""Synthetic CPU tests only. Never open real caches, bank labels, or GPU/model code."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("n7_fit_support", Path(__file__).with_name("fit_support.py"))
p = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p)
np = p.np


def synthetic():
    """Two scans share room 0; deliberately unequal point/room/class counts."""
    rng = np.random.default_rng(14)
    y, scene, ids = [], [], []
    for room in range(4):
        for scan in range(2 if room == 0 else 1):
            point = 0
            for c in range(3):
                for _ in range(2 + room + c + scan):
                    y.append(c); scene.append("scene%04d_%02d" % (room, scan)); ids.append(point)
                    point += 1
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    logits = rng.normal(size=(n, 3))
    logits[np.arange(n), y] += 0.45
    prob = np.exp(logits - logits.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
    native = rng.normal(size=(n, 3)); native[np.arange(n), y] += 0.8
    shuffled = native.copy()
    scene = np.asarray(scene)
    for name in np.unique(scene):
        rows = np.flatnonzero(scene == name)
        shuffled[rows] = native[np.roll(rows, 1)]
    bank = dict(scene=scene, point_id=np.asarray(ids, dtype=np.int64), coord=rng.normal(size=(n, 3)).astype(np.float32))
    source = dict(bank, row_index=np.arange(n), prob=prob, feat=rng.normal(size=(n, 256)).astype(np.float32))
    native_cache = dict(bank, row_index=np.arange(n), scores=native, shuffled_scores=shuffled,
                        donor_id=np.asarray(ids, dtype=np.int64) + 100)
    return y, bank, source, native_cache


def write_synthetic_sealed_output(root):
    y, bank, source, native = synthetic()
    bank_path = root / "synthetic_bank.npz"
    p.save_npz(bank_path, **bank, label=y)
    digest = p.sha256(bank_path)
    out = root / "out"; out.mkdir()
    p.write_json(out / "input_identity.json", {"synthetic": True})
    splits = p.make_splits(bank["scene"])
    p.seal_splits(out, bank, splits)
    logp = p.source_log_probabilities(source["prob"])
    scores, pred, records = p.leave_room_out(logp, native["scores"], native["shuffled_scores"], y, bank["scene"], splits,
                                            num_classes=3,
                                            on_fold=lambda r: p.write_json(out / ("folds/fold_%03d.json" % r["fold"]), r))
    p.save_npz(out / "oof_predictions.npz", scores=scores, predictions=pred, row_index=np.arange(len(y)),
               branch_names=np.asarray(p.BRANCHES))
    p.seal_predictions(out, {"bank": digest}, len(y), 3, 4)
    return out, bank_path, digest, y, pred, splits, records


class NumericalTests(unittest.TestCase):
    def test_analytic_gradient_central_difference_source_and_combination(self):
        y, bank, source, native = synthetic()
        logp = p.source_log_probabilities(source["prob"])
        w, _ = p.training_weights(y, p.physical_rooms(bank["scene"]), 3)
        e = p.centered_scores(native["scores"])
        e /= p.training_scale(e, w)
        for external, theta in ((None, np.array([0.7])), (e, np.array([0.7, 0.4])), (e, np.array([1.4, 1.2]))):
            loss, analytic = p.ce_gradient(theta, logp, external, y, w)
            numerical = []
            for axis in range(len(theta)):
                delta = np.zeros_like(theta); delta[axis] = 1e-6
                hi = p.ce_gradient(theta + delta, logp, external, y, w)[0]
                lo = p.ce_gradient(theta - delta, logp, external, y, w)[0]
                numerical.append((hi - lo) / 2e-6)
            self.assertTrue(np.isfinite(loss))
            np.testing.assert_allclose(analytic, numerical, rtol=3e-7, atol=3e-9)

    def test_class_room_weights_ignore_scan_duplication_and_point_multiplicity(self):
        y = np.array([0] * 10 + [0] + [1] * 2 + [1] * 5)
        rooms = np.array(["a"] * 10 + ["b"] + ["a"] * 2 + ["c"] * 5)
        w, info = p.training_weights(y, rooms, 2)
        self.assertAlmostEqual(w.sum(), 1.0)
        for c in range(2):
            self.assertAlmostEqual(w[y == c].sum(), 0.5)
            for room in np.unique(rooms[y == c]):
                self.assertAlmostEqual(w[(y == c) & (rooms == room)].sum(), 0.25)
        self.assertAlmostEqual(w[0], 0.025)
        self.assertAlmostEqual(w[10], 0.25)
        self.assertEqual(info["class_room_counts"], [2, 2])
        with self.assertRaisesRegex(p.ProtocolError, "missing training class"):
            p.training_weights(y, rooms, 3)

    def test_rms_single_scalar_and_degenerate_scores_fail(self):
        centered = p.centered_scores(np.array([[1., 3.], [0., 4.]]))
        sigma = p.training_scale(centered, np.array([0.25, 0.75]))
        self.assertAlmostEqual(sigma, np.sqrt(3.25))
        shifted = np.array([[1001., 1003.], [-17., -13.]])
        np.testing.assert_array_equal(centered, p.centered_scores(shifted))
        with self.assertRaisesRegex(p.ProtocolError, "RMS"):
            p.training_scale(p.centered_scores(np.ones((2, 3))), np.array([0.5, 0.5]))
        with self.assertRaisesRegex(p.ProtocolError, "nonfinite"):
            p.centered_scores(np.array([[np.nan, 1.]]))

    def test_real_optimizer_respects_nonnegative_boundary(self):
        # Source and external both systematically point away from the known class.
        # The constrained optimum is a=lower bound,b=0, not an inverted teacher.
        logp = np.log(np.array([[.01, .99], [.99, .01]]))
        y = np.array([0, 1]); w = np.array([.5, .5])
        external = np.array([[-1., 1.], [1., -1.]])
        result = p.fit_coefficients(logp, external, y, w)
        self.assertTrue(result["converged"])
        self.assertAlmostEqual(result["a"], 0.05, places=10)
        self.assertAlmostEqual(result["b"], 0., places=10)
        self.assertLess(result["projected_gradient_inf"], 1e-6)
        np.testing.assert_array_equal(p.projected_gradient(np.array([.05, 20.]), np.array([1., -2.]), p.BOUNDS), [0., 0.])
        np.testing.assert_array_equal(p.projected_gradient(np.array([.05, 20.]), np.array([-1., 2.]), p.BOUNDS), [-1., 2.])

    def test_success_false_and_nan_solution_cannot_be_used(self):
        from scipy.optimize import OptimizeResult
        y, bank, source, native = synthetic()
        logp = p.source_log_probabilities(source["prob"])
        w, _ = p.training_weights(y, p.physical_rooms(bank["scene"]), 3)
        for theta, status, success in (([1., 0.], 1, False), ([np.nan, 0.], 0, True), ([1., 0.], 2, False)):
            fake = OptimizeResult(x=np.array(theta), success=success, status=status, message="synthetic failure", nit=50, nfev=51)
            with mock.patch.object(p, "minimize", return_value=fake), self.assertRaises(p.FitFailure) as caught:
                p.fit_coefficients(logp, native["scores"], y, w)
            self.assertFalse(caught.exception.record["converged"])

    def test_source_temperature_positive_and_argmax_tie_preserved(self):
        prob = np.array([[.5, .5, 0.], [1e-300, .8, .2], [1., 0., 0.]])
        logp = p.source_log_probabilities(prob)
        for a in (.05, 1., 20.):
            np.testing.assert_array_equal((a * logp).argmax(1), [0, 1, 0])
        y = np.array([0, 1, 0]); w = np.full(3, 1/3)
        fitted = p.fit_coefficients(logp, None, y, w)
        self.assertEqual(fitted["b"], 0.)
        self.assertGreater(fitted["a"], 0)
        np.testing.assert_array_equal((fitted["a"] * logp).argmax(1), prob.argmax(1))
        with self.assertRaisesRegex(p.ProtocolError, "simplex"):
            p.source_log_probabilities(prob * .9)

    def test_room_oof_training_invariant_to_held_labels_and_scores(self):
        y, bank, source, native = synthetic()
        splits = p.make_splits(bank["scene"])
        tr, te = p.fold_rows(splits, 0)
        self.assertEqual(set(bank["scene"][te]), {"scene0000_00", "scene0000_01"})
        self.assertFalse(set(splits["room"][tr]) & set(splits["room"][te]))
        logp = p.source_log_probabilities(source["prob"])
        _, _, baseline = p.leave_room_out(logp, native["scores"], native["shuffled_scores"], y, bank["scene"], splits, 3)
        changed_y = y.copy(); changed_y[te] = (changed_y[te] + 1) % 3
        changed_native = native["scores"].copy(); changed_native[te] *= 100
        changed_shuffle = native["shuffled_scores"].copy(); changed_shuffle[te] *= .01
        _, _, changed = p.leave_room_out(logp, changed_native, changed_shuffle, changed_y, bank["scene"], splits, 3)
        self.assertEqual(baseline[0]["weights"], changed[0]["weights"])
        self.assertEqual(baseline[0]["fits"], changed[0]["fits"])
        self.assertNotEqual(baseline[0]["fits"]["main"]["sigma"], baseline[0]["fits"]["shuffled"]["sigma"])
        corrupted = dict(splits, train_indices=splits["train_indices"].copy())
        corrupted["train_indices"][0] = te[0]
        with self.assertRaisesRegex(p.ProtocolError, "complement"):
            p.fold_rows(corrupted, 0)

    def test_two_room_base_is_valid_but_single_room_class_fails(self):
        # Class 0 has two rooms, while classes 1/2 have three.
        scenes = np.array(["scene0000_00", "scene0001_00", "scene0000_00", "scene0001_00", "scene0002_00",
                           "scene0000_00", "scene0001_00", "scene0002_00"])
        y = np.array([0, 0, 1, 1, 1, 2, 2, 2])
        logp = np.log(np.full((8, 3), 1/3))
        scores = np.eye(3)[y] + np.arange(8)[:, None] * .01
        _, _, records = p.leave_room_out(logp, scores, scores[::-1].copy(), y, scenes, num_classes=3)
        self.assertEqual(records[0]["weights"]["class_room_counts"][0], 1)
        keep = np.arange(8) != 1
        with self.assertRaisesRegex(p.ProtocolError, "missing training class"):
            p.leave_room_out(logp[keep], scores[keep], scores[keep], y[keep], scenes[keep], num_classes=3)

    def test_failed_fold_recorded_and_no_later_folds_fitted(self):
        y, bank, source, native = synthetic()
        records = []
        failure = p.FitFailure("synthetic nonconvergence", {"a": 1., "b": 0., "converged": False})
        with mock.patch.object(p, "fit_coefficients", side_effect=failure) as fit, self.assertRaises(p.FitFailure):
            p.leave_room_out(p.source_log_probabilities(source["prob"]), native["scores"], native["shuffled_scores"],
                             y, bank["scene"], num_classes=3, on_fold=records.append)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0]["converged"])
        self.assertIn("source_only", records[0]["fits"])
        self.assertIn("failure", records[0])

    def test_metric_is_class_room_mean_not_point_or_scene_mean(self):
        # Base class: room a 100/100, room b 0/1 => 50%, not 100/101.
        # Novel class: only room a, 1/2 => 50%. Mean room-wide accuracy differs too.
        y = np.array([0] * 101 + [1, 1])
        rooms = np.array(["a"] * 100 + ["b", "a", "a"])
        pred = np.array([0] * 100 + [1, 1, 0])
        report, cm = p.aggregate_accuracy(y, pred, rooms, 2, 1)
        self.assertEqual(report["B_A"], 50.)
        self.assertEqual(report["N_A"], 50.)
        self.assertEqual(report["H_A"], 50.)
        self.assertNotAlmostEqual(report["B_A"], 10000/101)
        room_averaged = np.mean([100 * (pred[rooms == r] == y[rooms == r]).mean() for r in np.unique(rooms)])
        self.assertNotAlmostEqual(report["H_A"], room_averaged)
        np.testing.assert_array_equal(cm, [[100, 1], [1, 1]])
        zero, _ = p.aggregate_accuracy(np.array([0, 1]), np.array([1, 0]), np.array(["a", "b"]), 2, 1)
        self.assertEqual(zero["H_A"], 0.)

    def test_pair_changes_and_fixed_gates_do_not_use_oracle(self):
        y = np.array([0, 1, 2, 0, 1]); src = np.array([0, 0, 0, 0, 1]); main = np.array([1, 1, 1, 0, 1])
        report, codes, transition = p.pair_changes(y, src, main, np.array(["a", "a", "b", "b", "b"]), 3)
        self.assertEqual((report["corrected"], report["damaged"], report["wrong_to_wrong"], report["net_corrected"]), (1, 1, 1, 0))
        np.testing.assert_array_equal(codes, [-1, 1, 2, 0, 0])
        self.assertEqual(transition.sum(), 5)
        rows = {"source_only": {"B_A": 50., "N_A": 50., "H_A": 50.},
                "main": {"B_A": 50., "N_A": 51., "H_A": 51.},
                "shuffled": {"B_A": 1., "N_A": 1., "H_A": 50.5},
                "native_only": {"B_A": 100., "N_A": 100., "H_A": 100.}}
        _, gates = p.fixed_gates(rows, 0)
        self.assertFalse(gates["actual_net_positive"])
        self.assertTrue(all(v for k, v in gates.items() if k != "actual_net_positive"))
        rows["main"]["N_A"] = 50.49
        self.assertFalse(p.fixed_gates(rows, 1)[1]["novel_at_least_05"])
        rows["main"]["B_A"] = 49.69
        self.assertFalse(p.fixed_gates(rows, 1)[1]["base_at_least_minus03"])


class IdentityAndSealTests(unittest.TestCase):
    def test_exact_row_coordinate_and_donor_validation(self):
        _, bank, source, native = synthetic()
        n = len(bank["scene"])
        p.validate_alignment(bank, source, native, n, 3)
        for key in ("point_id", "scene"):
            corrupt = dict(native); corrupt[key] = native[key][::-1]
            with self.assertRaisesRegex(p.ProtocolError, "identity mismatch"):
                p.validate_alignment(bank, source, corrupt, n, 3)
        corrupt = dict(native, coord=native["coord"].copy())
        corrupt["coord"][0, 0] = np.nextafter(corrupt["coord"][0, 0], np.float32(np.inf))
        with self.assertRaisesRegex(p.ProtocolError, "coord"):
            p.validate_alignment(bank, source, corrupt, n, 3)
        with self.assertRaisesRegex(p.ProtocolError, "coordinates not byte"):
            p.validate_alignment(bank, source, dict(native, coord=native["coord"].astype(np.float64)), n, 3)
        with self.assertRaisesRegex(p.ProtocolError, "fixed-point"):
            p.validate_alignment(bank, source, dict(native, donor_id=bank["point_id"].copy()), n, 3)
        with self.assertRaisesRegex(p.ProtocolError, "bank coordinates"):
            p.validate_alignment(bank, source, native)  # production defaults reject a small fixture

    def test_seal_hash_binding_paths_and_forbidden_fields(self):
        _, _, source, _ = synthetic()
        with tempfile.TemporaryDirectory(prefix="n7_synthetic_") as temporary:
            root = Path(temporary)
            cache = root / "source.npz"; p.save_npz(cache, **source)
            identity = dict(control_memory_sha256=p.BANK_SHA, bank_manifest_sha256=p.MANIFEST_SHA,
                            identity_sha256=p.json_sha({"synthetic": True}), **p.SOURCE_IDENTITY)
            seal = dict(schema_version=1, cache_kind="source", files={"source.npz": p.sha256(cache)},
                        input_identity=identity, method_success=False, formal_eligible=False)
            path = root / "cache_seal.json"; p.write_json(path, seal)
            arrays, _ = p.verify_cache(cache, path, p.sha256(path), "source")
            np.testing.assert_array_equal(arrays["point_id"], source["point_id"])
            with self.assertRaisesRegex(p.ProtocolError, "seal hash"):
                p.verify_cache(cache, path, "0" * 64, "source")
            seal["input_identity"]["source_config_sha256"] = "0" * 64
            p.write_json(path, seal, replace=True)
            with self.assertRaisesRegex(p.ProtocolError, "identity mismatch"):
                p.verify_cache(cache, path, p.sha256(path), "source")
            with self.assertRaisesRegex(p.ProtocolError, "escapes"):
                p.safe_child(root, "../secret")
            with self.assertRaisesRegex(p.ProtocolError, "escapes"):
                p.safe_child(root, "C:/secret")

    def test_native_donor_metadata_bounds_seed_and_injectivity(self):
        import hashlib
        _, bank, _, native = synthetic()
        metadata = {}
        for scene in np.unique(bank["scene"]):
            seed = int.from_bytes(hashlib.sha256(("20261107|N7|fullscene_derangement|train|" + str(scene)).encode()).digest()[:8], "big")
            metadata[str(scene)] = dict(raw_points=1000, seed=seed, algorithm="Sattolo", bit_generator="PCG64",
                                        numpy_version=np.__version__, mapping_sha256="a" * 64)
        p.validate_donor_metadata(bank, native, {"shuffle_scenes": metadata})
        scene = str(bank["scene"][0]); metadata[scene]["seed"] += 1
        with self.assertRaisesRegex(p.ProtocolError, "seed"):
            p.validate_donor_metadata(bank, native, {"shuffle_scenes": metadata})
        metadata[scene]["seed"] -= 1
        corrupt = dict(native, donor_id=native["donor_id"].copy())
        corrupt["donor_id"][1] = corrupt["donor_id"][0]
        with self.assertRaisesRegex(p.ProtocolError, "injective"):
            p.validate_donor_metadata(bank, corrupt, {"shuffle_scenes": metadata})
        corrupt["donor_id"][1] = 1000
        with self.assertRaisesRegex(p.ProtocolError, "outside"):
            p.validate_donor_metadata(bank, corrupt, {"shuffle_scenes": metadata})

    def test_source_receipt_exact_artifacts_and_scene_row_binding(self):
        # 237 tiny metadata-only synthetic scans exercise the production inventory
        # without loading any real cache or running a model.
        with tempfile.TemporaryDirectory(prefix="n7_receipt_synthetic_") as temporary:
            root = Path(temporary)
            scenes = ["scene%04d_00" % i for i in range(237)]
            bank = {"scene": np.asarray(scenes)}
            internal_identity = {"fixture": "synthetic source metadata"}
            identity_hash = p.json_sha(internal_identity)
            files = {f: "a" * 64 for f in ("source_support.npz", "runtime.json", "input_identity.json", "model_state.json")}
            for i, scene in enumerate(scenes):
                rowname = "scenes/%s/source_rows.npz" % scene
                files[rowname] = "b" * 64
                commit = dict(status="committed", scene=scene, split="train", identity_sha256=identity_hash,
                              labels_read=False, coord_bitwise_equal=True, same_forward=True,
                              model_state_sha256=p.SOURCE_IDENTITY["source_model_state_sha256"], bank_rows=[i],
                              selected_points=1, source_rows_sha256=files[rowname])
                name = "scenes/%s/commit.json" % scene
                p.write_json(root / name, commit); files[name] = p.sha256(root / name)
            model = p.SOURCE_IDENTITY["source_model_state_sha256"]
            p.write_json(root / "model_state.json", dict(before=model, after=model, parameters_and_buffers_unchanged=True))
            p.write_json(root / "input_identity.json", dict(all_inputs_unchanged=True, scene_point_row_identity=True, labels_read=False))
            seal = dict(status="sealed", complete_source_support=True, labels_read=False, calibration_executed=False,
                        files=files, input_identity={"identity_sha256": identity_hash})
            path = root / "cache_seal.json"; p.write_json(path, seal)
            p.write_json(root / "manifest.json", dict(status="completed", completed=True, calibration_allowed=True,
                         cache_seal_sha256=p.sha256(path), identity=internal_identity, identity_sha256=identity_hash))
            p.validate_source_receipt(root / "source_support.npz", path, seal, bank)
            broken = dict(seal, files=dict(files)); del broken["files"]["runtime.json"]
            with self.assertRaisesRegex(p.ProtocolError, "478-artifact"):
                p.validate_source_receipt(root / "source_support.npz", path, broken, bank)
            commit_path = root / "scenes/scene0000_00/commit.json"
            commit = p.read_json(commit_path); commit["bank_rows"] = [1]
            p.write_json(commit_path, commit, replace=True)
            with self.assertRaisesRegex(p.ProtocolError, "row mapping"):
                p.validate_source_receipt(root / "source_support.npz", path, seal, bank)

    def test_native_receipt_requires_all_485_artifacts_and_complete_manifest(self):
        with tempfile.TemporaryDirectory(prefix="n7_native_receipt_synthetic_") as temporary:
            root = Path(temporary)
            scenes = ["scene%04d_00" % i for i in range(237)]
            bank = {"scene": np.asarray(scenes)}
            names = ["native_support.npz", "input_identity.json", "runtime.json", "model_state.json", "model_load.json",
                     "checkpoint_auxiliary.npz", "text_embeddings.npz", "text_encoder.json", "native_operator_smoke.npz",
                     "native_operator_smoke.json", "native_cost.json"]
            files = {f: "a" * 64 for f in names}
            model_sha = "c" * 64
            identity = dict(control_memory_sha256=p.BANK_SHA, bank_manifest_sha256=p.MANIFEST_SHA,
                            code_sha256=dict(p.NATIVE_PRODUCER_SHA), smoke_model_state_sha256=model_sha,
                            labels_read=False, source_p0_read=False, **p.NATIVE_IDENTITY)
            identity_hash = p.json_sha(identity)
            shuffles = {scene: {"fixture": "synthetic fullscene metadata"} for scene in scenes}
            for i, scene in enumerate(scenes):
                name = "scenes/%s/commit.json" % scene
                rowname = "scenes/%s/native_rows.npz" % scene
                files[rowname] = "b" * 64
                p.write_json(root / name, dict(scene=scene, status="committed", split="train", identity_sha256=identity_hash,
                             labels_read=False, source_p0_read=False, coord_bitwise_equal=True, same_forward=True,
                             model_unchanged=True, model_state_sha256=model_sha, forward_count=1, bank_rows=[i],
                             selected_points=1, native_rows_sha256=files[rowname], shuffle=shuffles[scene],
                             whole_vectors_moved=True, score_equality_rejected=False))
                files[name] = p.sha256(root / name)
            provenance = dict(input_identity=identity, identity_sha256=identity_hash, shuffle_scenes=shuffles,
                              all_inputs_unchanged=True, scene_point_row_identity=True, coord_bitwise_equal=True,
                              labels_read=False, source_p0_read=False)
            p.write_json(root / "input_identity.json", provenance)
            state = dict(before=model_sha, after=model_sha, parameters_and_buffers_unchanged=True)
            p.write_json(root / "model_state.json", state)
            seal = dict(files=files, status="sealed", complete_native_support=True, labels_read=False,
                        calibration_executed=False, input_identity=dict(identity, identity_sha256=identity_hash, shuffle_scenes=shuffles))
            path = root / "cache_seal.json"; p.write_json(path, seal)
            manifest = dict(status="completed", completed=True, calibration_allowed=True, cache_seal_sha256=p.sha256(path),
                            identity=identity, identity_sha256=identity_hash)
            p.write_json(root / "manifest.json", manifest)
            p.validate_native_receipt(root / "native_support.npz", path, seal, bank)
            missing = dict(seal, files=dict(files)); del missing["files"]["text_encoder.json"]
            with self.assertRaisesRegex(p.ProtocolError, "485-artifact"):
                p.validate_native_receipt(root / "native_support.npz", path, missing, bank)
            bad_producer = dict(seal, input_identity=dict(seal["input_identity"], code_sha256={}))
            with self.assertRaisesRegex(p.ProtocolError, "producer"):
                p.validate_native_receipt(root / "native_support.npz", path, bad_producer, bank)
            state["after"] = "d" * 64
            p.write_json(root / "model_state.json", state, replace=True)
            with self.assertRaisesRegex(p.ProtocolError, "model-state"):
                p.validate_native_receipt(root / "native_support.npz", path, seal, bank)
            state["after"] = model_sha
            p.write_json(root / "model_state.json", state, replace=True)
            first_commit_path = root / "scenes/scene0000_00/commit.json"
            first_commit = p.read_json(first_commit_path)
            first_commit["shuffle"] = {"fixture": "wrong shuffle"}
            p.write_json(first_commit_path, first_commit, replace=True)
            with self.assertRaisesRegex(p.ProtocolError, "shuffle contract"):
                p.validate_native_receipt(root / "native_support.npz", path, seal, bank)
            first_commit["shuffle"] = shuffles[scenes[0]]
            p.write_json(first_commit_path, first_commit, replace=True)
            manifest["calibration_allowed"] = False
            p.write_json(root / "manifest.json", manifest, replace=True)
            with self.assertRaisesRegex(p.ProtocolError, "authorize"):
                p.validate_native_receipt(root / "native_support.npz", path, seal, bank)

    def test_evaluator_checks_seal_before_any_label_access_and_detects_tamper(self):
        with tempfile.TemporaryDirectory(prefix="n7_synthetic_") as temporary:
            out, bank, digest, y, pred, splits, records = write_synthetic_sealed_output(Path(temporary))
            original = p.read_bank_labels
            accesses = []

            def observed(path, expected_sha, rows=None):
                accesses.append(True)
                self.assertTrue((out / "prediction_seal.json").is_file())
                self.assertTrue((out / "split_seal.json").is_file())
                return original(path, expected_sha, rows)

            with mock.patch.object(p, "read_bank_labels", side_effect=observed):
                summary, arrays = p.evaluate_sealed(out, bank, digest, 3, 1)
            self.assertEqual(accesses, [True])
            self.assertEqual(arrays["cm"].shape, (5, 3, 3))
            self.assertEqual(arrays["pairchanges"].shape, (5, len(y)))
            self.assertFalse(summary["formal_eligible"])
            self.assertFalse(summary["independent_audit_passed"])
            np.testing.assert_array_equal(pred[0], pred[1])
            fold = out / "folds/fold_000.json"
            with fold.open("ab") as stream:
                stream.write(b" ")
            with mock.patch.object(p, "read_bank_labels") as forbidden, self.assertRaisesRegex(p.ProtocolError, "hash mismatch"):
                p.evaluate_sealed(out, bank, digest, 3, 1)
            forbidden.assert_not_called()

    def test_no_prediction_seal_no_evaluation_labels(self):
        with tempfile.TemporaryDirectory(prefix="n7_synthetic_") as temporary:
            with mock.patch.object(p, "read_bank_labels") as forbidden, self.assertRaises(FileNotFoundError):
                p.evaluate_sealed(Path(temporary), "never-open.npz", "0" * 64, 3, 1)
            forbidden.assert_not_called()

    def test_output_refuses_overwrite_and_budget_limits(self):
        with tempfile.TemporaryDirectory(prefix="n7_synthetic_") as temporary:
            path = Path(temporary) / "value.json"
            p.write_json(path, {"a": 1})
            with self.assertRaisesRegex(p.ProtocolError, "overwrite"):
                p.write_json(path, {"a": 2})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
        with self.assertRaisesRegex(p.ProtocolError, "budget"):
            p.Deadline(1201)
        with mock.patch.object(p.time, "monotonic", side_effect=[10., 11.]):
            deadline = p.Deadline(1)
            with self.assertRaises(TimeoutError):
                deadline.check()


class ControlledBudget:
    """Deterministic clock; no sleep and no real workload in deadline regressions."""
    def __init__(self):
        self.seconds = 1.0
        self.now = 0.0

    def check(self):
        if self.now >= self.seconds:
            raise TimeoutError("synthetic deadline")

    def elapsed(self):
        return self.now


class TerminalBudgetTests(unittest.TestCase):
    @staticmethod
    def result():
        return dict(decision="pending_independent_audit", performance_gates={"synthetic_gate": True},
                    performance_gates_passed=True, results={"diagnostic_number": 3.25},
                    method_success=False, formal_eligible=False)

    def assert_incomplete(self, root, status):
        for name in ("summary.json", "run.json", "progress.json"):
            value = p.read_json(root / name)
            self.assertEqual(value["status"], status)
            self.assertFalse(value["completed"])
            self.assertEqual(value["decision"], "incomplete")
            self.assertFalse(value["performance_gates_passed"])
            self.assertFalse(value["success_verified"])
        summary = p.read_json(root / "summary.json")
        if "performance_gates" in summary:
            self.assertFalse(any(summary["performance_gates"].values()))

    def test_slow_summary_or_final_run_or_progress_cross_deadline(self):
        real_write = p.write_json
        for slow_file in ("summary.json", "run.json", "progress.json"):
            with self.subTest(slow_file=slow_file), tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
                root = Path(temporary); budget = ControlledBudget(); terminal = p.TerminalState(root, budget)
                terminal.start()
                slow_calls = []

                def slow_write(path, value, replace=False):
                    result = real_write(path, value, replace)
                    if Path(path).name == slow_file and value.get("completed") is True:
                        slow_calls.append(True)
                        budget.now = 1.01
                    return result

                with mock.patch.object(p, "write_json", side_effect=slow_write), self.assertRaises(TimeoutError):
                    terminal.complete(self.result())
                self.assertEqual(slow_calls, [True])
                self.assertFalse(terminal.success_verified.is_set())
                self.assert_incomplete(root, "timeout")
                summary = p.read_json(root / "summary.json")
                self.assertEqual(summary["results"]["diagnostic_number"], 3.25)
                self.assertTrue(summary["diagnostic_performance_gates"]["synthetic_gate"])
                # Main's exception handler can publish again without erasing
                # the preserved numeric evidence or converting timeout to failure.
                terminal.fail("failed", RuntimeError("later handler"))
                self.assert_incomplete(root, "timeout")
                self.assertTrue(p.read_json(root / "summary.json")["diagnostic_performance_gates_passed"])

    def test_write_exception_rewrites_all_terminal_statuses(self):
        real_write = p.write_json
        with tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
            root = Path(temporary); terminal = p.TerminalState(root, ControlledBudget()); terminal.start()
            def fail_final_run(path, value, replace=False):
                if Path(path).name == "run.json" and value.get("completed") is True:
                    raise OSError("synthetic final run write failure")
                return real_write(path, value, replace)
            with mock.patch.object(p, "write_json", side_effect=fail_final_run), self.assertRaises(OSError):
                terminal.complete(self.result())
            self.assert_incomplete(root, "failed")
            self.assertFalse(terminal.success_verified.is_set())

    def test_verified_success_survives_late_timer_without_exit(self):
        with tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
            root = Path(temporary); budget = ControlledBudget(); terminal = p.TerminalState(root, budget); terminal.start()
            terminal.complete(self.result())
            self.assertTrue(terminal.success_verified.is_set())
            before = {name: (root / name).read_bytes() for name in ("summary.json", "run.json", "progress.json")}
            budget.now = 2.0
            exit_process = mock.Mock()
            terminal.watchdog(exit_process)
            exit_process.assert_not_called()
            self.assertFalse(terminal.fail("timeout", TimeoutError("late")))
            self.assertEqual(before, {name: (root / name).read_bytes() for name in before})

    def test_watchdog_waiting_on_completion_lock_rechecks_success(self):
        import threading
        with tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
            root = Path(temporary); budget = ControlledBudget(); terminal = p.TerminalState(root, budget); terminal.start()
            entered = threading.Event(); exit_process = mock.Mock()
            def callback():
                entered.set()
                terminal.watchdog(exit_process)
            with p._IO_LOCK:
                thread = threading.Thread(target=callback)
                thread.start()
                self.assertTrue(entered.wait(1.0))
                terminal.complete(self.result())
                budget.now = 2.0
            thread.join(1.0)
            self.assertFalse(thread.is_alive())
            exit_process.assert_not_called()
            self.assertEqual(p.read_json(root / "summary.json")["status"], "completed")

    def test_unverified_watchdog_synchronizes_failure_before_exit(self):
        with tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
            root = Path(temporary); budget = ControlledBudget(); terminal = p.TerminalState(root, budget); terminal.start()
            budget.now = 1.0
            exit_process = mock.Mock(side_effect=lambda code: self.assert_incomplete(root, "timeout"))
            terminal.watchdog(exit_process)
            exit_process.assert_called_once_with(124)
            self.assertFalse(terminal.success_verified.is_set())

    def test_failure_before_summary_exists_creates_all_three_states(self):
        with tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
            root = Path(temporary); terminal = p.TerminalState(root, ControlledBudget()); terminal.start()
            terminal.fail("failed", ValueError("synthetic input failure"))
            self.assert_incomplete(root, "failed")

    def test_failed_replace_cleans_own_temporary_for_failure_publication(self):
        with tempfile.TemporaryDirectory(prefix="n7_terminal_synthetic_") as temporary:
            root = Path(temporary); target = root / "summary.json"
            with mock.patch.object(p.os, "replace", side_effect=OSError("synthetic replace failure")), self.assertRaises(OSError):
                p.write_json(target, {"completed": True})
            self.assertFalse(target.with_name("summary.json.tmp").exists())
            p.write_json(target, {"completed": False}, replace=True)
            self.assertFalse(p.read_json(target)["completed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
