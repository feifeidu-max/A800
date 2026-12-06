#!/usr/bin/env python3
"""Synthetic CPU tests only; no real development inputs, predictions, or GT."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("competition", Path(__file__).with_name("run_competition.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np = p.np


def scene_data(n=40, k=3):
    rng = np.random.default_rng(17)
    prob = np.zeros((n, 57), dtype=np.float64)
    prob[:, 0] = .7; prob[:, 1] = .3
    prob[::4, :2] = [.1, .9]
    masks = np.zeros((k, n), dtype=bool)
    if k:
        masks[0, :n//2] = True
    if k > 1:
        masks[1, n//2:] = True
    if k > 2:
        masks[2] = True
    return dict(point_id=np.arange(n), coord=rng.normal(size=(n, 3)), prob=prob, masks=masks,
                confidence=np.linspace(.9, .5, k), dc_feat=np.tile(np.eye(1, 32)[0], (n, 1)).astype(np.float32))


class CompetitionTests(unittest.TestCase):
    def test_hand_calculated_utility_and_confidence_midranks(self):
        masks = np.ones((1, 2), dtype=bool)
        prob = np.array([[1., 0.], [0., 1.]])
        dc = np.eye(2)
        result = p.utilities(masks, np.array([.8]), prob, dc)
        np.testing.assert_allclose(result["q"], [[.5, .5]])
        np.testing.assert_allclose(result["mu"], [[.5, .5]])
        np.testing.assert_allclose(result["class_mu"], [[[1., 0.], [0., 1.]]])
        for key, expected in (("rho", .5), ("g", .5), ("delta", .5), ("b", .5), ("reward", .125), ("U", -1.375)):
            np.testing.assert_allclose(result[key], [expected])
        result = p.utilities(np.ones((3, 2), dtype=bool), np.array([.2, .2, .9]), prob, np.zeros((2, 2)))
        np.testing.assert_allclose(result["rho"], [1/3, 1/3, 5/6])
        np.testing.assert_array_equal(result["g"], np.zeros(3))
        np.testing.assert_array_equal(result["b"], np.zeros(3))
        # Zero-probability classes contribute zero without a divide-by-zero.
        prob = np.array([[1., 0., 0.], [1., 0., 0.]])
        result = p.utilities(masks, np.array([.4]), prob, np.tile([3., 4.], (2, 1)))
        np.testing.assert_allclose(result["g"], [1.])
        np.testing.assert_allclose(result["b"], [0.])
        self.assertTrue(np.isfinite(result["U"]).all())

    def test_sampling_filtering_preserves_original_ids_and_cap(self):
        masks = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
        ids, kept, rows = p.select_candidates(masks, np.arange(4))
        np.testing.assert_array_equal(ids, [1, 3])
        self.assertEqual(rows[0]["status"], "empty_on_sample")
        self.assertEqual(rows[2]["kept_original_id"], 1)
        np.testing.assert_array_equal(kept, masks[[1, 3]])
        masks = np.eye(300, dtype=bool)
        ids, _, rows = p.select_candidates(masks, np.arange(300))
        np.testing.assert_array_equal(ids, np.linspace(0, 299, 256, dtype=np.int64))
        self.assertEqual(sum(r["status"] == "cap_not_selected" for r in rows), 44)
        self.assertEqual(p.seed("scene0001_00", "sample"), p.seed("scene0001_00", "sample"))
        self.assertNotEqual(p.seed("scene0001_00", "sample"), p.seed("scene0001_00", "dc_shuffle"))

    def test_strict_single_point_conflict_and_structure(self):
        masks = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]], dtype=bool)
        graph = p.conflict_graph(masks)
        np.testing.assert_array_equal(graph, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        self.assertFalse(p.feasible([0, 1], graph))
        self.assertTrue(p.feasible([0, 2], graph))
        star = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool)
        self.assertEqual(p.competitive_structure(star, np.array([10, 20, 30])), [10, 20, 30])

    def test_pair_exchange_gain_single_exchange_and_null(self):
        graph = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool)
        ids = np.array([3, 7, 11]); u = np.array([3., 2., 2.])
        init = p.greedy(u, graph, ids, True)
        self.assertEqual(init, [0])
        chosen, history = p.exchange(u, graph, ids, init)
        self.assertEqual(chosen, [1, 2]); self.assertEqual(history[0]["added_ids"], [7, 11])
        self.assertEqual(history[0]["removed_ids"], [3]); self.assertEqual(history[0]["net_gain"], 1.)
        chosen, history = p.exchange(np.array([5., 2., 2.]), graph, ids, [1, 2])
        self.assertEqual(chosen, [0]); self.assertEqual(history[0]["net_gain"], 1.)
        self.assertEqual(p.greedy(np.array([0., -1., -2.]), graph, ids, True), [])
        chosen, history = p.exchange(np.array([0., -1., -2.]), graph, ids, [])
        self.assertEqual((chosen, history), ([], []))
        self.assertEqual(p.greedy(np.array([1., 1., 1.]), graph, ids, True), [0])
        self.assertLessEqual(len(history), 20)

    def test_negative_controls_share_domain_full_length_and_zero_proposals(self):
        data = scene_data(53)
        with mock.patch.object(p, "SAMPLE_SIZE", 17):
            arrays, meta = p.process_scene("scene0001_00", data)
            repeat, _ = p.process_scene("scene0001_00", data)
        self.assertEqual(arrays["predictions"].shape, (7, 53))
        np.testing.assert_array_equal(arrays["predictions"], repeat["predictions"])
        sample = arrays["sample_point_id"]; outside = np.setdiff1d(np.arange(53), sample)
        for row in arrays["predictions"]:
            np.testing.assert_array_equal(row[outside], data["prob"][outside].argmax(1))
        np.testing.assert_allclose(arrays["main_q"], arrays["shuffle_q"])
        np.testing.assert_allclose(arrays["main_delta"], arrays["shuffle_delta"])
        np.testing.assert_allclose(arrays["main_rho"], arrays["shuffle_rho"])
        np.testing.assert_array_equal(np.sort(arrays["dc_shuffle_permutation"]), np.arange(17))
        owner = arrays["partition_owner_index"]
        for i in np.unique(owner[owner >= 0]):
            points = sample[owner == i]
            np.testing.assert_array_equal(arrays["predictions"][1, points], np.full(len(points), np.bincount(data["prob"][points].argmax(1), minlength=57).argmax()))
            np.testing.assert_array_equal(arrays["predictions"][2, points], np.full(len(points), data["prob"][points].mean(0).argmax()))
        self.assertEqual([b["name"] for b in meta["branches"]], list(p.BRANCHES))
        for k in range(3, 7):
            self.assertTrue(meta["branches"][k]["original_proposals_disjoint"])
        empty, emeta = p.process_scene("scene0001_00", scene_data(20, 0))
        self.assertEqual(empty["candidate_masks"].shape, (0, 20))
        np.testing.assert_array_equal(empty["predictions"], np.repeat(empty["predictions"][:1], 7, axis=0))
        self.assertFalse(any(emeta["GT_free_triggers"].values()))
        self.assertTrue(emeta["all_nonpositive"])

    def test_ignore_full57_cm_and_pairwise_changes(self):
        y = np.array([0, 0, 1, 1, -1])
        baseline = np.array([1, 0, 1, 2, 0], dtype=np.int16)
        prediction = np.array([0, 56, 1, 56, 56], dtype=np.int16)
        values = np.repeat(baseline[None], 7, axis=0); values[5] = prediction
        cm, changes = p.count_results(y, values, 0)
        self.assertEqual(cm.shape, (7, 57, 57)); self.assertEqual(cm[5].sum(), 4)
        np.testing.assert_array_equal(changes[5, :, :2], [[1, 0], [1, 0], [0, 1]])
        self.assertEqual(cm[5, 0, 56], 1)
        _, opposite = p.count_results(y, values, 5)
        np.testing.assert_array_equal(changes[5, 0], opposite[0, 1])
        with self.assertRaisesRegex(ValueError, "unauthorized"):
            p.count_results(np.array([12]), np.zeros((7, 1), dtype=np.int16), 0)

    def test_fixed_gates_compare_best_control_and_shuffle_not_only_source(self):
        cms = np.zeros((7, 7, 57, 57), dtype=np.int64)
        changes = np.zeros((7, 7, 7, 3, 12), dtype=np.int64)
        for s in range(7):
            for b in range(7):
                for c in range(12):
                    correct = 8 if b == 5 else (7 if b == 4 else 6)
                    cms[s, b, c, c] = correct; cms[s, b, c, 56] = 10-correct
                changes[s, 0, 5, 0, 0] = 2
                changes[s, 4, 5, 0, 0] = 1
                changes[s, 6, 5, 0, 0] = 1
        metadata = {s: {"GT_free_triggers": dict(competition_structure=True, positive_U_changes_source=True, exchange_changes_set_and_prediction=True)} for s in p.SCENES}
        result = p.summarize(cms, changes, metadata)
        self.assertEqual(result["best_control_index"], 4)
        self.assertEqual(result["decision"], "continue_conditional")
        changes[4:, 4, 5] = 0
        self.assertEqual(p.summarize(cms, changes, metadata)["decision"], "stop")
        for s in metadata:
            metadata[s]["GT_free_triggers"]["competition_structure"] = False
        self.assertFalse(p.summarize(cms, changes, metadata)["gates"]["GT_free_all_three"])

    def test_global_seal_precedes_any_gt_and_tampered_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"out"; dev = root/"dev"
            out.mkdir(); (dev/"evaluator").mkdir(parents=True)
            artifacts, commits, metadata = {}, {}, {}
            y = np.r_[np.arange(12), -1].astype(np.int32)
            for scene in p.SCENES:
                pred = np.repeat(np.r_[np.arange(12), 56][None], 7, axis=0).astype(np.int16)
                rel = f"scenes/{scene}/predictions.npz"
                artifacts[rel] = p.save_npz(out/rel, point_id=np.arange(13), predictions=pred, sample_point_id=np.arange(13))
                rel = f"scenes/{scene}/selection.json"
                artifacts[rel] = p.write_json(out/rel, {}, exclusive=True)
                rel = f"evaluator/targets_{scene}.npz"
                digest = p.save_npz(dev/rel, point_id=np.arange(13), target=y)
                commits[scene] = dict(evaluator_files={rel:digest}, base_counts=[1]*12)
                metadata[scene] = {"GT_free_triggers": dict(competition_structure=False, positive_U_changes_source=False, exchange_changes_set_and_prediction=False)}
            with mock.patch.object(p, "load_npz", side_effect=AssertionError("GT read before seal")):
                with self.assertRaisesRegex(ValueError, "sealed"):
                    p.evaluate_saved(out, dev, commits, metadata, artifacts, lambda *a: None)
            p.write_json(out/"prediction_seal.json", dict(predictions_before_GT=True, scenes=list(p.SCENES), artifacts=artifacts), exclusive=True)
            reads = []; original = p.load_npz
            def observed(path):
                if "evaluator" in Path(path).parts:
                    self.assertTrue((out/"prediction_seal.json").is_file())
                    self.assertTrue(all((out/rel).is_file() for rel in artifacts))
                    reads.append(str(path))
                return original(path)
            with mock.patch.object(p, "load_npz", side_effect=observed):
                summary, evaluation, targets = p.evaluate_saved(out, dev, commits, metadata, artifacts, lambda *a: None)
            self.assertEqual(len(reads), 7); self.assertEqual(len(targets), 7)
            self.assertEqual(evaluation["cm"].shape, (7, 7, 57, 57))
            self.assertEqual(evaluation["pair_changes"].shape, (7, 7, 7, 3, 12))
            self.assertEqual(summary["decision"], "stop")
            with (out/f"scenes/{p.SCENES[-1]}/selection.json").open("a") as f:
                f.write(" ")
            with mock.patch.object(p, "load_npz", side_effect=AssertionError("must reject before any GT")):
                with self.assertRaisesRegex(ValueError, "changed"):
                    p.evaluate_saved(out, dev, commits, metadata, artifacts, lambda *a: None)
            with self.assertRaises(FileExistsError):
                p.save_npz(out/f"scenes/{p.SCENES[0]}/predictions.npz", other=np.zeros(1))

    def test_complete_synthetic_manifest_contract_and_no_gt_in_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); prepared = root/"prepared"; dev = root/"dev"; out = root/"out"
            prepared.mkdir(); dev.mkdir(); out.mkdir()
            identity = "synthetic_identity"; commits, outputs, records, before, eval_meta = {}, {}, {}, {}, {}
            for scene in p.SCENES:
                data = scene_data(13, 0)
                relative = f"inputs/{scene}.npz"
                outputs[relative] = p.save_npz(prepared/relative, **data)
                target_relative = f"evaluator/targets_{scene}.npz"
                target_sha = p.save_npz(dev/target_relative, point_id=np.arange(13), target=np.r_[np.arange(12), -1])
                record = dict(status="committed", scene=scene, physical_room=scene[:9], identity_sha256=identity, n_points=13,
                    files={"query.npz": "synthetic_query_sha"}, evaluator_files={target_relative:target_sha}, base_counts=[1]*12,
                    checks={key:True for key in ("prediction_before_targets", "targets_base_only", "raw_point_alignment", "inputs_unchanged")})
                folder = dev/"scenes"/scene; folder.mkdir(parents=True)
                commit_path = folder/"commit.json"
                commits[scene] = p.write_json(commit_path, record, exclusive=True)
                query_path = str(folder/"query.npz")
                before[query_path] = "synthetic_query_sha"; before[str(commit_path)] = commits[scene]
                records[scene] = dict(n_points=13, n_proposals=0, point_id_arange=True, query_coord_equals_train_coord_bitwise=True,
                                      input_paths={"query":query_path,"commit":str(commit_path)})
                eval_meta[scene] = record["evaluator_files"]
            dev_run = dict(status="completed", identity_sha256=identity, scene_commit_sha256=commits,
                           identity=dict(partition="development", split="train", scenes=[dict(scene=s) for s in p.SCENES]))
            dev_sha = p.write_json(dev/"run.json", dev_run, exclusive=True)
            manifest = dict(status="completed", conditional_probe_allowed=True, provenance_status=p.PROVENANCE, scenes=list(p.SCENES),
                method_success=False, formal_eligible=False, unlock_locked_validation=False, query_gt_loaded=False, predictions_generated=False,
                historical_checkpoint_identity_verified=False, historical_cache_provenance_complete=False, evaluator_files_read=False,
                source_dev_dir=str(dev), source_dev_run_sha256=dev_sha, source_identity_sha256=identity, scene_commit_sha256=commits,
                evaluator_files_metadata=eval_meta, output_sha256=outputs, scene_records=records, input_sha256_before=before,
                input_sha256_after=before, all_inputs_unchanged=True, disclosures=["synthetic partial provenance"])
            p.write_json(prepared/"manifest.json", manifest, exclusive=True)
            with mock.patch.object(p, "DEV_SHA", dev_sha):
                result = p.execute(prepared, dev, out, lambda *a: None)
            self.assertEqual(result["decision"], "stop")
            self.assertFalse(result["formal_eligible"])
            self.assertEqual(result["provenance_status"], p.PROVENANCE)
            self.assertEqual(result["disclosures"], manifest["disclosures"])
            seal = p.read_json(out/"prediction_seal.json")
            self.assertEqual(len(seal["artifacts"]), 14)
            self.assertFalse(any("evaluator" in Path(path).parts for path in seal["input_sha256"]))
            self.assertEqual(len(result["artifact_sha256"]), 15)
            self.assertEqual(result["coverage"], dict(total_original_points=91, total_sample_points=91))

    def test_budget_cpu4_python38_and_no_overwrite(self):
        self.assertNotIn("torch", sys.modules)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key], "4")
        source = Path(p.__file__).read_text(encoding="utf-8")
        ast.parse(source, feature_version=(3, 8))
        with self.assertRaises(p.BudgetExceeded):
            p.checkpoint(10, clock=lambda: 10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"wall"
            code = ("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('probe',sys.argv[1]); "
                    "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a: time.sleep(10); "
                    "sys.exit(p.main(['--input-dir',sys.argv[2],'--dev-dir',sys.argv[3],'--out-dir',sys.argv[4],'--wall-seconds','0.05']))")
            done = subprocess.run([sys.executable, "-I", "-B", "-c", code, p.__file__, str(root/"input"), str(root/"dev"), str(out)], capture_output=True, timeout=20)
            self.assertEqual(done.returncode, 2, done.stderr.decode(errors="replace"))
            for filename in ("run.json", "progress.json", "summary.json"):
                record = p.read_json(out/filename)
                self.assertEqual(record["status"], "budget_exhausted")
                self.assertEqual(record["decision"], "incomplete")
                self.assertFalse(record["completed"])
                self.assertTrue({"status", "index", "total", "phase", "device"} <= set(record))
            with self.assertRaisesRegex(ValueError, "nonempty"):
                p.main(["--input-dir", str(root/"input"), "--dev-dir", str(root/"dev"), "--out-dir", str(out)])
            with mock.patch.object(p, "execute", side_effect=p.BudgetExceeded("single-scene 150-second budget exhausted")):
                rc = p.main(["--input-dir", str(root/"input"), "--dev-dir", str(root/"dev"), "--out-dir", str(root/"scene")])
            self.assertEqual(rc, 2)
            self.assertFalse((root/"scene/prediction_seal.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
