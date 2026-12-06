"""Synthetic CPU tests for the independent N8 saved-evidence verifier."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

SPEC = importlib.util.spec_from_file_location("n8_saved_verifier", str(Path(__file__).with_name("verify_probe.py")))
V = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V)


class PrimitiveTests(unittest.TestCase):
    def test_safe_paths_and_symlink(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "ok").write_bytes(b"abc")
            self.assertEqual(V.safe_child(root, "ok"), root / "ok")
            for value in ("", "../ok", "/ok", "a/../ok", "a//ok", "./ok", "C:/ok", "a\\ok", "ok/", "a\x00b"):
                with self.assertRaises(V.VerificationError, msg=repr(value)):
                    V.safe_child(root, value)
            try:
                (root / "link").symlink_to(root / "ok")
            except OSError:
                pass
            else:
                with self.assertRaises(V.VerificationError):
                    V.safe_child(root, "link")

    def test_duplicate_json_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "data.json"
            for value in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
                path.write_text(value)
                with self.assertRaises(V.VerificationError):
                    V.strict_json(path)

    def test_npz_no_pickle_or_duplicate(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "data.npz"
            np.savez(path, x=np.arange(3))
            np.testing.assert_array_equal(V.load_npz(path, {"x"})["x"], np.arange(3))
            with self.assertRaises(V.VerificationError):
                V.load_npz(path, {"different"})
            np.savez(path, x=np.array([{}], dtype=object))
            with self.assertRaises(ValueError):
                V.load_npz(path)
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("../x.npy", b"bad")
            with self.assertRaises(V.VerificationError):
                V.load_npz(path)

    def test_hash_binding_and_freshness(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "x"
            path.write_bytes(b"old")
            audit = V.Auditor(name, "0" * 64, "1" * 64)
            audit.bind("x", V.sha(path), 3)
            path.write_bytes(b"new")  # equal length is still a different artifact
            with self.assertRaises(V.VerificationError):
                audit.fresh()

    def test_strict_boolean_and_numbers(self):
        for bad in (0, 1, "true", None):
            with self.assertRaises(V.VerificationError):
                V.boolean(bad, "gate")
        for bad in (True, float("inf"), float("nan"), "1"):
            with self.assertRaises(V.VerificationError):
                V.number(bad, "cost")
        with self.assertRaises(V.VerificationError):
            V.same({"gate": 1}, {"gate": True}, "gates")
        with self.assertRaises(V.VerificationError):
            V.same({"gate": True, "extra": True}, {"gate": True}, "gates")

    def test_base_metrics_include_novel_prediction_errors(self):
        cm = np.zeros((57, 57), dtype=np.int64)
        for i in range(12):
            cm[i, i] = 10
        cm[0, 12] = 10
        result = V.base_metrics(cm)
        self.assertEqual(result["class_iou"][0], 50.0)
        self.assertAlmostEqual(result["macro_iou"], (50 + 11 * 100) / 12)
        self.assertTrue(result["classes_present"])

    def test_saved_masked_labels_pair_changes_and_ignore(self):
        labels = np.array([0, 1, 2, -1, 3], dtype=np.int64)
        pred = np.array([[0, 2, 1, 9, 4], [1, 1, 4, 0, 3],
                         [0, 1, 2, 0, 3], [0, 2, 1, 0, 4]], dtype=np.int64)
        cm, changes = V.label_counts(labels, pred)
        self.assertEqual(cm[0].sum(), 4)
        self.assertEqual(changes[0, 1].sum(axis=1).tolist(), [2, 1, 1])
        self.assertEqual(changes[1, 0].sum(axis=1).tolist(), [1, 2, 1])
        self.assertEqual(int(changes[0, 0].sum()), 0)
        labels[0] = 12
        with self.assertRaises(V.VerificationError):
            V.label_counts(labels, pred)

    def prediction_fixture(self, path):
        n = 3
        pred = np.zeros((4, n), dtype=np.int64)
        prob = np.zeros((4, n, 57), dtype=np.float32)
        prob[:, :, 0] = 1
        arrays = dict(branch=np.asarray(V.BRANCHES), prob=prob, pred=pred,
                      counts=np.ones(n, dtype=np.int32), coord=np.zeros((n, 3), dtype=np.float32),
                      point_id=np.arange(n, dtype=np.int64), replay_pred=pred[0].copy())
        np.savez(path, **arrays)
        return arrays

    def test_prediction_arrays_reject_corruption(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "predictions.npz"
            arrays = self.prediction_fixture(path)
            _, details = V.prediction_arrays(path)
            self.assertEqual(details["points"], 3)
            mutations = [
                ("branch", np.asarray(list(reversed(V.BRANCHES)))),
                ("pred", np.ones((4, 3), dtype=np.int64)),
                ("counts", np.zeros(3, dtype=np.int32)),
                ("point_id", np.array([1, 0, 2], dtype=np.int64)),
                ("replay_pred", np.ones(3, dtype=np.int64)),
                ("prob", arrays["prob"].astype(np.float64)),
                ("prob", np.full_like(arrays["prob"], np.nan)),
                ("prob", arrays["prob"] * np.float32(.9)),
                ("coord", np.full((3, 3), np.inf, dtype=np.float32)),
            ]
            for key, value in mutations:
                changed = dict(arrays, **{key: value})
                np.savez(path, **changed)
                with self.assertRaises(V.VerificationError, msg=key):
                    V.prediction_arrays(path)

    def test_performance_gates_tie_and_nonpositive_scene(self):
        cms = np.zeros((7, 4, 57, 57), dtype=np.int64)
        for scene in range(7):
            for branch in range(4):
                for label in range(12):
                    cms[scene, branch, label, label] = 10
                cms[scene, branch, 0, 12] = 2 if branch == 1 else 3
        pairs = np.zeros((7, 4, 4, 3, 12), dtype=np.int64)
        pairs[:, 0, 1, 0, 0] = 1
        gates, best, _ = V.performance_gates(cms, pairs, 1, True, True)
        self.assertEqual(best, 0)  # fixed control tie order
        self.assertTrue(all(gates.values()))
        pairs[4:, 0, 1, 0, 0] = 0
        gates, _, _ = V.performance_gates(cms, pairs, 1, True, True)
        self.assertFalse(gates["at_least_five_positive_scenes"])
        self.assertTrue(gates["net_positive_vs_same_strongest_control"])
        gates, _, _ = V.performance_gates(cms, pairs, 0, True, False)
        self.assertFalse(gates["actual_cross_window_key"])
        self.assertFalse(gates["every_scene_conservative_cost_at_most_2"])

    def test_deadline_rejects(self):
        audit = V.Auditor("unused", "0" * 64, "1" * 64, budget_seconds=-1)
        with self.assertRaises(V.VerificationError):
            audit.deadline()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def fixture_state():
    return dict(rng={key: "a" * (128 if key == "numpy" else 64)
                     for key in ("python", "numpy", "torch_cpu", "torch_cuda")},
                backend=dict(cudnn_benchmark=False, cudnn_deterministic=False,
                             cudnn_allow_tf32=True, matmul_allow_tf32=True,
                             deterministic_algorithms=False, default_dtype="torch.float32",
                             matmul_precision="highest", cpu_threads=4))


def timing(build=False):
    result = dict(attention_s=.1, tail_s=.1, head_s=.1, transfer_s=.01,
                  total_s=.35, external_wall_s=.4)
    if build:
        result.update(build_s=.2, output_s=.1)
    return result


class Fixture:
    """Hand-built saved evidence; no import or execution of any producer code."""
    def __init__(self, root, stage="smoke"):
        self.root, self.stage = Path(root), stage
        self.root.mkdir(parents=True)
        self.scenes = V.SCENES[:1] if stage == "smoke" else V.SCENES
        self.state = fixture_state()
        self.records, self.scene_costs, self.arrays = {}, {}, {}
        self.inputs = {"/frozen/" + name: digest for name, digest in V.FIXED_INPUTS.items()}
        self.inputs["/frozen/registration.txt"] = V.REGISTRATION_SHA
        for name, digest in V.PRODUCER_SHAS.items():
            self.inputs["/frozen/" + name] = digest
        self.geometries = {}
        for scene in self.scenes:
            self.geometries[scene] = {key: "b" * 64 for key in ("coord", "color", "normal")}
            for key in self.geometries[scene]:
                self.inputs["/frozen/train/%s/%s.npy" % (scene, key)] = "b" * 64
            self.make_scene(scene)
        self.runtime = dict(python="3.8", executable="/python", torch="2.0", numpy=np.__version__,
                            scipy="1.10.1", cuda="11.8", physical_gpu=7, device="cuda:0", cpu_threads=4,
                            pointcept_modules={"pointcept": "/frozen/pointcept/__init__.py"},
                            native_model_loaded=False, initialization_s=1.0)
        self.identity = dict(input_sha256=self.inputs, source_code_sha256={key: V.PRODUCER_SHAS[key]
                             for key in ("run_probe.py", "test_run_probe.py")}, source_model_sha256=V.MODEL_SHA,
                             stage=stage, scenes=list(self.scenes), branches=list(V.BRANCHES), split="train", seed=20261106,
                             scene_seed_rule="stable_seed(20261106,train,scene)", geometry_sha256=self.geometries,
                             adapter_sha256=V.PRODUCER_SHAS["adapter.py"], neighbors_sha256=V.PRODUCER_SHAS["neighbors.py"],
                             only_last_attention_changed=True, same_prefix_and_QKV=True, source_forward_per_fragment=1,
                             source_replay_atol=0, source_replay_rtol=0, labels_read=False, query_GT_read=False,
                             support_labels_used=False, frozen_parameters_and_buffers=True)
        self.model = dict(before=V.MODEL_SHA, after=V.MODEL_SHA, parameters_and_buffers_unchanged=True,
                          RNG_backend_before=self.state, RNG_backend_after=self.state,
                          source_sha256_before=self.inputs, source_sha256_after=self.inputs, all_inputs_unchanged=True)
        source = sum(row["source_full_with_capture_recipe_s"] for row in self.scene_costs.values())
        reference = sum(row["reference_lower_s"] for row in self.scene_costs.values())
        upper = sum(row["main_conservative_upper_bound_s"] for row in self.scene_costs.values())
        self.costs = dict(scene_costs=self.scene_costs, pooled_source_full_with_capture_recipe_s=source,
                          pooled_reference_lower_s=reference, pooled_main_conservative_upper_bound_s=upper,
                          pooled_diagnostic_source_with_capture_ratio=upper / source,
                          pooled_conservative_lower_reference_ratio=upper / reference,
                          io_elapsed_before_cost_receipt_s=.1, initialization_s=1.0, research_elapsed_before_seal_s=1.0,
                          peak_allocated_bytes=100, peak_reserved_bytes=200,
                          definition="Gate uses a lower reference; diagnostic capture ratio is not the gate.",
                          diagnostic_all_branches_are_deployment=False, source_replay_is_debug_only=True)
        for name, value in (("runtime.json", self.runtime), ("input_identity.json", self.identity),
                            ("model_state.json", self.model), ("costs.json", self.costs)):
            save_json(self.root / name, value)
        self.summary = dict(stage=stage, engineering_passed=True,
                            engineering_gates=dict(all_fragment_exact=True, original_point_argmax_exact=True,
                                full_fragment_coverage=True, real_cross_window_key=True, same_prefix_QKV=True,
                                source_state_unchanged=True, all_inputs_unchanged=True, all_predictions_sealed=True),
                            scenes=list(self.scenes), branches=list(V.BRANCHES), scene_checks=self.records,
                            scene_costs=self.scene_costs, costs=self.costs, model_sha256_before=V.MODEL_SHA,
                            model_sha256_after=V.MODEL_SHA, exact_replay_atol=0, exact_replay_rtol=0,
                            extra_full_model_forwards=0, prediction_artifacts=4 + 4 * len(self.scenes),
                            source_forward_per_fragment=1, independent_audit_passed=False,
                            formal_eligible=False, unlock_locked_validation=False, method_success=False,
                            status="completed", completed=True, budget_seconds=300.0 if stage == "smoke" else 1800.0,
                            elapsed_seconds=10.0)
        if stage == "smoke":
            self.summary.update(decision="smoke_passed", smoke_passed=True, performance_gates={},
                                performance_gates_passed=False, labels_read=False)
        else:
            self.make_evaluation()
        self.reseal()
        self.terminal()

    def make_scene(self, scene):
        n, k = 1025, 64
        path = self.root / "scenes" / scene
        path.mkdir(parents=True)
        pred = np.tile((np.arange(n) % 12).astype(np.int64), (4, 1))
        pred[1, 0] = 1  # distinct candidate, deliberately worse than source
        prob = np.zeros((4, n, 57), dtype=np.float32)
        for branch in range(4):
            prob[branch, np.arange(n), pred[branch]] = 1
        arrays = dict(branch=np.asarray(V.BRANCHES), prob=prob, pred=pred,
                      counts=np.ones(n, dtype=np.int32), coord=np.zeros((n, 3), dtype=np.float32),
                      point_id=np.arange(n, dtype=np.int64), replay_pred=pred[0].copy())
        self.arrays[scene] = arrays
        np.savez(path / "predictions.npz", **arrays)
        row = dict(fragment_index=0, tokens=n, source_full_s=10.0, source_prefix_s=8.0,
                   capture_cost=dict(clone_calls=10, cloned_bytes=100, hook_host_s=.01, validation_s=.02),
                   replay_debug_s=.4, replay_cost=timing(), exact_attention=True, exact_feat=True,
                   exact_logits=True, exact_softmax=True, parity_atol=0, parity_rtol=0, qkv_calls=1,
                   calls={key: 1 for key in V.HOOKS}, k=k, source_windows=2,
                   shared_neighborhood_setup_s=.1, cu_seqlens=[0, 1024, 2048], neighbors={})
        for key in ("source_index", "source_qkv", "source_attention", "replay_attention", "source_feat",
                    "replay_feat", "source_logits", "replay_logits", "actual_order", "source_inverse"):
            row[key + "_sha256"] = "c" * 64
        for branch in V.BRANCHES[1:]:
            cross = 0 if branch == "window_geometry" else 1
            seed = None
            shuffle = None
            if branch == "shuffled_geometry":
                text = "20261107|N8|geometry_shuffle|%s|0" % scene
                seed = int.from_bytes(V.hashlib.sha256(text.encode()).digest()[:8], "big")
                shuffle = dict(seed=seed, algorithm="Sattolo", bit_generator="PCG64", mapping_sha256="d" * 64)
            diag = dict(schema_version=1, scope="window" if branch == "window_geometry" else "global",
                        batch_size=1, points=n, requested_k=64, effective_k=k, degree_includes_self=True, self_column=0,
                        coordinate_dtype="float64", coordinates_copied=True, coordinates_shuffled=seed is not None,
                        workers=4, eps=0, p=2, leafsize=16, balanced_tree=True, compact_nodes=True,
                        query_chunk=512, max_chunk_candidates=2097152, window_count=2, query_points=n,
                        fraction_denominator_includes_self=True, actual_window_sizes=[1024, 1024],
                        not_in_actual_window_count=cross, not_in_actual_window_fraction=cross / (n * k),
                        not_in_actual_window_fraction_without_self=cross / (n * (k - 1)),
                        not_in_actual_window_definition="neighbor not in unique(window_ids[query_window[query]])",
                        max_candidates_per_chunk=1000, max_ball_candidates_per_chunk=1000, shuffle=shuffle)
            row["neighbors"][branch] = dict(neighbors_sha256="e" * 64, k=k, queries=n,
                            actual_cross_window_keys=cross, queries_with_cross_window_keys=cross,
                            self_first=True, unique_neighbors=True, distance_tie_order=True,
                            diagnostics=diag, shuffle_seed=seed, cost=timing(True))
        checks = dict(scene=scene, split="train", scene_seed=int(V.canonical_sha([20261106, "train", scene])[:8], 16),
                      full_fragments=1, all_fragment_exact=True, original_argmax_exact=True,
                      min_visits=1, max_visits=1, raw_points=n, original_mapping="identity",
                      actual_cross_window_keys=1, main_vs_window_changed_points=1,
                      labels_read=False, extra_full_model_forwards=0, same_prefix_QKV=True,
                      RNG_backend_before=self.state, RNG_backend_after=self.state)
        self.records[scene] = checks
        self.parity = dict(scene=scene, fragments=[row], checks=checks)
        save_json(path / "fragment_parity.json", self.parity)
        cost = dict(scene=scene, preprocess_s=1.0, input_transfer_s=.1, source_full_s=10.0, source_prefix_s=8.0,
                    source_output_s=.1, shared_neighborhood_setup_s=.1, replay_debug_s=.4, replay_output_s=.1,
                    aggregation_s={key: .05 for key in V.BRANCHES + ("source_replay",)},
                    branches={key: timing(True) for key in V.BRANCHES[1:]}, fragments=1,
                    diagnostic_all_branch_scene_wall_s=15.0, baseline_full_without_capture_measured=False,
                    source_prefix_subtraction_s=0.0)
        source, reference, upper = 11.25, 9.25, 12.1
        cost.update(source_deployment_s=source, source_full_with_capture_recipe_s=source,
                    reference_lower_s=reference, main_conservative_upper_bound_s=upper,
                    diagnostic_source_with_capture_ratio=upper / source,
                    conservative_lower_reference_ratio=upper / reference, main_cost_ratio=upper / reference)
        self.scene_costs[scene] = cost
        save_json(path / "costs.json", cost)
        save_json(path / "commit.json", dict(status="committed", scene=scene, split="train", labels_read=False,
                 geometry_sha256=self.geometries[scene], model_state_sha256=V.MODEL_SHA,
                 branches=list(V.BRANCHES), checks=checks))

    def make_evaluation(self):
        cms, pairs, labels, ids, point_scenes, preds = [], [], [], [], [], []
        for scene in self.scenes:
            data = self.arrays[scene]
            y = (np.arange(len(data["point_id"])) % 12).astype(np.int32)
            cm, pair = V.label_counts(y, data["pred"])
            cms.append(cm)
            pairs.append(pair)
            labels.append(y)
            ids.append(data["point_id"])
            point_scenes.append(np.full(len(y), scene))
            preds.append(data["pred"])
        cms, pairs = np.asarray(cms), np.asarray(pairs)
        np.savez(self.root / "evaluation.npz", cm=cms, pair_changes=pairs, scene=np.asarray(self.scenes),
                 branch=np.asarray(V.BRANCHES), label=np.concatenate(labels), point_id=np.concatenate(ids),
                 point_scene=np.concatenate(point_scenes), pred=np.concatenate(preds, axis=1))
        gates, best, stats = V.performance_gates(cms, pairs, 7, True, True)
        result = dict(decision="continue_conditional" if all(gates.values()) else "stop",
                      performance_gates=gates, performance_gates_passed=all(gates.values()),
                      results=[dict(branch=branch, **stats[i], cm=cms[:, i].sum(axis=0).tolist(),
                        per_scene={scene: V.base_metrics(cms[j, i]) for j, scene in enumerate(self.scenes)})
                               for i, branch in enumerate(V.BRANCHES)],
                      best_control=V.BRANCHES[best], best_control_index=best,
                      macro_gain_pp=stats[1]["macro_iou"] - stats[best]["macro_iou"],
                      historical_strong_simple=V.HISTORICAL_SIMPLE, historical_threshold_is_matched_control=False,
                      method_success=False, formal_eligible=False, unlock_locked_validation=False,
                      labels_read=True, evaluation_label_sha256={"/remote/train/%s/segment200.npy" % s: "f" * 64
                                                               for s in self.scenes}, scoring_scope="authorized base")
        for ref, key in ((0, "main_vs_source"), (best, "main_vs_best_control")):
            current = pairs[:, ref, 1]
            corrected, damaged = current[:, 0].sum(axis=1), current[:, 1].sum(axis=1)
            result[key] = dict(control=V.BRANCHES[ref], corrected=int(corrected.sum()), damaged=int(damaged.sum()),
                       net_corrected=int((corrected - damaged).sum()), positive_net_scenes=int((corrected > damaged).sum()),
                       per_scene={scene: dict(corrected=int(corrected[j]), damaged=int(damaged[j]),
                          net_corrected=int(corrected[j] - damaged[j])) for j, scene in enumerate(self.scenes)})
        self.summary.update(result)
        self.base = result

    def reseal(self):
        files = {}
        for scene in self.scenes:
            prefix = "scenes/" + scene + "/"
            commit = V.strict_json(self.root / (prefix + "commit.json"))
            for name, key in (("predictions.npz", "predictions_sha256"),
                              ("fragment_parity.json", "fragment_parity_sha256"), ("costs.json", "costs_sha256")):
                commit[key] = V.sha(self.root / (prefix + name))
            save_json(self.root / (prefix + "commit.json"), commit)
            for name in V.SCENE_FILES:
                files[prefix + name] = V.sha(self.root / (prefix + name))
        files.update({name: V.sha(self.root / name) for name in V.ROOT_FILES})
        seal = dict(schema_version=1, status="sealed", stage=self.stage, scenes=list(self.scenes),
                    branches=list(V.BRANCHES), files=files, input_sha256=self.inputs, predictions_before_GT=True,
                    labels_read=False, all_fragment_exact=True, point_identity_complete=True, model_state_sha256=V.MODEL_SHA)
        save_json(self.root / "prediction_seal.json", seal)
        digest = V.sha(self.root / "prediction_seal.json")
        self.summary["prediction_seal_sha256"] = digest
        if self.stage == "dev":
            self.base["prediction_seal_sha256"] = digest
            save_json(self.root / "base_evaluation.json", self.base)
        save_json(self.root / "summary.json", self.summary)

    def terminal(self):
        terminal = dict(status="completed", completed=True, stage=self.stage, phase="finished", physical_gpu=7,
                        device="cuda:0", cpu_threads=4, decision=self.summary["decision"], engineering_passed=True,
                        performance_gates_passed=self.summary["performance_gates_passed"], formal_eligible=False,
                        unlock_locked_validation=False, method_success=False, index=len(self.scenes), total=len(self.scenes),
                        budget_seconds=self.summary["budget_seconds"], elapsed_seconds=10.1)
        for name in ("run.json", "progress.json"):
            save_json(self.root / name, terminal)

    def verify(self):
        return V.verify(str(self.root), V.sha(self.root / "summary.json"), V.sha(self.root / "prediction_seal.json"))


class SavedAttemptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fixture = Fixture(Path(self.tmp.name) / "attempt")

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_smoke(self):
        result = self.fixture.verify()
        self.assertTrue(result["passed"], result.get("error"))
        self.assertIs(type(result["passed"]), bool)
        self.assertEqual(result["out_dir"], str(self.fixture.root))
        self.assertEqual(result["seal_name"], "prediction_seal.json")
        self.assertEqual(result["verifier_sha256"], V.sha(Path(V.__file__)))
        self.assertFalse(result["attention_recomputed"])
        self.assertTrue(any("historical" in item for item in result["limitations"]))

    def test_complete_dev_stop_is_valid_saved_execution(self):
        fixture = Fixture(Path(self.tmp.name) / "dev", "dev")
        result = fixture.verify()
        self.assertTrue(result["passed"], result.get("error"))
        self.assertEqual(result["details"]["decision"], "stop")
        self.assertTrue(result["saved_masked_labels_used"])

    def test_seal_binding_and_extra_files(self):
        out = self.fixture.root
        result = V.verify(str(out), "0" * 64, V.sha(out / "prediction_seal.json"))
        self.assertFalse(result["passed"])
        (out / "scenes" / self.fixture.scenes[0] / "extra.json").write_text("{}")
        self.assertFalse(self.fixture.verify()["passed"])

    def test_missing_sealed_artifact(self):
        (self.fixture.root / "runtime.json").unlink()
        self.assertFalse(self.fixture.verify()["passed"])

    def test_gate_assertions_do_not_override_fragment_evidence(self):
        path = self.fixture.root / "scenes" / self.fixture.scenes[0] / "fragment_parity.json"
        value = V.strict_json(path)
        value["fragments"][0]["exact_attention"] = False
        save_json(path, value)
        self.fixture.reseal()
        result = self.fixture.verify()
        self.assertFalse(result["passed"])
        self.assertIn("exact_attention", result["error"])

    def test_qkv_and_tensor_SHA_evidence_rejects(self):
        path = self.fixture.root / "scenes" / self.fixture.scenes[0] / "fragment_parity.json"
        value = V.strict_json(path)
        for key, bad in (("qkv_calls", 2), ("replay_logits_sha256", "a" * 64)):
            changed = json.loads(json.dumps(value))
            changed["fragments"][0][key] = bad
            save_json(path, changed)
            self.fixture.reseal()
            self.assertFalse(self.fixture.verify()["passed"], key)

    def test_prefix_cost_wrong_baseline_rejected(self):
        path = self.fixture.root / "scenes" / self.fixture.scenes[0] / "fragment_parity.json"
        value = V.strict_json(path)
        value["fragments"][0]["source_prefix_s"] = 1e9
        save_json(path, value)
        self.fixture.reseal()
        self.assertIn("prefix", self.fixture.verify()["error"])

    def test_modelstate_mutation_rejected(self):
        path = self.fixture.root / "model_state.json"
        value = V.strict_json(path)
        value["after"] = "a" * 64
        save_json(path, value)
        self.fixture.reseal()
        self.assertFalse(self.fixture.verify()["passed"])

    def test_actual_membership_and_degree_rejected(self):
        path = self.fixture.root / "scenes" / self.fixture.scenes[0] / "fragment_parity.json"
        value = V.strict_json(path)
        value["fragments"][0]["neighbors"]["window_geometry"]["actual_cross_window_keys"] = 1
        save_json(path, value)
        self.fixture.reseal()
        self.assertFalse(self.fixture.verify()["passed"])
        value["fragments"][0]["neighbors"]["window_geometry"]["actual_cross_window_keys"] = 0
        value["fragments"][0]["neighbors"]["window_geometry"]["k"] = 63
        save_json(path, value)
        self.fixture.reseal()
        self.assertFalse(self.fixture.verify()["passed"])

    def test_dev_CM_and_label_identity_tampering_rejected(self):
        fixture = Fixture(Path(self.tmp.name) / "dev", "dev")
        path = fixture.root / "evaluation.npz"
        value = V.load_npz(path)
        value["cm"][0, 0, 0, 0] += 1
        np.savez(path, **value)
        self.assertIn("CM differs", fixture.verify()["error"])
        value["point_id"][0] = 1
        np.savez(path, **value)
        self.assertIn("identity mismatch", fixture.verify()["error"])

    def test_dev_forged_gates_and_pair_changes_rejected(self):
        fixture = Fixture(Path(self.tmp.name) / "dev", "dev")
        original = json.loads(json.dumps(fixture.summary))
        fixture.summary["performance_gates"]["macro_gain_at_least_010pp"] = True
        fixture.base["performance_gates"]["macro_gain_at_least_010pp"] = True
        fixture.reseal()
        self.assertIn("performance gates", fixture.verify()["error"])
        fixture.summary = original
        fixture.base["performance_gates"]["macro_gain_at_least_010pp"] = False
        fixture.reseal()
        value = V.load_npz(fixture.root / "evaluation.npz")
        value["pair_changes"][0, 0, 1, 0, 0] += 1
        np.savez(fixture.root / "evaluation.npz", **value)
        self.assertIn("pair changes", fixture.verify()["error"])

    def test_terminal_failure_or_integer_smoke_flag_rejected(self):
        path = self.fixture.root / "run.json"
        state = V.strict_json(path)
        state["completed"] = False
        save_json(path, state)
        self.assertFalse(self.fixture.verify()["passed"])
        self.fixture.terminal()
        self.fixture.summary["smoke_passed"] = 1
        self.fixture.reseal()
        self.assertFalse(self.fixture.verify()["passed"])


if __name__ == "__main__":
    unittest.main()
