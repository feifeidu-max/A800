"""CPU code-boundary tests only; no real numerical validation, CUDA or cost result.

Synthetic formal artifacts live in TemporaryDirectory. External CUDA evidence /
geometry provenance is explicitly mocked ONLY where testing preflight coverage.
Real file/hash/NPZ validators, inference/accumulator and runtime-session cleanup
interfaces are exercised. Passing these tests does not certify runtime02.
"""
from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import benchmark_single_model as cost
import numpy as np
import torch

PRED = cost.load_prediction_code(ROOT / "round2/fixed_prediction")
OLD = PRED.old_code(ROOT)
PROTOCOL_PATH = ROOT / "evidence/protocol_7plus18_candidate.json"
PROTOCOL = OLD.p.read_json(PROTOCOL_PATH)
torch.set_num_threads(2)


def sealed(value, field):
    value = deepcopy(value)
    value.pop(field, None)
    value[field] = OLD.p.digest_json(value)
    return value


def synthetic_binding():
    # Deliberately synthetic: never presented to the real production validator.
    identity = dict(synthetic_cpu_backend=True, policy_keys=[dict(family="native", K=32), dict(family="implicit", K=64)])
    runtime_path = ROOT / "round2/fixed_spconv_runtime.py"
    return dict(runtime_identity=identity, runtime_identity_sha256=OLD.p.digest_json(identity),
        runtime_module=dict(path=str(runtime_path), sha256=OLD.p.sha256_file(runtime_path)),
        policy=dict(canonical_sha256="a" * 64), validation=dict(test_only=True))


def runtime_state(binding, *, installed=True, calls=(1, 1), **changes):
    result = dict(schema="spconv_fixed_algorithm_runtime_state_v1", installed=installed, poisoned=False, failures=[],
        identity=deepcopy(binding["runtime_identity"]), identity_sha256=binding["runtime_identity_sha256"], calls=sum(calls),
        per_key=[dict(policy_key=key, calls=n, cache_verified_calls=n, center_only_calls=0, constructor_candidates=1)
                 for key, n in zip(binding["runtime_identity"]["policy_keys"], calls)])
    result.update(changes)
    return sealed(result, "state_sha256")


def formal_fixture(directory, model_count):
    """Small arrays, complete model/scene file layout, no production validation."""
    scenes = ["%010x" % i for i in range(50)]
    geometry = {k: "b" * 64 for k in ("coord", "color", "normal")}
    binding = synthetic_binding()
    models = []
    for i in range(model_count):
        mid = cost.MODEL_IDS[i] if i < 3 else "CPU_BOUNDARY_%03d" % i
        candidate = mid.split("_k5_trial1_seed")[0]
        row = dict(id=mid, candidate=candidate, role="baseline" if i not in (1, 2) else "method",
            shot=5, trial=1, seed=20261106, checkpoint=str(directory / (mid + ".pth")),
            checkpoint_sha256="1" * 64, head_sha256="2" * 64, frozen_base_sha256="3" * 64, cache_identity_sha256="4" * 64)
        if i in (1, 2):
            row["baseline_id"] = cost.MODEL_IDS[0]
        models.append(row)
    registry = sealed(dict(schema=PRED.REGISTRY_SCHEMA, status="complete", protocol_sha256=PROTOCOL["protocol_sha256"],
        source_checkpoint_sha256=OLD.p.SOURCE_SHA, feature_seed=20261106, models=models,
        fixed86=dict(numerical_runtime=binding)), "manifest_sha256")
    registration = sealed(dict(train_split_sha256="c" * 64, val_split_sha256="d" * 64), "manifest_sha256")
    registration_path, spec_path = directory / "registration.json", directory / "spec.json"
    OLD.p.atomic_json(registration_path, registration)
    OLD.p.atomic_json(spec_path, {})
    recipe = dict(cpu_boundary_only=True)
    gate = dict(report_sha256="e" * 64, environment=dict(torch=str(torch.__version__), numpy=np.__version__,
        python=sys.version, executable=sys.executable))
    identity = dict(registry=registry, registry_sha256=OLD.p.digest_json(registry), scenes=scenes,
        code_sha256=PRED.code_hashes(OLD), numerics=PRED.NUMERICS, execution_variant=cost.FIXED_VARIANT,
        numerical_runtime=binding, protocol_file_sha256=OLD.p.sha256_file(PROTOCOL_PATH), registration=registration,
        target_root=str(directory / "geometry"), recipe_sha256=OLD.p.digest_json(recipe),
        gate=dict(source_geometry_verified=True, new_methods_verified_by_old_gate=False,
            fixed_numerical_runtime_verified_by_old_gate=False, report_sha256=gate["report_sha256"],
            gate_spec_sha256=OLD.p.sha256_file(spec_path)))
    token = OLD.p.digest_json(identity)
    ids, records = [r["id"] for r in models], []
    prediction_dir = directory / "formal_synthetic"
    for index, scene in enumerate(scenes):
        predictions = {}
        for mid in ids:
            relative = PRED.relative_prediction(scene, mid)
            predictions[mid] = dict(file=relative, **OLD.p.save_prediction(prediction_dir / relative,
                dict(point_id=np.arange(4, dtype=np.int64), pred_internal=np.array([0, 5, 12, 29], dtype=np.uint8))))
        first = dict(scene=scene, fragment=1, points=4, device="cuda:0", feature_sha256="f" * 64)
        marker = dict(schema=PRED.SCHEMA, complete=True, scene=scene, scene_index=index, identity_sha256=token,
            model_ids=ids, predictions=predictions, num_raw_points=4, coverage_complete=True, query_gt_loaded=False,
            geometry_sha256=geometry, numerical_runtime_state=runtime_state(binding),
            statistics=dict(first_fragment_features=first, shared_first_query_check=None))
        if index == 0:
            marker["statistics"]["shared_first_query_check"] = dict(device="cuda:0", points=4, model_ids=ids,
                logits_exact={mid: True for mid in ids}, feature_sha256="f" * 64)
        path = "scenes/" + scene + ".complete.json"
        PRED.seal(prediction_dir / path, marker, "marker_sha256", OLD)
        records.append(dict(scene=scene, scene_index=index, file=path, sha256=OLD.p.sha256_file(prediction_dir / path)))
    receipt = sealed(dict(numerical_runtime=binding, after_forward=runtime_state(binding),
        after_remove=runtime_state(binding, installed=False), cleanup_error=None, execution_error=None), "receipt_sha256")
    manifest = dict(schema=PRED.SCHEMA, status="complete", identity=identity, identity_sha256=token,
        query_gt_loaded=False, frozen_verified=True, scenes=records, numerical_runtime_final=receipt)
    PRED.seal(prediction_dir / "manifest.json", manifest, "manifest_sha256", OLD)
    args = SimpleNamespace(code_root=str(ROOT), prediction_code_root=str(ROOT / "round2/fixed_prediction"),
        predictions=str(prediction_dir), model_id=cost.MODEL_IDS[0], target_root=identity["target_root"],
        protocol=str(PROTOCOL_PATH), registration=str(registration_path), snapshot_dir=str(directory / "snapshots"),
        gate_execution_spec=str(spec_path), runtime_code_root=str(ROOT / "round2"), runtime_policy="test-policy",
        numerical_validation="test-validation", live_verification="test-gate", out=str(directory / "must_not_write_cost.json"))
    return SimpleNamespace(args=args, scenes=scenes, binding=binding, geometry=geometry, gate=gate,
                           recipe=recipe, identity=identity, directory=prediction_dir)


@contextmanager
def provenance_seams(fixture):
    # These mocks are external-evidence seams; validate_complete/validate_scene,
    # registry/NPZ/hash/state validators and prepare() itself remain real.
    with ExitStack() as stack:
        for owner, name, value in (
            (OLD.p, "validate_spec", None), (OLD.p, "read_splits", ([], fixture.scenes)),
            (OLD.adapter, "recipes_from_snapshots", {"test_recipe": fixture.recipe}),
            (OLD.p, "validate_live_report", fixture.gate), (OLD.p, "geometry_hashes", fixture.geometry),
            (PRED, "validate_execution_variant", None), (PRED, "numerical_binding", fixture.binding),
            (PRED, "validate_numerical_source", None)):
            stack.enter_context(patch.object(owner, name, return_value=value))
        yield


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fixed_cost_cpu_boundary_")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name).resolve()
        self.cuda = patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CPU tests must not initialize CUDA"))
        self.cuda.start()
        self.addCleanup(self.cuda.stop)

    def test_4300_full_preflight_and_last_corrupt_artifact_blocks_every_forward(self):
        fixture = formal_fixture(self.directory, 86)
        with provenance_seams(fixture), patch.object(OLD.p, "read_prediction", wraps=OLD.p.read_prediction) as reads:
            prepared = cost.prepare(fixture.args, PRED, OLD)
            self.assertEqual(reads.call_count, 4300)
            self.assertEqual({k: prepared.preflight[k] for k in ("models", "scenes", "predictions")},
                             dict(models=86, scenes=50, predictions=4300))
            self.assertEqual([m["scene"] for m in prepared.markers], fixture.scenes[:3])
        last = fixture.directory / PRED.relative_prediction(fixture.scenes[-1], fixture.identity["registry"]["models"][-1]["id"])
        original = last.read_bytes()
        last.write_bytes(original + b"CPU boundary corruption")
        with provenance_seams(fixture), patch.object(cost, "load_prediction_code", return_value=PRED), \
                patch.object(cost, "_PROCESS_CLAIMED", None), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7"), \
                patch.object(torch.cuda, "set_device") as device, patch.object(PRED, "load_heads") as heads, \
                patch.object(OLD.live, "FrozenSource") as source, patch.object(PRED, "numerical_runtime_session") as session, \
                patch.object(OLD.p, "read_prediction", wraps=OLD.p.read_prediction) as reads:
            with self.assertRaisesRegex(ValueError, "Prediction SHA256 mismatch"):
                cost.run(fixture.args)
            self.assertEqual(reads.call_count, 4300)
            for mock in (device, heads, source, session):
                mock.assert_not_called()
        self.assertFalse(Path(fixture.args.out).exists())
        self.assertFalse(Path(fixture.args.out + ".runtime").exists())
        last.unlink()
        with provenance_seams(fixture), self.assertRaisesRegex(ValueError, "Missing/extra prediction"):
            cost.prepare(fixture.args, PRED, OLD)
        last.write_bytes(original)
        extra = fixture.directory / "predictions/extra.npz"
        extra.write_bytes(original)
        with provenance_seams(fixture), self.assertRaisesRegex(ValueError, "Missing/extra prediction"):
            cost.prepare(fixture.args, PRED, OLD)

    def test_other_complete_registry_size_and_scene_order_are_not_guessed(self):
        fixture = formal_fixture(self.directory, 3)
        with provenance_seams(fixture):
            prepared = cost.prepare(fixture.args, PRED, OLD)
            self.assertEqual(prepared.preflight["predictions"], 150)
        fixture.scenes = list(reversed(fixture.scenes))
        with provenance_seams(fixture), self.assertRaisesRegex(ValueError, "val order"):
            cost.prepare(fixture.args, PRED, OLD)

    def test_binding_strict_equality_for_runtime_policy_and_validation(self):
        binding = synthetic_binding()
        args = SimpleNamespace(runtime_code_root="root", runtime_policy="policy", numerical_validation="validation", target_root="target")
        registry = sealed(dict(status="complete", fixed86=dict(numerical_runtime=binding)), "manifest_sha256")
        identity = dict(numerical_runtime=binding, registry=registry)
        with patch.object(PRED, "numerical_binding", return_value=binding) as bind, \
                patch.object(PRED, "validate_numerical_source") as source:
            self.assertEqual(cost.bind_numerics(args, PRED, OLD, identity, "gate"), binding)
            bind.assert_called_once_with("root", "policy", "validation", OLD)
            source.assert_called_once_with(binding, identity, OLD, live_gate="gate", geometry_root="target")
        for field in ("runtime_module", "policy", "validation", "runtime_identity_sha256"):
            wrong = deepcopy(binding)
            wrong[field] = "different"
            with self.subTest(field=field), patch.object(PRED, "numerical_binding", return_value=wrong), \
                    patch.object(PRED, "validate_numerical_source") as source, \
                    self.assertRaisesRegex(ValueError, "exactly match"):
                cost.bind_numerics(args, PRED, OLD, identity, "gate")
            source.assert_not_called()

    def test_real_binding_validator_rejects_missing_and_failed_validation(self):
        runtime = ROOT / "round2/fixed_spconv_runtime.py"
        policy_path, validation_path = self.directory / "policy.json", self.directory / "validation.json"
        policy = sealed(dict(schema="spconv_fixed_algorithm_policy_v1", entries=[]), "policy_sha256")
        OLD.p.atomic_json(policy_path, policy)
        with self.assertRaises(FileNotFoundError):
            PRED.numerical_binding(runtime.parent, policy_path, validation_path, OLD)
        validation = sealed(dict(schema="fixed_spconv_numerical_validation_v1", status="running", passed=False,
            runtime_identity=dict(installed_library={}), runtime_identity_sha256="a" * 64), "report_sha256")
        OLD.p.atomic_json(validation_path, validation)
        with self.assertRaisesRegex(ValueError, "validation missing/failed"):
            PRED.numerical_binding(runtime.parent, policy_path, validation_path, OLD)

    def test_clean_runtime_state_and_per_scene_key_progress(self):
        binding = synthetic_binding()
        before, after = runtime_state(binding, calls=(2, 3)), runtime_state(binding, calls=(4, 5))
        self.assertEqual(cost.check_runtime_progress(before, after, binding, PRED, OLD)["calls"], 4)
        invalid = [runtime_state(binding, calls=(2, 6)), runtime_state(binding, calls=(0, 6)),
            runtime_state(binding, calls=(4, 5), poisoned=True),
            runtime_state(binding, calls=(4, 5), failures=[dict(error="unknown key")]),
            runtime_state(binding, calls=(4, 5), installed=False)]
        wrong = deepcopy(after)
        wrong["per_key"][0]["policy_key"] = dict(unknown=True)
        invalid.append(sealed(wrong, "state_sha256"))
        wrong = deepcopy(after)
        wrong["identity_sha256"] = "0" * 64
        invalid.append(sealed(wrong, "state_sha256"))
        for state in invalid:
            with self.subTest(state=state), self.assertRaises(ValueError):
                cost.check_runtime_progress(before, state, binding, PRED, OLD)

    def test_actual_runtime_session_finally_removes_on_forward_failure_and_success(self):
        binding = synthetic_binding()
        for failing in (False, True):
            events = []
            class State:
                installed = True
                calls = (0, 0)
                def metadata(self):
                    return runtime_state(binding, installed=self.installed, calls=self.calls)
                def remove(self):
                    events.append("remove")
                    self.installed = False
            state = State()
            def install(policy, **kwargs):
                events.append("install")
                self.assertEqual(kwargs, dict(expected_policy_sha256=binding["policy"]["canonical_sha256"]))
                return state
            module = SimpleNamespace(install=install)
            spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
            output = self.directory / ("failure" if failing else "success")
            with patch.object(PRED.importlib.util, "spec_from_file_location", return_value=spec), \
                    patch.object(PRED.importlib.util, "module_from_spec", return_value=module), \
                    patch.object(PRED, "validate_numerical_binding", return_value={}):
                try:
                    with PRED.numerical_runtime_session(binding, OLD, output) as session:
                        session.install()
                        events.append("first_forward")
                        if failing:
                            raise RuntimeError("CPU injected forward failure")
                        state.calls = (1, 1)
                        session.checkpoint()
                except RuntimeError as exc:
                    self.assertTrue(failing)
                    self.assertIn("injected forward", str(exc))
            self.assertEqual(events, ["install", "first_forward", "remove"])
            self.assertFalse(state.installed)
            self.assertIsNone(session.receipt["cleanup_error"])
            self.assertEqual(session.receipt["execution_error"] is not None, failing)
            OLD.p.self_digest(OLD.p.read_json(output / "numerical_runtime_cleanup.json"), "receipt_sha256")

    def test_actual_runtime_session_removes_even_when_initial_state_check_fails(self):
        binding = synthetic_binding()
        state = SimpleNamespace(installed=True)
        def metadata():
            return runtime_state(binding, installed=state.installed, calls=(0, 0), poisoned=True)
        state.metadata = metadata
        state.remove = Mock(side_effect=lambda: setattr(state, "installed", False))
        spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
        with patch.object(PRED.importlib.util, "spec_from_file_location", return_value=spec), \
                patch.object(PRED.importlib.util, "module_from_spec", return_value=SimpleNamespace(install=lambda *a, **k: state)), \
                patch.object(PRED, "validate_numerical_binding", return_value={}), self.assertRaises(ValueError):
            with PRED.numerical_runtime_session(binding, OLD, self.directory) as session:
                session.install()
        state.remove.assert_called_once()
        self.assertFalse(state.installed)

    def test_fresh_process_and_existing_cuda_context_are_rejected(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))
        with patch.object(cost, "_PROCESS_CLAIMED", None):
            process = cost.claim_fresh_process(fake)
            self.assertEqual(process["pid"], os.getpid())
            with self.assertRaisesRegex(ValueError, "fresh process"):
                cost.claim_fresh_process(fake)
        with patch.object(cost, "_PROCESS_CLAIMED", None), self.assertRaisesRegex(ValueError, "fresh process"):
            cost.claim_fresh_process(SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: True)))

    def test_real_single_head_inference_keeps_chunk_softmax_index_and_raw_inverse(self):
        n = 8201
        ids = np.arange(n, dtype=np.int64)[::-1].copy()
        query = dict(num_points=n, num_raw_points=n + 3, point_id=ids,
            inverse=np.concatenate((ids, np.array([1, 7, 1], dtype=np.int64))), fragment_list=[])
        for index in (np.arange(n, dtype=np.int64), np.arange(4113, dtype=np.int64)[::-1].copy()):
            coords = np.column_stack((index, index % 11, index % 7)).astype(np.float32)
            inputs = dict(coord=coords, grid_coord=coords.astype(np.int64),
                feat=np.zeros((len(index), 6), dtype=np.float32), offset=np.array([len(index)], dtype=np.int64))
            query["fragment_list"].append(dict(index=index, point_id=ids[index], model_input=inputs))
        events = []
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sizes = []
            def forward(self, features):
                self.sizes.append(len(features))
                return features[:, :30].square() + features[:, 1:31]
        class Source:
            def assert_frozen(self, check_hash=False):
                return True
            def infer_fragment(self, inputs):
                events.append("source")
                feature = torch.from_numpy(inputs["coord"][:, :1]) * .0001 + torch.arange(256, dtype=torch.float32)[None, :] * .01
                return dict(features=feature, base_logits=feature[:, :12].square() + feature[:, 1:13])
        head, source = Head().requires_grad_(False).eval(), Source()
        totals = torch.zeros((n, 30), dtype=torch.float32)
        counts = np.zeros(n, dtype=np.int64)
        for fragment in query["fragment_list"]:
            features = source.infer_fragment(fragment["model_input"])["features"]
            for start in range(0, len(features), 4096):
                part = features[start:start+4096]
                index = fragment["index"][start:start+4096]
                logits = part[:, :30].square() + part[:, 1:31]
                totals[torch.from_numpy(index), :] += logits.softmax(-1)
                counts[index] += 1
        expected = totals.argmax(1).numpy().astype(np.uint8)[query["inverse"]]
        captured, original = [], OLD.p.Float32Accumulator
        def accumulator(q):
            value = original(q)
            captured.append(value)
            return value
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: events.append("sync")))
        with patch.object(OLD.p, "Float32Accumulator", side_effect=accumulator), \
                patch.object(PRED, "infer_query", wraps=PRED.infer_query) as infer, redirect_stdout(io.StringIO()):
            arrays, stats, _, _ = cost.infer_and_finalize(query, source, head, cost.MODEL_IDS[0], PRED, OLD, "0000000000", fake_torch)
        self.assertEqual(infer.call_args.kwargs, {"shared": None})
        self.assertEqual(list(infer.call_args.args[2]), [cost.MODEL_IDS[0]])
        self.assertEqual(head.sizes, [4096, 4096, 9, 4096, 17])
        self.assertTrue(torch.equal(captured[0].total, totals))
        self.assertTrue(np.array_equal(captured[0].count, counts))
        self.assertEqual(captured[0].total.dtype, torch.float32)
        self.assertEqual(captured[0].total.device.type, "cpu")
        cost.check_raw_predictions(arrays, expected, query["num_raw_points"], OLD)
        self.assertEqual(stats["backbone_forwards"], 2)
        self.assertEqual(stats["shared_head_seconds"], 0.)
        wrong = expected.copy()
        wrong[-1] = (int(wrong[-1]) + 1) % 30
        with self.assertRaisesRegex(ValueError, "bit-for-bit"):
            cost.check_raw_predictions(arrays, wrong, query["num_raw_points"], OLD)
        with self.assertRaisesRegex(ValueError, "bit-for-bit"):
            cost.check_raw_predictions(arrays, expected.astype(np.int64), query["num_raw_points"], OLD)
        arrays["point_id"] = arrays["point_id"][::-1]
        with self.assertRaises(ValueError):
            cost.check_raw_predictions(arrays, expected, query["num_raw_points"], OLD)

    def test_cli_is_single_model_and_legacy_predictor_is_rejected(self):
        self.assertEqual(cost.SCENE_INDICES, (0, 1, 2))
        parser = cost.parser()
        actions = {a.dest: a for a in parser._actions}
        self.assertEqual(tuple(actions["model_id"].choices), cost.MODEL_IDS)
        for name in ("runtime_code_root", "runtime_policy", "numerical_validation", "source_config", "source_weight"):
            self.assertTrue(actions[name].required)
        self.assertNotIn("scene_limit", actions)
        with self.assertRaisesRegex(ValueError, "new fixed_prediction"):
            cost.load_prediction_code(ROOT / "round2")

    def test_run_structure_preflight_install_finally_and_frozen_checks(self):
        # This static boundary backs the dynamic tests without pretending to run
        # the real CUDA timing path. No synthetic cost report is ever written.
        tree = ast.parse((HERE / "benchmark_single_model.py").read_text(encoding="utf-8"))
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)]
        line = lambda attr: min(n.lineno for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == attr)
        prepare_line = next(n.lineno for n in calls if isinstance(n.func, ast.Name) and n.func.id == "prepare")
        self.assertLess(prepare_line, line("load_heads"))
        self.assertLess(prepare_line, line("FrozenSource"))
        contexts = [n for n in run.body if isinstance(n, ast.With)]
        context = next(n for n in contexts if isinstance(n.items[0].context_expr, ast.Call)
                       and isinstance(n.items[0].context_expr.func, ast.Attribute)
                       and n.items[0].context_expr.func.attr == "numerical_runtime_session")
        measure_line = next(n.lineno for n in calls if isinstance(n.func, ast.Name) and n.func.id == "measure")
        self.assertLess(line("FrozenSource"), line("install"))
        self.assertLess(line("install"), measure_line)
        self.assertLess(measure_line, context.end_lineno + 1)
        self.assertLess(context.end_lineno, line("open"))
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr == "load_evaluation_gt" for n in ast.walk(tree)))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
