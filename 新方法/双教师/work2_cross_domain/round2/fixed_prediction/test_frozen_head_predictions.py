"""CPU-only synthetic registry/checkpoint/prediction/scoring tests; no SSH or CUDA."""
from __future__ import annotations
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import run_frozen_head_predictions as runner
import score_frozen_heads as scorer

from types import SimpleNamespace

OLD_ROOT = os.environ.get("FROZEN_TEST_CODE_ROOT", str(HERE.parents[1] / "run_snapshots/verify04"))
ASSET_ROOT = Path(os.environ.get("FROZEN_TEST_ASSET_ROOT", str(HERE.parent)))
LINEAR_ROOT = Path(os.environ.get("FROZEN_TEST_LINEAR_ROOT", str(ASSET_ROOT)))
SHARED_ROOT = Path(os.environ.get("FROZEN_TEST_SHARED_ROOT", str(ASSET_ROOT)))
old = runner.old_code(OLD_ROOT)
torch.set_num_threads(2)
PROTOCOL = old.p.read_json(old.root / "evidence/protocol_7plus18_candidate.json")


def registry_fixture(directory):
    cache_id, base_hash = "3" * 64, "4" * 64
    models = []
    for trial in (1, 2):
        for role, candidate in (("baseline", "B4_IMPRINT"), ("method", "R1_BALANCED"), ("ablation", "A0")):
            mid = "%s_k5_t%d_s20261106" % (candidate, trial)
            row = dict(id=mid, candidate=candidate, role=role, shot=5, trial=trial, seed=20261106,
                checkpoint=str((directory / (mid + ".pth")).resolve()), checkpoint_sha256="1" * 64,
                head_sha256="2" * 64, frozen_base_sha256=base_hash, cache_identity_sha256=cache_id)
            if role != "baseline":
                row["baseline_id"] = "B4_IMPRINT_k5_t%d_s20261106" % trial
            models.append(row)
    return dict(schema=runner.REGISTRY_SCHEMA, protocol_sha256=PROTOCOL["protocol_sha256"],
        source_checkpoint_sha256=old.p.SOURCE_SHA, feature_seed=20261106, models=models)


def make_checkpoint_registry(directory):
    registry = registry_fixture(directory)
    generator = torch.Generator().manual_seed(23)
    source_state = {name: torch.randn(shape, generator=generator) * .01 for name, shape in old.p.BASE_SHAPES.items()}
    source_path = directory / "source_head.pt"
    torch.save(source_state, source_path)
    source_hash = old.p.sha256_file(source_path)
    for row in registry["models"]:
        head = old.head.CrossDomainHead.from_source_state(source_state, old.head.SOURCE_BASE_NAMES, seed=row["seed"])
        # Pretend support-imprinted initialization: old random Sinit must not be required.
        with torch.no_grad():
            head.novel_proto.add_(.123)
        initial = old.train.tensor_state_hash(head)
        with torch.no_grad():
            head.novel_proto.add_(row["trial"] * .001)
        state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        base = old.train.tensor_state_hash(head, ("base_proto", "classifier"))
        payload = dict(schema="cross_domain_head_v1", state_dict=state, arm=row["candidate"], candidate=row["candidate"],
            shot=row["shot"], trial=row["trial"], seed=row["seed"], step=900, initial_head_sha256=initial,
            head_sha256=old.train.tensor_state_hash(head), frozen_base_sha256=base,
            cache_identity_sha256=row["cache_identity_sha256"], protocol_sha256=PROTOCOL["protocol_sha256"],
            source_checkpoint_sha256=old.p.SOURCE_SHA, num_internal_classes=30, source_head_file_sha256=source_hash)
        torch.save(payload, row["checkpoint"])
        row.update(head_sha256=payload["head_sha256"], frozen_base_sha256=base,
                   checkpoint_sha256=old.p.sha256_file(row["checkpoint"]), initial_head_sha256=initial)
    return registry, source_path, source_hash


def make_linear_registry(directory):
    registry, source_path, source_hash = make_checkpoint_registry(directory)
    state = torch.load(source_path, map_location="cpu", weights_only=True)
    source = old.head.CrossDomainHead.from_source_state(state, old.head.SOURCE_BASE_NAMES, seed=20261106)
    factory, _ = runner.linear_code(LINEAR_ROOT, old)
    for index, space in ((1, "full"), (2, "residual")):
        row = registry["models"][index]
        row.update(head_type="linear", feature_space=space)
        head = factory(source, seed=row["seed"], feature_space=space)
        initial = old.train.tensor_state_hash(head)
        with torch.no_grad():
            head.novel_classifier.bias.add_(.01)
        payload = dict(schema="cross_domain_linear_head_v1", feature_space=space,
            state_dict={k: v.detach().clone() for k, v in head.state_dict().items()}, arm=row["candidate"],
            candidate=row["candidate"], shot=row["shot"], trial=row["trial"], seed=row["seed"], step=900,
            initial_head_sha256=initial, head_sha256=old.train.tensor_state_hash(head),
            frozen_base_sha256=row["frozen_base_sha256"], cache_identity_sha256=row["cache_identity_sha256"],
            protocol_sha256=PROTOCOL["protocol_sha256"], source_checkpoint_sha256=old.p.SOURCE_SHA,
            num_internal_classes=30, source_head_file_sha256=source_hash)
        torch.save(payload, row["checkpoint"])
        row.update(checkpoint_sha256=old.p.sha256_file(row["checkpoint"]), head_sha256=payload["head_sha256"],
                   initial_head_sha256=initial)
    return registry, source_path, source_hash


def fake_runtime_binding():
    identity = dict(execution_variant=runner.RUNTIME_VARIANT, policy_keys=[dict(family="native", K=32, C=6)],
        runtime_source_sha256="1" * 64, policy_sha256="2" * 64, synthetic_cpu_backend=False,
        installed_library=dict(modules={}))
    return dict(runtime_identity=identity, runtime_identity_sha256=old.p.digest_json(identity))


def fake_runtime_state(binding, *, installed=True, calls=1):
    value = dict(identity=binding["runtime_identity"], identity_sha256=binding["runtime_identity_sha256"],
        installed=installed, poisoned=False, failures=[], calls=calls, center_only_calls=0,
        per_key=[dict(policy_key=binding["runtime_identity"]["policy_keys"][0], calls=calls,
            cache_verified_calls=calls, center_only_calls=0, constructor_candidates=1)])
    value["state_sha256"] = old.p.digest_json(value)
    return value


def make_predictions(directory):
    registry = registry_fixture(directory)
    scenes = ["%010x" % i for i in range(50)]
    runtime_binding = fake_runtime_binding()
    identity = dict(registry=registry, registry_sha256=old.p.digest_json(registry), scenes=scenes,
        code_sha256=runner.code_hashes(old), numerics=runner.NUMERICS,
        execution_variant=runner.FIXED_VARIANT, numerical_runtime=runtime_binding, sharedforward={},
        gate=dict(source_geometry_verified=True, new_methods_verified_by_old_gate=False, report_sha256="a" * 64))
    token, committed = old.p.digest_json(identity), []
    for index, scene in enumerate(scenes):
        records = {}
        for row in registry["models"]:
            relative = runner.relative_prediction(scene, row["id"])
            records[row["id"]] = dict(file=relative, **old.p.save_prediction(directory / relative,
                dict(point_id=np.arange(4, dtype=np.int64), pred_internal=np.array([0, 5, 12, 29], dtype=np.uint8))))
        marker = dict(schema=runner.SCHEMA, complete=True, scene=scene, scene_index=index, identity_sha256=token,
            model_ids=[r["id"] for r in registry["models"]], predictions=records, num_raw_points=4,
            coverage_complete=True, query_gt_loaded=False, geometry_sha256={k: "b" * 64 for k in ("coord", "color", "normal")},
            statistics=dict(backbone_forwards=1, source_seconds=.1, head_seconds={}, elapsed_seconds=.2,
                first_fragment_features=dict(scene=scene, fragment=1, points=4, device="cuda:0", feature_sha256="d" * 64),
                shared_first_query_check=dict(device="cuda:0", points=4, model_ids=[r["id"] for r in registry["models"]],
                    logits_exact={r["id"]: True for r in registry["models"]}, feature_sha256="d" * 64) if index == 0 else None),
            numerical_runtime_state=fake_runtime_state(runtime_binding), peak_memory={})
        relative = "scenes/" + scene + ".complete.json"
        runner.seal(directory / relative, marker, "marker_sha256", old)
        committed.append(dict(scene=scene, scene_index=index, file=relative, sha256=old.p.sha256_file(directory / relative)))
    receipt = dict(numerical_runtime=runtime_binding, after_forward=fake_runtime_state(runtime_binding),
        after_remove=fake_runtime_state(runtime_binding, installed=False), cleanup_error=None, execution_error=None)
    receipt["receipt_sha256"] = old.p.digest_json(receipt)
    manifest = dict(schema=runner.SCHEMA, status="complete", identity=identity, identity_sha256=token,
        query_gt_loaded=False, frozen_verified=True, scenes=committed, sessions=[], numerical_runtime_final=receipt)
    runner.seal(directory / "manifest.json", manifest, "manifest_sha256", old)
    return scenes, manifest


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="frozen_heads_synthetic_")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_valid_registry_ablation_and_bad_pair_hash_duplicates(self):
        registry = registry_fixture(self.directory)
        self.assertEqual(len(runner.validate_registry(registry, PROTOCOL, old)), 6)
        for edit in (dict(checkpoint_sha256="bad"), dict(frozen_base_sha256="5" * 64), dict(shot=2), dict(seed=True),
                     dict(baseline_id="missing"), dict(cache_identity_sha256="6" * 64), dict(checkpoint="relative.pth")):
            bad = deepcopy(registry)
            bad["models"][1].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                runner.validate_registry(bad, PROTOCOL, old)
        bad = deepcopy(registry)
        bad["models"].append(deepcopy(bad["models"][0]))
        with self.assertRaises(ValueError):
            runner.validate_registry(bad, PROTOCOL, old)

    def test_checkpoint_strict_cpu_hash_and_full8_source4(self):
        registry, source, sha = make_checkpoint_registry(self.directory)
        original, loads = torch.load, []
        def restricted(path, **kwargs):
            self.assertEqual(kwargs, dict(map_location="cpu", weights_only=True))
            loads.append(path)
            return original(path, **kwargs)
        with patch.object(torch, "load", side_effect=restricted):
            heads, binding = runner.load_heads(registry, source, sha, PROTOCOL, old)
        self.assertEqual(len(heads), 6)
        self.assertEqual(len(loads), 7)
        self.assertEqual(binding["source_head_sha256"], sha)
        for head in heads.values():
            self.assertFalse(head.training)
            self.assertTrue(all(not p.requires_grad for p in head.parameters()))
        path = registry["models"][0]["checkpoint"]
        with Path(path).open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "bytes mismatch"):
            runner.load_heads(registry, source, sha, PROTOCOL, old)
        payload = original(path, weights_only=True, map_location="cpu")
        payload["state_dict"]["backbone.weight"] = torch.zeros(1)
        torch.save(payload, path)
        registry["models"][0]["checkpoint_sha256"] = old.p.sha256_file(path)
        with self.assertRaisesRegex(ValueError, "no backbone"):
            runner.load_heads(registry, source, sha, PROTOCOL, old)

    def test_linear_full_residual_strict_six_tensor_load_and_same_source(self):
        registry, source_path, source_hash = make_linear_registry(self.directory)
        original = torch.load
        def restricted(path, **kwargs):
            self.assertEqual(kwargs, dict(map_location="cpu", weights_only=True))
            return original(path, **kwargs)
        with patch.object(torch, "load", side_effect=restricted):
            heads, binding = runner.load_heads(registry, source_path, source_hash, PROTOCOL, old, linear_code_root=LINEAR_ROOT)
        self.assertEqual(binding["linear_code"]["sha256"], old.p.sha256_file(LINEAR_ROOT / "linear_head.py"))
        runner.validate_linear_binding(dict(registry=registry, head_binding=binding), old)
        features = torch.randn(31, 256, generator=torch.Generator().manual_seed(42))
        reference = heads[registry["models"][0]["id"]].source_logits(features)
        for index, space in ((1, "full"), (2, "residual")):
            row, head = registry["models"][index], heads[registry["models"][index]["id"]]
            self.assertEqual(head.feature_space, space)
            self.assertEqual(set(head.state_dict()), set(old.p.BASE_SHAPES) | {"novel_classifier.weight", "novel_classifier.bias"})
            self.assertTrue(all(not p.requires_grad for p in head.parameters()))
            with torch.inference_mode():
                logits = runner.fragment_logits_cpu(head, features)
            self.assertEqual(logits.shape, (31, 30))
            self.assertTrue(torch.equal(logits[:, :12], reference))
            self.assertEqual(binding["checkpoints"][row["id"]]["head_type"], "linear")
        bad_binding = deepcopy(binding)
        bad_binding["linear_code"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source identity changed"):
            runner.validate_linear_binding(dict(registry=registry, head_binding=bad_binding), old)

    def test_linear_registry_and_payload_feature_space_are_mandatory(self):
        registry, source_path, source_hash = make_linear_registry(self.directory)
        with self.assertRaisesRegex(ValueError, "linear-code-root"):
            runner.load_heads(registry, source_path, source_hash, PROTOCOL, old)
        for change in ({"feature_space": None}, {"feature_space": "invalid"}, {"head_type": "unknown"}, {"head_type": "prototype"}):
            bad = deepcopy(registry)
            bad["models"][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_registry(bad, PROTOCOL, old)
        bad = deepcopy(registry)
        bad["models"][1].pop("feature_space")
        with self.assertRaisesRegex(ValueError, "feature_space"):
            runner.validate_registry(bad, PROTOCOL, old)
        bad = deepcopy(registry)
        bad["models"][1]["feature_space"] = "residual"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            runner.load_heads(bad, source_path, source_hash, PROTOCOL, old, linear_code_root=LINEAR_ROOT)
        # Declaring a linear payload as prototype cannot bypass the schema guard.
        bad = deepcopy(registry)
        bad["models"][1].pop("head_type")
        bad["models"][1].pop("feature_space")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            runner.load_heads(bad, source_path, source_hash, PROTOCOL, old, linear_code_root=LINEAR_ROOT)

    def test_linear_bad_shapes_missing_bias_and_extra_tensors_rejected(self):
        registry, source_path, source_hash = make_linear_registry(self.directory)
        row = registry["models"][1]
        original = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
        for alteration in ("weight_shape", "bias_shape", "missing_bias", "backbone", "prototype", "dtype", "state_hash"):
            payload = deepcopy(original)
            state = payload["state_dict"]
            if alteration == "weight_shape":
                state["novel_classifier.weight"] = torch.zeros(17, 256)
            elif alteration == "bias_shape":
                state["novel_classifier.bias"] = torch.zeros(18, 1)
            elif alteration == "missing_bias":
                state.pop("novel_classifier.bias")
            elif alteration == "backbone":
                state["backbone.weight"] = torch.zeros(1)
            elif alteration == "prototype":
                state["novel_proto"] = torch.zeros(18, 256)
            elif alteration == "dtype":
                state["novel_classifier.bias"] = state["novel_classifier.bias"].double()
            else:
                state["novel_classifier.bias"].add_(1.)
            torch.save(payload, row["checkpoint"])
            row["checkpoint_sha256"] = old.p.sha256_file(row["checkpoint"])
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                runner.load_heads(registry, source_path, source_hash, PROTOCOL, old, linear_code_root=LINEAR_ROOT)

    def test_source4_rejects_backbone_even_with_updated_file_hash(self):
        registry, source, sha = make_checkpoint_registry(self.directory)
        state = torch.load(source, map_location="cpu", weights_only=True)
        state["backbone.weight"] = torch.zeros(1)
        torch.save(state, source)
        with self.assertRaisesRegex(ValueError, "no backbone"):
            runner.load_heads(registry, source, old.p.sha256_file(source), PROTOCOL, old)

    def test_transfer_fastpath_exact_logits_and_chunk_boundaries_cpu(self):
        class SmallHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sizes = []
            def forward(self, values):
                self.sizes.append(len(values))
                return values[:, :30].square() + values[:, 1:31]
        features = torch.randn(8201, 256, generator=torch.Generator().manual_seed(4))
        head = SmallHead().eval()
        expected = torch.cat([head(part).cpu() for part in features.split(4096)])
        head.sizes = []
        actual = runner.fragment_logits_cpu(head, features)
        self.assertEqual(head.sizes, [4096, 4096, 9])
        self.assertTrue(torch.equal(expected, actual))
        a, b = torch.zeros_like(actual), torch.zeros_like(actual)
        for start in range(0, len(actual), 4096):
            a[start:start+4096] += expected[start:start+4096].softmax(-1)
            b[start:start+4096] += actual[start:start+4096].softmax(-1)
        self.assertTrue(torch.equal(a, b))

    def test_shared_helper_exact_cpu_and_first_chunk_mismatch_is_fatal(self):
        registry, source_path, source_hash = make_linear_registry(self.directory)
        heads, _ = runner.load_heads(registry, source_path, source_hash, PROTOCOL, old, linear_code_root=LINEAR_ROOT)
        spec = importlib.util.spec_from_file_location("_cpu_shared_test", SHARED_ROOT / "shared_head_forward.py")
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        features = torch.randn(4101, 256, generator=torch.Generator().manual_seed(56))
        check = runner.check_shared_chunk(features, heads, helper.shared_fragment_logits_cpu)
        self.assertEqual(check["points"], 4096)
        self.assertEqual(check["device"], "cpu")  # test seam; infer_query production requires cuda:0.
        with torch.inference_mode():
            shared = helper.shared_fragment_logits_cpu(features, heads)
            for mid, head in heads.items():
                self.assertTrue(torch.equal(shared[mid], runner.fragment_logits_cpu(head, features)))
        def wrong(part, models):
            values = helper.shared_fragment_logits_cpu(part, models)
            values[next(iter(values))][0, 0] += 1.
            return values
        with self.assertRaisesRegex(ValueError, "not exactly equal"):
            runner.check_shared_chunk(features, heads, wrong)

    def test_shared_evidence_requires_gpu_exact_checks_and_current_hashes(self):
        # Synthetic evidence tests validation only; it never starts a production forward.
        head_names = ["Sinit_20261106", "B1_20261106", "A1_20261106"] + [
            "linear_%s_%d" % (space, seed) for space in ("full", "residual") for seed in (20261106, 20261107)]
        report = dict(schema="shared_source_forward_equivalence_v1", verified=True, device="cuda:0",
            torch="synthetic-test-only", source_cache_identity="a" * 64,
            code_sha256={n: old.p.sha256_file((LINEAR_ROOT if n == "linear_head.py" else SHARED_ROOT) / n) for n in ("shared_head_forward.py", "verify_shared_forward.py", "linear_head.py")},
            checks=[dict(features=kind, head=head, points=n, logits_exact=True, logits_max_abs=0.,
                softmax_exact=True, overlap_sums_exact=True, raw_predictions_exact=True)
                for kind, n in (("real_cached", 12001), ("random", 8193)) for head in head_names])
        path = self.directory / "synthetic_shared_evidence.json"
        old.p.atomic_json(path, report)
        binding = runner.shared_binding(SHARED_ROOT, path, LINEAR_ROOT, old)
        runner.validate_shared_binding(binding, old)
        with patch.object(runner, "validate_numerical_binding"):
            runner.validate_execution_variant(dict(execution_variant=runner.FIXED_VARIANT, sharedforward=binding,
                numerical_runtime={}, registry=dict(fixed86=dict(numerical_runtime={})),
                head_binding=dict(linear_code=binding["files"]["linear_head.py"])), old)
        with self.assertRaisesRegex(ValueError, "CUDA runtime"):
            runner.validate_shared_binding(binding, old, runtime=True)
        for kind in ("cpu", "unverified", "inexact", "missing", "code", "points"):
            bad = deepcopy(report)
            if kind == "cpu": bad["device"] = "cpu"
            elif kind == "unverified": bad["verified"] = False
            elif kind == "inexact": bad["checks"][-1]["softmax_exact"] = False
            elif kind == "missing": bad["checks"].pop()
            elif kind == "code": bad["code_sha256"]["linear_head.py"] = "0" * 64
            else: bad["checks"][-1]["points"] = 3
            old.p.atomic_json(path, bad)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                runner.validate_shared_binding(runner.shared_binding(SHARED_ROOT, path, LINEAR_ROOT, old), old)
        old.p.atomic_json(path, report)
        with path.open("ab") as stream: stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "evidence file changed"):
            runner.validate_shared_binding(binding, old)
        with self.assertRaisesRegex(ValueError, "both|requires"):
            runner.shared_binding(SHARED_ROOT, None, LINEAR_ROOT, old)
        with self.assertRaisesRegex(ValueError, "fixed numerical"):
            runner.validate_execution_variant(dict(execution_variant="original", sharedforward=binding), old)

    def test_shared_preflight_blocks_gt_without_gpu_equivalence_evidence(self):
        scenes, manifest = make_predictions(self.directory)
        manifest["identity"].update(execution_variant=runner.FIXED_VARIANT, sharedforward=None)
        manifest["identity_sha256"] = old.p.digest_json(manifest["identity"])
        runner.seal(self.directory / "manifest.json", manifest, "manifest_sha256", old)
        with self.assertRaisesRegex(ValueError, "shared-forward binding"):
            scorer.score_set(self.directory, PROTOCOL, old, scenes=scenes,
                             gt_loader=lambda _: self.fail("GT must not open"))

    def test_all_predictions_precede_gt_and_private_counts(self):
        scenes, manifest = make_predictions(self.directory)
        events, original = [], old.p.read_prediction
        def read(*args, **kwargs):
            events.append("pred")
            return original(*args, **kwargs)
        def labels(scene):
            if "gt" not in events:
                self.assertEqual(events.count("pred"), 50 * 6)
            events.append("gt")
            return np.array([3, 3, 17, -1], dtype=np.int64)
        with patch.object(old.p, "read_prediction", side_effect=read), \
                patch.object(runner, "validate_execution_variant"), patch.object(runner, "validate_numerical_source"), \
                redirect_stdout(io.StringIO()):
            report = scorer.score_set(self.directory, PROTOCOL, old, scenes=scenes, gt_loader=labels)
        self.assertEqual(events.count("gt"), 50)
        self.assertEqual(report["predictions_prevalidated"], 300)
        self.assertEqual(report["models"][0]["error_counts"]["source_private_predictions_on_valid_gt"], 50)
        self.assertEqual(report["models"][0]["per_class"][0]["iou_percent"], 50.)
        self.assertEqual(report["ignored_gt_points"], 50)
        self.assertEqual(len(report["paired_per_trial"]), 4)
        self.assertFalse(report["selection"]["performed"])
        self.assertTrue(all(row["both_HM_positive"] is None for row in report["two_training_seed_stability"]))
        self.assertIn("不是未见测试集", scorer.chinese_report(report, old))

    def test_last_corrupt_missing_file_or_wrong_order_block_all_gt(self):
        scenes, manifest = make_predictions(self.directory)
        mid = manifest["identity"]["registry"]["models"][-1]["id"]
        path = self.directory / runner.relative_prediction(scenes[-1], mid)
        content = path.read_bytes()
        for state in ("corrupt", "missing", "order"):
            path.write_bytes(content)
            expected_scenes = scenes
            if state == "corrupt":
                with path.open("ab") as stream:
                    stream.write(b"bad")
            elif state == "missing":
                path.unlink()
            else:
                expected_scenes = scenes[::-1]
            with self.subTest(state=state), patch.object(runner, "validate_execution_variant"), \
                    patch.object(runner, "validate_numerical_source"), self.assertRaises(ValueError):
                scorer.score_set(self.directory, PROTOCOL, old, scenes=expected_scenes,
                    gt_loader=lambda _: self.fail("GT must not open"))

    def test_npz_point_id_and_full30_range(self):
        path = self.directory / "bad.npz"
        for ids, pred in (([0, 0], [5, 12]), ([1, 0], [5, 12]), ([0, 1], [5, 30]), ([0, 1], [-1, 12])):
            with self.subTest(ids=ids, pred=pred), self.assertRaises(ValueError):
                old.p.save_prediction(path, dict(point_id=np.asarray(ids, dtype=np.int64), pred_internal=np.asarray(pred, dtype=np.int64)))
        cm, counts = old.score.vector_confusion(np.array([0, 29]), np.array([3, -1]), PROTOCOL)
        self.assertEqual(int(cm[0, 25]), 1)
        self.assertEqual(counts["ignored_gt_points"], 1)

    def test_trial_statistics_keep_shot_and_training_seed_separate(self):
        rows = []
        for shot, seed, trial, value in ((1, 20261106, 1, 1.), (1, 20261106, 2, 3.), (5, 20261106, 1, 50.), (1, 20261107, 1, 7.)):
            rows.append(dict(candidate="B", role="baseline", shot=shot, seed=seed, trial=trial,
                             metrics_percent={k: value for k in scorer.METRICS}))
        stats = scorer.trial_statistics(rows, "metrics_percent")
        self.assertEqual(len(stats), 3)
        first = next(r for r in stats if r["shot"] == 1 and r["seed"] == 20261106)
        self.assertEqual(first["metrics"]["hm"]["mean"], 2.)
        self.assertAlmostEqual(first["metrics"]["hm"]["sample_std"], np.sqrt(2.))
        self.assertTrue(all(r["metrics"]["hm"]["sample_std"] is None for r in stats if r["n_trials"] == 1))

    def test_runtime_state_failure_and_key_coverage_rejected(self):
        binding = fake_runtime_binding()
        good = fake_runtime_state(binding)
        runner.check_runtime_state(good, binding, old, installed=True)
        for change in (dict(poisoned=True), dict(failures=["bad"]), dict(calls=0), dict(per_key=[]), dict(installed=False)):
            bad = deepcopy(good)
            bad.update(change)
            bad["state_sha256"] = old.p.digest_json({k: v for k, v in bad.items() if k != "state_sha256"})
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.check_runtime_state(bad, binding, old, installed=True)

    def test_runtime_context_restores_after_forward_error(self):
        binding = fake_runtime_binding()
        calls = []
        class State:
            def __init__(self):
                self.installed = True
            def metadata(self):
                return fake_runtime_state(binding, installed=self.installed)
            def remove(self):
                calls.append("removed")
                self.installed = False
        session = runner.NumericalRuntimeSession(SimpleNamespace(install=lambda *a, **k: State()), binding, old, self.directory)
        binding["policy"] = dict(canonical_sha256="f" * 64)
        with patch.object(runner, "validate_numerical_binding", return_value={}):
            session.install()
        receipt = session.close(dict(type="SyntheticError", message="forward failed"))
        self.assertEqual(calls, ["removed"])
        self.assertFalse(receipt["after_remove"]["installed"])
        self.assertIsNotNone(receipt["execution_error"])
        self.assertEqual(session.close(), receipt)
        self.assertEqual(calls, ["removed"])
        old.p.self_digest(old.p.read_json(self.directory / "numerical_runtime_cleanup.json"), "receipt_sha256")

    def test_new_version_requires_numerical_binding_before_any_gt(self):
        scenes, manifest = make_predictions(self.directory)
        with patch.object(runner, "validate_shared_binding"), self.assertRaisesRegex(ValueError, "numerical-runtime"):
            scorer.score_set(self.directory, PROTOCOL, old, scenes=scenes,
                gt_loader=lambda _: self.fail("GT opened before fixed runtime evidence validation"))

    def test_first_fragment_hash_and_runtime_cleanup_required_in_complete_preflight(self):
        scenes, manifest = make_predictions(self.directory)
        last_path = self.directory / manifest["scenes"][-1]["file"]
        marker = old.p.read_json(last_path)
        marker["statistics"].pop("first_fragment_features")
        runner.seal(last_path, marker, "marker_sha256", old)
        manifest["scenes"][-1]["sha256"] = old.p.sha256_file(last_path)
        runner.seal(self.directory / "manifest.json", manifest, "manifest_sha256", old)
        with patch.object(runner, "validate_execution_variant"), patch.object(runner, "validate_numerical_source"), \
                self.assertRaisesRegex(ValueError, "first-fragment"):
            scorer.score_set(self.directory, PROTOCOL, old, scenes=scenes,
                gt_loader=lambda _: self.fail("GT opened with missing scene anchor"))

    def test_prediction_has_no_gt_reader_or_scene_limit(self):
        tree = ast.parse((HERE / "run_frozen_head_predictions.py").read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr == "load_evaluation_gt" for n in ast.walk(tree)))
        self.assertNotIn("--scene-limit", (HERE / "run_frozen_head_predictions.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
