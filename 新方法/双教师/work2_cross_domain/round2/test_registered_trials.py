"""正式训练入口的 CPU 合成测试；只写两个作者文件，不产生磁盘测试产物。

python -I -B test_registered_trials.py --code-root <verify04> --development-code-root <devcode01>
"""
import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
loader = importlib.util.spec_from_file_location("registered_training", HERE / "train_registered_trials.py")
runner = importlib.util.module_from_spec(loader)
loader.loader.exec_module(runner)
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--code-root", default=str(HERE.parent / "run_snapshots/verify04"))
parser.add_argument("--development-code-root", default=str(HERE))
parser.add_argument("--linear-code-root", default=str(HERE))
args, rest = parser.parse_known_args()
DEV, OLD = runner.load_modules(args.code_root, args.development_code_root)
LINEAR = runner.load_linear_module(args.linear_code_root)


def candidate(cid, role="method"):
    init, orth, anchor, mode = {**runner.CANDIDATE_SETTINGS, **runner.LINEAR_SETTINGS}[cid]
    result = dict(id=cid, role=role, init=init, orth_weight=orth, anchor_weight=anchor, anchor=mode)
    if cid == "R2_AWARE":
        result["novel_similarity_quantile"] = .1
    return result


def spec():
    return dict(schema="cross_domain_confirmation_training_v1", protocol_sha256="a" * 64,
        source_checkpoint_sha256=OLD.cache.SOURCE_SHA256, selected_from_development="b" * 64,
        seeds=[20261106, 20261107], experiments=[dict(shot=1, trial=1), dict(shot=5, trial=2)],
        candidates=[candidate("B1", "baseline"), candidate("R2_AWARE", "ablation")],
        training=copy.deepcopy(runner.TRAINING),
        resources=dict(gpu=7, device="cuda:0", memory_fraction=.85, concurrent_processes=1))


def fixture(shot=1, trial=1, classes=range(12, 16)):
    generator = torch.Generator(device="cpu").manual_seed(671)
    state = {"base_proto": torch.eye(256)[:12].clone()}
    for layer, shape in ((0, (256, 256)), (2, (256, 256)), (4, (1, 256))):
        state[f"classifier.{layer}.weight"] = torch.randn(shape, generator=generator) * .03
    entries, rows = [], []
    for c in classes:
        for k in range(shot):
            parent = f"{trial * 10000 + c * 10 + k:010x}"
            path = "train_grid1mm_chunk6x6_stride3x3/" + parent + "_0"
            features = torch.randn(8, 256, generator=generator)
            features[:5, c + 20] += 5
            rows.append(dict(relative_path=path, scene=parent + "_0", parent_scene=parent, chunk=0,
                raw_class_id=c + 50, internal_class_id=c, shot=shot, trial=trial))
            entries.append(dict(entry_id=path, parent_scene=parent, authorized_class_id=c, split="train",
                protocol_sha256="a" * 64, source_checkpoint_sha256=OLD.cache.SOURCE_SHA256,
                features=features, support_target=torch.tensor([c] * 5 + [-1] * 3, dtype=torch.int64),
                point_id=torch.arange(8, dtype=torch.int64)))
    registration = dict(protocol_sha256="a" * 64, shot=shot, trial=trial, seed=trial * 10, entries=rows)
    return state, entries, registration


class MemoryArtifacts:
    """Exercise actual torch serialization and atomic commit order entirely in memory."""
    def __init__(self):
        self.files = {}
        self.events = []
        self.stack = contextlib.ExitStack()

    def __enter__(self):
        actual_exists, actual_is_file, actual_load = Path.exists, Path.is_file, torch.load
        def exists(path):
            return True if str(path) in self.files else actual_exists(path)
        def is_file(path):
            return True if str(path) in self.files else actual_is_file(path)
        def save_torch(path, value):
            buffer = io.BytesIO()
            torch.save(value, buffer)
            self.files[str(path)] = buffer.getvalue()
            self.events.append(("checkpoint", str(path)))
        def save_json(path, value):
            self.files[str(path)] = copy.deepcopy(value)
            self.events.append(("result", str(path)))
        def load(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and str(path) in self.files:
                return actual_load(io.BytesIO(self.files[str(path)]), *args, **kwargs)
            return actual_load(path, *args, **kwargs)
        self.stack.enter_context(mock.patch.object(Path, "exists", exists))
        self.stack.enter_context(mock.patch.object(Path, "is_file", is_file))
        self.stack.enter_context(mock.patch.object(OLD.cache, "atomic_torch", save_torch))
        self.stack.enter_context(mock.patch.object(OLD.cache, "atomic_json", save_json))
        self.stack.enter_context(mock.patch.object(OLD.cache, "read_json", lambda path: copy.deepcopy(self.files[str(path)])))
        self.stack.enter_context(mock.patch.object(OLD.cache, "sha256_file", lambda path: hashlib.sha256(self.files[str(path)]).hexdigest()))
        self.stack.enter_context(mock.patch.object(torch, "load", load))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


class RegisteredTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fixed_spec_requires_registered_algorithms_unique_baseline_and_ten_passes(self):
        value = spec()
        self.assertEqual(runner.validate_spec(value, OLD.cache.SOURCE_SHA256), "B1")
        for field, changed in (("training", {**value["training"], "passes": 1}),
                               ("seeds", [20261106]), ("selected_from_development", "pending")):
            bad = copy.deepcopy(value)
            bad[field] = changed
            with self.assertRaises(ValueError):
                runner.validate_spec(bad, OLD.cache.SOURCE_SHA256)
        bad = copy.deepcopy(value)
        bad["candidates"][1]["role"] = "baseline"
        with self.assertRaises(ValueError):
            runner.validate_spec(bad, OLD.cache.SOURCE_SHA256)
        bad = copy.deepcopy(value)
        bad["candidates"][1]["novel_similarity_quantile"] = .2
        with self.assertRaises(ValueError):
            runner.validate_spec(bad, OLD.cache.SOURCE_SHA256)

    def test_complete_18k_registration_and_parent_budget_reject_subsets(self):
        for shot in (1, 5):
            _, entries, registration = fixture(shot=shot, classes=range(12, 30))
            white = runner.validate_full_entries(OLD, entries, registration)
            self.assertEqual(len(white["train_entry_ids"]), 18 * shot)
            self.assertEqual(18 * shot * runner.TRAINING["passes"], 180 if shot == 1 else 900)
            with self.assertRaises(ValueError):
                runner.validate_full_entries(OLD, entries[:-1], registration)
            wrong = copy.deepcopy(entries)
            wrong[0]["parent_scene"] = "wrong"
            with self.assertRaises(ValueError):
                runner.validate_full_entries(OLD, wrong, registration)
        _, entries, registration = fixture()
        with self.assertRaises(ValueError):
            runner.validate_full_entries(OLD, entries, registration)
        self.assertEqual(len(runner.validate_full_entries(OLD, entries, registration, synthetic=True)["train_entry_ids"]), 4)

    def test_full_loop_paired_samples_base_frozen_and_production_reject_short_budget(self):
        state, entries, registration = fixture(shot=5)
        white = runner.validate_full_entries(OLD, entries, registration, synthetic=True)
        hp = {**runner.TRAINING, "passes": 1, "positive_points": 3, "unlabelled_points": 2}
        trained = []
        for cid in ("B1", "B2_ORTH", "R2_AWARE"):
            head, initial, aware = DEV.prepare_head(OLD, state, candidate(cid), entries, white, 20261106)
            with contextlib.redirect_stdout(io.StringIO()):
                result = runner.train_full_loop(DEV, OLD, head, entries, registration, candidate(cid), hp,
                    seed=20261106, device="cpu", aware=aware, synthetic=True)
            self.assertEqual(result["steps"], 20)
            self.assertEqual(set(result["exposure"].values()), {1})
            self.assertEqual(result["frozen_base_sha256"], initial["frozen_base_sha256"])
            self.assertTrue(all(result["checks"].values()))
            trained.append(result)
        self.assertEqual(len({r["sampling_fingerprint"] for r in trained}), 1)
        self.assertEqual(len({r["cache_sha256"] for r in trained}), 1)
        state, entries, registration = fixture(classes=range(12, 30))
        head = OLD.head.CrossDomainHead.from_source_state(state, OLD.head.SOURCE_BASE_NAMES)
        with self.assertRaises(ValueError):
            runner.train_full_loop(DEV, OLD, head, entries, registration, candidate("B1"), hp, seed=20261106)

    def test_k1_imprint_and_thresholds_use_only_its_trial_and_no_evaluation(self):
        state, entries, registration = fixture(shot=1, trial=3)
        _, unrelated, _ = fixture(shot=5, trial=4)
        for e in unrelated:
            e["features"].fill_(float("nan"))
        white = runner.validate_full_entries(OLD, entries, registration, synthetic=True)
        head, init, aware = DEV.prepare_head(OLD, state, candidate("R2_AWARE"), entries, white, 20261106)
        self.assertEqual(set(init["training_entry_ids"]), {e["entry_id"] for e in entries})
        self.assertEqual(len(init["threshold_sampling"]), 4)
        self.assertEqual({r["count"] for r in init["threshold_sampling"]}, {5})
        self.assertEqual(init["quantile"], .1)
        hp = {**runner.TRAINING, "passes": 1}
        with mock.patch.object(DEV, "evaluate_entries", side_effect=AssertionError("Must not evaluate")), \
                contextlib.redirect_stdout(io.StringIO()):
            result = runner.train_full_loop(DEV, OLD, head, entries, registration, candidate("R2_AWARE"), hp,
                seed=20261106, aware=aware, synthetic=True)
        self.assertEqual(result["steps"], 4)
        self.assertTrue(result["checks"]["no_support_evaluation"])

    def test_linear_registration_initialization_and_cpu_training_without_prototype_calls(self):
        value = spec()
        value["candidates"] = [candidate("B2_ORTH", "baseline"), candidate("LF0"), candidate("LF01", "ablation")]
        self.assertEqual(runner.validate_spec(value, OLD.cache.SOURCE_SHA256), "B2_ORTH")
        for cid in runner.LINEAR_SETTINGS:
            checked = copy.deepcopy(value)
            checked["candidates"] = [candidate("B2_ORTH", "baseline"), candidate(cid)]
            self.assertEqual(runner.validate_spec(checked, OLD.cache.SOURCE_SHA256), "B2_ORTH")
        for field, invalid in (("init", "linear_residual"), ("orth_weight", 1.), ("anchor_weight", .2), ("feature_space", "residual")):
            bad = copy.deepcopy(value)
            bad["candidates"][1][field] = invalid
            with self.assertRaises(ValueError):
                runner.validate_spec(bad, OLD.cache.SOURCE_SHA256)
        with self.assertRaises(ValueError):
            runner.load_linear_module(None)
        state, entries, registration = fixture(shot=1)
        full = runner.validate_full_entries(OLD, entries, registration, synthetic=True)
        hp = {**runner.TRAINING, "passes": 1, "positive_points": 3, "unlabelled_points": 2}
        outcomes, initialization_hashes = [], []
        for cid in ("LF0", "LF01", "LR0"):
            with mock.patch.object(DEV, "prepare_head", side_effect=AssertionError("No prototype initialization")), \
                    mock.patch.object(DEV, "fit_imprint", side_effect=AssertionError("No imprint")):
                head, init, aware = runner.prepare_registered_head(DEV, OLD, state, candidate(cid), entries,
                    full, 20261106, linear=LINEAR)
            self.assertFalse(hasattr(head, "novel_proto"))
            self.assertIsNone(aware)
            self.assertEqual(len(head.state_dict()), 6)
            self.assertEqual({n for n, p in head.named_parameters() if p.requires_grad}, runner.LINEAR_TRAINABLE)
            initial_linear = head.novel_classifier.weight.detach().clone()
            initialization_hashes.append(init["initial_head_sha256"])
            # Identical seed initializes the same head independently of support count/trial.
            _, other, other_reg = fixture(shot=5, trial=4)
            other_full = runner.validate_full_entries(OLD, other, other_reg, synthetic=True)
            _, other_init, _ = runner.prepare_registered_head(DEV, OLD, state, candidate(cid), other,
                other_full, 20261106, linear=LINEAR)
            self.assertEqual(init["initial_head_sha256"], other_init["initial_head_sha256"])
            with mock.patch.object(DEV, "orthogonality_loss", side_effect=AssertionError("No linear orth")), \
                    mock.patch.object(OLD.runner, "parameter_counts", side_effect=AssertionError("No 8-tensor check")), \
                    mock.patch.object(DEV, "evaluate_entries", side_effect=AssertionError("No evaluation")), \
                    contextlib.redirect_stdout(io.StringIO()):
                trained = runner.train_full_loop(DEV, OLD, head, entries, registration, candidate(cid), hp,
                    seed=20261106, synthetic=True)
            self.assertTrue(all(trained["checks"].values()))
            self.assertEqual(trained["frozen_base_sha256"], init["frozen_base_sha256"])
            self.assertFalse(torch.equal(head.novel_classifier.weight, initial_linear))
            self.assertEqual(trained["totals"]["orth"], 0.)
            outcomes.append(trained)
        self.assertEqual(len(set(initialization_hashes)), 1)
        self.assertEqual(len({r["sampling_fingerprint"] for r in outcomes}), 1)

    def test_linear_production_schema_skip_tamper_and_mixed_family_registry(self):
        state, entries, registration = fixture(shot=1, classes=range(12, 30))
        value = spec()
        value["candidates"] = [candidate("B2_ORTH", "baseline"), candidate("LF0")]
        source = OLD.head.CrossDomainHead.from_source_state(state, OLD.head.SOURCE_BASE_NAMES)
        base_hash = OLD.train.tensor_state_hash(source, ("base_proto", "classifier"))
        manifest = dict(cache_identity_sha256="c" * 64, source_head=dict(file_sha256="d" * 64, tensor_sha256=base_hash))
        binding = dict(spec_sha256=runner.digest(value), protocol_sha256=value["protocol_sha256"],
            source_checkpoint_sha256=OLD.cache.SOURCE_SHA256, linear_code_sha256="f" * 64)
        output = Path("/__registered_linear_memory_only__")
        with MemoryArtifacts() as memory, contextlib.redirect_stdout(io.StringIO()):
            baseline = runner.run_one(DEV, OLD, entries, state, manifest, registration, value["candidates"][0],
                value, binding, seed=20261106, device="cpu", output=output, linear=LINEAR)
            with mock.patch.object(DEV, "orthogonality_loss", side_effect=AssertionError("No linear orth")):
                result = runner.run_one(DEV, OLD, entries, state, manifest, registration, value["candidates"][1],
                    value, binding, seed=20261106, device="cpu", output=output, linear=LINEAR)
            self.assertEqual(result["training"]["steps"], 180)
            self.assertEqual(set(result["training"]["exposure"].values()), {10})
            payload = torch.load(output / result["checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(payload["schema"], "cross_domain_linear_head_v1")
            self.assertEqual(payload["candidate"], "LF0")
            self.assertEqual(payload["candidate_config"], value["candidates"][1])
            self.assertEqual(payload["feature_space"], "full")
            self.assertEqual(payload["head_type"], "linear")
            self.assertEqual(set(payload["state_dict"]), OLD.runner.BASE_NAMES | runner.LINEAR_TRAINABLE)
            self.assertNotIn("optimizer_state_dict", payload)
            with mock.patch.object(runner, "prepare_registered_head", side_effect=AssertionError("No refit")), \
                    mock.patch.object(runner, "train_full_loop", side_effect=AssertionError("No retraining")):
                again = runner.run_one(DEV, OLD, entries, state, manifest, registration, value["candidates"][1],
                    value, binding, seed=20261106, device="cpu", output=output, linear=LINEAR)
            self.assertEqual(result, again)
            check = runner.paired_check(result, baseline)
            self.assertTrue(check["same_support_sampling_exposure"])
            self.assertTrue(check["same_seed"])
            self.assertFalse(check["same_head_family"])
            self.assertIsNone(check["same_seed_initialization"])
            row = runner.model_row(result, output, "B2_ORTH")
            self.assertEqual(row["head_type"], "linear")
            self.assertEqual(row["feature_space"], "full")
            self.assertEqual(row["baseline_id"], "B2_ORTH_k1_trial1_seed20261106")
            self.assertEqual(runner.model_row(baseline, output, "B2_ORTH")["head_type"], "prototype")
            # Same six shapes cannot silently change full-feature to residual inference.
            payload["feature_space"] = "residual"
            OLD.cache.atomic_torch(output / result["checkpoint"], payload)
            bad = copy.deepcopy(result)
            bad["checkpoint_sha256"] = OLD.cache.sha256_file(output / result["checkpoint"])
            bad["result_sha256"] = runner.digest(runner.omit(bad, "result_sha256"))
            OLD.cache.atomic_json(output / f'result_{result["model_id"]}.json', bad)
            with self.assertRaises(ValueError):
                runner.run_one(DEV, OLD, entries, state, manifest, registration, value["candidates"][1],
                    value, binding, seed=20261106, device="cpu", output=output, linear=LINEAR)

    def test_real_k1_final_checkpoint_commit_skip_and_prediction_registry(self):
        state, entries, registration = fixture(shot=1, classes=range(12, 30))
        value = spec()
        c = candidate("B1", "baseline")
        initial_head = OLD.head.CrossDomainHead.from_source_state(state, OLD.head.SOURCE_BASE_NAMES)
        base = OLD.train.tensor_state_hash(initial_head, ("base_proto", "classifier"))
        manifest = dict(cache_identity_sha256="c" * 64,
                        source_head=dict(file_sha256="d" * 64, tensor_sha256=base))
        binding = dict(spec_sha256=runner.digest(value), protocol_sha256=value["protocol_sha256"],
                       source_checkpoint_sha256=OLD.cache.SOURCE_SHA256)
        output = Path("/__registered_trials_memory_only__")
        with MemoryArtifacts() as memory, contextlib.redirect_stdout(io.StringIO()):
            result = runner.run_one(DEV, OLD, entries, state, manifest, registration, c, value, binding,
                                    seed=20261106, device="cpu", output=output)
            self.assertEqual(result["training"]["steps"], 180)
            self.assertEqual(set(result["training"]["exposure"].values()), {10})
            self.assertEqual([event[0] for event in memory.events], ["checkpoint", "result"])
            payload = torch.load(output / result["checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(payload["candidate"], "B1")
            self.assertEqual(payload["candidate_config"], c)
            self.assertEqual((payload["shot"], payload["trial"]), (1, 1))
            self.assertEqual(len(payload["state_dict"]), 8)
            self.assertNotIn("optimizer_state_dict", payload)
            # Completed reuse must not regenerate initial random weights or refit imprint.
            with mock.patch.object(DEV, "prepare_head", side_effect=AssertionError("Skip must not refit")), \
                    mock.patch.object(runner, "train_full_loop", side_effect=AssertionError("Skip must not train")):
                again = runner.run_one(DEV, OLD, entries, state, manifest, registration, c, value, binding,
                                       seed=20261106, device="cpu", output=output)
            self.assertEqual(again, result)
            row = runner.model_row(result, output, "B1")
            self.assertEqual(row["id"], "B1_k1_trial1_seed20261106")
            self.assertTrue(Path(row["checkpoint"]).is_absolute())
            self.assertNotIn("baseline_id", row)
            method = copy.deepcopy(result)
            method.update(role="ablation", candidate="R2_AWARE", model_id="R2_AWARE_k1_trial1_seed20261106")
            method_row = runner.model_row(method, output, "B1")
            self.assertEqual(method_row["baseline_id"], row["id"])
            self.assertTrue(runner.paired_check(method, result)["same_support_sampling_exposure"])
            # A committed identity mismatch is rejected; never silently re-train over it.
            with self.assertRaises(ValueError):
                runner.run_one(DEV, OLD, entries, state, manifest, registration, c, value,
                    {**binding, "spec_sha256": "e" * 64}, seed=20261106, device="cpu", output=output)
            # Re-sign both serialized artifacts after a source mutation: tensor provenance still catches it.
            payload["state_dict"]["base_proto"][0, 0] += 1.
            OLD.cache.atomic_torch(output / result["checkpoint"], payload)
            bad = copy.deepcopy(result)
            bad["checkpoint_sha256"] = OLD.cache.sha256_file(output / result["checkpoint"])
            bad["result_sha256"] = runner.digest(runner.omit(bad, "result_sha256"))
            OLD.cache.atomic_json(output / f'result_{result["model_id"]}.json', bad)
            with self.assertRaises(ValueError):
                runner.run_one(DEV, OLD, entries, state, manifest, registration, c, value, binding,
                               seed=20261106, device="cpu", output=output)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
