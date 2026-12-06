"""CPU-only tests: python -I -B -X utf8 test_pdcat_trainer.py."""

import ast
import copy
import importlib.util
import io
import json
import pickle
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def install_pointcept_stubs():
    for name in ("pointcept", "pointcept.utils", "pointcept.engines", "pointcept.datasets"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    comm = types.ModuleType("pointcept.utils.comm")
    comm.is_main_process = lambda: True
    sys.modules[comm.__name__] = comm
    parent = types.ModuleType("hop3d_extensions")
    class Parent:
        def before_epoch(self):
            pass
    parent.GFS_VL_DualTeacherAccum_Trainer = Parent
    sys.modules[parent.__name__] = parent
    engine = types.ModuleType("pointcept.engines.train")
    class Registry:
        def register_module(self):
            return lambda cls: cls
    engine.TRAINERS = Registry()
    sys.modules[engine.__name__] = engine
    datasets = sys.modules["pointcept.datasets"]
    datasets.build_dataset = lambda cfg: None
    datasets.collate_fn = lambda data: data
    events = types.ModuleType("pointcept.utils.events")
    events.EventStorage = object
    events.ExceptionWriter = object
    sys.modules[events.__name__] = events


install_pointcept_stubs()
SPEC = importlib.util.spec_from_file_location("pdcat_trainer", HERE / "pdcat_trainer.py")
p = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = p
SPEC.loader.exec_module(p)
rs = p.rs


def example_payload():
    prior = rs.CorrectnessEvidence([0, 1], [0, 0], [3, 7], [0, 1], [True, True])
    labeled = rs.CorrectnessEvidence([2, 3], [2, 2], [7, 7], [1, 0], [True, True])
    model = rs.fit_reliability(prior, labeled)
    return {"schema": p.SCHEMA,
            "provenance": {"fit_split": "train", "validation_gt_used": False,
                           "test_gt_used": False, "support_sha256": "a" * 64,
                           "class_names": ["base0", "base1", "novel0", "novel1"],
                           "semantic_margin": "softmax_top2_difference",
                           "agreement": "vlm_argmax_equals_instance_label"},
            "model": {key: getattr(model, key) for key in model.__slots__},
            "quantiles": {"semantic_margin": 0.4, "instance_conf": 0.6}}


def records(counts):
    return [{"raw_id": 100 + cls, "basefirst_id": 12 + cls, "mask_path": "mask/%d_%d.npy" % (cls, i)}
            for cls, count in enumerate(counts) for i in range(count)]


class PlanDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return index, self.samples[index]


class TinyStrictDataset(torch.utils.data.Dataset):
    def __init__(self, root):
        self.adapter_root = root
        self.records = records([1, 2, 1, 2])
        self.class_records = {12: [0], 13: [1, 2], 14: [3], 15: [4, 5]}
        self.nb_mix_blks = 3
        self.support_plan = None
        self.epoch = -1

    def __len__(self):
        return 12

    def __getitem__(self, index):
        if self.support_plan is None:
            classes = random.sample(list(self.class_records), self.nb_mix_blks)
            selected = [random.sample(self.class_records[cls], 1)[0] for cls in classes]
        else:
            selected = self.support_plan[index]
        return index, list(selected), self.epoch


class SourceAndWeightTests(unittest.TestCase):
    def test_sources_pseudo_assignment_and_weights(self):
        original = [-1, 0, 12, 13, -1, -1]
        target = [-1, 0, 12, 13, 12, 14]
        pseudo = np.array([False, False, False, False, True, True])
        final, masks, confusion = p.source_partitions(
            original, target, pseudo, [0, 1, 2, 3, 0, 0],
            np.array([False, False, False, True, False, False]), 12, 15)
        np.testing.assert_array_equal(final, [0, 1, 2, 3, 4, 4])
        np.testing.assert_array_equal(np.sum(np.stack(masks), axis=0), np.ones(6))
        self.assertEqual(confusion[0, 4], 2)
        self.assertEqual(confusion[:, 1:].sum(), 5)
        weights = np.ones(15)
        weights[12:15] = [2, 3, 4]
        raw, normalized = p.point_weights(target, final, [0, 0, 0, .6, 0, 0], weights, [0, 1], [12], .1)
        np.testing.assert_allclose(raw, [0, 1, 2, 3, .5, 4])
        np.testing.assert_allclose(normalized[1:].mean(), 1.0)
        baseline, _ = p.point_weights(target, final, [0, 0, 0, .6, 0, 0], weights, None, [12], .1)
        self.assertEqual(baseline[4], .1)
        self.assertEqual(baseline[5], 4.0)

    def test_anchor_clips_and_empty_supervision(self):
        raw, _ = p.point_weights([2, 2, 2], [3, 3, 3], [0, .6, 1], [1, 1, 2])
        np.testing.assert_allclose(raw, [0.6, 2, 4.4])
        raw, norm = p.point_weights([], [], [], [1, 1, 1])
        self.assertEqual((len(raw), len(norm)), (0, 0))
        raw, norm = p.point_weights([-1, -1], [0, 0], [0, 0], [1, 1, 1])
        np.testing.assert_array_equal(norm, [0, 0])

    def test_invalid_assignments_or_ids_are_rejected(self):
        valid_mask = np.array([False, False])
        cases = [
            ([0, -1], [1, -1], valid_mask, [1, 0]),
            ([-1, -1], [2, -1], valid_mask, [0, 0]),
            ([-1, -1], [-1, -1], valid_mask, [0, 4]),
            ([2, -1], [2, -1], valid_mask, [1, 0]),
            ([-1, -1], [-1, 99], np.array([False, True]), [0, 0]),
        ]
        for original, target, pseudo, kinds in cases:
            with self.subTest(target=target, kinds=kinds), self.assertRaises(ValueError):
                p.source_partitions(original, target, pseudo, kinds, valid_mask, 2, 4)
        with self.assertRaises(ValueError):
            p.point_weights([4], [4], [0], [1, 1, 1])
        with self.assertRaises(ValueError):
            p.point_weights([1], [4], [0], [1, 1], [.5], [-1])
        with self.assertRaises(ValueError):
            p.point_weights([1], [4], [0], [1, 1], [float("nan")])

    def test_point_source_bounds_and_native_masks(self):
        table = {0: {"kind": "base", "n_points": 4}, 1: {"kind": "support", "n_points": 3}}
        p.validate_point_identity([0, 0, 1], [0, 3, 2], [1, 3, 2], [1, 1, 0], table)
        for sid, pid, kind, mask in [([2], [0], [0], [1]), ([0], [4], [0], [1]),
                                      ([1], [0], [3], [0]), ([0], [0], [0], [0]),
                                      ([0], [-1], [0], [1])]:
            with self.subTest(sid=sid, pid=pid), self.assertRaises(ValueError):
                p.validate_point_identity(sid, pid, kind, mask, table)


class ReliabilityTests(unittest.TestCase):
    def test_fitted_model_provenance_and_unknown_agreement(self):
        payload = example_payload()
        model, quantiles = p.reliability_from_payload(payload, "a" * 64, payload["provenance"]["class_names"])
        score, counts = p.pseudo_reliability(
            model, quantiles, [2, 2, 2], [2, 2, 2], [.5, .5, .5],
            [2, 3, -1], [.7, .7, 0], np.array([True, True, False]), 4)
        np.testing.assert_allclose(score, [model.score(2, 7), model.score(2, 3), model.global_prior])
        self.assertEqual(counts, {"known_instance": 2, "global_fallback": 1})
        self.assertNotEqual(model.global_prior, model.score(2, 3))

    def test_rejects_leakage_fallback_or_identity_mismatch(self):
        original = example_payload()
        names = original["provenance"]["class_names"]
        for section, key, bad in (("provenance", "fit_split", "val"),
                                  ("provenance", "validation_gt_used", True),
                                  ("provenance", "test_gt_used", None),
                                  ("provenance", "support_sha256", "b" * 64),
                                  ("provenance", "class_names", names[::-1]),
                                  ("model", "prior_records_used", 0),
                                  ("model", "global_is_fallback", True),
                                  ("quantiles", "semantic_margin", float("nan"))):
            changed = copy.deepcopy(original)
            changed[section][key] = bad
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                p.reliability_from_payload(changed, "a" * 64, names)

    def test_invalid_instance_does_not_invent_agreement(self):
        payload = example_payload()
        model, quantiles = p.reliability_from_payload(payload, "a" * 64, payload["provenance"]["class_names"])
        with self.assertRaises(ValueError):
            p.pseudo_reliability(model, quantiles, [2], [2], [.5], [-1], [.7], np.array([True]), 4)
        with self.assertRaises(ValueError):
            p.validate_instance_evidence([-1, 20], [0, 0], np.array([False, False]), 4)
        result, counts = p.pseudo_reliability(model, quantiles, [], [], [], [], [], np.array([], dtype=bool), 4)
        self.assertEqual(len(result), 0)
        self.assertEqual(counts["global_fallback"], 0)


class ExposureUnitTests(unittest.TestCase):
    def test_relative_units_retain_support_mass_difference(self):
        evidence = {(0, 12): [800.0, 0.0], (1, 13): [1200.0, 0.0]}
        old, _ = p.summarize_source_exposure([12, 13], evidence)
        new, diagnostics = p.summarize_source_exposure([12, 13], evidence, "median_source_mass_v2")
        np.testing.assert_allclose(old.support, [1.0, 1.0])
        np.testing.assert_allclose(new.support, [.8, 1.0])
        self.assertEqual(diagnostics["source_mass_scale"], 1000.0)
        self.assertEqual(diagnostics["sources_below_cap"], 1)
        state = rs.epoch_sampling_state([12, 13], [1, 1], new)
        self.assertGreater(state.probabilities[0], state.probabilities[1])

    def test_common_mass_rescaling_is_invariant_and_joint_cap_is_preserved(self):
        evidence = {(0, 12): [20.0, 30.0], (1, 13): [200.0, 0.0]}
        first, diagnostics = p.summarize_source_exposure([12, 13], evidence, "median_source_mass_v2")
        multiplied = {key: [v * 10000 for v in pair] for key, pair in evidence.items()}
        second, larger = p.summarize_source_exposure([12, 13], multiplied, "median_source_mass_v2")
        np.testing.assert_allclose(first.total, second.total)
        np.testing.assert_allclose(first.total, [.4, 1.0])
        np.testing.assert_allclose(first.support, [.16, 1.0])
        np.testing.assert_allclose(first.anchor, [.24, 0.0])
        self.assertEqual(larger["source_mass_scale"], diagnostics["source_mass_scale"] * 10000)

    def test_empty_and_invalid_source_mass(self):
        empty, diagnostics = p.summarize_source_exposure([12, 13], {}, "median_source_mass_v2")
        np.testing.assert_array_equal(empty.total, [0, 0])
        self.assertEqual(diagnostics["positive_source_classes"], 0)
        for pair in ([float("nan"), 1], [-1, 2], [1, 2, 3]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                p.summarize_source_exposure([12], {(0, 12): pair}, "median_source_mass_v2")
        with self.assertRaisesRegex(ValueError, "unknown exposure"):
            p.summarize_source_exposure([12], {}, "unregistered_unit")


class PlanTests(unittest.TestCase):
    def test_plan_preserves_slots_no_class_repeat_and_quota(self):
        rows = records([1, 2, 3, 1, 2])
        for epoch in range(3):
            with self.subTest(epoch=epoch):
                plan = p.build_support_plan(rows, 113, 3, epoch, 41)
                self.assertEqual(plan["schema"], p.PLAN_SCHEMA)
                self.assertEqual(plan["epoch"], epoch)
                self.assertEqual(len(plan["samples"]), 113)
                counts = Counter(index for sample in plan["samples"] for index in sample)
                for sample in plan["samples"]:
                    self.assertEqual(len(sample), 3)
                    self.assertEqual(len({rows[index]["basefirst_id"] for index in sample}), 3)
                self.assertEqual(sum(counts.values()), 339)
                for index, count in counts.items():
                    self.assertLessEqual(count, plan["record_quotas"][index])
                np.testing.assert_allclose(plan["sampling_state"]["probabilities"], np.ones(5) / 5)

    def test_previous_exposure_changes_probabilities_not_rng_streams(self):
        rows = records([1, 1, 1, 1])
        exposure = rs.ExposureSummary((12, 13, 14, 15), (0, 1, 3, 10), (0, 0, 0, 0), (0, 1, 3, 10))
        random.seed(123)
        np.random.seed(456)
        torch.manual_seed(789)
        before_python = random.getstate()
        before_numpy = np.random.get_state()
        before_torch = torch.get_rng_state().clone()
        first = p.build_support_plan(rows, 30, 3, 2, 11, exposure)
        second = p.build_support_plan(rows, 30, 3, 2, 11, exposure)
        after_numpy = np.random.get_state()
        self.assertEqual(before_python, random.getstate())
        self.assertEqual(before_numpy[0], after_numpy[0])
        np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
        self.assertEqual(before_numpy[2:], after_numpy[2:])
        self.assertTrue(torch.equal(before_torch, torch.get_rng_state()))
        self.assertEqual(first, second)
        self.assertGreater(first["sampling_state"]["probabilities"][0],
                           first["sampling_state"]["probabilities"][-1])
        self.assertNotEqual(first["samples"], p.build_support_plan(rows, 30, 3, 3, 11, exposure)["samples"])

    def test_unavailable_or_invalid_plan_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            p.build_support_plan(records([1, 1]), 5, 3, 0, 1)
        with self.assertRaises(ValueError):
            p.build_support_plan(records([1, 1, 1]), 5, 3, -1, 1)
        bad = records([1, 1, 1])
        bad[0]["basefirst_id"] = -1
        with self.assertRaises(ValueError):
            p.build_support_plan(bad, 5, 3, 0, 1)
        self.assertFalse(p._plan_feasible([1, 1, 1], set(), 3, 1, 3))

    def test_fixed_plan_consistent_across_dataloader_workers(self):
        samples = p.build_support_plan(records([1, 2, 1, 2, 1]), 24, 3, 3, 19)["samples"]
        def collect(workers):
            loader = torch.utils.data.DataLoader(PlanDataset(samples), batch_size=None,
                                                 shuffle=False, num_workers=workers)
            return [(int(index), list(row)) for index, row in loader]
        self.assertEqual(collect(0), collect(2))

    def test_plan_keeps_baseline_support_rng_consumption(self):
        class StrictSample:
            nb_mix_blks = 3
            class_records = {12: [0], 13: [1, 2], 14: [3, 4, 5], 15: [6]}
            support_plan = None
            def __len__(self):
                return 1
            def __getitem__(self, index):
                if self.support_plan is None:
                    classes = random.sample(list(self.class_records), self.nb_mix_blks)
                    chosen = [random.sample(self.class_records[cls], 1)[0] for cls in classes]
                else:
                    chosen = self.support_plan[index]
                return chosen, random.random()
        ds = StrictSample()
        random.seed(348)
        _, old_augmentation = ds[0]
        ds.support_plan = [[0, 1, 6]]
        random.seed(348)
        chosen, new_augmentation = p._SupportPlanReplayDataset(ds)[0]
        self.assertEqual(chosen, [0, 1, 6])
        self.assertEqual(old_augmentation, new_augmentation)

    def test_plan_is_published_before_rebuilt_workers(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = TinyStrictDataset(folder)
            trainer = object.__new__(p.PDCATExtTrainer)
            trainer.cfg = types.SimpleNamespace(seed=27, save_path=folder)
            trainer.logger = mock.Mock()
            trainer._pd_b, trainer._pd_previous = True, None
            trainer.train_loader = torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=True,
                                                               num_workers=2)
            p.isolate_loader_rng(trainer.train_loader, 27)
            trainer._publish_plan(5)
            self.assertEqual(dataset.epoch, 5)
            files = list((Path(folder) / ".pdcat_plans").rglob("*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text(encoding="utf-8"))["epoch"], 5)
            expected = trainer._pd_plan["samples"]
            loader = trainer._new_epoch_loader()
            observed = [(int(index), list(row), int(epoch)) for index, row, epoch in loader]
            self.assertEqual(len(observed), len(dataset))
            for index, row, epoch in observed:
                self.assertEqual(row, expected[index])
                self.assertEqual(epoch, 5)

    def test_scene_sampler_rng_is_isolated_from_global_torch_rng(self):
        def make_loader():
            loader = torch.utils.data.DataLoader(list(range(40)), batch_size=1, shuffle=True)
            p.isolate_loader_rng(loader, 57)
            return loader
        torch.manual_seed(123)
        old_state = torch.get_rng_state().clone()
        first = make_loader()
        self.assertTrue(torch.equal(old_state, torch.get_rng_state()))
        second = make_loader()
        order_a = [int(x) for x in first]
        torch.rand(1000)
        order_b = [int(x) for x in second]
        self.assertEqual(order_a, order_b)
        self.assertNotEqual(order_a, list(range(40)))


class OptimizerDeadlineRngTests(unittest.TestCase):
    def test_amp_skipped_step_does_not_advance_scheduler(self):
        class Scaler:
            def __init__(self, old, new):
                self.old, self.new, self.calls = old, new, []
            def get_scale(self):
                return self.old
            def unscale_(self, optimizer):
                self.calls.append("unscale")
            def step(self, optimizer):
                self.calls.append("step")
            def update(self):
                self.old = self.new
        optimizer, scheduler = mock.Mock(), mock.Mock()
        projected = mock.Mock()
        skipped = Scaler(8, 4)
        self.assertFalse(p.optimizer_step(optimizer, scheduler, skipped, projected))
        scheduler.step.assert_not_called()
        projected.assert_called_once()
        self.assertEqual(skipped.calls, ["unscale", "step"])
        success = Scaler(8, 8)
        self.assertTrue(p.optimizer_step(optimizer, scheduler, success))
        self.assertEqual(scheduler.step.call_count, 1)
        self.assertTrue(p.optimizer_step(optimizer, scheduler))
        self.assertEqual(scheduler.step.call_count, 2)
        optimizer.step.assert_called_once()

    def test_deadline_checks_reservation_and_group_budget(self):
        deadline = p.parse_deadline("2026-11-28T00:00:00+08:00")
        self.assertFalse(p.deadline_due(deadline, deadline - timedelta(seconds=421), 120))
        self.assertTrue(p.deadline_due(deadline, deadline - timedelta(seconds=420), 120))
        self.assertTrue(p.deadline_due(deadline, deadline - timedelta(seconds=299)))
        self.assertFalse(p.group_budget_exceeded(600, 600))
        self.assertTrue(p.group_budget_exceeded(600.01, 600))
        with self.assertRaises(ValueError):
            p.group_budget_exceeded(float("nan"), 600)
        for value in ("2026-11-28T00:00:00", "2026-11-28T00:00:00+00:00"):
            with self.assertRaises(ValueError):
                p.parse_deadline(value)
        with self.assertRaises(ValueError):
            p.deadline_due(deadline, deadline, -1)
        value = "2026-11-28T00:00:00+08:00"
        env = {"PDCAT_GPU_DEADLINE_UTC8": value}
        self.assertEqual(p.resolve_deadline(None, env), deadline)
        self.assertEqual(p.resolve_deadline(value, {}), deadline)
        self.assertEqual(p.resolve_deadline(value, env), deadline)
        with self.assertRaisesRegex(ValueError, "disagree"):
            p.resolve_deadline("2026-11-29T00:00:00+08:00", env)
        with self.assertRaises(ValueError):
            p.resolve_deadline(None, {})
        with self.assertRaises(ValueError):
            p.resolve_deadline(None, {"PDCAT_GPU_DEADLINE_UTC8": "2026-11-28T00:00:00"})

    def test_rng_state_serialization_restores_three_cpu_streams(self):
        random.seed(13)
        np.random.seed(14)
        torch.manual_seed(15)
        state = p.capture_rng()
        buffer = io.BytesIO()
        torch.save(state, buffer)
        expected = (random.random(), np.random.random(), torch.rand(3))
        buffer.seek(0)
        try:
            restored = torch.load(buffer, weights_only=False)
        except TypeError:
            buffer.seek(0)
            restored = torch.load(buffer)
        p.restore_rng(restored)
        actual = (random.random(), np.random.random(), torch.rand(3))
        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        self.assertTrue(torch.equal(expected[2], actual[2]))


class IntegrationWithStubsTests(unittest.TestCase):
    def test_frozen_vlm_hook_captures_exactly_one_aligned_forward(self):
        class VLM(torch.nn.Module):
            def __init__(self, field):
                super().__init__()
                self.field = field
                self.calls = 0
            def forward(self, data):
                self.calls += 1
                return {self.field: torch.tensor([[0., 1., 2.], [1., 0., -1.]])}
        expected = torch.softmax(torch.tensor([[0., 1., 2.], [1., 0., -1.]]), dim=1).topk(2, dim=1).values
        for field in ("seg_logits", "seg_scores"):
            with self.subTest(field=field):
                trainer = object.__new__(p.PDCATExtTrainer)
                trainer.VLM_3D = VLM(field)
                trainer._pd_a = True
                trainer._pd_class_weight = [1, 1, 1]
                def calibrate(data):
                    trainer.VLM_3D(data)
                    return torch.tensor([2, -1]), torch.tensor([True, False]), torch.tensor([.6, .7])
                trainer.target_calibrate = calibrate
                target, pseudo, confidence, label, margin = trainer._calibrate({})
                self.assertEqual(trainer.VLM_3D.calls, 1)
                self.assertEqual(label.tolist(), [2, 0])
                torch.testing.assert_close(margin, expected[:, 0] - expected[:, 1])
                trainer._pd_class_weight = [1, 1]
                with self.assertRaisesRegex(ValueError, "not aligned"):
                    trainer._calibrate({})
                self.assertEqual(len(trainer.VLM_3D._forward_hooks), 0)

    def test_vlm_missing_or_nonfinite_scores_fail_closed_and_remove_hook(self):
        class VLM(torch.nn.Module):
            def __init__(self, output):
                super().__init__()
                self.output = output
            def forward(self, data):
                return self.output
        for output, message in (({}, "missing VLM scores"),
                                ({"seg_scores": [[0., 1., 2.]]}, "missing VLM scores"),
                                ({"seg_scores": torch.tensor([[float("nan"), 1., 2.]])}, "not aligned")):
            with self.subTest(message=message):
                trainer = object.__new__(p.PDCATExtTrainer)
                trainer.VLM_3D = VLM(output)
                trainer._pd_a = True
                trainer._pd_class_weight = [1, 1, 1]
                def calibrate(data):
                    trainer.VLM_3D(data)
                    return torch.tensor([2]), torch.tensor([True]), torch.tensor([.6])
                trainer.target_calibrate = calibrate
                with self.assertRaisesRegex(ValueError, message):
                    trainer._calibrate({})
                self.assertEqual(len(trainer.VLM_3D._forward_hooks), 0)

    def test_vlm_predictions_match_exported_labels_including_ties(self):
        class VLM(torch.nn.Module):
            def __init__(self, labels):
                super().__init__()
                self.labels = labels
            def forward(self, data):
                output = {"seg_scores": torch.zeros((2, 4))}
                if self.labels is not None:
                    output["seg_preds"] = self.labels
                return output
        for preds, expected in ((None, [0, 0]), (torch.tensor([0, 3]), [0, 3])):
            trainer = object.__new__(p.PDCATExtTrainer)
            trainer.VLM_3D = VLM(preds)
            trainer._pd_a = True
            trainer._pd_class_weight = [1, 1, 1, 1]
            def calibrate(data):
                trainer.VLM_3D(data)
                return torch.tensor([2, 3]), torch.tensor([True, True]), torch.tensor([.6, .7])
            trainer.target_calibrate = calibrate
            _, _, _, label, margin = trainer._calibrate({})
            self.assertEqual(label.tolist(), expected)
            torch.testing.assert_close(margin, torch.zeros(2))
        for invalid in (torch.tensor([0., 1.]), torch.tensor([-100, 1]), torch.tensor([-1, 1]),
                        torch.tensor([4, 1]), torch.tensor([0]), torch.tensor([[0], [1]])):
            trainer.VLM_3D = VLM(invalid)
            with self.assertRaisesRegex(ValueError, "invalid VLM seg_preds"):
                trainer._calibrate({})
            self.assertEqual(len(trainer.VLM_3D._forward_hooks), 0)

    def test_cpu_mock_four_microbatches_and_gradient_projection(self):
        class Cfg(dict):
            __getattr__ = dict.__getitem__
        class VLM(torch.nn.Module):
            def forward(self, data):
                logits = torch.zeros((5, 15))
                logits[:, 12] = 2
                return {"seg_logits": logits}
        class Student(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 15)
            def forward(self, data):
                return {"seg_logits": self.linear(data["coord"])}
        trainer = object.__new__(p.PDCATExtTrainer)
        trainer.cfg = Cfg(enable_amp=False, empty_cache=False, enable_ogd=True)
        trainer.VLM_3D = VLM().eval()
        trainer.model = Student()
        trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=.01)
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 1)
        trainer.scaler = None
        trainer.gradient_basis = {"mock": True}
        trainer.project_gradients_ogd = mock.Mock(return_value=True)
        trainer._dt_micro_count, trainer._dt_accum_steps = 0, 4
        trainer._dt_noise_ids, trainer._dt_noise_weight = None, .4
        trainer._pd_a, trainer._pd_b = True, False
        trainer._pd_class_weight = np.ones(15)
        payload = example_payload()
        trainer._pd_model, trainer._pd_quantiles = p.reliability_from_payload(
            payload, "a" * 64, payload["provenance"]["class_names"])
        trainer._pd_counts = {"known_instance": 0, "global_fallback": 0, "pseudo": 0}
        trainer._pd_exposure = {}
        trainer._pd_confusion = np.zeros((5, 5), dtype=np.int64)
        trainer._pd_classes = [12, 13, 14]
        trainer._pd_updates, trainer._pd_pilot, trainer._pd_stop = 0, 1, None
        trainer.epoch = 0
        ds = types.SimpleNamespace(classes=list(range(15)), base_class_names=list(range(12)),
             source_table={0: {"kind": "base", "n_points": 4},
                           1: {"kind": "support", "n_points": 3}})
        trainer.train_loader = types.SimpleNamespace(dataset=ds)
        data = {"coord": torch.randn(5, 3), "color": torch.zeros(5, 3),
                "normal": torch.zeros(5, 3), "segment": torch.tensor([0, 12, 13, -1, -1]),
                "mask": torch.tensor([1, 0, 1, 1, 0]),
                "anchor_conf": torch.tensor([0., 0., .7, 0., 0.]),
                "anchor_mask": torch.tensor([False, False, True, False, False]),
                "ext_point_id": torch.tensor([0, 0, 1, 2, 1]),
                "ext_source_id": torch.tensor([0, 1, 0, 0, 1]),
                "ext_source_kind": torch.tensor([1, 2, 3, 0, 0]),
                "ext_epoch": torch.full((5,), -1),
                "ext_instance_label": torch.tensor([-1, -1, -1, 12, -1]),
                "ext_instance_conf": torch.tensor([0., 0., 0., .8, 0.]),
                "ext_instance_valid": torch.tensor([False, False, False, True, False])}
        def calibrate(batch):
            trainer.VLM_3D(batch)
            target = batch["segment"].clone()
            target[3], target[4] = 12, 14
            return target, torch.tensor([False, False, False, True, True]), torch.ones(5)
        trainer.target_calibrate = calibrate
        trainer.comm_info = {"input_dict": data}
        original = trainer.model.linear.weight.detach().clone()
        with mock.patch.object(torch.Tensor, "cuda", lambda self, non_blocking=False: self):
            for micro in range(4):
                trainer.run_step()
                self.assertEqual(trainer._pd_updates, int(micro == 3))
        self.assertEqual(trainer._dt_micro_count, 0)
        self.assertEqual(trainer._pd_stop, "pilot_complete")
        self.assertFalse(torch.equal(original, trainer.model.linear.weight))
        trainer.project_gradients_ogd.assert_called_once()
        self.assertEqual(trainer._pd_counts, {"known_instance": 4, "global_fallback": 4, "pseudo": 8})
        self.assertEqual(int(trainer._pd_confusion.sum()), 20)
        self.assertEqual(trainer._exposure_summary().total[:2], (1.0, 1.0))
        self.assertEqual(trainer.model.linear.weight.device.type, "cpu")

    def test_checkpoint_contains_state_and_rejects_partial_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = object.__new__(p.PDCATExtTrainer)
            trainer.cfg = types.SimpleNamespace(save_path=folder)
            trainer.regis_str = "fold"
            trainer.epoch = 2
            trainer._dt_micro_count = 0
            trainer._pd_deadline = datetime.now(timezone.utc) + timedelta(days=1)
            trainer._pd_updates = 7
            trainer._pd_identity = {"support_sha256": "a" * 64}
            trainer.model = torch.nn.Linear(2, 2)
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=.1)
            trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 1)
            trainer.scaler = None
            trainer._pd_plan = {"schema": p.PLAN_SCHEMA, "epoch": 2, "samples": [[0, 1, 2]]}
            trainer._pd_exposure = {(1, 2): [1, .5]}
            trainer._pd_previous = None
            trainer._pd_confusion = np.eye(5, dtype=np.int64)
            trainer._pd_counts = {"known_instance": 1, "global_fallback": 1, "pseudo": 2}
            trainer.best_metric_value = 0
            trainer.vlm_novel_proto = torch.ones(1, 2)
            trainer.gradient_basis = {"weight": torch.tensor([[1.]])}
            trainer.phase1_params = {"weight": torch.tensor([2.])}
            trainer.comm_info = {"iter": 11}
            trainer.train_loader = types.SimpleNamespace(generator=None, sampler=types.SimpleNamespace(generator=None))
            with mock.patch.object(p, "capture_rng", return_value=p.capture_rng()):
                trainer._save_checkpoint("epoch_complete", True)
                boundary = Path(folder) / "model" / "fold_pdcat_epoch_boundary.pth"
                boundary_bytes = boundary.read_bytes()
                trainer._save_checkpoint("pilot_complete", False)
            self.assertEqual(boundary.read_bytes(), boundary_bytes)
            path = Path(folder) / "model" / "fold_pdcat_terminal.pth"
            try:
                checkpoint = torch.load(path, weights_only=False)
            except TypeError:
                checkpoint = torch.load(path)
            for key in ("state_dict", "optimizer", "scheduler", "scaler", "rng", "plan", "exposure"):
                self.assertIn(key, checkpoint)
            manifest = json.loads((path.parent / "fold_pdcat_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "pilot_complete")
            self.assertFalse(manifest["full_80_epochs"])
            self.assertFalse(manifest["exact_resume_claimed"])
            self.assertEqual(manifest["epoch_boundary_checkpoint"], str(boundary))
            self.assertTrue(manifest["resume_replays_partial_epoch"])
            self.assertEqual(manifest["valid_total"], 4)
            self.assertTrue(manifest["checkpoint_started_before_deadline_buffer"])
            with self.assertRaisesRegex(ValueError, "mid-epoch resume"):
                trainer._restore_checkpoint(path)
            original = trainer.model.weight.detach().clone()
            with torch.no_grad():
                trainer.model.weight.add_(3)
            with mock.patch.object(p, "restore_rng") as restore:
                trainer._restore_checkpoint(boundary)
            restore.assert_called_once()
            self.assertTrue(torch.equal(trainer.model.weight, original))
            self.assertEqual(trainer.gradient_basis["weight"].device.type, "cpu")
            self.assertEqual(trainer.phase1_params["weight"].item(), 2.0)
            self.assertEqual(trainer.start_epoch, 3)
            trainer._dt_micro_count = 1
            with self.assertRaisesRegex(ValueError, "accumulation boundary"):
                trainer._save_checkpoint("deadline_stop", False)

    def test_python38_grammar(self):
        for path in (HERE / "pdcat_trainer.py", Path(__file__)):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=8)


class TrainLoopStopTests(unittest.TestCase):
    class Config(dict):
        __getattr__ = dict.__getitem__

    class Loader:
        def __init__(self, count):
            self.count = count
            self.generator = None
            self.sampler = types.SimpleNamespace(generator=None)

        def __len__(self):
            return self.count

        def __iter__(self):
            return iter(range(self.count))

    def make_trainer(self, folder, batches=4, pilot=0, epochs=80):
        trainer = object.__new__(p.PDCATExtTrainer)
        support_cfg = {"type": "PDCATStrictSupportDataset", "seed": 20}
        data_cfg = types.SimpleNamespace(fold=support_cfg, train=types.SimpleNamespace())
        trainer.cfg = self.Config(regis_train_list=["fold"], data=data_cfg, k_shot=1,
                                  nb_mix_blks=3, num_worker_per_gpu=0, save_path=folder)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 1)
        trainer.scaler = None
        trainer.best_metric_value = 0.0
        trainer.gradient_basis = None
        trainer.phase1_params = None
        trainer._pd_identity = {"test": "cpu-loop"}
        trainer._pd_deadline = datetime.now(timezone.utc) + timedelta(days=1)
        trainer._pd_group_seconds = 600
        trainer._pd_max_observed_group_seconds = 0.0
        trainer._pd_plan = {"schema": p.PLAN_SCHEMA, "epoch": 0, "samples": []}
        trainer._pd_classes = [12]
        trainer._pd_a = False
        trainer._pd_b = False
        trainer._pd_pilot = pilot
        trainer._pd_pilot_epochs = 0
        trainer._pd_skipped_updates = 0
        trainer._pd_updates = 0
        trainer._pd_stop = None
        trainer._pd_previous = None
        trainer._dt_micro_count = 0
        trainer._dt_accum_steps = 4
        trainer.start_epoch = 0
        trainer.max_epoch = epochs
        trainer.comm_info = {}
        trainer.logger = mock.Mock()
        trainer.writer = mock.Mock()
        loader = self.Loader(batches)
        trainer.build_train_loader = mock.Mock(return_value=loader)
        trainer._new_epoch_loader = mock.Mock(return_value=loader)
        trainer._setup_dataset = mock.Mock()
        trainer._publish_plan = mock.Mock()
        trainer.extract_3d_vlm_proto = mock.Mock(return_value=torch.ones(1, 2))
        trainer.before_train = mock.Mock()
        trainer.before_epoch = mock.Mock()
        trainer.before_step = mock.Mock()
        trainer.after_step = mock.Mock()
        trainer.after_epoch = mock.Mock()

        def run_step():
            trainer._dt_micro_count += 1
            trainer._pd_exposure[(0, 12)] = [float(trainer._dt_micro_count), 0.0]
            trainer._pd_confusion[2, 2] += 1
            if trainer._dt_micro_count == trainer._dt_accum_steps:
                trainer._dt_micro_count = 0
                trainer._pd_updates += 1
                if trainer._pd_pilot and trainer._pd_updates >= trainer._pd_pilot:
                    trainer._pd_stop = "pilot_complete"

        trainer.run_step = mock.Mock(side_effect=run_step)
        return trainer

    def run_loop(self, trainer, deadline_flags=()):
        flags = iter(deadline_flags)
        with mock.patch.object(p, "build_dataset", return_value=[0]), \
             mock.patch.object(p, "EventStorage", side_effect=lambda: nullcontext()), \
             mock.patch.object(p, "ExceptionWriter", side_effect=lambda: nullcontext()), \
             mock.patch.object(p, "deadline_due", side_effect=lambda *args: next(flags, False)), \
             mock.patch.object(p, "capture_rng", return_value=p.capture_rng()):
            trainer.train()

    def read_result(self, folder, suffix):
        model_dir = Path(folder) / "model"
        path = model_dir / ("fold_pdcat_" + suffix + ".pth")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
        manifest = json.loads((model_dir / "fold_pdcat_manifest.json").read_text(encoding="utf-8"))
        return path, checkpoint, manifest

    def test_deadline_early_branches_report_stop_in_real_train_loop(self):
        cases = (([True], 0), ([False, True], 0),
                 ([False, False, False, False, False, True], 4))
        for flags, expected_steps in cases:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as folder:
                trainer = self.make_trainer(folder)
                self.run_loop(trainer, flags)
                _, checkpoint, manifest = self.read_result(folder, "terminal")
                self.assertEqual(trainer._pd_stop, "deadline_stop")
                self.assertEqual(trainer.run_step.call_count, expected_steps)
                self.assertEqual(checkpoint["status"], "deadline_stop")
                self.assertFalse(checkpoint["epoch_complete"])
                self.assertEqual(manifest["status"], "deadline_stop")
                self.assertFalse(manifest["full_80_epochs"])
                trainer.after_epoch.assert_not_called()

    def test_pilot_at_epoch_boundary_saves_resumable_epoch_and_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder, batches=4, pilot=1)
            self.run_loop(trainer)
            path, checkpoint, manifest = self.read_result(folder, "epoch_boundary")
            self.assertEqual(trainer._pd_stop, "pilot_complete")
            self.assertEqual(trainer._pd_updates, 1)
            self.assertEqual(trainer.run_step.call_count, 4)
            trainer._publish_plan.assert_called_once_with(0)
            trainer.after_epoch.assert_called_once()
            self.assertEqual(checkpoint["status"], "pilot_complete")
            self.assertTrue(checkpoint["epoch_complete"])
            self.assertEqual(checkpoint["previous_exposure"].total, (1.0,))
            self.assertEqual(manifest["status"], "pilot_complete")
            self.assertFalse(manifest["full_80_epochs"])
            self.assertFalse(manifest["resume_replays_partial_epoch"])
            self.assertFalse((path.parent / "fold_pdcat_terminal.pth").exists())
            with mock.patch.object(p, "restore_rng"):
                trainer._restore_checkpoint(path)
            self.assertEqual(trainer.start_epoch, 1)
            self.assertEqual(trainer._pd_previous.total, (1.0,))

    def test_pilot_at_final_epoch_is_not_full_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder, batches=4, pilot=1, epochs=80)
            trainer.start_epoch = 79
            self.run_loop(trainer)
            _, checkpoint, manifest = self.read_result(folder, "epoch_boundary")
            self.assertEqual(checkpoint["status"], "pilot_complete")
            self.assertTrue(checkpoint["epoch_complete"])
            self.assertFalse(manifest["full_80_epochs"])
            self.assertEqual(trainer.run_step.call_count, 4)
            trainer.after_epoch.assert_called_once()

    def test_mid_epoch_pilot_remains_terminal_and_cannot_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder, batches=8, pilot=1)
            self.run_loop(trainer)
            path, checkpoint, manifest = self.read_result(folder, "terminal")
            self.assertEqual(trainer.run_step.call_count, 4)
            self.assertEqual(trainer._pd_stop, "pilot_complete")
            trainer.after_epoch.assert_not_called()
            self.assertFalse(checkpoint["epoch_complete"])
            self.assertTrue(manifest["resume_replays_partial_epoch"])
            self.assertFalse(manifest["full_80_epochs"])
            with self.assertRaisesRegex(ValueError, "mid-epoch resume"):
                trainer._restore_checkpoint(path)

    def test_epoch_pilot_stops_at_eighth_epoch_despite_skipped_update(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder, batches=4, pilot=0, epochs=80)
            trainer._pd_pilot_epochs = 8
            trainer._evaluate_training_holdout = mock.Mock()
            original_step = trainer.run_step.side_effect
            def skip_first_update():
                original_step()
                if trainer.epoch == 0 and trainer._dt_micro_count == 0:
                    trainer._pd_updates -= 1
                    trainer._pd_skipped_updates += 1
            trainer.run_step.side_effect = skip_first_update
            self.run_loop(trainer)
            _, checkpoint, manifest = self.read_result(folder, "epoch_boundary")
            self.assertEqual(trainer.run_step.call_count, 32)
            self.assertEqual(trainer.after_epoch.call_count, 8)
            self.assertEqual(trainer._evaluate_training_holdout.call_count, 8)
            self.assertEqual(trainer._pd_updates, 7)
            self.assertEqual(manifest["epoch"], 7)
            self.assertEqual(manifest["status"], "pilot_complete")
            self.assertTrue(manifest["epoch_complete"])
            self.assertEqual(manifest["pilot_epoch_prefix"], 8)
            self.assertEqual(checkpoint["amp_skipped_updates"], 1)
            self.assertFalse(manifest["full_80_epochs"])

    def test_non_80_epoch_run_is_not_marked_full_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder, batches=4, pilot=0, epochs=1)
            self.run_loop(trainer)
            _, checkpoint, manifest = self.read_result(folder, "epoch_boundary")
            self.assertEqual(checkpoint["status"], "epoch_complete")
            self.assertFalse(manifest["full_80_epochs"])
            trainer.after_epoch.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
