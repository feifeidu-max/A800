"""CPU-only tests: python -I -B -X utf8 test_training_holdout_metrics.py."""

import importlib.util
import json
import math
from pathlib import Path
import random
import unittest
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "training_holdout_metrics", HERE / "training_holdout_metrics.py")
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


class InputLogitsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        return {"seg_logits": batch["logits"] * self.scale}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)
        self.bn = torch.nn.BatchNorm1d(3)
        self.dropout = torch.nn.Dropout(0.8)
        self.head = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(0.5))
        self.observed = []

    def forward(self, batch):
        self.observed.append((torch.is_grad_enabled(),
                              [module.training for module in self.modules()],
                              batch["feat"].device,
                              batch["nested"]["tensors"][0].device))
        value = self.dropout(self.bn(self.linear(batch["feat"])))
        return {"seg_logits": self.head(value)}


class RandomCropDataset(Dataset):
    def __init__(self):
        self.crops = []
        self.features = torch.arange(90, dtype=torch.float32).reshape(30, 3) / 30

    def __len__(self):
        return 4

    def __getitem__(self, index):
        draws = (random.randrange(100000), int(np.random.randint(100000)),
                 int(torch.randint(100000, (1,)).item()))
        start = (sum(draws) + index) % 25
        self.crops.append((index, draws, start))
        return {"feat": self.features[start:start + 5].clone(),
                "segment": (torch.arange(start, start + 5) % 2).long(),
                "nested": {"tensors": [torch.tensor([index])], "name": "train"}}


def one_scene_collate(samples):
    return samples[0]


def rng_state(generator=None):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            generator.get_state() if generator is not None else None)


class HoldoutMetricsTests(unittest.TestCase):
    def assert_rng_equal(self, before, after):
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[1][0], after[1][0])
        np.testing.assert_array_equal(before[1][1], after[1][1])
        self.assertEqual(before[1][2:], after[1][2:])
        self.assertTrue(torch.equal(before[2], after[2]))
        if before[3] is None:
            self.assertIsNone(after[3])
        else:
            self.assertTrue(torch.equal(before[3], after[3]))

    def assert_model_state_equal(self, before, model):
        after = model.state_dict()
        self.assertEqual(list(before), list(after))
        for name, value in before.items():
            self.assertTrue(torch.equal(value, after[name]), name)

    def test_novel_predictions_remain_false_negatives_and_ce_uses_all_logits(self):
        logits1 = torch.tensor([[4., 0, 0, 0, 0, 0],
                                [0, 0, 0, 0, 4, 0],
                                [0, 0, 4, 0, 0, 0],
                                [0, 0, 0, 4, 0, 0]])
        logits2 = torch.tensor([[0., 4, 0, 0, 0, 0],
                                [0, 0, 0, 0, 0, 4]])
        loader = [{"segment": torch.tensor([0, 0, 1, -1]), "logits": logits1},
                  {"segment": torch.tensor([-1, -1])},
                  {"segment": torch.tensor([1, 1]), "logits": logits2}]
        model = InputLogitsModel()
        result = metrics.evaluate_training_holdout(model, loader, 6, 4, 17)

        self.assertEqual(result["confusion"], [[1, 0, 0, 0, 1, 0],
                                               [0, 1, 1, 0, 0, 1],
                                               [0, 0, 0, 0, 0, 0],
                                               [0, 0, 0, 0, 0, 0]])
        self.assertEqual(result["per_class_iou"][0], 0.5)
        self.assertAlmostEqual(result["per_class_iou"][1], 1 / 3)
        self.assertEqual(result["per_class_iou"][2:], [0.0, None])
        self.assertAlmostEqual(result["base_miou"], 5 / 18)
        self.assertEqual(result["base_accuracy"], 2 / 5)
        self.assertAlmostEqual(result["base_ce"], math.log(math.exp(4) + 5) - 8 / 5, places=6)
        self.assertEqual((result["valid_points"], result["batches"], model.calls), (5, 3, 2))
        self.assertEqual(result["metric_scope"], "training_domain_base_classes_only")
        self.assertIn("rows=base_ground_truth", result["confusion_layout"])
        json.dumps(result, allow_nan=False)

    def test_replays_crops_and_restores_all_cpu_state_with_real_bn_dropout_model(self):
        dataset = RandomCropDataset()
        generator = torch.Generator().manual_seed(814)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=one_scene_collate, generator=generator)
        model = TinyModel()
        model.train()
        model.bn.eval()
        model.head[1].eval()
        flags = [module.training for module in model.modules()]
        before_model = {name: value.clone() for name, value in model.state_dict().items()}
        before_rng = rng_state(generator)
        result1 = metrics.evaluate_training_holdout(model, loader, 4, 2, 109)
        crops1 = list(dataset.crops)
        self.assert_rng_equal(before_rng, rng_state(generator))
        self.assert_model_state_equal(before_model, model)
        self.assertEqual(flags, [module.training for module in model.modules()])
        self.assertEqual(len(model.observed), 4)
        for grad_enabled, module_flags, feature_device, nested_device in model.observed:
            self.assertFalse(grad_enabled)
            self.assertFalse(any(module_flags))
            self.assertEqual(feature_device, next(model.parameters()).device)
            self.assertEqual(nested_device, next(model.parameters()).device)

        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, generator=generator)
        changed_rng = rng_state(generator)
        dataset.crops.clear()
        result2 = metrics.evaluate_training_holdout(model, loader, 4, 2, 109)
        self.assertEqual(crops1, dataset.crops)
        self.assertEqual(result1, result2)
        self.assert_rng_equal(changed_rng, rng_state(generator))
        self.assert_model_state_equal(before_model, model)
        self.assertEqual(flags, [module.training for module in model.modules()])

        dataset.crops.clear()
        metrics.evaluate_training_holdout(model, loader, 4, 2, 110)
        self.assertNotEqual(crops1, dataset.crops)
        self.assert_rng_equal(changed_rng, rng_state(generator))

    def test_invalid_gt_ids_are_rejected_before_model_forward(self):
        for segment in (torch.tensor([0, 2]), torch.tensor([-2, 0]),
                        torch.tensor([999]), torch.tensor([0., 1.]),
                        torch.tensor([True, False])):
            with self.subTest(segment=segment):
                model = InputLogitsModel()
                with self.assertRaises(ValueError):
                    metrics.evaluate_training_holdout(
                        model, [{"segment": segment}], 4, 2, 21)
                self.assertEqual(model.calls, 0)

    def test_only_entirely_ignored_or_empty_holdout_is_rejected(self):
        for loader in ([], [{"segment": torch.tensor([-1, -1])}],
                       [{"segment": torch.tensor([], dtype=torch.long)}]):
            with self.subTest(loader=loader):
                model = InputLogitsModel()
                with self.assertRaisesRegex(ValueError, "no valid base-class points"):
                    metrics.evaluate_training_holdout(model, loader, 4, 2, 21)
                self.assertEqual(model.calls, 0)

    def test_invalid_outputs_and_nonfinite_valid_logits_are_rejected(self):
        class RawLogitsModel(InputLogitsModel):
            def forward(self, batch):
                return {"seg_logits": batch["logits"]}

        segment = torch.tensor([0, -1])
        for logits in (torch.ones(1, 4), torch.ones(2, 3),
                       torch.ones(2, 4, dtype=torch.int64),
                       torch.tensor([[float("nan"), 1, 2, 3], [1., 2, 3, 4]])):
            with self.subTest(logits=logits):
                with self.assertRaises(ValueError):
                    metrics.evaluate_training_holdout(
                        RawLogitsModel(), [{"segment": segment, "logits": logits}], 4, 2, 9)
        result = metrics.evaluate_training_holdout(
            InputLogitsModel(), [{"segment": segment,
                                  "logits": torch.tensor([[4., 0, 0, 0],
                                                          [float("nan"), 0, 0, 0]])}], 4, 2, 9)
        self.assertEqual(result["valid_points"], 1)
        self.assertEqual(result["base_accuracy"], 1.0)

    def test_exception_restores_rng_module_flags_and_mutated_persistent_state(self):
        class MutatingModel(TinyModel):
            def forward(self, batch):
                self.linear.weight.add_(2)
                self.bn.running_mean.add_(3)
                self.bn.num_batches_tracked.add_(1)
                self.dropout.train()
                random.random()
                np.random.random()
                torch.rand(1)
                raise RuntimeError("forward failed")

        dataset = RandomCropDataset()
        generator = torch.Generator().manual_seed(93)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=one_scene_collate, generator=generator)
        model = MutatingModel()
        model.train()
        model.bn.eval()
        flags = [module.training for module in model.modules()]
        state = {name: value.clone() for name, value in model.state_dict().items()}
        before_rng = rng_state(generator)
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            metrics.evaluate_training_holdout(model, loader, 4, 2, 5)
        self.assert_rng_equal(before_rng, rng_state(generator))
        self.assert_model_state_equal(state, model)
        self.assertEqual(flags, [module.training for module in model.modules()])

    def test_loader_exception_restores_state(self):
        class FailingDataset(RandomCropDataset):
            def __getitem__(self, index):
                if index == 1:
                    random.random()
                    np.random.random()
                    torch.rand(1)
                    raise RuntimeError("loader failed")
                return super().__getitem__(index)

        generator = torch.Generator().manual_seed(88)
        loader = DataLoader(FailingDataset(), batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=one_scene_collate, generator=generator)
        model = TinyModel()
        flags = [module.training for module in model.modules()]
        state = {name: value.clone() for name, value in model.state_dict().items()}
        before_rng = rng_state(generator)
        with self.assertRaisesRegex(RuntimeError, "loader failed"):
            metrics.evaluate_training_holdout(model, loader, 4, 2, 55)
        self.assert_rng_equal(before_rng, rng_state(generator))
        self.assert_model_state_equal(state, model)
        self.assertEqual(flags, [module.training for module in model.modules()])

    def test_uninitialized_cuda_is_never_probed_or_seeded(self):
        batch = {"segment": torch.tensor([0]), "logits": torch.tensor([[3., 1., 0.]])}
        with mock.patch.object(torch.cuda, "is_initialized", return_value=False), \
             mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA probe")), \
             mock.patch.object(torch.cuda, "get_rng_state_all", side_effect=AssertionError("CUDA state")), \
             mock.patch.object(torch.cuda, "manual_seed_all", side_effect=AssertionError("CUDA seed")), \
             mock.patch.object(torch.cuda, "set_rng_state_all", side_effect=AssertionError("CUDA restore")):
            result = metrics.evaluate_training_holdout(InputLogitsModel(), [batch], 3, 2, 123)
        self.assertEqual(result["base_accuracy"], 1.0)

    def test_initialized_cuda_rng_is_seeded_and_restored_on_failure(self):
        events = []
        saved = [torch.tensor([8, 4, 2], dtype=torch.uint8)]

        class FailingModel(InputLogitsModel):
            def forward(self, batch):
                raise RuntimeError("expected failure")

        batch = {"segment": torch.tensor([0]), "logits": torch.tensor([[1., 0., 0.]])}
        with mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
             mock.patch.object(torch.cuda, "get_rng_state_all", side_effect=lambda: saved), \
             mock.patch.object(torch.cuda, "manual_seed_all", side_effect=lambda seed: events.append(("seed", seed))), \
             mock.patch.object(torch.cuda, "set_rng_state_all", side_effect=lambda state: events.append(("restore", state))):
            with self.assertRaisesRegex(RuntimeError, "expected failure"):
                metrics.evaluate_training_holdout(FailingModel(), [batch], 3, 2, 45)
        self.assertEqual(events[0], ("seed", 45))
        self.assertEqual(events[1][0], "restore")
        self.assertTrue(torch.equal(events[1][1][0], saved[0]))

    def test_state_restoration_is_bit_exact_without_reloading_unchanged_nan(self):
        batch = {"segment": torch.tensor([0]), "logits": torch.tensor([[3., 1., 0.]])}
        unchanged = InputLogitsModel()
        unchanged.register_buffer("nan_buffer", torch.tensor([float("nan")]))
        with mock.patch.object(unchanged, "load_state_dict", wraps=unchanged.load_state_dict) as load:
            metrics.evaluate_training_holdout(unchanged, [batch], 3, 2, 5)
            load.assert_not_called()

        class SignedZeroModel(InputLogitsModel):
            def __init__(self):
                super().__init__()
                self.scale.data.zero_()

            def forward(self, value):
                self.scale.copy_(torch.tensor(-0.0))
                return {"seg_logits": value["logits"]}

        changed = SignedZeroModel()
        self.assertFalse(torch.signbit(changed.scale).item())
        metrics.evaluate_training_holdout(changed, [batch], 3, 2, 5)
        self.assertFalse(torch.signbit(changed.scale).item())

    def test_invalid_configuration_is_rejected(self):
        for classes, base, seed in ((0, 1, 0), (3, 0, 0), (3, 4, 0),
                                    (3, 1, 1.5), (True, 1, 0)):
            with self.subTest(classes=classes, base=base, seed=seed):
                with self.assertRaises((ValueError, TypeError)):
                    metrics.evaluate_training_holdout(InputLogitsModel(), [], classes, base, seed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
