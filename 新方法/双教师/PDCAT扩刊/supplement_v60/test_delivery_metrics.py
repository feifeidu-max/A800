"""CPU regression tests for the independent v60 delivery metrics module."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from delivery_metrics import replay_original_weighting, summarize_delivery


def reference_v60(logits, target, pseudo, conf, anchor, class_weights, ids,
                  omega=0.4, alpha=3, tau=0.6):
    """Small independent transcription of the published weighting branch."""
    valid = target != -1
    weight = None
    if conf is not None and anchor is not None:
        ac = conf.float().reshape(-1)
        am = anchor.bool().reshape(-1)
        if ac.numel() == target.numel():
            aw = torch.ones_like(target, dtype=torch.float32)
            valid_anchor = am & valid
            if valid_anchor.any():
                conf_vals = ac[valid_anchor]
                if conf_vals.max() > 1e-6:
                    w = 1.0 + alpha * (conf_vals - tau)
                    aw[valid_anchor] = torch.clamp(w, 0.3, 3.0)
            if class_weights is not None:
                cw = torch.ones_like(aw)
                if valid.any():
                    cw[valid] = class_weights[target[valid].clamp(0, 56)]
                weight = aw * cw
            else:
                weight = aw
            if ids and bool(pseudo.any()):
                noisy = pseudo & torch.isin(target, torch.tensor(ids, device=target.device))
                if bool(noisy.any()):
                    weight[noisy] = omega
            if valid.any():
                mean_w = weight[valid].mean()
                if mean_w > 1e-6:
                    weight = weight / mean_w
    if valid.any():
        if weight is None:
            loss = F.cross_entropy(logits, target, ignore_index=-1)
            weight = torch.ones_like(target, dtype=torch.float32)
        else:
            log_probs = F.log_softmax(logits, dim=1)
            masked = torch.where(valid, target.clone(), torch.zeros_like(target))
            masked = torch.clamp(masked, 0, logits.size(1) - 1)
            nll = -log_probs[torch.arange(logits.size(0)), masked]
            nll = nll * valid.float()
            nll = nll * weight
            loss = nll[valid].mean()
    else:
        loss = torch.tensor(0.0, device=logits.device)
        if weight is None:
            weight = torch.ones_like(target, dtype=torch.float32)
    return loss, torch.where(valid, weight, torch.zeros_like(weight))


class DeliveryMetricsTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator(device="cpu").manual_seed(428)

    def make_case(self, k=30):
        logits = torch.randn(9, k, generator=self.generator, dtype=torch.float64)
        input_segment = torch.tensor([1, 2, 12, 13, 14, -1, -1, 15, 0])
        target = torch.tensor([1, 3, 12, 13, 14, 20, -1, 15, -1])
        pseudo = torch.tensor([0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.bool)
        native = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1, 1])
        anchor = torch.tensor([1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.bool)
        conf = torch.tensor([0.9, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0])
        class_weights = torch.linspace(1.0, 3.0, k)
        return logits, input_segment, target, pseudo, native, conf, anchor, class_weights

    def test_mixed_sources_loss_conservation_and_diagnostics(self):
        for k in (30, 57):
            with self.subTest(classes=k):
                logits, segment, target, pseudo, native, conf, anchor, cw = self.make_case(k)
                summary, loss = summarize_delivery(
                    logits, segment, target, pseudo, native, conf, anchor, cw, (20,))
                self.assertEqual(summary["counts"], {
                    "total_points": 9, "valid_points": 7, "ignored_unknown": 2,
                    "base_native": 2, "support": 2, "anchor": 1,
                    "pseudo": 1, "other_supervised": 1, "unknown_origin": 0,
                })
                self.assertEqual(summary["diagnostics"]["native_valid_labels_changed"], 2)
                self.assertEqual(summary["diagnostics"]["native_valid_labels_reassigned"], 1)
                self.assertEqual(summary["diagnostics"]["native_valid_labels_removed"], 1)
                self.assertEqual(summary["diagnostics"]["anchor_flag_on_base_input"], 1)
                self.assertIn("not_identity_verified", summary["attribution_basis"])
                sources = summary["sources"].values()
                weighted_total = sum(x["weighted_CE_contribution"] for x in sources)
                unweighted_total = sum(x["unweighted_CE_contribution"] for x in sources)
                weight_total = sum(x["weight_sum"] for x in sources)
                self.assertAlmostEqual(weighted_total, loss.item(), places=12)
                self.assertAlmostEqual(unweighted_total,
                                       F.cross_entropy(logits, target, ignore_index=-1).item(),
                                       places=12)
                self.assertAlmostEqual(weight_total, 7.0, places=5)
                json.dumps(summary, allow_nan=False)
                expected_loss, expected_weights = reference_v60(
                    logits, target, pseudo, conf, anchor, cw, (20,))
                actual_loss, weights, flags = replay_original_weighting(
                    logits, target, pseudo, conf, anchor, cw, (20,))
                torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
                torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
                self.assertEqual(flags["weight_path"], "weighted")
                self.assertEqual(flags["noise_override_count"], 1)

    def test_original_fallback_and_zero_confidence(self):
        logits, _, target, pseudo, _, conf, anchor, cw = self.make_case()
        for case_conf, case_anchor, path in (
            (None, anchor, "fallback_missing_anchor_conf"),
            (conf, None, "fallback_missing_anchor_mask"),
            (None, None, "fallback_missing_anchor_conf_and_mask"),
            (conf[:-1], anchor, "fallback_anchor_conf_length_mismatch"),
        ):
            with self.subTest(path=path):
                loss, weights, flags = replay_original_weighting(
                    logits, target, pseudo, case_conf, case_anchor, cw, (20,))
                self.assertEqual(flags["weight_path"], path)
                self.assertFalse(flags["class_weight_applied"])
                self.assertEqual(flags["noise_override_count"], 0)
                self.assertIsNone(flags["mean_raw_valid"])
                torch.testing.assert_close(loss, F.cross_entropy(logits, target, ignore_index=-1),
                                           rtol=0, atol=0)
                torch.testing.assert_close(weights, (target != -1).float(), rtol=0, atol=0)
                # An unused, short class-weight vector must not block fallback.
                short_loss, _, _ = replay_original_weighting(
                    logits, target, pseudo, case_conf, case_anchor, cw[:1], (20,))
                torch.testing.assert_close(short_loss, loss, rtol=0, atol=0)
        zero = torch.zeros_like(conf)
        loss, weights, flags = replay_original_weighting(
            logits, target, pseudo, zero, anchor, cw, (20,))
        expected_loss, expected_weights = reference_v60(
            logits, target, pseudo, zero, anchor, cw, (20,))
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        self.assertEqual(flags["anchor_weight_status"], "all_zero_or_below_threshold")
        self.assertTrue(flags["class_weight_applied"])
        self.assertEqual(flags["noise_override_count"], 1)
        self.assertFalse(torch.equal(weights, (target != -1).float()))

    def test_noise_override_is_replacement_not_multiplication(self):
        logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [1.0, 2.0]])
        target = torch.tensor([0, 1, -1])
        pseudo = torch.tensor([False, True, False])
        conf = torch.tensor([0.9, 0.9, 0.0])
        anchor = torch.tensor([True, True, False])
        cw = torch.tensor([2.0, 5.0])
        loss, weights, flags = replay_original_weighting(
            logits, target, pseudo, conf, anchor, cw, (1,), 0.4)
        raw0 = (1.0 + 3.0 * (conf[0] - 0.6)) * cw[0]
        mean = (raw0 + 0.4) / 2.0
        expected = torch.stack((raw0 / mean, torch.tensor(0.4) / mean, torch.tensor(0.0)))
        torch.testing.assert_close(weights, expected, rtol=0, atol=0)
        self.assertAlmostEqual(flags["mean_raw_valid"], mean.item(), places=6)
        expected_loss, _ = reference_v60(logits, target, pseudo, conf, anchor, cw, (1,))
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)

    def test_misaligned_anchor_attribution_is_unavailable(self):
        logits, segment, target, pseudo, native, conf, anchor, cw = self.make_case()
        # The original falls back before it ever uses the mismatched mask.
        for wrong_anchor in (anchor[:-1], None):
            summary, loss = summarize_delivery(
                logits, segment, target, pseudo, native, conf[:-1], wrong_anchor, cw, (20,))
            self.assertEqual(summary["anchor_attribution"], "unavailable")
            self.assertIsNone(summary["counts"]["anchor"])
            self.assertIsNone(summary["counts"]["support"])
            self.assertEqual(summary["counts"]["unknown_origin"], 4)
            self.assertIsNone(summary["diagnostics"]["anchor_flag_on_base_input"])
            total = sum(s["weighted_CE_contribution"] for s in summary["sources"].values()
                        if s["available"])
            self.assertAlmostEqual(total, loss.item(), places=12)
        with self.assertRaisesRegex(ValueError, "anchor_mask length"):
            replay_original_weighting(logits, target, pseudo, conf, anchor[:-1], cw, (20,))
        with self.assertRaisesRegex(ValueError, "anchor_mask length"):
            summarize_delivery(logits, segment, target, pseudo, native, conf, anchor[:-1], cw, (20,))

    def test_no_mutation_no_rng_change_no_parameter_grad_change(self):
        logits, segment, target, pseudo, native, conf, anchor, cw = self.make_case()
        parameter = torch.nn.Parameter(logits.clone())
        parameter.grad = torch.full_like(parameter, 0.125)
        inputs = [parameter, segment, target, pseudo, native, conf, anchor, cw]
        snapshots = [x.detach().clone() for x in inputs]
        original_grad = parameter.grad.clone()
        rng = torch.random.get_rng_state().clone()
        summary, loss = summarize_delivery(
            parameter, segment, target, pseudo, native, conf, anchor, cw, (20,))
        self.assertTrue(loss.requires_grad)
        grad, = torch.autograd.grad(loss, (parameter,), retain_graph=True, allow_unused=True)
        self.assertIsNotNone(grad)
        self.assertGreater(grad.norm().item(), 0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(torch.equal(parameter.grad, original_grad))
        for before, after in zip(snapshots, inputs):
            torch.testing.assert_close(before, after.detach(), rtol=0, atol=0)
        self.assertEqual(summary["counts"]["valid_points"], 7)

    def test_empty_supervision_matches_original(self):
        logits = torch.ones(3, 30, requires_grad=True)
        target = torch.full((3,), -1, dtype=torch.long)
        pseudo = torch.zeros(3, dtype=torch.bool)
        native = torch.ones(3, dtype=torch.bool)
        conf = torch.zeros(3)
        anchor = torch.zeros(3, dtype=torch.bool)
        summary, loss = summarize_delivery(logits, target, target, pseudo, native,
                                           conf, anchor, torch.empty(0))
        self.assertEqual(loss.item(), 0.0)
        self.assertFalse(loss.requires_grad)  # Original constructs a fresh scalar.
        self.assertEqual(summary["counts"]["valid_points"], 0)
        self.assertIsNone(summary["weight_flags"]["mean_raw_valid"])
        self.assertEqual(sum(s["weighted_CE_contribution"] for s in summary["sources"].values()), 0)
        json.dumps(summary, allow_nan=False)

    def test_mean_normalization_is_conditional(self):
        logits = torch.zeros(3, 2)
        target = torch.tensor([0, 1, -1])
        pseudo = torch.tensor([True, True, False])
        conf = torch.zeros(3)
        anchor = torch.zeros(3, dtype=torch.bool)
        # A zero mean skips division in the original, instead of manufacturing 1s.
        loss, weights, flags = replay_original_weighting(
            logits, target, pseudo, conf, anchor, torch.zeros(2))
        self.assertEqual(flags["mean_raw_valid"], 0.0)
        self.assertFalse(flags["mean_normalization_applied"])
        self.assertTrue(torch.equal(weights, torch.zeros(3)))
        self.assertEqual(loss.item(), 0.0)

    def test_invalid_shapes_ids_and_dtypes_raise(self):
        logits, segment, target, pseudo, native, conf, anchor, cw = self.make_case()
        cases = [
            lambda: replay_original_weighting(logits.reshape(-1), target, pseudo),
            lambda: replay_original_weighting(logits, target[:-1], pseudo),
            lambda: replay_original_weighting(logits, target, pseudo[:-1]),
            lambda: replay_original_weighting(logits, target.int(), pseudo),
            lambda: replay_original_weighting(logits, target, pseudo.int()),
            lambda: replay_original_weighting(logits, target - 1, pseudo),
            lambda: replay_original_weighting(logits, torch.full_like(target, 30), pseudo),
            lambda: replay_original_weighting(logits, target, pseudo, conf, anchor, cw[:3]),
            lambda: replay_original_weighting(logits, target, pseudo, conf, anchor, cw[None, :]),
            lambda: replay_original_weighting(logits, target, pseudo, conf, anchor, cw, (30,)),
            lambda: replay_original_weighting(logits, target, pseudo, conf, anchor, cw, (-1,)),
            lambda: replay_original_weighting(logits, target, pseudo, conf, anchor, cw, (1.5,)),
            lambda: summarize_delivery(logits, segment[:-1], target, pseudo, native),
            lambda: summarize_delivery(logits, segment, target, pseudo, native[:-1]),
            lambda: summarize_delivery(logits, segment + 31, target, pseudo, native),
            lambda: summarize_delivery(logits, segment, target, pseudo, native + 2),
        ]
        for index, call in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises((ValueError, TypeError)):
                    call()

    def test_unsigned_input_segment_compares_without_wraparound(self):
        logits = torch.zeros(3, 30)
        segment = torch.tensor([0, 12, 29], dtype=torch.uint8)
        target = segment.long()
        pseudo = torch.zeros(3, dtype=torch.bool)
        native = torch.tensor([1, 0, 0], dtype=torch.uint8)
        anchor = torch.tensor([0, 1, 0], dtype=torch.uint8)
        summary, _ = summarize_delivery(logits, segment, target, pseudo, native,
                                        torch.ones(3), anchor)
        self.assertEqual(summary["counts"]["base_native"], 1)
        self.assertEqual(summary["counts"]["anchor"], 1)
        self.assertEqual(summary["counts"]["support"], 1)
        self.assertEqual(segment.dtype, torch.uint8)

    def test_full_class_range_against_original_branch(self):
        for k in (30, 57):
            with self.subTest(classes=k):
                n = 73
                logits = torch.randn(n, k, generator=self.generator)
                target = torch.randint(-1, k, (n,), generator=self.generator)
                target[:3] = torch.tensor([-1, 0, k - 1])
                pseudo = torch.rand(n, generator=self.generator) > 0.6
                anchor = torch.rand(n, generator=self.generator) > 0.5
                conf = torch.rand(n, generator=self.generator).reshape(1, n)
                # Exercise both clamping boundaries as well as reshape(-1).
                conf[0, 1] = -2.0
                conf[0, 2] = 4.0
                anchor[1:3] = True
                cw = 0.1 + 3.0 * torch.rand(k, generator=self.generator)
                for case_cw in (cw, None):
                    loss, weights, flags = replay_original_weighting(
                        logits, target, pseudo, conf, anchor.reshape(n, 1),
                        case_cw, (0, k - 1))
                    reference_loss, reference_weights = reference_v60(
                        logits, target, pseudo, conf, anchor, case_cw, (0, k - 1))
                    torch.testing.assert_close(loss, reference_loss, rtol=0, atol=0)
                    torch.testing.assert_close(weights, reference_weights, rtol=0, atol=0)
                    self.assertAlmostEqual(weights.sum().item(), (target != -1).sum().item(),
                                           places=4)
                    self.assertEqual(flags["weight_path"], "weighted")

    def test_exact_original_57_cap_with_more_classes(self):
        logits = torch.zeros(2, 60)
        target = torch.tensor([58, 0])
        pseudo = torch.zeros(2, dtype=torch.bool)
        conf = torch.zeros(2)
        anchor = torch.zeros(2, dtype=torch.bool)
        cw = torch.arange(1, 58, dtype=torch.float32)
        loss, weights, flags = replay_original_weighting(logits, target, pseudo, conf, anchor, cw)
        expected_loss, expected_weights = reference_v60(logits, target, pseudo, conf, anchor, cw, ())
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        self.assertAlmostEqual(flags["mean_raw_valid"], 29.0)


if __name__ == "__main__":
    unittest.main()
