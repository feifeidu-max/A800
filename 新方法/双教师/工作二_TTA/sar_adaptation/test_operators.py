"""Five real-PyTorch CPU tests for fixed reliable entropy and SAM operators."""
import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

spec = importlib.util.spec_from_file_location("sar_adaptation_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def model_and_fragments():
    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.LayerNorm(4), nn.Linear(4, 3))
    x = (torch.tensor([[0.1, 0.4, 1.0], [0.6, -0.2, 0.8], [-0.7, 0.9, 0.3]]),
         torch.tensor([[0.8, 0.5, -1.2]]),
         torch.tensor([[1.1, -0.2, 0.1], [-0.4, 0.3, 0.7]]))
    weights = [np.array([0.125, 0.0625, 0.25], dtype=np.float64),
               np.array([0.0625], dtype=np.float64),
               np.array([0.25, 0.25], dtype=np.float64)]
    return model, x, weights


def exact(tensor):
    return tensor.detach().cpu().contiguous().numpy().tobytes()


class SarOperatorsTest(unittest.TestCase):
    def test_global_masked_entropy_matches_direct_autograd(self):
        model, fragments, weights = model_and_fragments()
        _, params = op.configure(model)
        masks = [np.array([True, False, True]), np.array([True]), np.array([False, True])]
        mass = op.selected_mass(weights, masks)
        self.assertEqual(mass, 0.6875)
        logits = [model(x) for x in fragments]
        for item in logits:
            values = op.entropy_values(item)
            self.assertEqual(values.dtype, torch.float32)
            self.assertTrue(torch.isfinite(values).all())
        joined = torch.cat(logits)
        lp = torch.log_softmax(joined, dim=1)
        all_weights = torch.from_numpy(np.concatenate(weights))
        all_mask = torch.from_numpy(np.concatenate(masks))
        direct = ((-(lp.exp() * lp).sum(1)) * all_weights * all_mask).sum() / mass
        direct.backward()
        direct_grads = [p.grad.clone() if p.grad is not None else None for p in params]
        model.zero_grad(set_to_none=True)
        losses = []
        for index, (x, weight, mask) in enumerate(zip(fragments, weights, masks)):
            w = torch.tensor(weight, dtype=torch.float32) if index == 1 else weight
            m = torch.tensor(mask) if index == 1 else mask
            loss = op.masked_entropy(model(x), w, m, mass)
            losses.append(float(loss.detach()))
            loss.backward()
        self.assertAlmostEqual(sum(losses), float(direct.detach()), places=7)
        for parameter, expected in zip(params, direct_grads):
            if expected is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, expected, rtol=2e-6, atol=2e-7)
        fragment_mean_sum = sum(float(op.masked_entropy(model(x), w, m, op.selected_mass([w], [m])).detach())
                                for x, w, m in zip(fragments, weights, masks))
        self.assertGreater(abs(fragment_mean_sum - float(direct.detach())), 0.1)

    def test_two_pass_masks_use_distinct_global_masses(self):
        weights = [np.array([0.1, 0.15, 0.2], dtype=np.float64),
                   np.array([0.05, 0.2, 0.3], dtype=np.float64)]
        e1 = [torch.tensor([1.0, 1.8, 0.3]), torch.tensor([0.2, 2.0, 1.5])]
        e2 = [torch.tensor([1.9, 0.3, 0.2]), torch.tensor([0.4, 0.1, 2.1])]
        threshold = 0.4 * math.log(57)
        m1 = [(value < threshold).numpy() for value in e1]
        m2 = [a & (value < threshold).numpy() for a, value in zip(m1, e2)]
        self.assertAlmostEqual(op.selected_mass(weights, m1), 0.65, places=15)
        self.assertAlmostEqual(op.selected_mass(weights, m2), 0.25, places=15)
        self.assertTrue(all(np.all(~second | first) for first, second in zip(m1, m2)))
        self.assertFalse(m2[0][1])

    def test_sam_restores_exact_values_preserving_second_gradient(self):
        model, fragments, weights = model_and_fragments()
        snapshot = op.snapshot_model(model)
        source = op.state_fingerprint(model)
        try:
            _, params = op.configure(model)
            optimizer = op.make_sgd(params)
            for x, w in zip(fragments, weights):
                op.masked_entropy(model(x), w, np.ones(len(w), dtype=bool), 1.0).backward()
            before = [exact(p) for p in params]
            first = [None if p.grad is None else p.grad.clone() for p in params]
            perturbation = op.perturb(params)
            self.assertFalse(perturbation["diagnostics"]["skipped"])
            self.assertGreater(perturbation["diagnostics"]["grad_norm"], 0.0)
            self.assertAlmostEqual(perturbation["diagnostics"]["actual_perturb"], 0.05, places=6)
            self.assertTrue(any(exact(p) != original for p, original in zip(params, before)))
            self.assertTrue(all(g is None or torch.equal(p.grad, g) for p, g in zip(params, first)))
            optimizer.zero_grad(set_to_none=True)
            for x, w in zip(fragments, weights):
                op.masked_entropy(model(x), w, np.ones(len(w), dtype=bool), 1.0).backward()
            second = [None if p.grad is None else p.grad.clone() for p in params]
            op.restore_perturb(params, perturbation["saved"])
            self.assertEqual(before, [exact(p) for p in params])
            self.assertTrue(all((p.grad is None if g is None else torch.equal(p.grad, g))
                                for p, g in zip(params, second)))
            self.assertTrue(any(a is not None and b is not None and not torch.equal(a, b)
                                for a, b in zip(first, second)))
            optimizer.step()
            self.assertTrue(any(exact(p) != original for p, original in zip(params, before)))
        finally:
            op.restore_model(model, snapshot)
        self.assertEqual(source, op.state_fingerprint(model))

    def test_empty_and_zero_norm_skip_vs_nonfinite_error(self):
        model, fragments, weights = model_and_fragments()
        _, params = op.configure(model)
        masks = [np.zeros(len(w), dtype=bool) for w in weights]
        self.assertEqual(op.selected_mass(weights, masks), 0.0)
        with self.assertRaisesRegex(ValueError, "mass"):
            op.masked_entropy(model(fragments[0]), weights[0], masks[0], 0.0)
        with self.assertRaises(ValueError):
            op.selected_mass(weights, masks[:-1])
        before = [exact(p) for p in params]
        result = op.perturb(params, [torch.zeros_like(p) for p in params])
        self.assertTrue(result["diagnostics"]["skipped"])
        self.assertEqual(result["diagnostics"]["grad_norm"], 0.0)
        self.assertEqual(before, [exact(p) for p in params])
        grads = [torch.zeros_like(p) for p in params]
        grads[0].view(-1)[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            op.perturb(params, grads)
        self.assertEqual(before, [exact(p) for p in params])

    def test_fresh_sgd_and_exception_finally_restoration(self):
        model, _, _ = model_and_fragments()
        _, params = op.configure(model)
        first = op.make_sgd(params)
        second = op.make_sgd(params)
        self.assertIsNot(first, second)
        self.assertFalse(first.state)
        self.assertFalse(second.state)
        self.assertEqual(first.defaults["lr"], 0.001)
        self.assertEqual(first.defaults["momentum"], 0.9)
        self.assertEqual(first.defaults["dampening"], 0.0)
        self.assertEqual(first.defaults["weight_decay"], 0.0)
        self.assertFalse(first.defaults["nesterov"])
        for lr in (0.0, 0.0005, 0.001):
            self.assertEqual(op.make_optimizer(params, lr).param_groups[0]["lr"], lr)
        before = [exact(p) for p in params]
        grads = [torch.ones_like(p) for p in params]
        result = op.perturb(params, grads)
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            try:
                for parameter in params:
                    parameter.grad = torch.full_like(parameter, 0.25)
                raise RuntimeError("synthetic failure")
            finally:
                op.restore_perturb(params, result["saved"])
        self.assertEqual(before, [exact(p) for p in params])
        self.assertTrue(all(torch.equal(p.grad, torch.full_like(p, 0.25)) for p in params))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
