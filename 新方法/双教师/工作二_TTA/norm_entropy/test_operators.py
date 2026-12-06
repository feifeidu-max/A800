"""Minimal real-PyTorch synthetic CPU checks; no source model or data."""
import importlib.util
import unittest
from pathlib import Path

import torch
from torch import nn

spec = importlib.util.spec_from_file_location("norm_entropy_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(3, 4)
        self.bn = nn.BatchNorm1d(4)
        self.ln = nn.LayerNorm(4)
        self.classifier = nn.Linear(4, 3)
        self.base_proto = nn.Parameter(torch.tensor([0.3, -0.2, 0.1]))
        self.register_buffer("nonpersistent", torch.tensor([2.0]), persistent=False)
        self.bn.running_mean.copy_(torch.tensor([0.1, -0.2, 0.3, 0.4]))
        self.bn.running_var.copy_(torch.tensor([1.0, 1.2, 0.8, 1.4]))

    def forward(self, x):
        return self.classifier(self.ln(self.bn(self.conv(x)))) + self.base_proto


def fragments():
    return (torch.tensor([[1.0, 2.0, -0.5], [0.3, -0.4, 0.8], [-1.0, 0.2, 1.5]]),
            torch.tensor([[0.7, -0.2, 0.4], [1.7, 0.1, -0.7], [0.5, 1.1, -1.0]]))


class OperatorsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model = Toy()
        self.model.train()
        self.model.bn.eval()
        self.model.conv.weight.requires_grad_(False)
        self.model.conv.weight.grad = torch.full_like(self.model.conv.weight, 0.125)
        self.model.ln.bias.grad = torch.full_like(self.model.ln.bias, -0.25)

    def test_configure_collects_only_norm_and_requires_running_stats(self):
        snapshot = op.snapshot_model(self.model)
        before = op.state_fingerprint(self.model)
        try:
            names, params = op.configure(self.model)
            self.assertEqual(names, ["bn.weight", "bn.bias", "ln.weight", "ln.bias"])
            self.assertEqual(op.norm_module_counts(self.model), {"BatchNorm1d": 1, "LayerNorm": 1})
            self.assertEqual({id(p) for p in params}, {id(p) for p in self.model.parameters() if p.requires_grad})
            self.assertTrue(all(not m.training for m in self.model.modules()))
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))
            running = self.model.bn.running_mean.clone(), self.model.bn.running_var.clone()
            self.model(fragments()[0])
            self.assertTrue(torch.equal(running[0], self.model.bn.running_mean))
            self.assertTrue(torch.equal(running[1], self.model.bn.running_var))
        finally:
            op.restore_model(self.model, snapshot)
        self.assertEqual(before, op.state_fingerprint(self.model))

        bad_bn = Toy()
        bad_bn.bn.track_running_stats = False
        with self.assertRaisesRegex(ValueError, "running statistics"):
            op.configure(bad_bn)
        bad_bn = Toy()
        bad_bn.bn.running_mean = None
        with self.assertRaisesRegex(ValueError, "running statistics"):
            op.configure(bad_bn)
        shared = Toy()
        shared.conv.bias = shared.bn.bias
        with self.assertRaisesRegex(ValueError, "forbidden owner"):
            op.configure(shared)

    def test_visit_weighted_entropy_and_gradients(self):
        a = torch.tensor([[3.0, -2.0], [4.0, 0.0]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([[0.0, 4.0], [-1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        wa = torch.tensor([1.0 / 3.0, 1.0 / 6.0], dtype=torch.float64)
        wb = torch.tensor([1.0 / 6.0, 1.0 / 3.0], dtype=torch.float64)
        loss = op.entropy_weighted(a, wa) + op.entropy_weighted(b, wb)
        direct = torch.cat([a, b]).log_softmax(1)
        expected = -(torch.cat([wa, wb])[:, None] * direct.exp() * direct).sum()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
        self.assertGreater(float(a.grad.norm() + b.grad.norm()), 0.0)
        # Opposing visits distinguish the objective from aggregated entropy.
        per_visit = -(a.detach().softmax(1)[1] * a.detach().log_softmax(1)[1]).sum()
        per_visit += -(b.detach().softmax(1)[0] * b.detach().log_softmax(1)[0]).sum()
        probability = (a.detach().softmax(1)[1] + b.detach().softmax(1)[0]) / 2
        aggregated = -(probability * probability.log()).sum()
        self.assertGreater(float(aggregated - per_visit / 2), 0.5)
        for bad in (torch.tensor([-0.1, 0.1]), torch.tensor([float("nan"), 0.0]),
                    torch.tensor([0.6, 0.6]), torch.tensor([1, 0])):
            with self.assertRaises(ValueError):
                op.entropy_weighted(a, bad)
        self.assertEqual(float(op.entropy_weighted(a, torch.zeros(2))), 0.0)

    def test_one_adam_step_changes_only_norm_and_restores_source(self):
        snapshot = op.snapshot_model(self.model)
        source = op.state_fingerprint(self.model)
        try:
            names, params = op.configure(self.model)
            initial = op.state_fingerprint(self.model)
            optimizer = op.make_optimizer(params, 0.001)
            self.assertEqual(optimizer.defaults["betas"], (0.9, 0.999))
            self.assertEqual(optimizer.defaults["eps"], 1e-8)
            self.assertEqual(optimizer.defaults["weight_decay"], 0.0)
            for x in fragments():
                op.entropy_weighted(self.model(x), torch.full((3,), 1.0 / 6.0)).backward()
            gradients = [p.grad for p in params if p.grad is not None]
            self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.norm()) for g in gradients), 0.0)
            self.assertTrue(all(p.grad is None for n, p in self.model.named_parameters() if n not in names))
            optimizer.step()
            updated = op.state_fingerprint(self.model)
            self.assertNotEqual(initial["parameters"], updated["parameters"])
            self.assertEqual(initial["non_norm_parameters"], updated["non_norm_parameters"])
            self.assertEqual(initial["buffers"], updated["buffers"])
        finally:
            op.restore_model(self.model, snapshot)
        self.assertEqual(source, op.state_fingerprint(self.model))

    def test_zero_lr_adam_preserves_parameter_bytes_and_restores_source(self):
        snapshot = op.snapshot_model(self.model)
        source = op.state_fingerprint(self.model)
        try:
            _, params = op.configure(self.model)
            initial = op.state_fingerprint(self.model)
            optimizer = op.make_optimizer(params, 0.0)
            for x in fragments():
                op.entropy_weighted(self.model(x), torch.full((3,), 1.0 / 6.0)).backward()
            self.assertGreater(sum(float(p.grad.norm()) for p in params if p.grad is not None), 0.0)
            optimizer.step()
            updated = op.state_fingerprint(self.model)
            self.assertEqual(initial["parameters"], updated["parameters"])
            self.assertEqual(initial["buffers"], updated["buffers"])
            self.assertTrue(optimizer.state)
        finally:
            op.restore_model(self.model, snapshot)
            optimizer = None
        self.assertEqual(source, op.state_fingerprint(self.model))

    def test_exception_finally_restores_all_and_rejects_changed_state_keys(self):
        snapshot = op.snapshot_model(self.model)
        source = op.state_fingerprint(self.model)
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            try:
                op.configure(self.model)
                with torch.no_grad():
                    self.model.bn.weight.add_(3)
                    self.model.bn.running_mean.add_(5)
                    self.model.nonpersistent.add_(7)
                self.model.ln.train()
                self.model.ln.weight.grad = torch.ones_like(self.model.ln.weight)
                raise RuntimeError("synthetic failure")
            finally:
                op.restore_model(self.model, snapshot)
        self.assertEqual(source, op.state_fingerprint(self.model))
        self.model.register_buffer("new_buffer", torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "state_dict keys changed"):
            op.restore_model(self.model, snapshot)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
