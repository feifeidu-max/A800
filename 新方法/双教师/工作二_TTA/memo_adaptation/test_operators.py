"""Five real-PyTorch CPU checks using only synthetic two-view fragments."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

spec = importlib.util.spec_from_file_location("memo_adaptation_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


class Toy(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.proj = nn.Linear(4, 57).to(dtype=dtype)
        self.scale = nn.Parameter(torch.tensor(0.8, dtype=dtype))

    def forward(self, features, view):
        logits = self.proj(features) * self.scale
        mask = torch.zeros_like(logits)
        mask[:, 55 if view == 0 else 54] = -1000000.0
        mask[:, 56] = -1000000.0
        return logits + mask


def fragments(dtype):
    base = torch.tensor([[0.3, -1.0, 0.7, 2.0], [-0.4, 0.1, 1.2, -0.8],
                         [0.8, 0.5, -0.2, 1.1], [1.5, -0.7, 0.4, 0.1]], dtype=dtype)
    indices = [[np.array(x, dtype=np.int64) for x in ((0, 1, 2), (0, 2), (3,))],
               [np.array(x, dtype=np.int64) for x in ((0, 3), (1, 2, 3), (1,))]]
    return [[(idx, base[torch.from_numpy(idx)] + view * 0.25 + fragment * 0.05)
             for fragment, idx in enumerate(indices[view])] for view in range(2)]


def direct_autograd(model, visits, kind):
    sums = []
    for view, group in enumerate(visits):
        total = torch.zeros((4, 57), dtype=torch.float64)
        for index, features in group:
            probability = torch.softmax(model(features, view), dim=-1).to(torch.float64)
            total = total.index_add(0, torch.from_numpy(index), probability)
        sums.append(total)
    probs = [total / total.sum(dim=1, keepdim=True) for total in sums]
    def h(p):
        return -p * torch.log(p + 1e-12)
    if kind == "mean":
        loss = (h(probs[0]).sum() + h(probs[1]).sum()) / 8.0
    else:
        loss = h((probs[0] + probs[1]) / 2.0).sum() / 4.0
    loss.backward()
    grads = [p.grad.detach().clone() for p in model.parameters()]
    values = [total.detach().numpy().copy() for total in sums]
    return float(loss.detach()), grads, values


def replay(model, visits, coefficients, fp32):
    model.zero_grad(set_to_none=True)
    for view, group in enumerate(visits):
        for fragment, (index, features) in enumerate(group):
            logits = model(features, view)
            if fp32:
                raw = torch.from_numpy(index) if fragment == 0 else index
                loss = op.vjp_loss(logits, raw, coefficients[view])
            else:
                fixed = torch.from_numpy(coefficients[view][index]).detach()
                loss = (torch.softmax(logits, dim=-1) * fixed).sum()
            loss.backward()
    return [p.grad.detach().clone() for p in model.parameters()]


class MemoCoreTest(unittest.TestCase):
    def test_view_statistics_positive_mass_and_zero_columns(self):
        u = np.zeros((3, 57), dtype=np.float64)
        u[:, 0] = [1.0, 2.0, 0.2]
        u[:, 1] = [0.0, 1.0, 0.8]
        before = u.copy()
        stats = op.view_statistics(u)
        np.testing.assert_array_equal(u, before)
        np.testing.assert_array_equal(stats["mass"], [1.0, 3.0, 1.0])
        np.testing.assert_allclose(stats["prob"].sum(axis=1), 1.0, rtol=0, atol=1e-15)
        self.assertTrue(np.all(stats["prob"][:, 2:] == 0))
        for invalid in (np.zeros((2, 57), dtype=np.float64),
                        np.ones((2, 57), dtype=np.float32),
                        np.full((2, 57), np.nan, dtype=np.float64),
                        np.full((2, 57), -1.0, dtype=np.float64),
                        np.ones((2, 56), dtype=np.float64)):
            with self.assertRaises(ValueError):
                op.view_statistics(invalid)

    def test_smoothed_coefficients_are_finite_for_zero_columns(self):
        u0 = np.zeros((2, 57), dtype=np.float64)
        u1 = np.zeros((2, 57), dtype=np.float64)
        u0[:, 0], u0[:, 1] = [1.0, 2.0], [0.0, 1.0]
        u1[:, 0], u1[:, 2] = [0.0, 1.0], [3.0, 1.0]
        stats = [op.view_statistics(u) for u in (u0, u1)]
        for kind in ("mean", "marginal"):
            result = op.objective_coefficients(stats[0], stats[1], kind)
            self.assertTrue(np.isfinite(result["loss"]))
            self.assertEqual(result["diagnostics"]["epsilon"], 1e-12)
            self.assertEqual(len(result["coefficients"]), 2)
            for coefficient in result["coefficients"]:
                self.assertEqual(coefficient.dtype, np.float64)
                self.assertEqual(coefficient.shape, (2, 57))
                self.assertTrue(np.isfinite(coefficient).all())
            for p, b in zip((s["prob"] for s in stats), result["coefficients"]):
                np.testing.assert_allclose((p * b).sum(axis=1), 0.0, atol=1e-15)
        with self.assertRaises(ValueError):
            op.objective_coefficients(stats[0], stats[1], "other")

    def test_fp64_direct_autograd_vs_frozen_coefficient_replay(self):
        for kind in ("mean", "marginal"):
            with self.subTest(kind=kind):
                torch.manual_seed(7)
                model = Toy(torch.float64)
                visits = fragments(torch.float64)
                direct_loss, direct_grads, sums = direct_autograd(model, visits, kind)
                result = op.objective_coefficients(*(op.view_statistics(u) for u in sums), kind=kind)
                self.assertAlmostEqual(direct_loss, result["loss"], places=13)
                self.assertTrue(np.all(sums[0][:, 55] == 0.0))
                self.assertTrue(np.all(sums[1][:, 54] == 0.0))
                self.assertTrue(np.all(sums[0][:, 56] == 0.0) and np.all(sums[1][:, 56] == 0.0))
                replay_grads = replay(model, visits, result["coefficients"], fp32=False)
                for direct, repeated in zip(direct_grads, replay_grads):
                    self.assertTrue(torch.isfinite(direct).all() and torch.isfinite(repeated).all())
                    torch.testing.assert_close(direct, repeated, rtol=1e-11, atol=1e-13)

    def test_fp32_softmax_fp64_aggregation_vs_vjp_loss(self):
        for kind in ("mean", "marginal"):
            with self.subTest(kind=kind):
                torch.manual_seed(7)
                model = Toy(torch.float32)
                visits = fragments(torch.float32)
                direct_loss, direct_grads, sums = direct_autograd(model, visits, kind)
                result = op.objective_coefficients(*(op.view_statistics(u) for u in sums), kind=kind)
                self.assertAlmostEqual(direct_loss, result["loss"], places=13)
                replay_grads = replay(model, visits, result["coefficients"], fp32=True)
                for direct, repeated in zip(direct_grads, replay_grads):
                    self.assertTrue(torch.isfinite(direct).all() and torch.isfinite(repeated).all())
                    torch.testing.assert_close(direct, repeated, rtol=2e-5, atol=2e-8)
                self.assertGreater(sum(float(g.norm()) for g in direct_grads), 0.0)
        coeff = np.zeros((4, 57), dtype=np.float64)
        with self.assertRaises(ValueError):
            op.vjp_loss(torch.ones((2, 57), dtype=torch.float64), np.array([0, 1], dtype=np.int64), coeff)
        with self.assertRaises(ValueError):
            op.vjp_loss(torch.ones((2, 57)), np.array([0, 4], dtype=np.int64), coeff)

    def test_proxy_and_three_fresh_adam_rates(self):
        for name in ("snapshot_model", "restore_model", "configure", "norm_module_counts",
                     "entropy_weighted", "state_fingerprint"):
            self.assertIs(getattr(op, name), getattr(op._norm_core, name))
        model = nn.Sequential(nn.BatchNorm1d(3), nn.LayerNorm(3), nn.Linear(3, 2))
        source = op.state_fingerprint(model)
        snapshot = op.snapshot_model(model)
        try:
            _, params = op.configure(model)
            optimizers = [op.make_optimizer(params, lr) for lr in (0.0, 0.0005, 0.001)]
            self.assertEqual([opt.param_groups[0]["lr"] for opt in optimizers], [0.0, 0.0005, 0.001])
            self.assertTrue(all(not opt.state for opt in optimizers))
            self.assertTrue(all(opt.defaults["betas"] == (0.9, 0.999) and
                                opt.defaults["eps"] == 1e-8 and
                                opt.defaults["weight_decay"] == 0.0 for opt in optimizers))
            with self.assertRaises(ValueError):
                op.make_optimizer(params, 0.01)
        finally:
            op.restore_model(model, snapshot)
        self.assertEqual(source, op.state_fingerprint(model))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
