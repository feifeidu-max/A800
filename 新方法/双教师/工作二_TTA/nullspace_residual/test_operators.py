"""CPU-only synthetic checks for N16; pass --operators /absolute/operators.py."""
import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--operators", required=True)
args, remaining = parser.parse_known_args()
spec = importlib.util.spec_from_file_location("n16_synthetic_operators", args.operators)
op = importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def assets():
    rng = np.random.default_rng(137)
    raw = dict(base_proto=rng.normal(size=(12, 256)), novel_proto=rng.normal(size=(45, 256)))
    for prefix in ("classifier", "classifier_n"):
        raw[prefix+".0.weight"] = np.eye(256)
        raw[prefix+".2.weight"] = np.eye(256)
        raw[prefix+".4.weight"] = rng.normal(size=(1, 256)) * .5
    return raw


def sample():
    rng = np.random.default_rng(914)
    q = rng.normal(size=(57, 256)); labels = np.arange(57, dtype=np.int64)
    rooms = np.array(["room%d" % (k % 5) for k in range(57)])
    logits = rng.normal(size=(57, 57))*.4
    p = np.exp(logits-logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return q, p, labels, rooms


def initial(q, h, branch="base_null", seed=42):
    scaler, fmap = op.make_scaler_featuremap(q, seed); p, _ = op.make_projection(h, branch, seed)
    return dict(A=np.zeros((16, 256)), **scaler, **{"U": fmap["U"], "P": p},
                branch=branch, seed=seed, head_order=h["order"].cpu().numpy())


class OperatorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = assets(); cls.head = op.prepare_head(cls.raw); cls.q, cls.p0, cls.labels, cls.rooms = sample()

    def test01_npz_head_background_and_freeze(self):
        raw = {k: v.copy() for k, v in self.raw.items()}
        raw["novel_proto"] = np.vstack((np.full((1, 256), 333.), raw["novel_proto"]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"synthetic_head.npz"; np.savez(path, **raw)
            h = op.load_head(path)
        np.testing.assert_allclose(h["V"].numpy(), self.head["V"].numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(h["B"].norm(dim=1).numpy(), 1., atol=3e-16)
        for key in ("weights_base", "weights_novel"):
            self.assertTrue(all(w.dtype == torch.float64 and not w.requires_grad for w in h[key]))
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test02_two_ray_direct_nonorthogonal(self):
        q = torch.as_tensor(np.vstack((self.q[:5], -self.q[:5])), dtype=torch.float64)
        direct = op.head_logits(q, self.head, direct=True); fast = op.head_logits(q, self.head)
        self.assertTrue(torch.allclose(fast, direct, atol=1e-10, rtol=1e-10))
        self.assertLess(op.head_parity(q, self.head), 1e-10)
        self.assertGreater(float((self.head["B"]@self.head["B"].T-torch.eye(12)).abs().max()), .01)

    def test03_projection_rank_deficiency_random_control(self):
        raw = {k: v.copy() for k, v in self.raw.items()}; raw["base_proto"][6:] = raw["base_proto"][:6]
        h = op.prepare_head(raw); pb, diag = op.make_projection(h, "base_null", 42)
        self.assertEqual(diag["rank_B"], 6)
        pr, rd = op.make_projection(h, "random_null", 42)
        self.assertEqual(rd["effective_parameters"], 16*250)
        self.assertAlmostEqual(np.trace(pr), np.trace(pb), places=10)
        np.testing.assert_array_equal(pr, op.make_projection(h, "random_null", 42)[0])
        self.assertLess(np.abs(h["B"].numpy()@pb).max(), 1e-10)
        self.assertGreater(np.abs(h["B"].numpy()@pr).max(), 1e-3)
        self.assertLess(np.abs(pr@pr-pr).max(), 1e-10)

    def test04_train_scaler_and_qr(self):
        scaler, fmap = op.make_scaler_featuremap(self.q, 42)
        np.testing.assert_allclose(scaler["mu"], self.q.mean(0), atol=2e-16)
        self.assertAlmostEqual(float(scaler["s"]), np.sqrt(np.mean((self.q-self.q.mean(0))**2)))
        np.testing.assert_allclose(fmap["U"].T@fmap["U"], np.eye(16), atol=1e-14)
        np.testing.assert_array_equal(fmap["U"], op.make_scaler_featuremap(self.q, 42)[1]["U"])
        self.assertFalse(np.array_equal(fmap["U"], op.make_scaler_featuremap(self.q, 43)[1]["U"]))
        with self.assertRaisesRegex(ValueError, "scale"):
            op.make_scaler_featuremap(np.ones((3, 256)), 42)

    def test05_class_room_point_weights_and_missing(self):
        y = np.concatenate((self.labels, np.repeat([0, 1], [3, 2])))
        rooms = np.concatenate((self.rooms, ["other", "other", "third", "other", "other"]))
        w = op.training_weights(y, rooms); wb = op.training_weights(y, rooms, np.arange(12))
        np.testing.assert_allclose(np.bincount(y, weights=w, minlength=57), np.full(57, 1/57), atol=1e-16)
        np.testing.assert_allclose(np.bincount(y, weights=wb, minlength=57)[:12], np.full(12, 1/12), atol=1e-16)
        self.assertEqual(wb[y >= 12].sum(), 0.)
        self.assertAlmostEqual(w[(y == 0)&(rooms == "other")].sum(), 1/(57*3))
        with self.assertRaisesRegex(ValueError, "missing"):
            op.training_weights(y[y != 56], rooms[y != 56])

    def test06_residual_gradient_and_direct_gradient(self):
        q = torch.tensor(self.q[:3], dtype=torch.float64, requires_grad=True)
        fast = op.head_logits(q, self.head); grad = torch.autograd.grad(fast.square().sum(), q)[0]
        direct = op.head_logits(q, self.head, direct=True); gd = torch.autograd.grad(direct.square().sum(), q)[0]
        self.assertTrue(torch.allclose(grad, gd, atol=1e-10, rtol=1e-10))
        state = initial(self.q, self.head); a = torch.zeros((16, 256), dtype=torch.float64, requires_grad=True)
        z = torch.tanh(((q.detach()-op.tensor(state["mu"]))/op.tensor(state["s"]))@op.tensor(state["U"]))
        p = op.tensor(state["P"]); source = op.tensor(self.p0[:3]); baseline = op.head_logits(q.detach(), self.head)
        def loss(value):
            difference = op.head_logits(q.detach()+op.tensor(state["s"])*z@(value@p), self.head)-baseline
            return -op.anchor_log_probs(source, difference)[torch.arange(3), torch.arange(3)].mean()+.005*(value@p).square().sum()
        ga = torch.autograd.grad(loss(a), a)[0]
        direction = op.tensor(np.random.default_rng(61).normal(size=(16, 256))); direction /= direction.norm()
        eps = 1e-5; numerical = (loss(a.detach()+eps*direction)-loss(a.detach()-eps*direction))/(2*eps)
        self.assertAlmostEqual(float((ga*direction).sum()), float(numerical), places=8)
        self.assertGreater(float(ga.norm()), 0.)
        self.assertTrue(all(w.grad is None for w in self.head["weights_base"]))

    def test07_zero_anchor_source_bytes_not_renormalized(self):
        state = initial(self.q, self.head)
        p0 = self.p0.copy(); p0[:, 0] = 0.; p0 /= p0.sum(1, keepdims=True); p0 *= 1.+5e-7
        result = op.predict(self.q, p0, state, self.head)
        self.assertEqual(result["prob"].tobytes(), p0.tobytes())
        self.assertTrue(result["zero_anchor_exact"])
        self.assertEqual(np.count_nonzero(result["delta"]), 0)
        self.assertEqual(result["base_logit_drift_max"], 0.)

    def test08_zero_support_probability_and_target_failure(self):
        state = initial(self.q, self.head); state["A"] = np.random.default_rng(17).normal(size=(16, 256))*.02
        p0 = self.p0.copy(); p0[:, 3] = 0.; p0 /= p0.sum(1, keepdims=True)
        result = op.predict(self.q, p0, state, self.head)
        self.assertEqual(np.count_nonzero(result["prob"][:, 3]), 0)
        d = result["logit_difference"]; raw = p0*np.exp(d-d.max(1, keepdims=True)); expected = raw/raw.sum(1, keepdims=True)
        np.testing.assert_allclose(result["prob"], expected, atol=2e-16, rtol=1e-13)
        self.assertLess(result["base_logit_drift_max"], 1e-9)
        with self.assertRaisesRegex(ValueError, "p0=0"):
            op.fit_one(self.q, p0, self.labels, self.rooms, self.head, "base_null", 42, "cpu")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            op.predict(self.q*np.nan, p0, state, self.head)

    def test09_class_permutation_and_full_57_base_kl(self):
        perm = np.random.default_rng(12).permutation(57); inverse = np.argsort(perm)
        hp = op.prepare_head(self.raw, class_order=perm)
        q = op.tensor(self.q); difference = op.head_logits(q+.1, self.head)-op.head_logits(q, self.head)
        dp = op.head_logits(q+.1, hp)-op.head_logits(q, hp)
        np.testing.assert_allclose(dp.numpy(), difference.numpy()[:, perm], atol=1e-13)
        def terms(p0, labels, head, diff):
            w = op.tensor(op.training_weights(labels, self.rooms))
            wb = op.tensor(op.training_weights(labels, self.rooms, np.flatnonzero(head["base_mask"].numpy())))
            source = op.tensor(p0); logp = op.anchor_log_probs(source, diff)
            return op.objective(logp, source, torch.as_tensor(labels), w, wb, torch.ones((16, 256))*.001, "base_KL"), logp, wb
        original, logp, wb = terms(self.p0, self.labels, self.head, difference)
        moved, _, _ = terms(self.p0[:, perm], inverse[self.labels], hp, dp)
        np.testing.assert_allclose([float(v) for v in original], [float(v) for v in moved], atol=1e-13)
        manual = (op.tensor(self.p0)*(op.tensor(self.p0).log()-logp)).sum(1)
        self.assertAlmostEqual(float(original[3]), float((wb*manual).sum()), places=14)
        self.assertEqual(np.count_nonzero(wb.numpy()[12:]), 0)
        self.assertAlmostEqual(float(original[0]), float(sum(original[1:])), places=14)

    def test10_fixed_200_adam_two_seeds_four_branches(self):
        reference = {k: v.clone() for k, v in self.head.items() if isinstance(v, torch.Tensor)}
        features = {}; final_result = None
        for seed in (42, 43):
            for branch in op.BRANCHES:
                result = op.fit_one(self.q, self.p0, self.labels, self.rooms, self.head, branch, seed, device="cpu")
                trace, state, diag = result["trace"], result["state"], result["diagnostics"]
                self.assertEqual([row["step"] for row in trace], list(range(201)))
                self.assertEqual(diag["updates"], 200); self.assertEqual(trace[0]["a_norm"], 0.)
                self.assertEqual(state["A"].shape, (16, 256)); self.assertEqual(state["A"].dtype, np.float64)
                self.assertTrue(all(np.isfinite(v) for row in trace for v in row.values()))
                self.assertLess(trace[-1]["loss"], trace[0]["loss"])
                prediction = op.predict(self.q, self.p0, state, self.head)
                independent_ce = -np.log(prediction["prob"][np.arange(57), self.labels]).mean()
                self.assertAlmostEqual(trace[-1]["ce"], independent_ce, places=12)
                self.assertAlmostEqual(trace[-1]["reg"], .005*np.square(state["A"]@state["P"]).sum(), places=12)
                if branch == "base_null": self.assertLess(prediction["base_logit_drift_max"], 1e-9)
                if seed in features: np.testing.assert_array_equal(features[seed], state["U"])
                else: features[seed] = state["U"].copy()
                final_result = result
        self.assertFalse(np.array_equal(features[42], features[43]))
        for k, v in reference.items(): self.assertTrue(torch.equal(self.head[k], v))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"synthetic_state.npz"; np.savez(path, **final_result["state"])
            with np.load(path, allow_pickle=False) as z: restored = {k: z[k] for k in z.files}
            output = op.predict(self.q, self.p0, restored, self.head)
            np.testing.assert_array_equal(output["prob"], op.predict(self.q, self.p0, final_result["state"], self.head)["prob"])


if __name__ == "__main__":
    unittest.main(argv=[__file__]+remaining, verbosity=2)
