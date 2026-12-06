"""Synthetic CPU checks; --operators names the isolated self-written core file."""
import argparse
import importlib.util
import inspect
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

parser = argparse.ArgumentParser(); parser.add_argument("--operators", required=True)
args, remaining = parser.parse_known_args()
spec = importlib.util.spec_from_file_location("n17_synthetic_operators", args.operators)
op = importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
torch.set_num_threads(4); torch.set_num_interop_threads(1)


def sample(one_room=False):
    rng = np.random.default_rng(731); x = []; y = []; room = []
    for c in range(57):
        for r in range(1 if one_room else 2):
            count = 3+r
            a = rng.normal(size=(count, 256))*.3+(c%7)*.03+r*.15
            x.append(a); y.extend([c]*count); room.extend(["room%d" % r]*count)
    x = np.concatenate(x); y = np.asarray(y); room = np.asarray(room)
    rows = np.arange(len(y), dtype=np.int64)*3+17
    order = rng.permutation(len(x))
    return x[order], y[order], room[order], rows[order]


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.rooms, cls.rows = sample()
        cls.stats = op.prepare_stats(cls.x, cls.y, cls.rooms, cls.rows)
        cls.models = op.fit_models(cls.stats, device="cpu")
        cls.query = np.random.default_rng(517).normal(size=(4, 256))

    def test01_class_room_weights_tau_and_full_mixture(self):
        s = self.stats; c = 0; selected = self.y==c
        group = s["real_class"]==c; mu = s["real_mean"][group].mean(0)
        expected = np.zeros((256, 256)); raw = expected.copy()
        for r in np.unique(self.rooms[selected]):
            x = self.x[selected&(self.rooms==r)]; centered = x-mu
            expected += centered.T@centered/len(x)/2
            raw += x.T@x/len(x)/2
        np.testing.assert_allclose(s["class_cov"][c], expected, atol=3e-16)
        np.testing.assert_allclose(s["rawmoment"][c], raw, atol=3e-16)
        np.testing.assert_allclose(s["class_mean"][c], mu, atol=1e-16)
        self.assertAlmostEqual(float(s["tau"]), np.trace(s["class_cov"].mean(0))/256)
        np.testing.assert_allclose(np.bincount(self.y, weights=s["point_weight"]), np.full(57, 1/57), atol=1e-16)
        self.assertGreater(np.abs(s["class_cov"][0]-s["real_cov"][group].mean(0)).max(), 1e-3)
        self.assertFalse(np.allclose(self.x[selected].mean(0), mu))

    def test02_center_covariance_uses_n_not_nminusone(self):
        s = self.stats; room = str(s["real_room"][0]); c = s["real_class"][0]
        x = self.x[(self.y==c)&(self.rooms==room)]; delta = x-x.mean(0)
        np.testing.assert_allclose(s["real_cov"][0], delta.T@delta/len(x), atol=3e-16)
        self.assertGreater(np.abs(s["real_cov"][0]-np.cov(x,rowvar=False)).max(), .01)

    def test03_spectral_matches_direct_ridge_residual(self):
        s, m = self.stats, self.models; cov = s["real_cov"][0]; tau = float(s["tau"])
        mu = s["real_mean"][0]; q = self.query-mu
        reconstruction = np.linalg.solve(cov+tau*np.eye(256), cov)
        direct = np.square(q-q@reconstruction).sum(1)
        k = m["real_index"][0]; v = m["eigvec"][k]; val = m["eigval"][k]
        spectral = np.square((q@v)*(tau/(val+tau))).sum(1)
        np.testing.assert_allclose(spectral, direct, atol=1e-10, rtol=1e-10)
        spectrum = op.psd_eigh(cov[None], device="cpu")
        np.testing.assert_allclose(spectrum[0][0], val, atol=1e-13, rtol=1e-12)
        self.assertGreater(float(m["maximum_psd_negative_relative"]), 0.)
        self.assertLessEqual(float(m["maximum_psd_negative_relative"]), 1e-10)

    def test04_psd_negative_roundoff_only_no_jitter(self):
        good = np.eye(256); good[0,0] = -5e-11
        val, _, diag = op.psd_eigh(good[None])
        self.assertEqual(val.min(), 0.); self.assertAlmostEqual(diag["psd_negative_max"][0], 5e-11)
        bad = good.copy(); bad[0,0] = -2e-10
        with self.assertRaisesRegex(ValueError, "negative eigenvalue"):
            op.psd_eigh(bad[None])
        asym = np.eye(256); asym[0,1] = .01
        with self.assertRaisesRegex(ValueError, "symmetry"):
            op.psd_eigh(asym[None])
        zero = np.zeros((1,256,256)); val, _, _ = op.psd_eigh(zero)
        self.assertEqual(np.count_nonzero(val), 0)

    def test05_real_shuffle_identity_counts_and_fixed_randomness(self):
        s = self.stats
        np.testing.assert_array_equal(s["real_count"], s["shuffle_count"])
        np.testing.assert_array_equal(s["real_room"], s["shuffle_room"])
        for c in range(57):
            lo, hi = s["class_group_offsets"][c:c+2]
            begin, end = s["real_row_offsets"][[lo,hi]]; b, e = s["shuffle_row_offsets"][[lo,hi]]
            np.testing.assert_array_equal(np.sort(s["real_rows"][begin:end]), np.sort(s["shuffle_rows"][b:e]))
            expected = np.random.Generator(np.random.PCG64(20261107+c)).permutation(np.sort(self.rows[self.y==c]))
            np.testing.assert_array_equal(s["shuffle_rows"][b:e], expected)
        self.assertFalse(np.array_equal(s["real_rows"], s["shuffle_rows"]))
        sort = np.argsort(self.rows); same = op.prepare_stats(self.x[sort], self.y[sort], self.rooms[sort], self.rows[sort])
        np.testing.assert_array_equal(s["shuffle_rows"], same["shuffle_rows"])
        np.testing.assert_array_equal(s["real_cov"], same["real_cov"])

    def test06_one_room_reduces_mean_average_best_worst(self):
        x, y, room, rows = sample(one_room=True)
        stats = op.prepare_stats(x,y,room,rows); models = op.fit_models(stats, device="cpu")
        scores = op.score(self.query, models); idx = {name:i for i,name in enumerate(op.BRANCHES)}
        for name in ("room_average", "room_best", "pooled", "shuffled_room"):
            np.testing.assert_allclose(scores[idx[name]], scores[idx["room_worst"]], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(scores[idx["room_mean"]], scores[idx["class_mean"]], atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(stats["class_room_count"], np.ones(57))

    def test07_class_permutation_main_and_canonical_shuffle(self):
        perm = np.random.default_rng(61).permutation(57); inverse = np.argsort(perm)
        stats = op.prepare_stats(self.x, inverse[self.y], self.rooms, self.rows, canonical_class=perm)
        np.testing.assert_allclose(stats["tau"], self.stats["tau"], atol=1e-15)
        np.testing.assert_allclose(stats["class_cov"], self.stats["class_cov"][perm], atol=1e-15)
        models = op.fit_models(stats, device="cpu")
        actual = op.score(self.query, models); expected = op.score(self.query, self.models)[:,:,perm]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        for c in range(57):
            a,b = stats["class_group_offsets"][c:c+2]; a,b=stats["shuffle_row_offsets"][[a,b]]
            lo,hi = self.stats["class_group_offsets"][perm[c]:perm[c]+2]; lo,hi=self.stats["shuffle_row_offsets"][[lo,hi]]
            np.testing.assert_array_equal(stats["shuffle_rows"][a:b], self.stats["shuffle_rows"][lo:hi])

    def test08_zero_probability_source_copy_and_branch_order(self):
        rng = np.random.default_rng(12); p = rng.random((len(self.query),57)); p[:,4] = 0
        p /= p.sum(1,keepdims=True); p *= 1+1e-7; p = p.astype(np.float32)
        result = op.predict(self.query, p, self.models)
        self.assertEqual(result["prob"].shape, (10,4,57)); self.assertEqual(result["prob"].dtype, np.float64)
        self.assertEqual(result["source_prob"].tobytes(), p.tobytes())
        self.assertEqual(result["prob"][0].tobytes(), p.astype(np.float64).tobytes())
        self.assertEqual(np.count_nonzero(result["prob"][:,:,4]), 0)
        np.testing.assert_allclose(result["prob"][1:].sum(-1), 1., atol=2e-15)
        np.testing.assert_allclose(result["score"], -result["error"]/(256*float(self.stats["tau"])), atol=0,rtol=0)
        self.assertEqual(result["branches"].tolist(), ["source"]+list(op.BRANCHES))
        sc = result["score"]; raw = p.astype(float)[None]*np.exp(sc-sc.max(-1,keepdims=True)); raw /= raw.sum(-1,keepdims=True)
        np.testing.assert_allclose(result["prob"][1:], raw, atol=2e-15,rtol=1e-12)

    def test09_pure_npz_roundtrip_train_only_full_batch(self):
        self.assertEqual(list(inspect.signature(op.prepare_stats).parameters), ["feat_train","labels_train","rooms_train","row_train","canonical_class"])
        self.assertNotIn("label", str(inspect.signature(op.score)))
        with tempfile.TemporaryDirectory() as folder:
            for kind, value in (("stats",self.stats),("models",self.models)):
                path = Path(folder)/(kind+".npz"); np.savez(path, **value)
                with np.load(path,allow_pickle=False) as z:
                    restored = {k:z[k] for k in z.files}
                self.assertTrue(all(v.dtype.kind != "O" for v in restored.values()))
                for k, v in value.items(): np.testing.assert_array_equal(restored[k], np.asarray(v))
                if kind == "models":
                    np.testing.assert_allclose(op.score(self.query,restored), op.score(self.query,self.models), atol=1e-12, rtol=1e-12)
        before = {k:v.copy() for k,v in self.stats.items()}
        for k,v in before.items(): np.testing.assert_array_equal(self.stats[k],v)

    def test10_failure_contracts_and_worst_best_order(self):
        missing = self.y!=56
        with self.assertRaisesRegex(ValueError, "57"):
            op.prepare_stats(self.x[missing], self.y[missing], self.rooms[missing], self.rows[missing])
        with self.assertRaisesRegex(ValueError, "tau"):
            op.prepare_stats(np.zeros_like(self.x),self.y,self.rooms,self.rows)
        rows = self.rows.copy(); rows[0] = rows[1]
        with self.assertRaisesRegex(ValueError, "unique"):
            op.prepare_stats(self.x,self.y,self.rooms,rows)
        scores = op.score(self.query,self.models); ix={b:i for i,b in enumerate(op.BRANCHES)}
        self.assertTrue((scores[ix["room_best"]] >= scores[ix["room_average"]]-1e-14).all())
        self.assertTrue((scores[ix["room_average"]] >= scores[ix["room_worst"]]-1e-14).all())
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            op.score(self.query*np.nan,self.models)


if __name__ == "__main__":
    unittest.main(argv=[__file__]+remaining, verbosity=2)
