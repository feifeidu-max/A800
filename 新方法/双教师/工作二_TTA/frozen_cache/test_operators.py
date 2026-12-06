"""Five CPU-only synthetic checks for frozen support cache operators."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("frozen_cache_operators", Path(__file__).with_name("operators.py"))
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def assets():
    rows, labels, rooms = [], [], []
    for cls in range(57):
        for room, scales in (("room_a", (1.0, 3.0)), ("room_b", (2.0,)), ("room_c", (0.5, 1.5, 2.5))):
            for index, scale in enumerate(scales):
                row = np.zeros(256, dtype=np.float64)
                row[cls] = scale
                row[57] = 0.15 * (index + 1)
                row[58] = (cls + 1) / 200.0
                rows.append(row)
                labels.append(cls)
                rooms.append(room)
    return np.stack(rows), np.asarray(labels, dtype=np.int64), np.asarray(rooms)


def direct(query, features, labels, rooms, beta, variant, excluded):
    q = query / np.linalg.norm(query)
    output = np.empty(57, dtype=np.float64)
    for cls in range(57):
        eligible = (labels == cls) & (rooms != excluded)
        selected = features[eligible]
        selected_rooms = rooms[eligible]
        unique = np.unique(selected_rooms)
        if variant == "prototype":
            mu = np.stack([selected[selected_rooms == room].mean(axis=0) for room in unique]).mean(axis=0)
            key = mu / np.linalg.norm(mu)
            output[cls] = np.exp(beta * (np.clip(q @ key, -1, 1) - 1))
        else:
            keys = selected / np.linalg.norm(selected, axis=1, keepdims=True)
            kernel = np.exp(beta * (np.clip(keys @ q, -1, 1) - 1))
            output[cls] = kernel.mean() if variant == "point_kernel" else np.mean(
                [kernel[selected_rooms == room].mean() for room in unique])
    return output


class FrozenCacheTest(unittest.TestCase):
    def setUp(self):
        self.features, self.labels, self.rooms = assets()
        self.support = op.prepare_support(self.features, self.labels, self.rooms)
        self.query = np.stack([self.features[0], self.features[12], self.features[23]])

    def test_three_variants_match_direct_room_excluded_formulas(self):
        held = np.asarray(["room_a", "room_b", "room_c"])
        for variant in ("room_kernel", "point_kernel", "prototype"):
            scores = op.score(self.query, self.support, 5.5, variant, held, batch_size=2)
            self.assertEqual(scores.dtype, np.float64)
            self.assertEqual(scores.shape, (3, 57))
            expected = np.stack([direct(q, self.features, self.labels, self.rooms, 5.5, variant, room)
                                 for q, room in zip(self.query, held)])
            np.testing.assert_allclose(scores, expected, rtol=1e-13, atol=1e-15)
            self.assertTrue(np.all((scores >= np.exp(-11) - 1e-15) & (scores <= 1.0 + 1e-15)))
        noexclude = op.score(self.query, self.support, 1.0, "room_kernel")
        absent = op.score(self.query, self.support, 1.0, "room_kernel", np.asarray(["absent"] * 3))
        np.testing.assert_array_equal(noexclude, absent)

    def test_whole_room_excluded_and_prototype_uses_raw_features(self):
        keep = self.rooms != "room_a"
        support2 = op.prepare_support(self.features[keep], self.labels[keep], self.rooms[keep])
        for variant in ("room_kernel", "point_kernel", "prototype"):
            excluded = op.score(self.query, self.support, 1.0, variant, np.asarray(["room_a"] * 3))
            explicit = op.score(self.query, support2, 1.0, variant)
            np.testing.assert_array_equal(excluded, explicit)
        proto = op.score(self.query[:1], self.support, 10.0, "prototype", np.asarray(["room_a"]))
        normalized = self.features / np.linalg.norm(self.features, axis=1, keepdims=True)
        wrong = direct(self.query[0], normalized, self.labels, self.rooms, 10.0, "prototype", "room_a")
        self.assertGreater(np.max(np.abs(proto[0] - wrong)), 1e-5)
        one_room = self.rooms == "room_a"
        limited = op.prepare_support(self.features[one_room], self.labels[one_room], self.rooms[one_room])
        for variant in ("room_kernel", "point_kernel", "prototype"):
            with self.assertRaisesRegex(ValueError, "no support"):
                op.score(self.query[:1], limited, 1.0, variant, np.asarray(["room_a"]))

    def test_reweight_identity_zero_columns_and_dtype(self):
        p0 = np.zeros((3, 57), dtype=np.float32)
        p0[:, :3] = [[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [1.0, 0.0, 0.0]]
        scores = op.score(self.query, self.support, 1.0, "room_kernel")
        unchanged = op.reweight(p0, scores, 0.0)
        self.assertEqual(unchanged.dtype, p0.dtype)
        self.assertEqual(unchanged.tobytes(), p0.tobytes())
        self.assertFalse(np.shares_memory(unchanged, p0))
        updated = op.reweight(p0, scores, 2.0)
        direct_p = p0.astype(np.float64) * np.exp(2.0 * (scores - scores.max(axis=1, keepdims=True)))
        direct_p /= direct_p.sum(axis=1, keepdims=True)
        self.assertEqual(updated.dtype, np.float64)
        np.testing.assert_allclose(updated, direct_p, rtol=0, atol=0)
        self.assertTrue(np.all(updated[p0 == 0] == 0))
        np.testing.assert_allclose(updated.sum(1), 1.0, atol=1e-15)
        self.assertEqual(np.argmax(updated.astype(np.float32), axis=1).shape, (3,))

    def test_support_weights_and_nll_zero_target_failure(self):
        weights = op.training_weights(self.labels, self.rooms)
        self.assertEqual(weights.dtype, np.float64)
        np.testing.assert_allclose(np.bincount(self.labels, weights=weights, minlength=57), 1.0 / 57, atol=1e-15)
        for room in ("room_a", "room_b", "room_c"):
            self.assertAlmostEqual(float(weights[(self.labels == 0) & (self.rooms == room)].sum()), 1.0 / (57 * 3))
        p0 = np.full((len(self.labels), 57), 1.0 / 57, dtype=np.float64)
        self.assertAlmostEqual(op.nll(p0, self.labels, weights), np.log(57), places=13)
        p0[0, 1] += p0[0, 0]
        p0[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "target probability"):
            op.nll(p0, self.labels, weights)
        invalid = self.features.copy()
        invalid[0] = 0
        with self.assertRaisesRegex(ValueError, "norm"):
            op.prepare_support(invalid, self.labels, self.rooms)

    def test_fixed_grid_selection_and_tie_baseline(self):
        p0 = np.full((len(self.labels), 57), 1.0 / 57, dtype=np.float64)
        selected = op.select_hyperparams(self.features, p0, self.labels, self.rooms, self.support,
                                         "room_kernel", batch_size=64)
        self.assertEqual(len(selected["grid"]), 16)
        self.assertEqual(set(selected["oof_scores"]), {1.0, 5.5, 10.0})
        self.assertEqual(len(selected["timings"]), 9)
        self.assertEqual({(t["beta"], t["room"]) for t in selected["timings"]},
                         {(beta, room) for beta in (1.0, 5.5, 10.0) for room in ("room_a", "room_b", "room_c")})
        self.assertTrue(all(t["seconds"] >= 0 and t["points"] > 0 and t["variant"] == "room_kernel"
                            for t in selected["timings"]))
        weights = op.training_weights(self.labels, self.rooms)
        for item in selected["grid"]:
            prob = (p0 if item["beta"] is None else
                    op.reweight(p0, selected["oof_scores"][item["beta"]], item["alpha"]))
            self.assertAlmostEqual(op.nll(prob, self.labels, weights), item["nll"], places=14)
        self.assertAlmostEqual(op.nll(selected["oof_prob"], self.labels, weights), selected["selected_nll"], places=14)
        self.assertEqual(selected["grid"][0]["beta"], None)
        self.assertEqual(selected["grid_declared"], {"beta": [1.0, 5.5, 10.0],
                                                    "alpha": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]})
        self.assertGreater(selected["improvement"], 1e-12)
        self.assertIn(selected["beta"], (1.0, 5.5, 10.0))
        self.assertIn(selected["alpha"], (0.25, 0.5, 1.0, 2.0, 4.0))
        flat = np.tile(np.eye(1, 256, dtype=np.float64), (len(self.features), 1))
        uniform = op.prepare_support(flat, self.labels, self.rooms)
        tied = op.select_hyperparams(flat, p0, self.labels, self.rooms, uniform,
                                    "prototype", batch_size=64)
        self.assertEqual(tied["alpha"], 0.0)
        self.assertIsNone(tied["beta"])
        self.assertEqual(tied["improvement"], 0.0)
        self.assertEqual(tied["selected_nll"], tied["baseline_nll"])
        self.assertEqual(tied["oof_prob"].tobytes(), p0.tobytes())
        self.assertFalse(np.shares_memory(tied["oof_prob"], p0))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
