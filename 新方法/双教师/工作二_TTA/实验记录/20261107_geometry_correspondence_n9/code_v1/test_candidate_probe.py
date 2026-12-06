#!/usr/bin/env python3
"""Small CPU fixtures; no real support rows, models, GPU, or raw GT."""
import importlib.util
import inspect
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_n9_candidate_fixture', str(HERE / 'candidate_probe.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class CandidateContracts(unittest.TestCase):
    @staticmethod
    def fixture():
        rng = np.random.Generator(np.random.PCG64(921))
        features = rng.normal(size=(24, 256)).astype(np.float32)
        scenes = np.asarray(['scene%04d_%02d' % (room, scan) for room in range(3) for scan in range(2) for _ in range(4)])
        return features, scenes

    def test_cross_entire_room_and_full_cosine_reference(self):
        features, scenes = self.fixture()
        original = features.copy()
        indices, sims = p.select_top8(features, scenes)
        rooms = p.physical_rooms(scenes)
        x = features.astype(np.float64)
        x /= np.linalg.norm(x, axis=1)[:, None]
        scores = x @ x.T
        for i in range(len(x)):
            allowed = np.flatnonzero(rooms != rooms[i])
            reference = allowed[np.lexsort((allowed, -scores[i, allowed]))[:8]]
            self.assertTrue(np.array_equal(indices[i], reference))
            np.testing.assert_allclose(sims[i], scores[i, reference], rtol=0, atol=1e-15)
        self.assertTrue(np.array_equal(features, original))
        self.assertTrue(np.all(rooms[indices] != rooms[:, None]))

    def test_exact_ties_use_global_rows_and_label_permutation_is_irrelevant(self):
        features, scenes = self.fixture()
        features.fill(1)
        data_a = dict(feat=features, scene=scenes, label=np.arange(24) % 3)
        data_b = dict(feat=features, scene=scenes, label=(np.arange(24) * 7 + 4) % 57)
        a, sa = p.select_top8(data_a['feat'], data_a['scene'])
        b, sb = p.select_top8(data_b['feat'], data_b['scene'])
        self.assertNotIn('label', inspect.signature(p.select_top8).parameters)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(sa, sb))
        rooms = p.physical_rooms(scenes)
        for i in range(len(features)):
            self.assertEqual(a[i].tolist(), np.flatnonzero(rooms != rooms[i])[:8].tolist())

    def test_invalid_features_or_insufficient_legal_centers_fail(self):
        features, scenes = self.fixture()
        features[0] = 0
        with self.assertRaisesRegex(ValueError, 'zero'):
            p.select_top8(features, scenes)
        features, scenes = self.fixture()
        with self.assertRaisesRegex(ValueError, 'fewer than eight'):
            p.select_top8(features[:10], scenes[:10])

    def test_label_reader_requires_seal_and_rejects_candidate_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with mock.patch.object(p.np, 'load', side_effect=AssertionError('label I/O forbidden')):
                with self.assertRaises(FileNotFoundError):
                    p.load_labels_after_seal(out, out / 'bank.npz', {})
            path = out / 'candidates.npz'
            path.write_bytes(b'fixture')
            p.write_json(out / 'candidate_seal.json', dict(status='sealed', labels_read=False, k=8,
                         files={'candidates.npz': p.sha(path)}))
            p.verify_seal(out)
            path.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'changed'):
                p.verify_seal(out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
