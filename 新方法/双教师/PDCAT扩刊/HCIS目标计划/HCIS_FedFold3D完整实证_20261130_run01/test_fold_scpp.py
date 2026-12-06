"""CPU-only contract tests for the paired ScanNet++ worker."""
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('fold_scpp', Path(__file__).with_name('fold_scpp.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class SyntheticScanNetPP(unittest.TestCase):
    @staticmethod
    def head(dim, bias=False):
        return nn.Sequential(nn.Linear(dim, dim, bias=bias), nn.ReLU(inplace=True),
                             nn.Linear(dim, dim, bias=False), nn.ReLU(inplace=True),
                             nn.Linear(dim, 1, bias=False)).eval()

    def test_fold_matches_both_signs_with_nonorthogonal_base(self):
        torch.manual_seed(141)
        dim = 8
        sb, sn = torch.randn(3, dim), torch.randn(4, dim)
        native = SimpleNamespace(base_proto=sb, novel_proto=sn, classifier=self.head(dim),
                                 classifier_n=self.head(dim))
        f = torch.cat((sb, sn, -sb, -sn, torch.randn(257, dim)), dim=0)
        b, n = F.normalize(sb, dim=1), F.normalize(sn, dim=1)
        bfeat = (f @ b.T)[:, :, None] * b
        residual = f - bfeat.sum(1)
        nfeat = (residual @ n.T)[:, :, None] * n
        bg = residual - nfeat.sum(1)
        yb = native.classifier(bfeat.flatten(0, 1)).reshape(len(f), len(b))
        yn = native.classifier_n(torch.cat((bg[:, None], nfeat), 1).flatten(0, 1)).reshape(len(f), len(n) + 1)
        expected = torch.cat((yb, yn[:, 1:]), dim=1)
        fold = worker.FoldedHead(native)
        self.assertGreater(float((b @ b.T - torch.eye(len(b))).abs().max()), 0.1)
        self.assertGreater(float((fold.positive + fold.negative).abs().max()), 0.01)
        torch.testing.assert_close(fold(f), expected, atol=2e-6, rtol=1e-6)

    def test_fold_rejects_bias(self):
        model = SimpleNamespace(base_proto=torch.randn(2, 8), novel_proto=torch.randn(2, 8),
                                classifier=self.head(8, bias=True), classifier_n=self.head(8))
        with self.assertRaisesRegex(RuntimeError, 'bias-free'):
            worker.FoldedHead(model)

    def test_inverse_keeps_raw_order_and_verifies_full_rep_coverage(self):
        inverse = np.array([2, 0, 2, 0, 1], dtype=np.int32)
        np.testing.assert_array_equal(worker.first_for_inverse(inverse, 5, 3), [1, 4, 0])
        with self.assertRaisesRegex(RuntimeError, 'missing inverse'):
            worker.first_for_inverse(np.array([0, 0, 2]), 3, 3)
        for bad in (np.array([1, 0, 3]), np.array([1, -1, 0]), np.array([1., 1., 0.])):
            with self.assertRaisesRegex(RuntimeError, 'invalid raw-to-1cm inverse'):
                worker.first_for_inverse(bad, 3, 3)

    def test_readout_uses_mean_not_per_fragment_softmax_and_falls_back(self):
        sums = np.array([[2., -1.], [0., 0.], [np.nan, 1.]], dtype=np.float32)
        visits = np.array([2, 5, 7], dtype=np.int32)
        p = np.array([[0.6, 0.4], [0.75, 0.25], [0.2, 0.8]], dtype=np.float32)
        pf = p[:, ::-1].copy()
        b = np.array([[1., -1.], [1., 1.]], dtype=np.float64)
        a, f, invalid = worker.linear_pair(sums, visits, p, pf, b, 0.5, 0.4)
        q = np.exp(np.array([0., -4.]))
        q /= q.sum()
        self.assertEqual(invalid, 2)
        for output, original in ((a, p), (f, pf)):
            expected = 0.6 * original[0].astype(np.float64) + 0.4 * q
            np.testing.assert_allclose(output[0], expected / expected.sum(), rtol=0, atol=1e-14)
            np.testing.assert_array_equal(output[1:], original[1:])
        x, y, _ = worker.linear_pair(sums, visits, p, pf, b, 0.5, 0)
        np.testing.assert_array_equal(x, p)
        np.testing.assert_array_equal(y, pf)

    def test_reconstruction_uses_first_inverse_row_and_historical_weights(self):
        coord = np.array([[0., 0., 0.], [0.004, 0., 0.], [0.02, 0., 0.],
                          [0.02, 0., 0.018], [0.10, 0., 0.]])
        color = np.array([[10, 10, 10], [20, 20, 20], [40, 40, 40], [10, 10, 10], [10, 10, 10]], np.uint8)
        normal = np.tile(np.array([0., 0., 1.]), (len(coord), 1))
        normal[0] *= -1
        normal[-1] = 0
        inverse = np.array([1, 1, 0, 2, 3])
        first = worker.first_for_inverse(inverse, len(coord), 4)
        rep = np.array([[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
        g = worker.Reconstruct(coord, color, normal, first, workers=1)
        nbr, w = g.neighbors(slice(0, len(coord)))
        actual = g.mix(rep, inverse, nbr, w)
        d = np.array([0.004, 0.016])
        dc = np.array([10., 20.]) / 255.0
        weights = np.exp(-d ** 2 / (2 * 0.02 ** 2)) * np.exp(-3 * dc ** 2 / (2 * 0.10 ** 2))
        expected = 0.25 * rep[1] + 0.75 * ((weights @ rep[[1, 0]]) / weights.sum())
        np.testing.assert_allclose(actual[1], expected, rtol=0, atol=1e-15)
        self.assertEqual(float(w[1, nbr[1] == 2].sum()), 0.0)
        np.testing.assert_array_equal(actual[-1], rep[3])
        np.testing.assert_array_equal(g.mix(rep, inverse, nbr, w, beta=0.0), rep[inverse])
        for block in worker.slices(len(coord), 2):
            nb, wb = g.neighbors(block)
            np.testing.assert_array_equal(g.mix(rep, inverse[block], nb, wb), actual[block])

    def test_numeric_report_tracks_low_margins_separately(self):
        native = np.array([[0.500000001, 0.499999999], [0.7, 0.3], [0.50002, 0.49998]])
        folded = native.copy()
        folded[0] = native[0, ::-1]
        c = worker.Compare()
        labels, other = c.add(native, folded)
        np.testing.assert_array_equal(labels, [0, 0, 0])
        np.testing.assert_array_equal(other, [1, 0, 0])
        stats = c.result()
        self.assertEqual(stats['flips'], 1)
        self.assertEqual(stats['margin_flip_counts'][0], 1)
        self.assertEqual(stats['flips_outside_2x_row_abs_bound'], 0)
        self.assertAlmostEqual(stats['max_native_margin_at_flip'], 2e-9, delta=1e-15)

    def test_cpu_scene_finish_produces_six_raw_axis_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = '0123456789'
            room = root / 'val' / scene
            room.mkdir(parents=True)
            history_path = root / (scene + '.npz')
            coord = np.array([[0., 0., 0.], [0.005, 0., 0.], [1., 0., 0.]], np.float32)
            np.save(room / 'color.npy', np.full_like(coord, 255, dtype=np.uint8))
            np.save(room / 'normal.npy', np.tile([0., 0., 1.], (3, 1)))
            native = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
            inverse = np.array([1, 1, 0])
            labels = np.array([0, 0, 1], dtype=np.int8)
            np.savez_compressed(history_path, **{k: labels for k in ('b0', 'a050', 'a075', 'a100')})
            h = worker.sha_file(history_path)
            acc = SimpleNamespace(prob=native, feat=np.zeros((2, 2), np.float32), count=np.array([2, 5]))
            report = {'timing': {}}
            with patch.object(worker, 'DATA', root), patch.object(worker, 'HISTORY', root):
                a = worker.finish_scene(scene, acc, native.copy(), coord, inverse,
                                        worker.first_for_inverse(inverse, 3, 2), np.eye(2), report, h)
            self.assertEqual(worker.sha_file(history_path), h)
            self.assertTrue(worker.parity_passed(report))
            self.assertEqual(set(a), set(worker.LABEL_KEYS))
            self.assertEqual(report['reconstruction_applied_points'], 3)
            for pred in a.values():
                self.assertEqual(pred.dtype, np.uint8)
                np.testing.assert_array_equal(pred, labels)
            report['historical']['a075']['native_mismatches'] = 1
            self.assertFalse(worker.parity_passed(report))

    def test_gate_identity_failure_and_exclusive_write(self):
        rows = [dict(scene=scene,
                     historical={k: {'native_mismatches': 0} for k in ('b0', 'a075')},
                     numeric={k: dict(max_abs=0., flip_fraction=0., flips_outside_2x_row_abs_bound=0)
                              for k in worker.STAGES}) for scene in worker.GATE_ROOMS]
        digest = 'a' * 64
        gate = dict(phase='gate', status='passed', key=worker.KEY, seed=worker.SEED,
                    worker_sha256=digest, model_state_sha256=worker.MODEL_SHA,
                    history_index_sha256=worker.HISTORY_INDEX_SHA, query_geometry_sha256=worker.GEOMETRY_SHA,
                    matrix_sha256=worker.MATRIX_SHA, scene_order=list(worker.GATE_ROOMS), rooms=rows)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            guarded = root / 'hcis_fedfold_full_test'
            guarded.mkdir()
            p = guarded / 'gate.json'
            with patch.object(worker, 'USER_ROOT', root):
                self.assertEqual(worker.checked_stage_path(p), p)
                with self.assertRaisesRegex(RuntimeError, 'guarded staging tree'):
                    worker.checked_stage_path(root / 'hcis_fedfold_gpu_probe' / 'gate.json')
            worker.write_json(p, gate)
            gate_sha = worker.sha_file(p)
            self.assertEqual(worker.read_gate(p, gate_sha, digest), gate)
            with self.assertRaises(FileExistsError):
                worker.write_json(p, {})
            with self.assertRaisesRegex(RuntimeError, 'SHA mismatch'):
                worker.read_gate(p, 'b' * 64, digest)
            with self.assertRaisesRegex(RuntimeError, 'successful three-room gate'):
                worker.read_gate(p, gate_sha, 'b' * 64)


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    unittest.main()
