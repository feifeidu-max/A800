#!/usr/bin/env python3
"""CPU-only synthetic tests for the ScanNet++ stream and independent receipts."""
from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'fold_scpp_stream_regis1.py'
spec = importlib.util.spec_from_file_location('_test_scpp_stream', ENTRY)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
P = S.load_module(HERE / 'fold_scpp_pool.py', S.POOL_SHA, '_test_scpp_stream_pool')
CORE = next(HERE.parents[2].glob('*_TTA/pipeline_revisit_20261112/code_v1/core.py'))
C = S.load_module(CORE, S.CORE_SHA, '_test_scpp_stream_core')


def wire():
    return dict(stream_representative_source=0, stream_representative_mix=0, stream_scalar_diagnostics=0)


def add(st, ix, feature, p):
    f = torch.tensor(feature, dtype=torch.float32)
    st.add(torch.tensor(ix, dtype=torch.long), torch.tensor(p, dtype=torch.float32), f.double() @ st.weight, f)


class StreamTests(unittest.TestCase):
    def test_fold_fuses_positive_negative_logits_and_fp64_readout(self):
        matrix = torch.tensor([[1., -1.], [-1., 2.], [.1, .4]], dtype=torch.float64)
        pos, neg = torch.tensor([.5, -.4], dtype=torch.float64), torch.tensor([.3, .8], dtype=torch.float64)
        head = SimpleNamespace(projection=matrix, positive=pos, negative=neg)
        w = torch.tensor([[2., 1.], [1., 0.], [0., -1.]], dtype=torch.float64)
        f = torch.tensor([[1., 0., 0.], [-2., 0., 0.], [0., 1., 1.]])
        z, score = S.FusedScores(torch, head, w)(f)
        coef = f.double() @ matrix
        torch.testing.assert_close(z, torch.where(coef >= 0, pos * coef, -neg * coef).float())
        torch.testing.assert_close(score, f.double() @ w)

    def test_stream_averages_scores_before_softmax_and_matches_native(self):
        w = torch.tensor([[1., -.1], [.2, .7]], dtype=torch.float64)
        st = S.ScoreStream(torch, 3, w)
        add(st, [0, 1], [[4., 0.], [1., 3.]], [[.8, .2], [.3, .7]])
        add(st, [2, 0], [[6., 1.], [0., 1.]], [[.4, .6], [.1, .9]])
        add(st, [0], [[1., 0.]], [[.7, .3]])
        x = np.array([[5., 1.], [1., 3.], [6., 1.]], dtype=np.float32)
        ps = np.array([[.8, .2], [.3, .7], [.4, .6]], dtype=np.float32)
        ps[0] += np.array([.1, .9], dtype=np.float32)
        ps[0] += np.array([.7, .3], dtype=np.float32)
        acc = SimpleNamespace(fragments=3, count=np.array([3, 1, 1], np.int32), feat=x, prob=ps)
        a, b, invalid = S.native_finish(C, acc, w.numpy(), .5, .4)
        self.assertEqual(invalid, 0)
        tx = wire()
        p, mix, diag = st.finish(.5, .4, tx, need_source_prob=True, block=2)
        self.assertEqual(diag['total_visits'], 5)
        self.assertEqual(diag['accumulator_bytes'], 3 * (2 * 4 + 2 * 8 + 4))
        np.testing.assert_allclose(p, a, rtol=0, atol=1e-7)
        np.testing.assert_allclose(mix, b, rtol=0, atol=1e-7)
        per_fragment = C.distribution(np.array([[4., 0.], [0., 1.], [1., 0.]]) @ w.numpy(), .5).mean(0)
        self.assertGreater(np.max(np.abs(mix[0] - (.6 * p[0] + .4 * per_fragment))), 1e-3)
        self.assertEqual(tx['stream_representative_source'], 3 * 2 * 4)
        self.assertEqual(tx['stream_representative_mix'], 3 * 2 * 8)
        tx = wire()
        labels, mix2, _ = st.finish(.5, .4, tx, need_source_prob=False, block=1)
        np.testing.assert_array_equal(labels, p.argmax(1))
        np.testing.assert_allclose(mix2, mix, rtol=0, atol=1e-15)
        self.assertEqual(tx['stream_representative_source'], 3)

    def test_zero_and_nonzero_null_vector_fail_instead_of_guessing_fallback(self):
        w = torch.tensor([[1., 0.], [0., 1.], [0., 0.]], dtype=torch.float64)
        st = S.ScoreStream(torch, 2, w)
        add(st, [0, 1], [[0., 0., 0.], [0., 0., 2.]], [[.8, .2], [.2, .8]])
        with self.assertRaises(S.StreamUnresolved) as error:
            st.finish(.5, .4, wire())
        self.assertEqual(error.exception.diagnostics['exact_zero_score_rows'], 2)
        self.assertIn('no fallback', error.exception.diagnostics['policy'])
        acc = SimpleNamespace(fragments=1, count=np.ones(2, np.int32),
                              feat=np.array([[0., 0., 0.], [0., 0., 2.]], np.float32),
                              prob=np.array([[.8, .2], [.2, .8]], np.float32))
        base, mixed, invalid = S.native_finish(C, acc, w.numpy(), .5, .4)
        self.assertEqual(invalid, 1)
        np.testing.assert_array_equal(mixed[0], base[0])
        self.assertGreater(np.max(np.abs(mixed[1] - base[1])), .01)

    def test_near_cancellation_and_nonfinite_and_missing_rows_are_diagnosed(self):
        w = torch.eye(2, dtype=torch.float64)
        st = S.ScoreStream(torch, 2, w)
        add(st, [0], [[1., 0.]], [[.6, .4]])
        add(st, [0], [[-1. + 2 ** -24, 0.]], [[.6, .4]])
        with self.assertRaises(S.StreamUnresolved) as error:
            st.finish(.5, .4, wire())
        d = error.exception.diagnostics
        self.assertEqual(d['unvisited_rows'], 1)
        self.assertEqual(d['nonzero_score_within_cancellation_bound_rows'], 1)
        st = S.ScoreStream(torch, 1, w)
        add(st, [0], [[float('nan'), 0.]], [[.5, .5]])
        with self.assertRaises(S.StreamUnresolved) as nan:
            st.finish(.5, .4, wire())
        self.assertEqual(nan.exception.diagnostics['nonfinite_score_rows'], 1)
        self.assertIsNone(nan.exception.diagnostics['feature_abs_max'])

    def test_fragment_indices_must_be_unique_and_bounded_per_visit(self):
        S.fragment_index(np.array([2, 0, 1]), 3)
        for x in (np.array([1, 1]), np.array([0, 3]), np.array([-1]), np.array([1.0]), np.array([], dtype=int)):
            with self.assertRaises(ValueError):
                S.fragment_index(x, 3)

    def test_independent_scene_never_calls_native_head_or_copies_256d(self):
        scene = S.GATE_ROOMS[0]
        w = torch.zeros((S.DIM, S.CLASSES), dtype=torch.float64)
        w[0, 0] = w[1, 1] = 1
        f = torch.zeros((2, S.DIM), dtype=torch.float32)
        f[0, 0] = f[1, 1] = 3.
        ds = SimpleNamespace(raw_coord=np.array([[0., 0., 0.], [.005, 0., 0.], [.3, 0., 0.]], np.float32),
                             scene_to_idx={scene: 0})

        class Point:
            def __init__(self, values):
                self.values = values

        class Model:
            def __init__(self):
                self.calls = 0

            def backbone(self, p):
                self.calls += 1
                return p.values['features']

            def __call__(self, batch):
                raise AssertionError('independent fold called the native classifier')

        model = Model()
        ex = SimpleNamespace(device='cpu', model=model, _dataset=lambda _: ds, _rng=lambda _: nullcontext())
        ds.prepare_test_data = lambda _: dict(segment=np.full(2, -1), origin_segment=np.full(3, -1),
                                               inverse=np.array([0, 0, 1]), fragment_list=[
                                                   {'index': torch.tensor([0, 1]), 'features': f},
                                                   {'index': torch.tensor([0]), 'features': f[:1]}])
        fio = SimpleNamespace(IGNORE_INDEX=-1, stable_seed=lambda *_: 17, query_model_input=lambda b: b)
        fake_cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                                    memory_allocated=lambda: 0, memory_reserved=lambda: 0,
                                    max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0,
                                    is_available=lambda: False)
        imports = {'pointcept.datasets.utils': SimpleNamespace(collate_fn=lambda b: b[0]),
                   'pointcept.models.default': SimpleNamespace(Point=Point),
                   'resource': SimpleNamespace(getrusage=lambda _: SimpleNamespace(ru_maxrss=0), RUSAGE_SELF=0)}
        cpu = torch.Tensor.cpu
        copied = []

        def watched(tensor, *args, **kwargs):
            self.assertFalse(tensor.ndim == 2 and tensor.shape[1] == S.DIM, 'attempted 256D host transfer')
            copied.append(tuple(tensor.shape))
            return cpu(tensor, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'val' / scene
            d.mkdir(parents=True)
            np.save(d / 'color.npy', np.zeros((3, 3), dtype=np.uint8))
            np.save(d / 'normal.npy', np.tile([0., 0., 1.], (3, 1)))
            with patch.dict(sys.modules, imports), patch.object(torch, 'cuda', fake_cuda), \
                    patch.object(torch.Tensor, 'cpu', watched), patch.object(P, 'DATA', Path(tmp)):
                pred, report = S.run_scene(P, C, fio, ex, lambda feat: (feat[:, :S.CLASSES], feat.double() @ w),
                                           w.numpy(), w, scene, {'points': 3, 'representatives': 2}, 'folded_stream')
        self.assertEqual(model.calls, 2)
        self.assertTrue(copied)
        for result in pred.values():
            np.testing.assert_array_equal(result, [0, 0, 1])
        self.assertEqual(report['query_feature_256d_d2h_bytes'], 0)
        self.assertEqual(report['d2h_bytes']['stream_representative_mix'], 2 * S.CLASSES * 8)
        self.assertEqual(report['d2h_bytes']['stream_representative_source'], 2)
        self.assertEqual(report['backbone_forwards'], 2)

    def test_gate_rejects_outside_numeric_bounds_and_old_gate_filename(self):
        n = 10000
        num = lambda p=0., f=0., m=0: dict(points=n, max_abs=p, flip_fraction=f, flips_outside_2x_row_abs_bound=m)
        rows = [dict(scene=s, raw_points=n, native_fallback_representatives=0,
                     numeric={k: num(5e-4, 1e-4) for k in S.STAGES}) for s in S.GATE_ROOMS]
        self.assertTrue(S.is_gate_pass(rows[0]))
        for bad in (num(5.1e-4), num(f=1.1e-4), num(m=1)):
            row = dict(rows[0], numeric=dict(rows[0]['numeric'], a075=bad))
            self.assertFalse(S.is_gate_pass(row))
        self.assertFalse(S.is_gate_pass(dict(rows[0], native_fallback_representatives=1)))
        identity = dict(experiment=S.EXPERIMENT, worker_sha256=S.file_sha(ENTRY))
        gate = dict(identity, schema=S.GATE_SCHEMA, status='passed', rooms=rows)
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / 'active_pair_gate.json'
            new = Path(tmp) / S.GATE_FILE
            S.write_json(old, gate)
            S.write_json(new, gate)
            S.verified_gate(new, S.file_sha(new), identity)
            with self.assertRaisesRegex(ValueError, 'new stream gate'):
                S.verified_gate(old, S.file_sha(old), identity)
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                S.verified_gate(new, '2' * 64, identity)

    def test_warmup_and_50_scope_are_fixed_before_seeing_predictions(self):
        order = [f'{i:010x}' for i in range(50)]
        h = {s: {'points': len(order) - i} for i, s in enumerate(order)}
        bench = S.select_scenes(h, order, 'bench')
        self.assertEqual(len(bench), 10)
        self.assertEqual(bench[0], order[-1])
        self.assertEqual(bench[-1], order[0])
        self.assertEqual(S.warm_scenes('bench', 'auto', bench), bench)
        self.assertEqual(S.select_scenes(h, order, 'full'), order)
        self.assertEqual(len(S.warm_scenes('full', 'auto', order)), 1)
        self.assertEqual(S.warm_scenes('gate', 'auto', []), [])


class CompareTests(unittest.TestCase):
    def make_run(self, root, arm, uid, flip=False):
        p = root / 'predictions'
        p.mkdir(parents=True)
        rows = []
        for i in range(10):
            scene = f'{i:010x}'
            labels = {k: np.array([0, 0, 1], dtype=np.uint8) for k in S.STAGES}
            if i == 9 and flip:
                labels['a075'][1] = 2
            path = p / (scene + '.npz')
            np.savez_compressed(path, **labels)
            rows.append(dict(scene=scene, raw_points=3, representatives=2, scene_seed=i, inverse_sha256='a' * 64,
                             fragments=2, fragment_visits=4, reconstruction_applied_points=2,
                             query_feature_256d_d2h_bytes=4096 if arm == 'native_sgca' else 0,
                             inference_wall_s=2 if arm == 'native_sgca' else 1, peak_allocated_bytes=10,
                             peak_reserved_bytes=11, total_selected_d2h_bytes=100,
                             prediction_file='predictions/' + path.name, prediction_bytes=path.stat().st_size,
                             prediction_sha256=S.file_sha(path), labels_sha256={k: S.sha(v) for k, v in labels.items()}))
        seal = dict(schema=S.RUN_SCHEMA, experiment=S.EXPERIMENT, worker_sha256=S.file_sha(ENTRY),
                    status='sealed', phase='bench', arm=arm, query_gt_read=False, timings_are_independent=True,
                    parent_stream_gate_sha256='1' * 64, model_state_sha256='2' * 64, checkpoint_sha256='3' * 64,
                    readout_sha256='4' * 64, geometry_sha256='5' * 64, seed=S.SEED, layout='synthetic',
                    class_names=[], raw_class_ids=[], scene_order=[r['scene'] for r in rows], warmup_scene_order=[],
                    calibration={}, run_nonce=arm, runtime={'uuid': uid}, budget={}, rooms=rows,
                    prediction_index_sha256=S.sha(''.join(f'{r["scene"]}:{r["prediction_sha256"]}\n' for r in rows).encode()))
        at = root / S.RUN_FILE
        S.write_json(at, seal)
        return S.file_sha(at)

    def test_independent_outputs_score_label_differences_without_gt_or_cross_gpu_ratio(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            n, f = root / 'native', root / 'stream'
            ns = self.make_run(n, 'native_sgca', 'test-a')
            fs = self.make_run(f, 'folded_stream', 'test-b', flip=True)
            out = root / 'compare'
            self.assertEqual(S.compare_runs(n, ns, f, fs, out), 4)
            result = json.loads((out / 'stream_independent_comparison.json').read_bytes())
            self.assertFalse(result['same_physical_gpu'])
            self.assertIsNone(result['time_ratio_native_over_stream'])
            self.assertEqual(result['rooms'][-1]['label_flips']['a075'], 1)
            self.assertFalse(result['query_gt_read'])
            with self.assertRaises(FileExistsError):
                S.compare_runs(n, ns, f, fs, out)


if __name__ == '__main__':
    unittest.main()
