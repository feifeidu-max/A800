#!/usr/bin/env python3
"""Five CPU synthetic integration tests of frozen random-feature ridge worker."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path)); result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result); return result


HERE = Path(__file__).resolve().parent
M = module(HERE/'run.py', '_random_ridge_worker_test')
OP = module(HERE/'operators.py', '_random_ridge_real_core_test')
torch.set_num_threads(4)


def fixture():
    classes = 57; n = classes*2
    labels = np.repeat(np.arange(classes, dtype=np.int64), 2)
    rooms = np.tile(np.array(['scene0001', 'scene0002']), classes)
    scenes = np.char.add(rooms, '_00')
    features = np.zeros((n, 256), np.float32)
    features[np.arange(n), labels] = 1.; features[:, 80] = np.tile([.1, .2], classes)
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scenes, point_id=np.arange(n, dtype=np.int64),
                  coord=np.zeros((n, 3), np.float32), feat=features, prob=np.full((n, 57), 1./57, np.float32))
    return source, labels, rooms


class FakeTerminal:
    def __init__(self): self.cost = {}; self.fit_count = 0
    def check(self): pass
    def progress(self, *args, **kwargs): pass


class Tests(unittest.TestCase):
    def test_01_projection_raw_and_weighted_ridge(self):
        source, labels, rooms = fixture(); W = OP.make_projection(seed=42)
        np.testing.assert_array_equal(W, np.random.default_rng(42).standard_normal((256, 512)))
        support = OP.prepare_support(source['feat'], labels, rooms, W)
        for variant in M.VARIANTS:
            state = OP.fit(support, variant, 1., exclude_room='scene0001', device='cpu')
            self.assertLessEqual(state['residual'], 1e-8)
            scores = OP.predict_scores(source['feat'][:3], state, device='cpu', batch_size=1024)
            self.assertEqual(scores.dtype, np.float64); self.assertEqual(scores.shape, (3, 57))
        self.assertEqual(state['traincount'], 57)

    def test_02_real_selection_whole_room_and_grid(self):
        source, labels, rooms = fixture(); terminal = FakeTerminal()
        with mock.patch.object(M, 'ROWS', len(labels)):
            selection, oof, models = M.run_selection(source, labels, rooms, np.full(57, 2), OP, terminal, device='cpu')
        self.assertEqual(set(selection['variants']), set(M.VARIANTS))
        self.assertEqual(len(selection['variants']['random_relu']['grid']), 37)
        self.assertEqual(oof['linear_score_l0p1'].shape, (len(labels), 57))
        self.assertEqual(models['zero_B'].shape, (512, 57))
        self.assertEqual(terminal.fit_count, 3*2*3 + terminal.cost['final_model_count'])
        self.assertEqual(len(terminal.cost['solve_events']), 3*2*3)
        self.assertFalse(selection['selection_is_unbiased_evaluation'])

    def test_03_query_invalid_fallback_alpha_zero(self):
        source, labels, rooms = fixture(); W = OP.make_projection(); support = OP.prepare_support(source['feat'], labels, rooms, W)
        state = OP.fit(support, 'random_relu', 1., device='cpu')
        linear = OP.fit(support, 'linear', 1., device='cpu')
        models = dict(W=W, zero_B=state['coefficients'].numpy(), linear_B=linear['coefficients'].numpy(), linear_fitted=np.asarray(True))
        n = 4; feat = source['feat'][:n].copy(); feat[1] = 0.; feat[2, 0] = np.nan
        query = dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=source['prob'][:n].copy())
        selection = {'projection_sha256': OP.projection_sha256(W), 'variants': {v: {'alpha': 0., 'lambda_rel': None, 'temperature': None} for v in M.VARIANTS}}
        selection['variants']['linear'] = {'alpha': .1, 'lambda_rel': 1., 'temperature': 1.}
        probs, pred, checks, _ = M.predict_scene('scene0081_00', query, selection, models, OP, torch, FakeTerminal(), device='cpu')
        self.assertEqual(probs.dtype, np.float32); self.assertEqual(probs.shape, (5, n, 57))
        np.testing.assert_array_equal(probs[0], probs[1]); np.testing.assert_array_equal(probs[:, [1, 2]], np.broadcast_to(probs[0, [1, 2]], (5, 2, 57)))
        self.assertEqual(checks['invalid_feature_rows'], [1, 2]); self.assertEqual(checks['cpu_gpu_score_reason']['random_relu'], 'alpha_zero_no_score')
        np.testing.assert_array_equal(pred[2], probs[2].argmax(1))

    def test_04_canonical_zero_and_tie(self):
        source, labels, rooms = fixture()
        with mock.patch.object(M, 'ROWS', len(labels)):
            selection, _, _ = M.run_selection(source, labels, rooms, np.full(57, 2), OP, FakeTerminal(), device='cpu')
        self.assertTrue(M.validate_selection(selection['variants']))
        variants = selection['variants']; row = variants['linear']; base = row['baseline_nll']
        for item in row['grid']: item['nll'] = base
        row.update(alpha=0., lambda_rel=None, temperature=None, selected_nll=base, improvement=0.)
        M.validate_selection(variants)
        candidates = [r for r in row['grid'] if r['alpha'] == .05]
        for item in candidates: item['nll'] = base-.1
        row.update(alpha=.05, lambda_rel=1., temperature=4., selected_nll=base-.1, improvement=.1)
        M.validate_selection(variants)
        row['lambda_rel'] = .01
        with self.assertRaisesRegex(ValueError, 'tie'): M.validate_selection(variants)

    def test_05_budget_fresh_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'; out.mkdir(); terminal = M.Terminal(out, 'select', started=M.time.monotonic()-901)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('fixture budget'), {}, None))
            self.assertEqual(M.read_json(out/'summary.json')['status'], 'timeout')
            args = ['--stage', 'select']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('stage', 'out_dir'): args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
        self.assertEqual(M.BUDGETS, {'select': (900, 930), 'smoke': (600, 630), 'full': (2400, 2430)})


if __name__ == '__main__': unittest.main()
