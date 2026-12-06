#!/usr/bin/env python3
"""Five CPU synthetic tests of calibrated sealed ridge scores."""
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
M = module(HERE/'run.py', '_score_calibration_worker_test')
OP = module(HERE/'operators.py', '_score_calibration_real_core_test')
torch.set_num_threads(4)


def fixture():
    labels = np.repeat(np.arange(57, dtype=np.int64), 2); n = len(labels)
    rooms = np.tile(np.array(['scene0001', 'scene0002']), 57); scenes = np.char.add(rooms, '_00')
    features = np.zeros((n, 256), np.float32); features[np.arange(n), labels] = 1.; features[:, 80] = np.tile([.1, .2], 57)
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scenes, point_id=np.arange(n, dtype=np.int64),
                  coord=np.zeros((n, 3), np.float32), feat=features, prob=np.full((n, 57), 1./57, np.float32))
    weights = OP.training_weights(labels, rooms)
    old = dict(row_index=source['row_index'].copy(), scene=scenes.copy(), point_id=source['point_id'].copy(),
               room=rooms.copy(), label=labels.copy(), weight=weights.copy(), source_prob=source['prob'].copy())
    scores = np.zeros((n, 57), np.float64); scores[np.arange(n), labels] = .1
    for variant in M.VARIANTS:
        for suffix in ('l0p01', 'l0p1', 'l1'): old[variant + '_score_' + suffix] = scores.copy()
    W = OP.make_projection(); support = OP.prepare_support(features, labels, rooms, W)
    zero = OP.fit(support, 'random_relu', 1., device='cpu')
    models = dict(W=W, zero_B=zero['coefficients'].numpy(), zero_lambda_abs=np.asarray(zero['lambda']),
                  zero_residual=np.asarray(zero['residual']))
    return source, labels, rooms, old, models


class FakeTerminal:
    def __init__(self): self.cost = {}; self.fit_count = 0; self.temperature_fit_count = 0
    def check(self): pass
    def progress(self, *args, **kwargs): pass


class Tests(unittest.TestCase):
    def test_01_temperature_convex_boundary_and_argmax(self):
        source, labels, rooms, old, _ = fixture(); scores = old['linear_score_l1']; weights = OP.training_weights(labels, rooms)
        fitted = OP.fit_temperature(scores, labels, weights)
        self.assertGreater(fitted['temperature'], 0.)
        self.assertLessEqual(fitted['nll_after'], fitted['nll_before_T1'])
        np.testing.assert_array_equal(scores.argmax(1), (scores/fitted['temperature']).argmax(1))
        boundary = OP.fit_temperature(np.zeros_like(scores), labels, weights)
        self.assertEqual(boundary['boundary'], 'lower')

    def test_02_real_core_13grid_no_old_refits(self):
        source, labels, rooms, old, models = fixture(); terminal = FakeTerminal()
        with mock.patch.object(M, 'PROJECTION_SHA', OP.projection_sha256(models['W'])):
            selection, oof, result = M.run_selection(source, labels, rooms, old, models, OP, terminal, device='cpu')
        self.assertEqual(terminal.temperature_fit_count, 9)
        self.assertLessEqual(terminal.fit_count, 3)
        self.assertEqual(len(selection['variants']['linear']['grid']), 13)
        self.assertEqual(oof['random_relu_score_l0p1'].dtype, np.float64)
        np.testing.assert_array_equal(result['zero_B'], models['zero_B'])
        self.assertTrue(M.validate_selection(selection['variants']))

    def test_03_old_oof_binding_rejects_mutation(self):
        source, labels, rooms, old, _ = fixture(); weights = OP.training_weights(labels, rooms)
        M.validate_oof_identity(source, labels, rooms, old, weights)
        old['room'] = old['room'].copy(); old['room'][0] = 'scene9999'
        with self.assertRaisesRegex(ValueError, 'identity'): M.validate_oof_identity(source, labels, rooms, old, weights)

    def test_04_query_alpha_zero_invalid_fallback_and_nonzero_temperature(self):
        source, labels, rooms, old, models = fixture(); support = OP.prepare_support(source['feat'], labels, rooms, models['W'])
        state = OP.fit(support, 'linear', 1., device='cpu')
        models.update(linear_B=state['coefficients'].numpy(), linear_fitted=np.asarray(True))
        n = 4; feat = source['feat'][:n].copy(); feat[1] = 0.; feat[2, 0] = np.nan
        query = dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=source['prob'][:n].copy())
        selection = {'projection_sha256': OP.projection_sha256(models['W']),
                     'variants': {v: {'alpha': 0., 'lambda_rel': None, 'temperature': None} for v in M.VARIANTS}}
        selection['variants']['linear'] = {'alpha': .1, 'lambda_rel': 1., 'temperature': .003}
        probs, pred, checks, _ = M.predict_scene('scene0081_00', query, selection, models, OP, torch, FakeTerminal(), device='cpu')
        self.assertEqual(probs.dtype, np.float32); np.testing.assert_array_equal(probs[0], probs[1])
        np.testing.assert_array_equal(probs[:, [1, 2]], np.broadcast_to(probs[0, [1, 2]], (5, 2, 57)))
        self.assertEqual(checks['invalid_feature_rows'], [1, 2]); np.testing.assert_array_equal(pred[2], probs[2].argmax(1))
        scores = np.zeros((1, 57), np.float64); p = np.zeros((1, 57), np.float32); p[0, 0] = 1.
        self.assertEqual(OP.newmix(p, scores, None, 0.).tobytes(), p.tobytes())
        self.assertGreater(OP.newmix(p, scores, .003, .1)[0, 1], 0.)

    def test_05_budget_fresh_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'; out.mkdir(); terminal = M.Terminal(out, 'select', started=M.time.monotonic()-301)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('fixture budget'), {}, None))
            self.assertEqual(M.read_json(out/'summary.json')['status'], 'timeout')
            args = ['--stage', 'select']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('stage', 'out_dir'): args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
        self.assertEqual(M.BUDGETS, {'select': (300, 330), 'smoke': (600, 630), 'full': (2400, 2430)})


if __name__ == '__main__': unittest.main()
