#!/usr/bin/env python3
"""CPU synthetic tests of pure-probability and single-branch cost operators."""
import contextlib
import copy
import importlib.util
import random
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


ROOT = Path(__file__).resolve().parent.parent
REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
if (ROOT / 'score_calibration' / 'run.py').is_file():
    paths = dict(cost=ROOT/'score_cost'/'operators.py', io=ROOT/'joint_inference'/'feature_io.py',
                 cal=ROOT/'score_calibration'/'run.py', op=ROOT/'score_calibration'/'operators.py')
else:
    paths = dict(cost=Path(__file__).resolve().with_name('operators.py'),
                 io=REMOTE/'work2_joint_20261106'/'code'/'feature_io.py',
                 cal=REMOTE/'work2_score_calibration_20261108'/'code_v1'/'run.py',
                 op=REMOTE/'work2_score_calibration_20261108'/'code_v1'/'operators.py')
M = module(paths['cost'], '_cost_operators_test')
IO = module(paths['io'], '_cost_io_test')
CAL = module(paths['cal'], '_cost_cal_test')
OP = module(paths['op'], '_cost_score_test')
torch.set_num_threads(4)


def collate(items):
    return {key: value.clone() for key, value in items[0].items()}


def fragment(indices):
    ids = torch.tensor(indices, dtype=torch.int64); count = len(indices)
    return dict(index=ids, coord=torch.zeros((count, 3)), grid_coord=torch.zeros((count, 3), dtype=torch.int32),
                feat=torch.zeros((count, 6)), offset=torch.tensor([count]))


class Dataset:
    def __init__(self, inverse=None, invalid_segment=False):
        self.inverse = inverse; self.invalid_segment = invalid_segment
        n = 4 if inverse is None else len(inverse)
        self.raw_coord = np.zeros((n, 3), dtype=np.float32)
        self.scene_to_idx = {'scene0081_00': 0}

    def prepare_test_data(self, index):
        random.random(); np.random.rand(); torch.rand(1)
        segment = np.full(4, IO.IGNORE_INDEX, dtype=np.int32)
        if self.invalid_segment:
            segment[0] = 0
        return dict(segment=segment, inverse=self.inverse,
                    origin_segment=np.full(len(self.raw_coord), IO.IGNORE_INDEX, np.int32),
                    fragment_list=[fragment([0, 1, 2]), fragment([1, 2, 3]), fragment([0, 3])])


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.calls = 0; self.eval()

    def forward(self, batch):
        self.calls += 1
        return {'seg_logits': torch.rand((len(batch['index']), 57), dtype=torch.float32)}


class Extractor:
    _rng = IO.FrozenExtractor._rng
    def __init__(self, inverse=None, invalid_segment=False):
        self.seed = 20261106; self.device = 'cpu'; self._torch = torch; self.num_classes = 57
        self.cfg = {'empty_cache': False}; self.model = Model()
        self.data = Dataset(inverse, invalid_segment)

    def _dataset(self, split):
        return self.data

    def _scene_path(self, scene, split):
        if scene != 'scene0081_00' or split != 'val':
            raise ValueError('bad fixture scene')
        return scene

    def _ensure_model(self):
        pass


def accumulator_reference(extractor):
    with extractor._rng(IO.stable_seed(extractor.seed, 'val', 'scene0081_00')):
        prepared = extractor.data.prepare_test_data(0)
        accumulator = IO.FragmentAccumulator(len(prepared['segment']), 57)
        for item in prepared['fragment_list']:
            batch = IO.query_model_input(collate([item]))
            logits = extractor.model(batch)['seg_logits']
            probs = torch.softmax(logits, dim=-1).float().cpu().numpy()
            accumulator.add(batch['index'].numpy(), probs, np.zeros((len(probs), 256), np.float32))
        return accumulator.finish(prepared['inverse'], len(extractor.data.raw_coord))[0]


def synthetic_model():
    W = np.zeros((256, 512), np.float64); W[0] = 1.
    models = {'W': W, 'zero_B': np.zeros((512, 57), np.float64)}; variants = {}
    for variant, dim, alpha in (('linear', 256, .4), ('random_linear', 512, .4), ('random_relu', 512, .2)):
        B = np.zeros((dim, 57), np.float64); B[0, 1] = .2
        models[variant + '_B'] = B; models[variant + '_fitted'] = np.asarray(True)
        variants[variant] = dict(alpha=alpha, lambda_rel=.01, temperature=.25)
    return dict(variants=variants, projection_sha256=OP.projection_sha256(W)), models


def query(n):
    feat = np.zeros((n, 256), np.float32); feat[:, 0] = 1.
    p = np.zeros((n, 57), np.float32); p[:, 0] = .75; p[:, 1] = .25
    return dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=p)


class Terminal:
    def check(self):
        pass


def rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def same_rng(test, before):
    test.assertEqual(random.getstate(), before[0])
    n = np.random.get_state(); test.assertEqual(n[0], before[1][0])
    np.testing.assert_array_equal(n[1], before[1][1]); test.assertEqual(n[2:], before[1][2:])
    test.assertTrue(torch.equal(torch.get_rng_state(), before[2]))


class Tests(unittest.TestCase):
    def test_01_probability_matches_actual_accumulator_and_no_hook(self):
        source = Extractor(); expected = accumulator_reference(source); source.model.calls = 0
        before = rng_snapshot(); callbacks = []
        with mock.patch.object(source.model, 'register_forward_hook', side_effect=AssertionError('feature hook forbidden')):
            result = M.extract_probability(source, IO, 'scene0081_00', collate_fn=collate,
                                           on_fragment=lambda i, total: callbacks.append((i, total)))
        same_rng(self, before)
        self.assertEqual(source.model.calls, 3); self.assertEqual(callbacks, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(result['prob'].dtype, np.float32); self.assertEqual(result['prob'].tobytes(), expected.tobytes())
        np.testing.assert_array_equal(result['point_id'], np.arange(4, dtype=np.int64))
        self.assertFalse(result['checks']['feature_hook']); self.assertFalse(result['checks']['feature_copy'])
        self.assertFalse(result['checks']['feature_aggregation']); self.assertFalse(result['checks']['query_gt_loaded'])

    def test_02_inverse_restores_raw_axis_and_probability(self):
        inverse = np.array([0, 1, 2, 3, 2], np.int64); source = Extractor(inverse=inverse)
        expected = accumulator_reference(source)
        result = M.extract_probability(source, IO, 'scene0081_00', collate_fn=collate)
        self.assertEqual(result['checks']['original_mapping'], 'inverse')
        np.testing.assert_array_equal(result['point_id'], np.arange(5, dtype=np.int64))
        self.assertEqual(result['prob'].tobytes(), expected.tobytes())
        np.testing.assert_array_equal(result['prob'][2], result['prob'][4])

    def test_03_single_branch_equals_calibration_without_extra_branches(self):
        selection, models = synthetic_model(); sample = query(1030)
        sample['feat'][1] = 0.; sample['feat'][2, 0] = np.nan; sample['feat'][3, 0] = np.inf
        sample['feat'][4, 0] = -1.
        allprob, pred, _, _ = CAL.predict_scene('scene0081_00', sample, selection, models, OP, torch, Terminal(), device='cpu')
        real_predict = OP.predict_scores
        for i, variant in enumerate(M.VARIANTS, 2):
            with mock.patch.object(OP, 'predict_scores', wraps=real_predict) as scores, \
                 mock.patch.object(OP, 'fit', side_effect=AssertionError('fit forbidden')), \
                 mock.patch.object(OP, 'fit_temperature', side_effect=AssertionError('calibration forbidden')):
                result = M.single_predict(sample, variant, selection, models, CAL, OP, torch, device='cpu')
            self.assertEqual(scores.call_count, 1)
            self.assertEqual(scores.call_args.args[1]['variant'], variant)
            self.assertEqual(scores.call_args.kwargs['batch_size'], 1024)
            self.assertEqual(result['prob'].tobytes(), allprob[i].tobytes())
            np.testing.assert_array_equal(result['pred'], pred[i])
            self.assertEqual(result['checks']['invalid_feature_rows'], [1, 2, 3])
            self.assertEqual(result['timings']['blocks'], 2)
        self.assertFalse(np.array_equal(allprob[4, 4], allprob[0, 4]))

    def test_04_alpha_zero_and_all_invalid_skip_scores(self):
        selection, models = synthetic_model(); sample = query(5); sample['feat'][:] = 0.
        with mock.patch.object(OP, 'predict_scores', side_effect=AssertionError('score not expected')):
            result = M.single_predict(sample, 'linear', selection, models, CAL, OP, torch, device='cpu')
        self.assertEqual(result['prob'].tobytes(), sample['prob'].tobytes())
        self.assertEqual(result['checks']['invalid_feature_rows'], list(range(5)))
        sample['feat'][:, 0] = 1.; selection['variants']['linear'] = dict(alpha=0., lambda_rel=None, temperature=None)
        with mock.patch.object(OP, 'predict_scores', side_effect=AssertionError('score not expected')):
            result = M.single_predict(sample, 'linear', selection, models, CAL, OP, torch, device='cpu')
        self.assertEqual(result['prob'].tobytes(), sample['prob'].tobytes())
        with self.assertRaisesRegex(ValueError, 'invalid single branch'):
            M.single_predict(sample, 'source', selection, models, CAL, OP, torch, device='cpu')

    def test_05_rng_restored_when_callback_or_placeholder_fails(self):
        source = Extractor(); before = rng_snapshot()
        def fail(index, total):
            raise RuntimeError('callback failed')
        with self.assertRaisesRegex(RuntimeError, 'callback failed'):
            M.extract_probability(source, IO, 'scene0081_00', collate_fn=collate, on_fragment=fail)
        same_rng(self, before)
        self.assertEqual(len(source.model._forward_hooks), 0)
        source = Extractor(invalid_segment=True); before = rng_snapshot()
        with self.assertRaisesRegex(ValueError, 'non-placeholder segment'):
            M.extract_probability(source, IO, 'scene0081_00', collate_fn=collate)
        same_rng(self, before); self.assertEqual(source.model.calls, 0)


if __name__ == '__main__':
    unittest.main()
