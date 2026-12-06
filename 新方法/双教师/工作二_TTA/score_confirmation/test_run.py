#!/usr/bin/env python3
"""CPU tests for fixed-selection 24-room score confirmation."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


ROOT = Path(__file__).resolve().parent.parent
M = module(ROOT / 'score_confirmation' / 'run.py', '_confirmation_test')
CAL = module(ROOT / 'score_calibration' / 'run.py', '_confirmation_cal_test')
REF = module(ROOT / 'frozen_cache' / 'run.py', '_confirmation_ref_test')
OP = module(ROOT / 'score_calibration' / 'operators.py', '_confirmation_op_test')
CAL_DIR = ROOT / '实验记录' / '20261108_score_calibration' / 'select_attempt1'
OLD_DIR = ROOT / '实验记录' / '20261108_random_discriminant' / 'select_attempt1'
PLAN_PATH = ROOT / '实验记录' / '20261107_sparse_confirmation' / 'scene_plan.json'
CACHE_PATH = ROOT / '实验记录' / '20261107_sparse_confirmation' / 'cache_attempt1' / 'cache_seal.json'
torch.set_num_threads(4)


class FakeTerminal:
    def __init__(self):
        self.cost, self.runtime, self.secondary = {'scenes': []}, {}, []
        self.completed_scenes = 0

    def check(self):
        pass

    def progress(self, *args, **kwargs):
        pass


def synthetic_model():
    W = np.zeros((256, 512), dtype=np.float64)
    W[0] = 1.
    models = {'W': W, 'zero_B': np.zeros((512, 57), dtype=np.float64)}
    variants = {}
    for variant, dim, alpha in (('linear', 256, .4), ('random_linear', 512, .4), ('random_relu', 512, .2)):
        B = np.zeros((dim, 57), dtype=np.float64)
        B[0, 1] = .2
        models[variant + '_B'] = B
        models[variant + '_fitted'] = np.asarray(True)
        variants[variant] = {'alpha': alpha, 'lambda_rel': .01, 'temperature': .25}
    return {'variants': variants, 'projection_sha256': OP.projection_sha256(W)}, models


def synthetic_query(n):
    feat = np.zeros((n, 256), dtype=np.float32)
    feat[:, 0] = 1.
    prob = np.zeros((n, 57), dtype=np.float32)
    prob[:, 0] = .75
    prob[:, 1] = .25
    return dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=prob)


class Tests(unittest.TestCase):
    def test_01_sealed_fixed_selection_keeps_old_input_identity(self):
        selection, models, _, _ = M.load_fixed_selection(CAL_DIR, OLD_DIR, REF, CAL, OP, torch, lambda: None)
        expected = {'linear': (.01, .06221638386260307, .4),
                    'random_linear': (.01, .06385877547138814, .4),
                    'random_relu': (.01, .07846672632080011, .2)}
        for variant, values in expected.items():
            row = selection['variants'][variant]
            self.assertEqual((row['lambda_rel'], row['temperature'], row['alpha']), values)
        self.assertEqual(OP.projection_sha256(models['W']), M.PROJECTION_SHA)
        changed = dict(M.CALIBRATION_INPUTS, scene_plan=M.PLAN_SHA, source_cache=M.CACHE_SHA)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            M.verify_selection_seal(CAL_DIR, M.CALIBRATION_SELECTION_SHA, changed, REF, lambda: None)

    def test_02_real_prediction_batch_axis_and_fallback(self):
        selection, models = synthetic_model()
        query = synthetic_query(1030)
        query['feat'][1] = 0.
        query['feat'][2, 4] = np.nan
        query['feat'][3, 4] = np.inf
        query['feat'][4, 0] = -1.  # Legal raw feature with zero ReLU projection.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene = 'scene0086_00'
            folder = root / 'cache' / 'scenes' / scene; folder.mkdir(parents=True)
            with (folder / 'query.npz').open('wb') as stream:
                np.savez(stream, **query)
            digest = M.sha(folder / 'query.npz')
            out = root / 'out'; out.mkdir()
            terminal = FakeTerminal()
            real_predict = OP.predict_scores
            real_h = OP._core._h_tensor
            batches, calls = [], []
            def prediction(*args, **kwargs):
                calls.append((len(args[0]), kwargs['batch_size'], kwargs['device']))
                return real_predict(*args, **kwargs)
            def features(x, *args, **kwargs):
                batches.append(len(x))
                return real_h(x, *args, **kwargs)
            with mock.patch.object(OP, 'predict_scores', side_effect=prediction), \
                 mock.patch.object(OP._core, '_h_tensor', side_effect=features), \
                 mock.patch.object(OP, 'fit', side_effect=AssertionError('fit forbidden')), \
                 mock.patch.object(OP, 'fit_temperature', side_effect=AssertionError('calibration forbidden')):
                records = M.scene_loop(out, [{'scene': scene}], {'scenes': [dict(scene=scene, points=1030, query_sha256=digest)]},
                                       root / 'cache', selection, models, OP, CAL, REF, torch, terminal, device='cpu')
            self.assertEqual(len(records), 1)
            self.assertEqual(terminal.completed_scenes, 1)
            self.assertTrue(calls and all(size == 1024 for _, size, _ in calls))
            self.assertIn(1024, batches)
            self.assertIn(3, batches)
            with np.load(out / ('probabilities_' + scene + '.npz'), allow_pickle=False) as data:
                p = data['prob']; self.assertEqual(p.shape, (5, 1030, 57)); self.assertEqual(p.dtype, np.float32)
                self.assertEqual(tuple(data['branches']), M.BRANCHES)
                self.assertEqual(p[0].tobytes(), query['prob'].tobytes())
                self.assertEqual(p[1].tobytes(), query['prob'].tobytes())
                np.testing.assert_array_equal(p[:, [1, 2, 3]], np.broadcast_to(query['prob'][[1, 2, 3]], (5, 3, 57)))
                self.assertFalse(np.array_equal(p[4, 4], p[0, 4]))
                with np.load(out / ('predictions_' + scene + '.npz'), allow_pickle=False) as pred:
                    np.testing.assert_array_equal(pred['point_id'], query['point_id'])
                    np.testing.assert_array_equal(pred['pred'], p.argmax(2).astype(np.uint8))
                with np.load(out / ('sample_' + scene + '.npz'), allow_pickle=False) as sample:
                    np.testing.assert_array_equal(sample['prob'], p[:, :16])
            checks = M.read_json(out / ('checks_' + scene + '.json'))
            self.assertEqual(checks['invalid_feature_rows'], [1, 2, 3])
            self.assertTrue(all(checks['cpu_gpu_score_max_abs'][v] <= 1e-8 for v in M.VARIANTS))

    def test_03_no_valid_first16_and_alpha_zero_reasons(self):
        selection, models = synthetic_model(); query = synthetic_query(17)
        query['feat'][:16] = 0.
        selection['variants']['random_linear'] = {'alpha': 0., 'lambda_rel': None, 'temperature': None}
        p, pred, checks, _ = CAL.predict_scene('scene0086_00', query, selection, models, OP, torch, FakeTerminal(), device='cpu')
        self.assertEqual(checks['invalid_feature_rows'], list(range(16)))
        self.assertEqual(checks['cpu_gpu_score_reason']['linear'], 'no_valid_first16')
        self.assertEqual(checks['cpu_gpu_score_reason']['random_relu'], 'no_valid_first16')
        self.assertEqual(checks['cpu_gpu_score_reason']['random_linear'], 'alpha_zero_no_score')
        self.assertIsNone(checks['cpu_gpu_score_max_abs']['linear'])
        self.assertEqual(p[3].tobytes(), query['prob'].tobytes())
        np.testing.assert_array_equal(pred, p.argmax(2).astype(np.uint8))

    def test_04_plan_and_cache_separate_from_selection(self):
        plan = M.read_json(PLAN_PATH); rows = M.validate_plan(plan)
        self.assertEqual(M.sha(PLAN_PATH), M.PLAN_SHA)
        self.assertEqual(M.sha(CACHE_PATH), M.CACHE_SHA)
        wrong = copy.deepcopy(plan); wrong['scenes'][1]['physical_room'] = wrong['scenes'][0]['physical_room']
        with self.assertRaisesRegex(ValueError, 'physical axes'):
            M.validate_plan(wrong)
        source = M.read_json(CACHE_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); seal = copy.deepcopy(source)
            for row, record in zip(rows, seal['scenes']):
                folder = root / 'scenes' / row['scene']; folder.mkdir(parents=True)
                commit = dict(status='committed', scene=row['scene'], physical_room=row['physical_room'],
                              points=record['points'], query_sha256=record['query_sha256'], source_seed=20261106,
                              model_state_sha256=M.MODEL_SHA, coord_bitwise_equal=True, labels_read=False, query_gt_loaded=False,
                              geometry_sha256_before={k: row['geometry'][k]['sha256'] for k in ('coord', 'color', 'normal')},
                              geometry_sha256_after={k: row['geometry'][k]['sha256'] for k in ('coord', 'color', 'normal')})
                M.write_json(folder / 'commit.json', commit)
                record['commit_sha256'] = M.sha(folder / 'commit.json')
                seal['files']['scenes/' + row['scene'] + '/commit.json'] = record['commit_sha256']
            M.write_json(root / 'cache_seal.json', seal)
            with mock.patch.object(M, 'CACHE_SHA', M.sha(root / 'cache_seal.json')):
                self.assertEqual(M.validate_query_cache(root, rows, REF, lambda: None)['scene_count'], 24)
                first = root / 'scenes' / rows[0]['scene'] / 'commit.json'
                with first.open('a', encoding='utf-8') as stream:
                    stream.write(' ')
                with self.assertRaisesRegex(ValueError, 'input SHA mismatch'):
                    M.validate_query_cache(root, rows, REF, lambda: None)

    def test_05_runtime_restores_on_failure_and_fresh_budget(self):
        terminal = FakeTerminal()
        py = random.getstate(); numpy = np.random.get_state(); cpu = torch.get_rng_state().clone()
        threads, matmul, cudnn = torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}):
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                with REF.runtime_scope(torch, terminal, device='cpu'):
                    random.random(); np.random.rand(); torch.rand(1)
                    raise RuntimeError('fixture failure')
        self.assertEqual(random.getstate(), py)
        now = np.random.get_state()
        self.assertEqual(now[0], numpy[0]); np.testing.assert_array_equal(now[1], numpy[1]); self.assertEqual(now[2:], numpy[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu))
        self.assertEqual((torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32),
                         (threads, matmul, cudnn))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'; out.mkdir()
            timed = M.Terminal(out, started=M.time.monotonic()-2401)
            with self.assertRaises(TimeoutError):
                timed.check()
            self.assertFalse(timed.finish({}, TimeoutError('fixture budget'), {}, None))
            self.assertEqual(M.read_json(out / 'summary.json')['status'], 'timeout')
            args = []
            for action in M.parser()._actions:
                if action.required and action.dest != 'out_dir':
                    args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                M.main(args)
        self.assertEqual((M.INNER, M.OUTER, M.BATCH), (2400, 2430, 1024))


if __name__ == '__main__':
    unittest.main()
