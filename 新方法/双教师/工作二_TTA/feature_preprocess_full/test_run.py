#!/usr/bin/env python3
"""Small CPU-only synthetic checks for the six-branch streaming runner."""
import importlib.util
import os
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path.resolve()))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
M = load(HERE/'run.py', '_full_runner_test')
if (ROOT/'score_full'/'run.py').is_file():
    full_path = ROOT/'score_full'/'run.py'
    adapter_path = ROOT/'feature_preprocess'/'run.py'
    cache_path = ROOT/'frozen_cache'/'run.py'
    io_path = ROOT/'joint_inference'/'feature_io.py'
    runtime_path = ROOT/'regis345_validation'/'gpu1_v1'/'cache_runtime.py'
    selection_dir = ROOT/'实验记录'/'20261108_feature_preprocess'/'select_attempt1_fetch1'/'artifacts'
else:
    full_path = REMOTE/'work2_score_full_20261108'/'code_v1'/'run.py'
    adapter_path = REMOTE/'work2_feature_preprocess_20261108'/'code_v1'/'run.py'
    cache_path = REMOTE/'work2_frozen_cache_20261108'/'code_v1'/'run.py'
    io_path = REMOTE/'work2_joint_20261106'/'code'/'feature_io.py'
    runtime_path = REMOTE/'work2_regis345_validation_20261108'/'gpu1_runtime_v1'/'cache_runtime.py'
    selection_dir = REMOTE/'work2_feature_preprocess_20261108'/'runs'/'select_attempt1'
FULL = load(full_path, '_full_reference_test')
ADAPTER = load(adapter_path, '_full_adapter_test')
REF = load(cache_path, '_full_cache_test')
IO = load(io_path, '_full_io_test')
RUNTIME = load(runtime_path, '_full_runtime_test')
try:
    import torch
except (ImportError, OSError):
    torch = None


class TorchCPU:
    float64 = np.float64
    @staticmethod
    def as_tensor(value, dtype=None):
        return np.asarray(value, dtype=dtype)


class Calibration:
    @staticmethod
    def predict_scores(feat, state, device, batch_size):
        return np.asarray(feat, np.float64) @ state['coefficients']

    @staticmethod
    def newmix(prob, scores, temperature, alpha):
        scores = scores / temperature
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        result = (1-alpha)*prob.astype(np.float64) + alpha*exp/exp.sum(axis=1, keepdims=True)
        return result / result.sum(axis=1, keepdims=True)


class Core:
    calibration = Calibration()
    @staticmethod
    def query_valid(feat, variant, mean):
        raw = np.isfinite(feat).all(1) & (np.linalg.norm(feat.astype(np.float64), axis=1) > 0)
        transformed = feat.astype(np.float64) - mean if variant == 'cl2' else feat
        return raw & (np.linalg.norm(transformed, axis=1) > 1e-12)

    @staticmethod
    def predict_scores(feat, state, device, batch_size):
        x = feat.astype(np.float64)
        if state['variant'] == 'cl2': x = x - state['mean']
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return x @ state['B']


def fixture():
    n = 19
    feat = np.zeros((n, 256), np.float32); feat[:, 0] = 1
    feat[1] = 0; feat[2, 1] = np.nan; feat[3, 1] = np.inf
    prob = np.zeros((n, 57), np.float32); prob[:, 0] = .75; prob[:, 1] = .25
    data = dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=prob,
        timings=dict(fragments=2), checks=dict(query_gt_loaded=False, same_forward=True, amp=False,
        point_id_is_raw_row=True, raw_points=n, scene_seed=IO.stable_seed(20261106, 'val', 'scene0081_00'),
        min_point_visits=1, max_point_visits=2, original_mapping='identity'))
    models = {'W': np.zeros((256, 512), np.float64)}
    for name in ('raw', 'l2', 'cl2'):
        models[name+'_B'] = np.zeros((256, 57), np.float64); models[name+'_B'][0, 1] = .2
        models[name+'_mean'] = np.zeros(256 if name == 'cl2' else 0, np.float64)
        models[name+'_fitted'] = np.asarray(True)
    variants = {name: dict(alpha=.4, temperature=.25) for name in ('raw', 'l2', 'cl2')}
    return data, dict(variants=variants, winner=dict(alpha=.4, variant='cl2')), models


def geometry(root, scene, n):
    root.mkdir(parents=True)
    result = {}
    for name in ('coord', 'color', 'normal'):
        path = root/(name+'.npy'); np.save(str(path), np.zeros((n, 3), np.float32))
        result[name] = dict(path=str(path), sha256=M.sha(path), shape=[n, 3], dtype='float32', bytes=path.stat().st_size)
    return dict(scene=scene, points=n, physical_room=scene[:9], geometry=result)


class Handle:
    def __init__(self, hooks, fn): self.hooks, self.fn = hooks, fn
    def remove(self): self.hooks.remove(self.fn)


class Model:
    def __init__(self): self.pre, self.post = [], []
    def register_forward_pre_hook(self, fn): self.pre.append(fn); return Handle(self.pre, fn)
    def register_forward_hook(self, fn): self.post.append(fn); return Handle(self.post, fn)
    def forward(self):
        for fn in list(self.pre): fn(self, ())
        for fn in list(self.post): fn(self, (), None)


class Extractor:
    def __init__(self, data, fail=False): self.model, self.data, self.fail = Model(), data, fail
    def sha256_model(self): return M.MODEL_SHA
    def extract_scene(self, scene, split):
        self.model.forward()
        if self.fail: raise ValueError('synthetic source failure')
        self.model.forward()
        return self.data


class Terminal:
    def __init__(self):
        self.cost = {'scenes': []}; self.runtime = {}; self.secondary = []
        self.forward_attempted = self.forward_completed = self.completed_scenes = 0
        self.source_forward_executed = False
    def check(self): pass
    def progress(self, *args, **kwargs): pass


class Tests(unittest.TestCase):
    def test_sealed_selection_no_oof_access(self):
        if not selection_dir.is_dir(): self.skipTest('selection artifacts not available')
        real_open = Path.open
        def guarded(path, *args, **kwargs):
            if path.name == 'support_oof.npz': raise AssertionError('OOF must not be read')
            return real_open(path, *args, **kwargs)
        with mock.patch.object(Path, 'open', guarded):
            selection, models, seal = M.load_selection(selection_dir, ADAPTER, REF, lambda: None)
            M.rebind_selection(selection_dir, seal, REF, lambda: None)
        self.assertEqual(selection['winner']['variant'], 'cl2')
        self.assertEqual(seal['inputs']['worker'], M.FIXED['adapter_worker'])
        self.assertEqual(models['cl2_B'].shape, (256, 57))

    def test_scene_hooks_axes_probabilities_and_scope(self):
        data, selection, models = fixture(); terminal = Terminal(); extractor = Extractor(data)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/'out'; out.mkdir()
            row = geometry(root/'data', 'scene0081_00', len(data['point_id']))
            records = M.scene_loop(out, [row], extractor, IO, 20261106, selection, models, ADAPTER, Core(), TorchCPU(), terminal, REF, FULL, device='cpu')
            self.assertEqual((terminal.forward_attempted, terminal.forward_completed, terminal.completed_scenes), (2, 2, 1))
            self.assertFalse(extractor.model.pre or extractor.model.post)
            self.assertEqual(records[0]['invalid_feature_count'], 3)
            checks = M.read_json(out/records[0]['paths']['checks'])
            self.assertTrue(checks['source_model_forward_executed'])
            self.assertFalse(checks['adapter_checks']['source_model_forward_executed'])
            self.assertEqual(checks['adapter_checks']['invalid_feature_rows'], [1, 2, 3])
            self.assertEqual(set(checks['probability_hash_format']), {'algorithm', 'dtype', 'byte_order', 'order', 'shape'})
            with np.load(out/records[0]['paths']['sample'], allow_pickle=False) as sample:
                prob = sample['prob']; self.assertEqual(prob.shape, (6, 16, 57))
                self.assertEqual(prob[0].tobytes(), prob[1].tobytes())
                self.assertEqual(prob[4].tobytes(), prob[5].tobytes())
                np.testing.assert_array_equal(prob[:, 1:4], np.broadcast_to(prob[0, 1:4], (6, 3, 57)))
            with np.load(out/records[0]['paths']['prediction'], allow_pickle=False) as pred:
                self.assertEqual(pred['pred'].shape, (6, 19)); self.assertEqual(pred['pred'].dtype, np.uint8)
                np.testing.assert_array_equal(pred['point_id'], np.arange(19, dtype=np.int64))
                self.assertEqual(tuple(pred['branches']), M.BRANCHES)

    def test_partial_failure_and_fresh(self):
        data, selection, models = fixture(); terminal = Terminal(); extractor = Extractor(data, fail=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/'out'; out.mkdir(); row = geometry(root/'data', 'scene0081_00', 19)
            with self.assertRaisesRegex(ValueError, 'synthetic source failure'):
                M.scene_loop(out, [row], extractor, IO, 20261106, selection, models, ADAPTER, Core(), TorchCPU(), terminal, REF, FULL, device='cpu')
            self.assertEqual((terminal.forward_attempted, terminal.forward_completed, terminal.completed_scenes), (1, 1, 0))
            self.assertTrue(terminal.source_forward_executed); self.assertFalse(extractor.model.pre or extractor.model.post)
            self.assertEqual(terminal.cost['active_scene']['source_forward_fragment_calls'], 1)
            args = ['--stage', 'smoke', '--seed', '20261106']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('stage', 'seed', 'out_dir'): args += [action.option_strings[0], 'unused']
            args += ['--out-dir', str(out)]
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
            args[-1] = str(root/'failed')
            self.assertEqual(M.main(args), 1)
            summary = M.read_json(root/'failed'/'summary.json')
            self.assertEqual(summary['scene_count'], 0); self.assertFalse(summary['source_model_forward_executed'])
            self.assertEqual(M.read_json(root/'failed'/'failure_cost.json')['source_forward_fragment_calls'], 0)

    def test_bad_axes_and_fragment_counts_fail_closed(self):
        for corruption in ('axis', 'fragments'):
            data, selection, models = fixture(); terminal = Terminal(); extractor = Extractor(data)
            if corruption == 'axis': data['point_id'][1] = 9
            else: data['timings']['fragments'] = 3
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); out = root/'out'; out.mkdir()
                row = geometry(root/'data', 'scene0081_00', 19)
                with self.assertRaises(ValueError):
                    M.scene_loop(out, [row], extractor, IO, 20261106, selection, models, ADAPTER, Core(), TorchCPU(), terminal, REF, FULL, device='cpu')
                self.assertEqual(terminal.completed_scenes, 0)
                self.assertEqual(terminal.forward_completed, 2)
                self.assertFalse(extractor.model.pre or extractor.model.post)
                self.assertEqual(list(out.iterdir()), [])

    def test_selection_producer_mismatch_rejected(self):
        if not selection_dir.is_dir(): self.skipTest('selection artifacts not available')
        original = M.read_json(selection_dir/'selection_seal.json')
        original['inputs']['runtime_worker'] = '0'*64
        with mock.patch.object(M, 'read_json', return_value=original):
            with self.assertRaisesRegex(ValueError, 'producer identity'):
                M.load_selection(selection_dir, ADAPTER, REF, lambda: None)

    @unittest.skipIf(torch is None, 'local torch installation unavailable')
    def test_rng_and_backend_restored_on_failure(self):
        terminal = Terminal(); py = random.getstate(); state = np.random.get_state(); cpu = torch.get_rng_state().clone()
        threads = torch.get_num_threads(); dtype = torch.get_default_dtype(); benchmark = torch.backends.cudnn.benchmark
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS':'4', 'MKL_NUM_THREADS':'4', 'OPENBLAS_NUM_THREADS':'4'}):
            with self.assertRaisesRegex(ValueError, 'failure'):
                with FULL.preserve_runtime(torch, terminal, device='cpu'):
                    with RUNTIME.runtime_scope(torch, terminal, device='cpu'):
                        random.random(); np.random.rand(); torch.rand(1); torch.set_default_dtype(torch.float64)
                        torch.backends.cudnn.benchmark = not benchmark
                        raise ValueError('failure')
        self.assertEqual(random.getstate(), py); np.testing.assert_array_equal(np.random.get_state()[1], state[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu)); self.assertEqual(torch.get_num_threads(), threads)
        self.assertEqual(torch.get_default_dtype(), dtype); self.assertEqual(torch.backends.cudnn.benchmark, benchmark)


if __name__ == '__main__': unittest.main()
