#!/usr/bin/env python3
"""CPU-only synthetic tests for the registered full runner."""
import importlib.util
import os
from pathlib import Path
import random
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load(HERE/'full.py', '_registered_full_test')
R = load(HERE/'runtime.py', '_registered_runtime_test')
C = load(HERE/'common.py', '_registered_common_test')
BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
A = load(ROOT/'feature_preprocess'/'run.py' if (ROOT/'feature_preprocess'/'run.py').is_file()
         else BASE/'work2_feature_preprocess_20261108/code_v1/run.py', '_registered_adapter_test')
FULL = load(ROOT/'score_full'/'run.py' if (ROOT/'score_full'/'run.py').is_file()
            else BASE/'work2_score_full_20261108/code_v1/run.py', '_registered_full_ref_test')
IO = load(ROOT/'joint_inference'/'feature_io.py' if (ROOT/'joint_inference'/'feature_io.py').is_file()
          else BASE/'work2_joint_20261106/code/feature_io.py', '_registered_io_test')


class Calibration:
    @staticmethod
    def predict_scores(feat, state, device, batch_size):
        return np.asarray(feat, np.float64) @ state['coefficients'].cpu().numpy()

    @staticmethod
    def newmix(prob, scores, temperature, alpha):
        z = scores/temperature; e = np.exp(z-z.max(axis=1, keepdims=True))
        p = (1-alpha)*prob.astype(np.float64)+alpha*e/e.sum(axis=1, keepdims=True)
        return p/p.sum(axis=1, keepdims=True)


class Core:
    calibration = Calibration()
    @staticmethod
    def query_valid(feat, variant, mean):
        x = feat.astype(np.float64)
        raw = np.isfinite(x).all(axis=1) & (np.linalg.norm(x, axis=1) > 0)
        z = x-mean if variant == 'cl2' else x
        return raw & (np.linalg.norm(z, axis=1) > 1e-12)

    @staticmethod
    def predict_scores(feat, state, device, batch_size):
        x = feat.astype(np.float64)
        if state['variant'] == 'cl2': x = x-state['mean']
        return (x/np.linalg.norm(x, axis=1, keepdims=True)) @ state['B']


def fixture():
    n = 19; feat = np.zeros((n, 256), np.float32); feat[:, 0] = 1
    feat[1] = 0; feat[2, 1] = np.nan
    prob = np.zeros((n, 57), np.float32); prob[:, 0] = .75; prob[:, 1] = .25
    data = dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=prob,
                timings=dict(fragments=2), checks=dict(query_gt_loaded=False, same_forward=True, amp=False,
                point_id_is_raw_row=True, raw_points=n, scene_seed=IO.stable_seed(20261106, 'val', 'scene0081_00'),
                min_point_visits=1, max_point_visits=2, original_mapping='identity'))
    models = {'W': np.zeros((256, 512), np.float64)}
    for name in ('raw', 'l2', 'cl2'):
        models[name+'_B'] = np.zeros((256, 57), np.float64); models[name+'_B'][0, 1] = 2
        models[name+'_mean'] = np.zeros(256 if name == 'cl2' else 0, np.float64)
        models[name+'_fitted'] = np.asarray(True)
    variants = {name: dict(alpha=.4, temperature=.25) for name in ('raw', 'l2', 'cl2')}
    return data, models, variants


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(494): self.register_buffer('v'+str(i), torch.tensor(i))
    def forward(self): return torch.tensor(1)


class Extractor:
    def __init__(self, data, fail=False):
        self.model = Model().eval(); self.data = data; self.fail = fail; self.state = 'modelhash'
    def sha256_model(self): return self.state
    def extract_scene(self, scene, split):
        self.model()
        if self.fail: raise ValueError('synthetic extraction failure')
        self.model(); return self.data


def row(root, n):
    root.mkdir()
    geometry = {}
    for name in ('coord', 'color', 'normal'):
        path = root/(name+'.npy'); np.save(path, np.zeros((n, 3), np.float32))
        geometry[name] = dict(path=str(path), sha256=C.sha(path), bytes=path.stat().st_size)
    return dict(scene='scene0081_00', points=n, geometry=geometry)


def terminal(out):
    return F.Terminal(out, 'smoke', 2, 20261106, time.monotonic())


class Tests(unittest.TestCase):
    def run_scene(self, out, item, extractor, selection, models, term):
        return F.scene_loop(out, [item], extractor, IO, 20261106, selection, models, A, Core(), torch,
                            term, C, FULL, C, dict(model_state_sha256='modelhash'), device='cpu')

    def test_all_winners_and_invalid_rows(self):
        for variant in (None, 'raw', 'l2', 'cl2'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); out = root/'out'; out.mkdir()
                data, models, variants = fixture()
                selection = dict(variants=variants, winner=dict(variant=variant, alpha=0 if variant is None else .4))
                t = terminal(out); result = self.run_scene(out, row(root/'geometry', 19), Extractor(data), selection, models, t)
                self.assertEqual((t.forward_attempted, t.forward_completed, t.completed_scenes), (2, 2, 1))
                info = C.read_json(out/result[0]['paths']['checks'])
                self.assertEqual(info['adapter_checks']['selected_branch'], F.expected_branch(selection))
                with np.load(out/result[0]['paths']['sample'], allow_pickle=False) as saved:
                    p = saved['prob']; self.assertEqual(p[5].tobytes(), p[F.BRANCHES.index(F.expected_branch(selection))].tobytes())
                    np.testing.assert_array_equal(p[:, 1:3], np.broadcast_to(p[0, 1:3], (6, 2, 57)))

    def test_forward_failure_removes_hooks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); out = root/'out'; out.mkdir(); data, models, variants = fixture()
            ex = Extractor(data, fail=True); t = terminal(out)
            with self.assertRaisesRegex(ValueError, 'synthetic extraction'):
                self.run_scene(out, row(root/'geometry', 19), ex, dict(variants=variants, winner=dict(variant=None, alpha=0)), models, t)
            self.assertEqual((t.forward_attempted, t.forward_completed, t.completed_scenes), (1, 1, 0))
            self.assertFalse(ex.model._forward_hooks or ex.model._forward_pre_hooks)
            self.assertEqual(list(out.iterdir()), [])

    def test_axis_and_fragment_mismatch_fail_closed(self):
        for kind in ('axis', 'fragment'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); out = root/'out'; out.mkdir(); data, models, variants = fixture()
                if kind == 'axis': data['point_id'][1] = 9
                else: data['timings']['fragments'] = 3
                t = terminal(out)
                with self.assertRaises(ValueError):
                    self.run_scene(out, row(root/'geometry', 19), Extractor(data), dict(variants=variants, winner=dict(variant=None, alpha=0)), models, t)
                self.assertEqual(t.completed_scenes, 0); self.assertEqual(list(out.iterdir()), [])

    def test_model_and_geometry_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); out = root/'out'; out.mkdir(); data, models, variants = fixture(); item = row(root/'geometry', 19)
            ex = Extractor(data); ex.state = 'other'
            with self.assertRaisesRegex(ValueError, 'frozen model'):
                self.run_scene(out, item, ex, dict(variants=variants, winner=dict(variant=None, alpha=0)), models, terminal(out))
            with Path(item['geometry']['normal']['path']).open('ab') as stream: stream.write(b'x')
            with self.assertRaises(ValueError):
                self.run_scene(out, item, Extractor(data), dict(variants=variants, winner=dict(variant=None, alpha=0)), models, terminal(out))

    def test_runtime_restores_cpu_rng_and_backend_after_error(self):
        t = types.SimpleNamespace(runtime={}, cost={}, secondary=[])
        py, npstate, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        threads, dtype, benchmark = torch.get_num_threads(), torch.get_default_dtype(), torch.backends.cudnn.benchmark
        env = dict(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, 'failure'):
                with R.runtime_scope(torch, t):
                    random.random(); np.random.rand(); torch.rand(1)
                    torch.set_default_dtype(torch.float64); torch.backends.cudnn.benchmark = not benchmark
                    raise ValueError('failure')
        self.assertEqual(random.getstate(), py); np.testing.assert_array_equal(np.random.get_state()[1], npstate[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu)); self.assertEqual(torch.get_num_threads(), threads)
        self.assertEqual(torch.get_default_dtype(), dtype); self.assertEqual(torch.backends.cudnn.benchmark, benchmark)
        self.assertEqual(t.runtime['logical_device'], 'cpu'); self.assertFalse(t.secondary)

    def test_device_mapping_checked_before_cuda_call(self):
        cuda = mock.Mock()
        fake = types.SimpleNamespace(cuda=cuda)
        with mock.patch.dict(os.environ, dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='7')):
            with self.assertRaisesRegex(ValueError, 'visible physical GPU mismatch'): R.check_device(fake, 1)
            cuda.is_available.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'physical GPU must'): R.check_device(fake, 2)
            with mock.patch.object(R, 'cuda_uuid', return_value=R.GPU_UUID[1]):
                with self.assertRaisesRegex(ValueError, 'UUID mismatch'): R.check_device(fake, 7)
                cuda.is_available.assert_not_called()


if __name__ == '__main__': unittest.main()
