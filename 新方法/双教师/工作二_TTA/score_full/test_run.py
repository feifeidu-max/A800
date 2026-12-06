#!/usr/bin/env python3
"""CPU synthetic tests for the fixed full-validation streaming driver."""
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import tempfile
import types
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
REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
if (ROOT / 'score_calibration' / 'run.py').is_file():
    paths = dict(worker=ROOT/'score_full'/'run.py', cal=ROOT/'score_calibration'/'run.py',
                 ref=ROOT/'frozen_cache'/'run.py', op=ROOT/'score_calibration'/'operators.py',
                 io=ROOT/'joint_inference'/'feature_io.py', confirm=ROOT/'score_confirmation'/'run.py',
                 cal_dir=ROOT/'实验记录'/'20261108_score_calibration'/'select_attempt1',
                 old_dir=ROOT/'实验记录'/'20261108_random_discriminant'/'select_attempt1')
else:
    paths = dict(worker=Path(__file__).resolve().with_name('run.py'),
                 cal=REMOTE/'work2_score_calibration_20261108'/'code_v1'/'run.py',
                 ref=REMOTE/'work2_frozen_cache_20261108'/'code_v1'/'run.py',
                 op=REMOTE/'work2_score_calibration_20261108'/'code_v1'/'operators.py',
                 io=REMOTE/'work2_joint_20261106'/'code'/'feature_io.py',
                 confirm=REMOTE/'work2_score_confirmation_20261108'/'code_v1'/'run.py',
                 cal_dir=REMOTE/'work2_score_calibration_20261108'/'runs'/'select_attempt1',
                 old_dir=REMOTE/'work2_random_discriminant_20261108'/'runs'/'select_attempt1')
M = module(paths['worker'], '_score_full_test')
CAL = module(paths['cal'], '_score_full_cal_test')
REF = module(paths['ref'], '_score_full_ref_test')
OP = module(paths['op'], '_score_full_op_test')
IO = module(paths['io'], '_score_full_io_test')
CONFIRM = module(paths['confirm'], '_score_full_confirm_test')
CAL_DIR = paths['cal_dir']
OLD_DIR = paths['old_dir']
torch.set_num_threads(4)


def fixed_model():
    W = np.zeros((256, 512), np.float64); W[0] = 1.
    models = {'W': W, 'zero_B': np.zeros((512, 57), np.float64)}
    variants = {}
    for variant, dim, alpha in (('linear', 256, .4), ('random_linear', 512, .4), ('random_relu', 512, .2)):
        B = np.zeros((dim, 57), np.float64); B[0, 1] = .2
        models[variant + '_B'] = B; models[variant + '_fitted'] = np.asarray(True)
        variants[variant] = dict(alpha=alpha, lambda_rel=.01, temperature=.25)
    return dict(variants=variants, projection_sha256=OP.projection_sha256(W)), models


def extracted(n=19, seed=20261106, scene='scene0081_00'):
    feat = np.zeros((n, 256), np.float32); feat[:, 0] = 1.
    prob = np.zeros((n, 57), np.float32); prob[:, 0] = .75; prob[:, 1] = .25
    return dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat, prob=prob,
        timings=dict(prepare_s=0., forward_s=0., aggregate_s=0., total_s=0., fragments=2),
        checks=dict(query_gt_loaded=False, same_forward=True, amp=False, point_id_is_raw_row=True,
                    raw_points=n, scene_seed=IO.stable_seed(seed, 'val', scene), min_point_visits=1,
                    max_point_visits=2, original_mapping='identity'))


def geometry(root, scene, n):
    folder = root / 'val' / scene; folder.mkdir(parents=True)
    records = {}
    for name in ('coord', 'color', 'normal'):
        path = folder / (name + '.npy')
        np.save(str(path), np.zeros((n, 3), dtype=np.uint8 if name == 'color' else np.float32))
        records[name] = dict(path=str(path), sha256=M.sha(path), shape=[n, 3],
                             dtype='uint8' if name == 'color' else 'float32', bytes=path.stat().st_size)
    return dict(scene=scene, physical_room=scene[:9], points=n, geometry=records)


class FakeTerminal:
    def __init__(self):
        self.cost, self.runtime, self.secondary = {'scenes': []}, {}, []
        self.completed_scenes = self.forward_attempted = self.forward_completed = 0
        self.source_forward_executed = False
        self.events = []

    def check(self):
        pass

    def progress(self, phase, index, total, scene=None, fragment_index=None):
        self.events.append((phase, scene, fragment_index))


class DummyModel(torch.nn.Module):
    def forward(self, x):
        return x + 1


class FakeExtractor:
    def __init__(self, result, fail=False):
        self.model = DummyModel(); self.result = result; self.fail = fail; self.calls = 0

    def sha256_model(self):
        return M.MODEL_SHA

    def extract_scene(self, scene, split='val'):
        self.calls += 1
        self.model(torch.zeros(1))
        if self.fail:
            raise ValueError('synthetic extraction error')
        self.model(torch.zeros(1))
        return self.result


class Tests(unittest.TestCase):
    def test_01_sealed_selection_no_fitting_or_reselection(self):
        with mock.patch.object(OP, 'fit', side_effect=AssertionError('fit forbidden')), \
             mock.patch.object(OP, 'fit_temperature', side_effect=AssertionError('temperature fit forbidden')), \
             mock.patch.object(OP, 'calibrate_select', side_effect=AssertionError('reselection forbidden')):
            selection, models, seal, old = CONFIRM.load_fixed_selection(CAL_DIR, OLD_DIR, REF, CAL, OP, torch, lambda: None)
        self.assertEqual(seal['inputs']['scene_plan'], CONFIRM.OLD_PLAN_SHA)
        self.assertEqual(seal['inputs']['score_selection'], M.OLD_SCORE_SELECTION_SHA)
        self.assertEqual(old['inputs']['scene_plan'], CONFIRM.OLD_PLAN_SHA)
        self.assertEqual(selection['variants']['random_relu']['alpha'], .2)
        self.assertEqual(OP.projection_sha256(models['W']), CONFIRM.PROJECTION_SHA)

    def test_02_stream_scene_outputs_hashes_axes_and_fallback(self):
        selection, models = fixed_model(); data = extracted()
        data['feat'][1] = 0.; data['feat'][2, 1] = np.nan; data['feat'][3, 1] = np.inf
        data['feat'][4, 0] = -1.
        fake = FakeExtractor(data); terminal = FakeTerminal(); scene = 'scene0081_00'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); row = geometry(root / 'data', scene, len(data['point_id']))
            out = root / 'out'; out.mkdir()
            with mock.patch.object(OP, 'fit', side_effect=AssertionError('fit forbidden')), \
                 mock.patch.object(OP, 'fit_temperature', side_effect=AssertionError('temperature fit forbidden')):
                records = M.scene_loop(out, [row], fake, IO, 20261106, selection, models, CAL, OP, torch, terminal, REF, device='cpu')
            self.assertEqual(fake.calls, 1); self.assertEqual(terminal.forward_attempted, 2)
            self.assertEqual(terminal.forward_completed, 2); self.assertEqual(terminal.completed_scenes, 1)
            self.assertEqual([event[2] for event in terminal.events if event[0] == 'fragment'], [1, 2])
            self.assertEqual(set(p.name for p in out.iterdir()), {'predictions_'+scene+'.npz', 'sample_'+scene+'.npz', 'checks_'+scene+'.json'})
            p, predicted, checks, _ = CAL.predict_scene(scene, {k: data[k] for k in ('point_id','coord','feat','prob')},
                                                        selection, models, OP, torch, FakeTerminal(), 'cpu')
            with np.load(out / ('predictions_' + scene + '.npz'), allow_pickle=False) as result:
                np.testing.assert_array_equal(result['point_id'], data['point_id'])
                np.testing.assert_array_equal(result['pred'], p.argmax(2).astype(np.uint8))
                self.assertEqual(result['pred'].dtype, np.uint8); self.assertEqual(tuple(result['branches']), M.BRANCHES)
            with np.load(out / ('sample_' + scene + '.npz'), allow_pickle=False) as sample:
                np.testing.assert_array_equal(sample['prob'], p[:, :16])
            saved = M.read_json(out / ('checks_' + scene + '.json'))
            self.assertEqual(saved['adapter_checks']['invalid_feature_rows'], [1, 2, 3])
            self.assertFalse(saved['adapter_checks']['source_model_forward_executed'])
            self.assertTrue(saved['source_model_forward_executed'])
            self.assertFalse(saved['full_probability_saved'])
            self.assertEqual(p[0].tobytes(), p[1].tobytes())
            self.assertEqual(saved['probability_sha256'], {v: hashlib.sha256(p[i].tobytes(order='C')).hexdigest()
                                                           for i, v in enumerate(M.BRANCHES)})
            self.assertFalse(np.array_equal(p[4, 4], p[0, 4]))
            np.testing.assert_array_equal(p[:, [1, 2, 3]], np.broadcast_to(p[0, [1, 2, 3]], (5, 3, 57)))
            self.assertEqual(records[0]['points'], len(data['point_id']))

    def test_03_source_fail_closed_counts_and_hook_cleanup(self):
        selection, models = fixed_model(); data = extracted(); fake = FakeExtractor(data, fail=True); terminal = FakeTerminal()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); row = geometry(root / 'data', 'scene0081_00', len(data['point_id']))
            out = root / 'out'; out.mkdir()
            with self.assertRaisesRegex(ValueError, 'synthetic extraction error'):
                M.scene_loop(out, [row], fake, IO, 20261106, selection, models, CAL, OP, torch, terminal, REF, device='cpu')
            self.assertEqual(terminal.forward_attempted, 1); self.assertEqual(terminal.forward_completed, 1)
            self.assertTrue(terminal.source_forward_executed); self.assertEqual(terminal.completed_scenes, 0)
            self.assertEqual(terminal.cost['active_scene']['source_forward_fragment_calls'], 1)
            self.assertEqual(len(fake.model._forward_pre_hooks), 0); self.assertEqual(len(fake.model._forward_hooks), 0)
            self.assertEqual(list(out.iterdir()), [])
        acc = IO.FragmentAccumulator(1, 57); f = np.zeros((1, 256), np.float32); f[0, 0] = np.nan
        prob = np.full((1, 57), 1./57, np.float32)
        with self.assertRaises(IO.ProtocolError):
            acc.add(np.array([0]), prob, f)

    def test_04_rng_backend_restoration_on_exception(self):
        terminal = FakeTerminal(); py = random.getstate(); npr = np.random.get_state(); cpu = torch.get_rng_state().clone()
        before = (torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                  torch.backends.cudnn.benchmark, torch.are_deterministic_algorithms_enabled(), torch.get_default_dtype())
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS':'4', 'MKL_NUM_THREADS':'4', 'OPENBLAS_NUM_THREADS':'4'}):
            with self.assertRaisesRegex(ValueError, 'fixture failure'):
                with M.preserve_runtime(torch, terminal, device='cpu'):
                    with REF.runtime_scope(torch, terminal, device='cpu'):
                        random.random(); np.random.rand(); torch.rand(1); torch.set_default_dtype(torch.float64)
                        torch.backends.cudnn.benchmark = not before[3]
                        raise ValueError('fixture failure')
        self.assertEqual(random.getstate(), py)
        after_rng = np.random.get_state(); self.assertEqual(after_rng[0], npr[0])
        np.testing.assert_array_equal(after_rng[1], npr[1]); self.assertEqual(after_rng[2:], npr[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu))
        self.assertEqual((torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                          torch.backends.cudnn.benchmark, torch.are_deterministic_algorithms_enabled(), torch.get_default_dtype()), before)

    def test_05_budget_fresh_and_two_inference_seeds(self):
        self.assertEqual(M.BUDGETS, {'smoke': (300, 330), 'full': (10800, 10830)})
        self.assertEqual(M.SEEDS, (20261106, 20261107))
        self.assertNotEqual(IO.stable_seed(20261106, 'val', 'scene0081_00'), IO.stable_seed(20261107, 'val', 'scene0081_00'))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'; out.mkdir()
            terminal = M.Terminal(out, 'smoke', 20261106, started=M.time.monotonic()-301)
            with self.assertRaises(TimeoutError):
                terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('fixture budget'), {}, [], None))
            self.assertEqual(M.read_json(out / 'summary.json')['status'], 'timeout')
            args = ['--stage', 'smoke', '--seed', '20261106']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('stage', 'seed', 'out_dir'):
                    args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                M.main(args)


if __name__ == '__main__':
    unittest.main()
