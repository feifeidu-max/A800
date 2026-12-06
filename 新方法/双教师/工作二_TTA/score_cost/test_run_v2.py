"""Five CPU-only synthetic tests for the v2 single-pipeline cost worker."""
import importlib.util
from contextlib import contextmanager
import json
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
LOCAL = (ROOT / 'score_full' / 'run.py').is_file()
M = module(HERE / 'run_v2.py' if (HERE / 'run_v2.py').is_file() else HERE / 'run.py', '_cost_worker_v2_test')
FULL = module(ROOT / 'score_full' / 'run.py' if LOCAL else REMOTE / 'work2_score_full_20261108' / 'code_v1' / 'run.py',
              '_cost_full_test')
REF = module(ROOT / 'frozen_cache' / 'run.py' if LOCAL else REMOTE / 'work2_frozen_cache_20261108' / 'code_v1' / 'run.py',
             '_cost_ref_test')
IO = module(ROOT / 'joint_inference' / 'feature_io.py' if LOCAL else REMOTE / 'work2_joint_20261106' / 'code' / 'feature_io.py',
            '_cost_io_test')
TORCH = None


def geometry(root, scene, n):
    folder = root / 'val' / scene; folder.mkdir(parents=True)
    result = {}
    for kind in ('coord', 'color', 'normal'):
        path = folder / (kind + '.npy'); np.save(path, np.zeros((n, 3), np.float32))
        result[kind] = dict(path=str(path), sha256=M.sha(path), shape=[n, 3], dtype='float32', bytes=path.stat().st_size)
    return dict(scene=scene, physical_room=scene[:9], points=n, geometry=result)


def probability(n):
    p = np.zeros((n, 57), np.float32); p[:, 0] = .75; p[:, 1] = .25
    return p


class HookHandle:
    def __init__(self, hooks, callback):
        self.hooks, self.callback = hooks, callback
    def remove(self):
        self.hooks.remove(self.callback)


class DummyModel:
    def __init__(self):
        self.pre, self.post = [], []
    def register_forward_pre_hook(self, callback):
        self.pre.append(callback); return HookHandle(self.pre, callback)
    def register_forward_hook(self, callback):
        self.post.append(callback); return HookHandle(self.post, callback)
    def __call__(self, value):
        for callback in list(self.pre): callback(self, (value,))
        for callback in list(self.post): callback(self, (value,), value)
        return value


class FakeExtractor:
    def __init__(self):
        self.model = DummyModel(); self.calls = 0; self.dataset_calls = []
        self.rng_seeds = []; self.in_rng = False

    @contextmanager
    def _rng(self, seed):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        self.rng_seeds.append(seed); self.in_rng = True
        try:
            random.seed(seed); np.random.seed(seed); yield
        finally:
            random.setstate(python_state); np.random.set_state(numpy_state); self.in_rng = False

    def _dataset(self, split):
        if not self.in_rng:
            raise AssertionError('dataset constructed outside RNG scope')
        self.dataset_calls.append(split)
        random.random(); np.random.random()
        return object()

    def sha256_model(self):
        return M.MODEL_SHA

    def extract_scene(self, scene, split='val'):
        self.calls += 1; self.model(0); self.model(0)
        n = 4; feat = np.ones((n, 256), np.float32)
        return dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32), feat=feat,
                    prob=probability(n), timings=dict(prepare_s=0., forward_s=0., aggregate_s=0., total_s=0., fragments=2),
                    checks=dict(query_gt_loaded=False, same_forward=True, amp=False, point_id_is_raw_row=True,
                                raw_points=n, scene_seed=IO.stable_seed(M.SEED, 'val', scene), min_point_visits=1,
                                max_point_visits=2, original_mapping='identity'))


class FakeFee:
    def __init__(self):
        self.probability_calls = 0; self.single_calls = []

    def extract_probability(self, extractor, io, scene, split='val', on_fragment=None):
        self.probability_calls += 1
        for index in (1, 2):
            extractor.model(0); on_fragment(index, 2)
        return dict(point_id=np.arange(4, dtype=np.int64), prob=probability(4),
                    timings=dict(prepare_s=0., forward_s=0., aggregate_s=0., total_s=0., fragments=2),
                    checks=dict(query_gt_loaded=False, point_id_is_raw_row=True, raw_points=4,
                                scene_seed=io.stable_seed(M.SEED, 'val', scene), feature_hook=False,
                                feature_copy=False, feature_aggregation=False))

    def single_predict(self, query, variant, selection, models, cal, op, torch, device='cuda:0', check=None):
        self.single_calls.append(variant); p = query['prob'].copy()
        return dict(prob=p, pred=p.argmax(1).astype(np.uint8), checks=dict(variant=variant),
                    timings=dict(score_seconds=0., mix_seconds=0., blocks=1))


class FakeCalibration:
    @staticmethod
    def probability_gate(p, n):
        if p.shape != (n, 57) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1.):
            raise ValueError('bad probability')


def reference(root, scene, n=4, wrong=False):
    p = probability(n); pred = np.stack([p.argmax(1).astype(np.uint8)] * 5)
    if wrong: pred[4, 0] = 1
    pred_name, check_name = 'reference.npz', 'reference_checks.json'
    np.savez(root / pred_name, scene=np.asarray(scene), point_id=np.arange(n, dtype=np.int64), pred=pred,
             branches=np.asarray(M.BRANCHES))
    digest = M.probability_sha(p)
    M.write_json(root / check_name, dict(full_probability_saved=False, probability_sha256={b: digest for b in M.BRANCHES}))
    return dict(scene=scene, paths=dict(prediction=pred_name, checks=check_name),
                sha256=dict(prediction=M.sha(root / pred_name), checks=M.sha(root / check_name)))


def one_scene(root, arm, wrong=False):
    scene = 'scene1000_00'; row = geometry(root / 'data', scene, 4)
    out = root / 'out'; out.mkdir(); refdir = root / 'ref'; refdir.mkdir()
    record = reference(refdir, scene, wrong=wrong); extractor = FakeExtractor(); fee = FakeFee()
    terminal = M.Terminal(out, arm, 1)
    result = M.scene_loop(out, [row], extractor, IO, fee, {}, {}, FakeCalibration(), None, TORCH, terminal, FULL, REF,
                          refdir, {'scene_predictions': [record]}, device='cpu')
    return result, terminal, extractor, fee, out


class CostWorkerTests(unittest.TestCase):
    def test_01_fixed_quantile_order(self):
        rows = [dict(scene='scene%04d_00' % i, points=i+1) for i in range(312)]
        expected = (rows[77]['scene'], rows[155]['scene'], rows[233]['scene'])
        with mock.patch.object(M, 'SCENES', expected), mock.patch.object(M, 'POINTS', (78, 156, 234)):
            self.assertEqual([r['scene'] for r in M.quantile_rows(list(reversed(rows)))], list(expected))
            rows[77]['scene'] = 'scene9999_00'
            with self.assertRaises(ValueError): M.quantile_rows(rows)

    def test_02_all_arms_only_single_pipeline(self):
        for arm in M.ARMS:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as folder:
                records, terminal, extractor, fee, out = one_scene(Path(folder), arm)
                self.assertEqual(terminal.forward_attempted, 2); self.assertEqual(terminal.forward_completed, 2)
                self.assertEqual(terminal.completed_scenes, 1); self.assertEqual(records[0]['points'], 4)
                self.assertEqual(fee.probability_calls, int(arm == 'source_probability'))
                self.assertEqual(extractor.calls, int(arm != 'source_probability'))
                self.assertEqual(fee.single_calls, [] if arm in M.ARMS[:2] else [arm])
                cost = terminal.cost['scenes'][0]
                self.assertGreaterEqual(cost['online_wall_seconds'], cost['save_prediction_seconds'])
                self.assertEqual(cost['fragments'], 2)
                checks = M.read_json(out / 'checks_scene1000_00.json')
                self.assertTrue(checks['reference_prediction_exact']); self.assertTrue(checks['reference_probability_sha_exact'])
                self.assertFalse(checks['query_labels_read']); self.assertFalse(checks['full_probability_saved'])

    def test_03_reference_mismatch_retains_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, 'reference prediction mismatch'):
                one_scene(root, 'random_relu', wrong=True)
            self.assertTrue((root / 'out' / 'predictions_scene1000_00.npz').exists())
            self.assertFalse((root / 'out' / 'cost_seal.json').exists())

    def test_04_exception_removes_hooks_and_keeps_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); row = geometry(root / 'data', 'scene1000_00', 4)
            out = root / 'out'; out.mkdir(); extractor = FakeExtractor(); terminal = M.Terminal(out, 'linear', 1)
            def fail(scene, split='val'):
                extractor.model(0); raise ValueError('synthetic')
            extractor.extract_scene = fail
            with self.assertRaisesRegex(ValueError, 'synthetic'):
                M.scene_loop(out, [row], extractor, IO, FakeFee(), {}, {}, FakeCalibration(), None, TORCH,
                             terminal, FULL, REF, root, {'scene_predictions': []}, device='cpu')
            self.assertEqual(terminal.forward_attempted, 1); self.assertEqual(terminal.forward_completed, 1)
            self.assertEqual(terminal.completed_scenes, 0); self.assertEqual(extractor.model.pre, [])
            self.assertEqual(extractor.model.post, []); self.assertIn('synthetic', terminal.cost['active_scene']['error'])

    def test_05_progress_budget_fresh_and_no_autonext(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); term = M.Terminal(root, 'linear', 2)
            extractor = FakeExtractor(); python_state, numpy_state = random.getstate(), np.random.get_state()
            start = M.time.perf_counter(); M.initialize_dataset(extractor, IO, TORCH, term, device='cpu')
            elapsed = M.time.perf_counter() - start
            self.assertEqual(extractor.dataset_calls, ['val'])
            self.assertEqual(extractor.rng_seeds, [IO.stable_seed(M.SEED, 'val', M.SCENES[0])])
            self.assertEqual(extractor.calls, 0); self.assertEqual(term.forward_completed, 0)
            self.assertEqual(random.getstate(), python_state)
            after = np.random.get_state(); self.assertEqual(after[0], numpy_state[0])
            np.testing.assert_array_equal(after[1], numpy_state[1]); self.assertEqual(after[2:], numpy_state[2:])
            self.assertGreaterEqual(term.cost['dataset_initialization_seconds'], 0.)
            self.assertGreaterEqual(elapsed, term.cost['dataset_initialization_seconds'])
            term.progress('scene', 1, scene='scene1000_00')
            progress = M.read_json(root / 'progress.json')
            self.assertEqual((progress['index'], progress['total'], progress['arm'], progress['round']), (1, 3, 'linear', 2))
            expired = M.Terminal(root, 'linear', 1, started=M.time.monotonic()-1801)
            with self.assertRaises(TimeoutError): expired.check()
            args = ['--arm', 'linear', '--round', '1']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('arm', 'round', 'out_dir'):
                    args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(root)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
            self.assertEqual(M.INNER, 1800); self.assertEqual(M.OUTER, 1830)


if __name__ == '__main__':
    unittest.main(verbosity=2)
