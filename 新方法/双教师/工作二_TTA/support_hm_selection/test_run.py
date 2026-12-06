"""Synthetic-only tests for fixed support-HM selection and inference."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hm_run', str(HERE / 'run.py'))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class FakeTorch:
    float64 = np.float64

    @staticmethod
    def as_tensor(value, dtype):
        return np.asarray(value, dtype=dtype)


class FakeCalibration:
    @staticmethod
    def predict_scores(features, state, device, batch_size):
        return np.tile(np.arange(57, dtype=np.float64), (len(features), 1))

    @staticmethod
    def newmix(prob, scores, temperature, alpha):
        x = np.exp((scores - scores.max(1, keepdims=True)) / temperature)
        x /= x.sum(1, keepdims=True)
        mixed = (1-alpha)*prob.astype(np.float64) + alpha*x
        return mixed/mixed.sum(1, keepdims=True)


class FakePreprocess:
    @staticmethod
    def query_valid(features, variant, mean):
        x = features.astype(np.float64)
        valid = np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 0)
        if variant == 'l2':
            valid &= np.linalg.norm(x, axis=1) > 1e-12
        if variant == 'cl2':
            valid &= np.linalg.norm(x-mean, axis=1) > 1e-12
        return valid

    predict_scores = staticmethod(FakeCalibration.predict_scores)


class FakeCore:
    preprocess = FakePreprocess()
    calibration = FakeCalibration()


class RunTests(unittest.TestCase):
    def test_duplicate_priority_and_exact_tuple(self):
        source = dict(variant=None, lambda_rel=None, temperature=None, alpha=0.)
        raw = dict(variant='raw', lambda_rel=.1, temperature=1., alpha=.1)
        self.assertEqual(run.duplicate_of(source, source, source), 'source')
        self.assertEqual(run.duplicate_of(raw, raw, raw), 'original_linear')
        self.assertIsNone(run.duplicate_of(dict(raw, alpha=.2), raw, raw))

    def test_five_branch_fallback(self):
        feat = np.ones((5, 256), np.float32)
        feat[1] = 0.; feat[2, 0] = np.nan; feat[3] = 1e-15
        prob = np.full((5, 57), 1/57, np.float32)
        query = dict(point_id=np.arange(5, dtype=np.int64), coord=np.zeros((5, 3), np.float32), feat=feat, prob=prob)
        raw = dict(variant='raw', lambda_rel=.1, temperature=1., alpha=.1)
        nll = dict(variant='l2', lambda_rel=.1, temperature=1., alpha=.2)
        hm = dict(variant='cl2', lambda_rel=.01, temperature=1., alpha=.4)
        selection = dict(raw_tuple=raw, nll_winner=nll, winner=hm, duplicate_of=None)
        models = {'W': np.zeros((256,512), np.float64)}
        for name in ('raw', 'l2', 'hm'):
            models[name+'_B'] = np.zeros((256,57), np.float64)
            models[name+'_mean'] = np.ones(256, np.float64) if name == 'hm' else np.empty(0, np.float64)
        probs, pred, checks, _ = run.predict_scene(query, selection, models, FakeCore(), FakeTorch(), lambda: None, 'cpu')
        self.assertEqual(probs.shape, (5,5,57))
        self.assertEqual(checks['invalid_rows_by_variant']['original_linear'], [1,2])
        self.assertEqual(checks['invalid_rows_by_variant']['nll_selected'], [1,2,3])
        self.assertEqual(checks['invalid_rows_by_variant']['hm_selected'], [0,1,2,4])
        self.assertTrue(np.array_equal(probs[0], probs[1]))
        self.assertTrue(np.array_equal(pred, probs.argmax(2)))
        self.assertTrue(np.array_equal(probs[3,3], prob[3]))
        self.assertTrue(np.array_equal(probs[4,0], prob[0]))

    def test_fresh_npz_and_unsafe_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.npz'
            with self.assertRaises(ValueError): run.write_npz(path, {'x': np.array([object()])})
            run.write_npz(path, {'x': np.arange(3)})
            with self.assertRaises(FileExistsError): run.write_npz(path, {'x': np.arange(3)})

    def test_bad_old_seal(self):
        with self.assertRaises(ValueError): run.verify_old('unused', '0'*64, None, lambda: None, False)

    def test_failed_run_keeps_counts(self):
        def fail(args, terminal):
            terminal.fit_count = 1
            raise RuntimeError('synthetic')
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'fresh'; argv = ['--stage', 'select']
            for key in ('core', 'core-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'old-selection-dir',
                        'old-selection-seal-sha256', 'cache-worker', 'runtime-worker'):
                argv += ['--'+key, 'dummy']
            with patch.object(run, 'execute', side_effect=fail):
                self.assertEqual(run.main(argv+['--out-dir', str(out)]), 1)
            with (out/'failure_cost.json').open(encoding='utf-8') as stream:
                self.assertEqual(json.load(stream)['fit_count'], 1)
            self.assertFalse((out/'selection_seal.json').exists())

    def test_real_core_cpu_synthetic(self):
        try:
            import torch
        except (ImportError, OSError) as exc:
            self.skipTest('PyTorch unavailable: '+str(exc))
        core_spec = importlib.util.spec_from_file_location('hm_core_test', str(HERE/'operators.py'))
        core = importlib.util.module_from_spec(core_spec); core_spec.loader.exec_module(core)
        y = np.repeat(np.arange(57, dtype=np.int64), 2)
        rooms = np.tile(np.array(['room0', 'room1']), 57)
        p = np.full((len(y),57), 1/57, np.float32)
        scores = {v: {lam: np.zeros((len(y),57), np.float64) for lam in run.RIDGES} for v in ('raw','l2','cl2')}
        weights = core.calibration.training_weights(y, rooms)
        local = {}
        for variant in ('raw','l2','cl2'):
            grid = [dict(lambda_rel=None, temperature=None, alpha=0., nll=core.calibration.nll(p,y,weights))]
            for lam in run.RIDGES:
                for alpha in (.05,.1,.2,.4):
                    mixed = core.calibration.newmix(p, scores[variant][lam], 1., alpha)
                    grid.append(dict(lambda_rel=lam, temperature=1., alpha=alpha, nll=core.calibration.nll(mixed,y,weights)))
            local[variant] = dict(grid=grid, baseline_nll=grid[0]['nll'])
        old = core.preprocess.select_global(local); old['variants'] = local
        for variant in local:
            local[variant].update(alpha=0., lambda_rel=None, temperature=None)
        result = core.select_support(p, scores, y, rooms, old)
        source_data = dict(row_index=np.arange(len(y), dtype=np.int64), scene=np.full(len(y), 'synthetic'),
                           point_id=np.arange(len(y), dtype=np.int64), prob=p, feat=np.ones((len(y),256), np.float32))
        old_oof = dict(row_index=source_data['row_index'], scene=source_data['scene'], point_id=source_data['point_id'],
                       label=y, room=rooms, weight=weights, source_prob=p)
        for variant in scores:
            for lam, suffix in run.RIDGES.items():
                old_oof[variant+'_score_'+suffix] = scores[variant][lam]
        class Terminal:
            fit_count = 0
            final_fit_count = 0
            cost = {}
            def check(self):
                pass
        with patch.object(run, 'validate_oof'):
            chosen, output, models_out = run.run_selection(source_data, y, rooms, old, {}, old_oof,
                                                            {'files': {}}, core, Terminal())
        self.assertEqual(chosen['duplicate_of'], 'source')
        self.assertEqual(chosen['fit_count'], 0)
        self.assertTrue(np.array_equal(output['candidate_confusion'], result['candidate_confusion']))
        self.assertFalse(bool(models_out['hm_fitted']))
        self.assertEqual(result['winner']['alpha'], 0.)
        self.assertEqual(result['candidate_confusion'].shape, (37,57,57))
        self.assertEqual(result['hm_prob'].dtype, np.float32)
        query = dict(point_id=np.arange(2, dtype=np.int64), coord=np.zeros((2,3),np.float32),
                     feat=np.ones((2,256),np.float32), prob=p[:2].copy())
        source = dict(variant=None, lambda_rel=None, temperature=None, alpha=0.)
        selection = dict(raw_tuple=source, nll_winner=source, winner=source, duplicate_of='source')
        probs, _, checks, _ = run.predict_scene(query, selection, {}, core, torch, lambda: None, 'cpu')
        self.assertTrue(np.array_equal(probs[0], probs[4]))
        self.assertTrue(checks['selected_exact'])
        raw = dict(variant='raw', lambda_rel=.1, temperature=1., alpha=.1)
        nll = dict(variant='l2', lambda_rel=.1, temperature=1., alpha=.2)
        hm = dict(variant='cl2', lambda_rel=.01, temperature=1., alpha=.4)
        models = {'W': np.zeros((256,512), np.float64)}
        for name in ('raw', 'l2', 'hm'):
            models[name+'_B'] = np.arange(256*57, dtype=np.float64).reshape(256,57)*1e-6
            models[name+'_mean'] = np.zeros(256, np.float64) if name == 'hm' else np.empty(0, np.float64)
        selection = dict(raw_tuple=raw, nll_winner=nll, winner=hm, duplicate_of=None)
        probs, pred, checks, _ = run.predict_scene(query, selection, models, core, torch, lambda: None, 'cpu')
        self.assertEqual(probs.shape, (5,2,57))
        self.assertTrue(np.array_equal(pred, probs.argmax(axis=2)))
        self.assertTrue(all(value == 0 for value in checks['cpu_gpu_score_max_abs'].values()))


if __name__ == '__main__':
    unittest.main()
