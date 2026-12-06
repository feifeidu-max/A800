"""Synthetic interface tests; no GPU, support data, labels or experiment."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

spec = importlib.util.spec_from_file_location('feature_preprocess_run', str(Path(__file__).resolve().with_name('run.py')))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class FakeCalibration:
    @staticmethod
    def predict_scores(features, state, device, batch_size):
        return np.zeros((len(features), 57), np.float64)

    @staticmethod
    def newmix(prob, scores, temperature, alpha):
        p = (1-alpha)*prob.astype(np.float64) + alpha/57
        return p/p.sum(axis=1, keepdims=True)


class FakeCore:
    calibration = FakeCalibration()

    @staticmethod
    def query_valid(features):
        valid = np.isfinite(features).all(1)
        values = np.where(np.isfinite(features), features, 0).astype(np.float64)
        valid &= np.linalg.norm(values, axis=1) > 0
        return valid

    @staticmethod
    def predict_scores(features, state, device, batch_size):
        return np.zeros((len(features), 57), np.float64)


class FakeTorch:
    float64 = np.float64

    @staticmethod
    def as_tensor(value, dtype):
        return np.asarray(value, dtype=dtype)


class ContractTests(unittest.TestCase):
    def query(self):
        feat = np.ones((4, 256), np.float32)
        feat[1] = 0
        feat[2, 0] = np.nan
        return dict(point_id=np.arange(4, dtype=np.int64), coord=np.zeros((4, 3), np.float32),
                    feat=feat, prob=np.full((4, 57), 1/57, np.float32))

    def test_invalid_rows_fallback_and_selected_copy(self):
        query = self.query()
        variants = {v: dict(alpha=.1, temperature=1.) for v in ('raw', 'shrinkage', 'isotropic')}
        selection = dict(variants=variants, winner=dict(variant='isotropic', alpha=.1))
        models = {'W': np.zeros((256, 512), np.float64), 'raw_B': np.zeros((256, 57), np.float64)}
        for v in ('shrinkage', 'isotropic'):
            for key in ('B', 'bias', 'mu', 'tau', 'rho', 'residual', 'fitted'):
                models[v+'_'+key] = np.asarray(1.)
        probs, pred, checks, _ = run.predict_scene(query, selection, models, FakeCore(), FakeTorch(), lambda: None, 'cpu')
        self.assertEqual(checks['invalid_feature_rows'], [1, 2])
        self.assertEqual(checks['invalid_rows_by_variant']['isotropic'], [1, 2])
        self.assertTrue(checks['selected_exact'])
        self.assertTrue(np.array_equal(probs[5], probs[4]))
        self.assertTrue(np.array_equal(pred, probs.argmax(2)))

    def test_unfitted_locals_are_source(self):
        query = self.query()
        variants = {v: dict(alpha=0., temperature=None) for v in ('raw', 'shrinkage', 'isotropic')}
        models = {v+'_fitted': np.asarray(False) for v in variants}
        probs, _, checks, _ = run.predict_scene(query, dict(variants=variants, winner=dict(variant=None, alpha=0.)),
                                                models, FakeCore(), FakeTorch(), lambda: None, 'cpu')
        self.assertTrue(all(np.array_equal(p, query['prob']) for p in probs))
        self.assertEqual(checks['selected_branch'], 'source')

    def test_query_schema_rejects_invalid_coordinates(self):
        query = self.query(); query['coord'][0, 0] = np.nan
        with self.assertRaises(ValueError): run.query_gate(query, 4)

    def test_fixed_identity(self):
        class Args:
            core_sha256 = '1'*64
            protocol_sha256 = '2'*64
            worker_sha256 = '3'*64
        old = {'inputs': {'worker': '4'*64}, 'files': {'models.npz': '5'*64}}
        inputs = run.selection_inputs(Args(), old)
        self.assertEqual(inputs['runtime_worker'], run.RUNTIME_WORKER)
        self.assertEqual(inputs['source_support_seal'], run.SOURCE_SEAL_SHA)
        self.assertEqual(inputs['old_selection_files'], old['files'])

    def test_npz_no_object_and_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.npz'
            with self.assertRaises(ValueError): run.write_npz(path, {'bad': np.array([object()])})
            run.write_npz(path, {'ok': np.array([1])})
            with self.assertRaises(FileExistsError): run.write_npz(path, {'ok': np.array([1])})

    def test_partial_failure_keeps_real_counts(self):
        def fail(args, terminal):
            terminal.fit_count = terminal.oof_fit_count = 2
            terminal.temperature_fit_count = 1
            raise RuntimeError('synthetic failure')
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'fresh'
            argv = ['--stage', 'select']
            for key in ('core', 'core-sha256', 'protocol', 'protocol-sha256', 'worker-sha256',
                        'old-selection-dir', 'old-selection-seal-sha256', 'cache-worker', 'runtime-worker'):
                argv += ['--'+key, 'dummy']
            argv += ['--out-dir', str(out)]
            with patch.object(run, 'execute', side_effect=fail):
                self.assertEqual(run.main(argv), 1)
            with (out/'failure_cost.json').open(encoding='utf-8') as stream:
                cost = json.load(stream)
            with (out/'summary.json').open(encoding='utf-8') as stream:
                summary = json.load(stream)
            self.assertEqual((cost['fit_count'], cost['temperature_fit_count']), (2, 1))
            self.assertEqual((summary['fit_count'], summary['temperature_fit_count']), (2, 1))
            self.assertFalse((out/'selection_seal.json').exists())

    def selection_fixture(self):
        source = dict(variant=None, rho=None, temperature=None, alpha=0., nll=2.)
        grid = [source]
        for rho in (.01, .1, 1.):
            for alpha in (.05, .1, .2, .4):
                grid.append(dict(variant='isotropic' if rho == 1. else 'shrinkage', rho=rho,
                                 temperature=1., alpha=alpha, nll=1. if (rho, alpha) == (.1, .05) else 3.))
        variants = {'raw': dict(alpha=.1, temperature=1., lambda_rel=.1)}
        for name, rhos in (('shrinkage', (.01, .1)), ('isotropic', (1.,))):
            local = [{k: v for k, v in x.items() if k != 'variant'} for x in grid
                     if x['alpha'] == 0. or x['rho'] in rhos]
            best = next(x for x in local if x['nll'] == 1.) if name == 'shrinkage' else local[0]
            variants[name] = dict(rho=best['rho'], temperature=best['temperature'], alpha=best['alpha'],
                                  baseline_nll=2., selected_nll=best['nll'], improvement=2.-best['nll'], grid=local)
        w = np.zeros((256, 512), np.float64)
        models = dict(W=w, raw_B=np.zeros((256, 57), np.float64), raw_fitted=np.asarray(True),
                      raw_lambda_abs=np.asarray(1.), raw_residual=np.asarray(0.))
        for name in ('shrinkage', 'isotropic'):
            fitted = name == 'shrinkage'; models[name+'_fitted'] = np.asarray(fitted)
            values = dict(B=np.zeros((256, 57)), bias=np.zeros(57), mu=np.zeros((57, 256)),
                          tau=np.asarray(1.), rho=np.asarray(.1), residual=np.asarray(0.))
            for key, value in values.items(): models[name+'_'+key] = value if fitted else np.empty(0, np.float64)
        selection = dict(variants=variants, grid=grid, winner=next(x for x in grid if x['nll'] == 1.),
                         baseline_nll=2., selected_nll=1., improvement=1., old_models_sha256='old',
                         projection_sha256='synthetic', source_model_saw_support=True,
                         selection_is_unbiased_evaluation=False, query_labels_read=False,
                         fit_count=574, temperature_fit_count=3)
        return selection, models

    def test_selection_contract_and_tampering(self):
        import hashlib
        selection, models = self.selection_fixture()
        digest = hashlib.sha256(models['W'].tobytes()).hexdigest()
        selection['projection_sha256'] = digest
        with patch.object(run, 'W_SHA', digest):
            run.validate_new_selection(selection, models, {'old_selection_files': {'models.npz': 'old'}})
            selection['variants']['shrinkage']['rho'] = .01
            with self.assertRaises(ValueError):
                run.validate_new_selection(selection, models, {'old_selection_files': {'models.npz': 'old'}})

    def test_cpu_gpu_discrepancy_fails_closed(self):
        class Divergent(FakeCore):
            @staticmethod
            def predict_scores(features, state, device, batch_size):
                return np.full((len(features), 57), 1. if device == 'gpu' else 0., np.float64)
        query = self.query()
        variants = {v: dict(alpha=.1, temperature=1.) for v in ('raw', 'shrinkage', 'isotropic')}
        models = {'W': np.zeros((256, 512)), 'raw_B': np.zeros((256, 57))}
        for variant in ('shrinkage', 'isotropic'):
            for key in ('B', 'bias', 'mu', 'tau', 'rho', 'residual', 'fitted'):
                models[variant+'_'+key] = np.asarray(True)
        with self.assertRaises(ValueError):
            run.predict_scene(query, dict(variants=variants, winner=dict(variant='isotropic', alpha=.1)),
                              models, Divergent(), FakeTorch(), lambda: None, 'gpu')

    def test_real_core_predict_interface(self):
        try:
            import torch
        except ImportError as error:
            self.skipTest('Torch unavailable: '+str(error))
        core_path = Path(__file__).resolve().with_name('operators.py')
        spec = importlib.util.spec_from_file_location('_shrinkage_test_core', str(core_path))
        core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
        query = self.query()
        variants = {v: dict(alpha=.1, temperature=1.) for v in ('raw', 'shrinkage', 'isotropic')}
        models = {'W': np.zeros((256, 512), np.float64), 'raw_B': np.zeros((256, 57), np.float64)}
        for name in ('shrinkage', 'isotropic'):
            for key, value in dict(B=np.zeros((256, 57)), bias=np.arange(57, dtype=np.float64),
                                   mu=np.zeros((57, 256)), tau=np.asarray(1.), rho=np.asarray(1.),
                                   residual=np.asarray(0.), fitted=np.asarray(True)).items():
                models[name+'_'+key] = value
        probs, pred, checks, _ = run.predict_scene(query, dict(variants=variants, winner=dict(variant='isotropic', alpha=.1)),
                                                   models, core, torch, lambda: None, 'cpu')
        self.assertTrue(checks['selected_exact'])
        self.assertEqual(checks['invalid_feature_rows'], [1, 2])
        self.assertTrue(np.array_equal(probs[4, [1, 2]], query['prob'][[1, 2]]))
        self.assertTrue(np.array_equal(pred, probs.argmax(axis=2)))

    def test_bad_old_seal(self):
        with self.assertRaises(ValueError): run.verify_old('unused', '0'*64, None, lambda: None, False)


if __name__ == '__main__':
    unittest.main()
