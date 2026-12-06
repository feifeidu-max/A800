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
    def query_valid(features, variant, mean):
        valid = np.isfinite(features).all(1)
        values = np.where(np.isfinite(features), features, 0).astype(np.float64)
        valid &= np.linalg.norm(values, axis=1) > 1e-12
        if variant == 'cl2':
            valid &= np.linalg.norm(values-mean, axis=1) > 1e-12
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
        variants = {v: dict(alpha=.1, temperature=1., lambda_rel=.1) for v in ('raw', 'l2', 'cl2')}
        selection = dict(variants=variants, winner=dict(variant='cl2', alpha=.1))
        models = {'W': np.zeros((256, 512), np.float64)}
        for v in variants:
            models[v+'_B'] = np.zeros((256, 57), np.float64)
            models[v+'_mean'] = np.ones(256, np.float64) if v == 'cl2' else np.empty(0, np.float64)
            models[v+'_fitted'] = np.asarray(True)
        probs, pred, checks, _ = run.predict_scene(query, selection, models, FakeCore(), FakeTorch(), lambda: None, 'cpu')
        self.assertEqual(checks['invalid_feature_rows'], [1, 2])
        self.assertEqual(checks['invalid_rows_by_variant']['cl2'], [0, 1, 2, 3])
        self.assertTrue(checks['selected_exact'])
        self.assertTrue(np.array_equal(probs[5], probs[4]))
        self.assertTrue(np.array_equal(pred, probs.argmax(2)))

    def test_unfitted_cl2_does_not_transform(self):
        query = self.query()
        variants = {v: dict(alpha=0., temperature=None, lambda_rel=None) for v in ('raw', 'l2', 'cl2')}
        models = {v+'_mean': np.empty(0, np.float64) for v in variants}
        models.update({v+'_fitted': np.asarray(False) for v in variants})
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

    def test_bad_old_seal(self):
        with self.assertRaises(ValueError): run.verify_old('unused', '0'*64, None, lambda: None, False)


if __name__ == '__main__':
    unittest.main()
