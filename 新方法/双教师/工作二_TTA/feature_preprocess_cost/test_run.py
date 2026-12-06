"""CPU-only checks for the single-arm cost worker."""
import importlib.util
from pathlib import Path
import random
import tempfile
import types
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('feature_cost_worker', str(HERE / 'run.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
fee_path = HERE.parent / 'score_cost' / 'run_v2.py'
if not fee_path.is_file():
    fee_path = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_cost_v2_20261108/code_v1/run.py')
spec = importlib.util.spec_from_file_location('fee_v2', str(fee_path))
fee = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fee)


class FakeTorch:
    float64 = np.float64
    @staticmethod
    def as_tensor(value, dtype=None): return np.asarray(value, dtype=dtype)


class Operators:
    def __init__(self):
        self.calls = []
        self.calibration = types.SimpleNamespace(predict_scores=self.raw, newmix=self.mix)
    def raw(self, x, state, device, batch_size):
        self.calls.append(('raw', device, batch_size)); return np.ones((len(x), 57), np.float64)
    def predict_scores(self, x, state, device, batch_size):
        self.calls.append(('cl2', device, batch_size)); return np.ones((len(x), 57), np.float64)
    def query_valid(self, x, variant, mean):
        self.calls.append(('valid', variant)); return np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 0)
    @staticmethod
    def mix(p, scores, temperature, alpha): return p.astype(np.float64)


class Tests(unittest.TestCase):
    def setUp(self):
        self.query = {'prob': np.full((3, 57), 1/57, np.float32), 'feat': np.ones((3, 256), np.float32)}
        self.query['feat'][1] = 0
        self.models = {'raw_B': np.ones((256, 57)), 'W': np.ones((256, 512)),
                       'cl2_B': np.ones((256, 57)), 'cl2_mean': np.zeros(256)}
        self.selection = {'variants': {a: {'temperature': 1., 'alpha': .4} for a in ('raw', 'cl2')}}
        self.op = Operators()

    def predict(self, arm):
        return worker.single_predict(self.query, arm, self.selection, self.models, self.op, FakeTorch, lambda: None, device='cpu')

    def test_source_has_no_scoring(self):
        result = self.predict('source_with_features')
        self.assertIs(result['prob'], self.query['prob']); self.assertEqual(self.op.calls, [])
        self.assertEqual(result['timings']['score_seconds'], 0.)

    def test_raw_only_and_fallback(self):
        result = self.predict('raw')
        self.assertEqual(self.op.calls, [('raw', 'cpu', 1024)])
        self.assertEqual(result['checks']['invalid_feature_rows'], [1])
        self.assertEqual(result['prob'][1].tobytes(), self.query['prob'][1].tobytes())
        self.assertEqual(worker.validate_scores(self.query, result['sample'], lambda: None), 0.)

    def test_cl2_only_and_fallback(self):
        result = self.predict('cl2')
        self.assertEqual(self.op.calls, [('valid', 'cl2'), ('cl2', 'cpu', 1024)])
        self.assertEqual(result['checks']['invalid_feature_rows'], [1])
        self.assertEqual(result['prob'][1].tobytes(), self.query['prob'][1].tobytes())

    def test_initialize_restores_rng(self):
        from contextlib import contextmanager
        @contextmanager
        def rng(seed):
            state = random.getstate()
            try:
                random.seed(seed); yield
            finally: random.setstate(state)
        class Extractor:
            _rng = staticmethod(rng)
            def _dataset(self, split): random.random(); self.split = split
        terminal = types.SimpleNamespace(check=lambda: None, cost={})
        extractor = Extractor(); before = random.getstate()
        fee.initialize_dataset(extractor, types.SimpleNamespace(stable_seed=lambda *x: 42), None, terminal, device='cpu')
        self.assertEqual(before, random.getstate()); self.assertEqual(extractor.split, 'val')
        self.assertGreaterEqual(terminal.cost['dataset_initialization_seconds'], 0.)

    def test_reference_mismatch_leaves_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ids = np.arange(3, dtype=np.int64); prob = self.query['prob']; pred = prob.argmax(1).astype(np.uint8)
            paths = {'prediction': 'p.npz', 'sample': 's.npz', 'checks': 'c.json'}
            worker.write_npz(root/paths['prediction'], dict(scene=np.asarray('scene0000_00'), point_id=ids, pred=np.zeros((6,3),np.uint8), branches=np.asarray(worker.BRANCHES)))
            worker.write_npz(root/paths['sample'], dict(scene=np.asarray('scene0000_00'), point_id=ids, prob=np.zeros((6,3,57),np.float32), branches=np.asarray(worker.BRANCHES)))
            worker.write_json(root/paths['checks'], {})
            output = root/'saved_prediction.npz'; worker.write_npz(output, {'pred': pred})
            record = dict(scene='scene0000_00', paths=paths, sha256={k: worker.sha(root/v) for k,v in paths.items()})
            ref = types.SimpleNamespace(safe_path=lambda r, n: Path(r)/n)
            with self.assertRaisesRegex(ValueError, 'sample mismatch'):
                worker.reference_scene(ref, root, record, 'source_with_features', ids, pred, prob, worker.probability_sha(prob))
            self.assertTrue(output.is_file())

    def test_failure_cost_is_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); out = root/'new_output'
            argv = ['--arm', 'raw', '--round', '1']
            for key in ('plan', 'protocol', 'fee-reference', 'full-reference', 'full-worker', 'adapter-worker',
                        'core', 'cache-worker', 'extractor', 'config', 'checkpoint', 'selection-dir', 'reference-prediction-dir'):
                argv += ['--'+key, str(root/('input_'+key))]
            argv += ['--worker-sha256', '0'*64, '--out-dir', str(out)]
            self.assertEqual(worker.main(argv), 1)
            self.assertTrue((out/'failure_cost.json').is_file())
            self.assertEqual(worker.read_json(out/'summary.json')['status'], 'failed')
            self.assertFalse((out/'cost_seal.json').exists())

    def test_cli_and_hash_format(self):
        self.assertEqual(worker.parser()._option_string_actions['--arm'].choices, worker.ARMS)
        p = np.ascontiguousarray(self.query['prob']); self.assertEqual(len(worker.probability_sha(p)), 64)
        self.assertEqual(fee.gpu_finish(None, 'cpu', fee.gpu_start(None, 'cpu'))['peak_allocated_bytes'], None)


if __name__ == '__main__': unittest.main()
