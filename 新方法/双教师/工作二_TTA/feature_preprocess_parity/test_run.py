#!/usr/bin/env python3
"""CPU-only tests; run with python -I test_run.py."""
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

PATH = Path(__file__).resolve().with_name('run.py')
spec = importlib.util.spec_from_file_location('_parity_under_test', str(PATH))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tensor:
    def __init__(self, array): self.array = np.asarray(array)
    def cpu(self): return self
    def numpy(self): return self.array


class FakeTorch:
    float64 = np.float64
    @staticmethod
    def as_tensor(value, dtype): return np.asarray(value, dtype=dtype)
    @staticmethod
    def get_rng_state(): return Tensor(np.arange(10, dtype=np.uint8))


class Calibration:
    def __init__(self): self.calls = []
    def predict_scores(self, feat, state, device, batch_size):
        self.calls.append((device, len(feat)))
        return np.repeat(feat[:, :1].astype(np.float64), 57, axis=1)
    def newmix(self, p, scores, temperature, alpha):
        return p.astype(np.float64) + scores * .001


def query():
    feat = np.ones((3, 256), dtype=np.float32)
    feat[1] = 0
    feat[2, 0] = np.nan
    return dict(point_id=np.arange(3, dtype=np.int64), feat=feat,
                prob=np.full((3, 57), 1/57, dtype=np.float32))


def selection(): return {'variants': {'raw': {'temperature': .06221638386260307, 'alpha': .4}}}


class Tests(unittest.TestCase):
    def test_raw_invalid_mask_and_single_full_score(self):
        cal = Calibration(); q = query()
        valid, scores, prob, pred, delta = runner.raw_predict(q, selection(),
            {'raw_B': [1], 'W': [1]}, types.SimpleNamespace(calibration=cal), FakeTorch, lambda: None)
        np.testing.assert_array_equal(valid, [True, False, False])
        np.testing.assert_array_equal(scores[1:], 0)
        np.testing.assert_array_equal(prob[1:], q['prob'][1:])
        self.assertEqual(scores.dtype, np.float64); self.assertEqual(pred.dtype, np.uint8)
        self.assertEqual(delta, 0); self.assertEqual(cal.calls, [('cuda:0', 1), ('cpu', 1)])

    def test_nonfinite_score_rejected(self):
        class Bad(Calibration):
            def predict_scores(self, feat, state, device, batch_size):
                return np.full((len(feat), 57), np.nan)
        with self.assertRaisesRegex(ValueError, 'score schema'):
            runner.raw_predict(query(), selection(), {'raw_B': [1], 'W': [1]},
                types.SimpleNamespace(calibration=Bad()), FakeTorch, lambda: None)

    def test_rng_hash_does_not_advance_rng(self):
        py = random.getstate(); npstate = np.random.get_state()
        first = runner.rng_fingerprint(FakeTorch, cuda=False)
        second = runner.rng_fingerprint(FakeTorch, cuda=False)
        self.assertEqual(first, second); self.assertEqual(py, random.getstate())
        current = np.random.get_state()
        self.assertEqual(npstate[0], current[0]); np.testing.assert_array_equal(npstate[1], current[1])
        self.assertEqual(npstate[2:], current[2:])

    def test_source_saved_before_later_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); q = query(); runner.save_source(out, q)
            with self.assertRaises(ValueError): runner.need(False, 'later comparison failure')
            with np.load(out/'source.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['point_id'], q['point_id'])
                np.testing.assert_array_equal(data['feat'], q['feat'])

    def test_false_parity_still_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in runner.MEMBERS: (out/name).write_bytes(name.encode())
            digest = runner.seal_output(out, 1, {'worker': 'a'}, False)
            seal = runner.read_json(out/'probe_seal.json')
            self.assertEqual(digest, runner.sha(out/'probe_seal.json'))
            self.assertFalse(seal['parity_passed']); self.assertEqual(seal['status'], 'sealed')
            self.assertEqual(len(seal['files']), 7)

    def test_failure_retains_counters_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            argv = ['--probe', '1']
            for name in ('plan','protocol','worker-sha256','fee-worker','fee-reference','full-reference',
                         'full-worker','adapter-worker','core','cache-worker','extractor','config','checkpoint',
                         'selection-dir','reference-prediction-dir'):
                argv += ['--'+name, str(Path(tmp)/name)]
            argv += ['--out-dir', str(out)]
            def fail(args, terminal):
                terminal.forward_attempted = 2; terminal.forward_completed = 1
                terminal.source_forward_executed = True
                terminal.trace['fragments'].append({'index': 1})
                raise ValueError('simulated failure')
            with patch.object(runner, 'execute', fail):
                self.assertEqual(runner.main(argv), 1)
            summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
            cost = json.loads((out/'failure_cost.json').read_text(encoding='utf-8'))
            trace = json.loads((out/'trace.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['completed']); self.assertEqual(cost['source_forward_attempted'], 2)
            self.assertEqual(cost['source_forward_fragment_calls'], 1); self.assertEqual(len(trace['fragments']), 1)


if __name__ == '__main__': unittest.main()
