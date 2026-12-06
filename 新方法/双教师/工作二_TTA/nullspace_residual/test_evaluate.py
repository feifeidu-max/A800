"""Synthetic acceptance tests for the precommitted support gate."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('_n16_support_metrics', Path(__file__).with_name('evaluate.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GateTests(unittest.TestCase):
    def test_each_seed_must_pass(self):
        labels = np.repeat(np.arange(57, dtype=np.int64), 6)
        rooms = np.tile(np.array(['a', 'a', 'a', 'b', 'b', 'b']), 57)
        source = labels.copy()
        source[np.arange(len(labels)) % 6 >= 4] = (source[np.arange(len(labels)) % 6 >= 4] + 1) % 57
        main = labels.copy()
        main[np.arange(len(labels)) % 6 == 5] = (main[np.arange(len(labels)) % 6 == 5] + 1) % 57
        pred = np.broadcast_to(source, (2, 5, len(labels))).copy()
        pred[:, 4] = main
        result = module.evaluate(labels, rooms, pred)
        self.assertEqual(result['decision'], 'support_probe_pass')
        self.assertFalse(result['formal_eligible'])
        pred[1, 4] = source
        result = module.evaluate(labels, rooms, pred)
        self.assertTrue(result['seeds']['42']['passed'])
        self.assertFalse(result['seeds']['43']['passed'])
        self.assertEqual(result['decision'], 'stop')

    def test_best_control_cannot_be_ignored(self):
        labels = np.repeat(np.arange(57, dtype=np.int64), 2)
        rooms = np.tile(np.array(['a', 'b']), 57)
        pred = np.broadcast_to(labels, (2, 5, len(labels))).copy()
        pred[:, 0, ::2] = (pred[:, 0, ::2] + 1) % 57
        result = module.evaluate(labels, rooms, pred)
        for record in result['seeds'].values():
            self.assertFalse(record['gates']['versus_best_control'])
            self.assertFalse(record['gates']['net_control'])
            self.assertFalse(record['gates']['differs_from_best'])
        self.assertEqual(result['decision'], 'stop')

    def test_class_within_room_balance(self):
        labels = np.arange(57, dtype=np.int64)
        rooms = np.full(57, 'first')
        prediction = labels.copy()
        labels = np.concatenate((labels, np.zeros(100, np.int64)))
        rooms = np.concatenate((rooms, np.full(100, 'second')))
        prediction = np.concatenate((prediction, np.ones(100, np.int64)))
        record = module.metrics(labels, rooms, prediction)
        self.assertEqual(record['class_room_accuracy'][0], .5)
        self.assertAlmostEqual(record['B_A'], 100 * 11.5 / 12)
        self.assertEqual(record['N_A'], 100.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
