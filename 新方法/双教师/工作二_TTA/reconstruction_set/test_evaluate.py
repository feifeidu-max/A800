"""N17 fixed metric/control gates on synthetic support points only."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('_n17_metric_tests', Path(__file__).with_name('evaluate.py'))
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class EvaluationTests(unittest.TestCase):
    def test_class_within_room_balance_and_harmonic_formula(self):
        labels = np.concatenate((np.arange(57), np.zeros(100, np.int64)))
        rooms = np.concatenate((np.full(57, 'one'), np.full(100, 'two')))
        prediction = np.concatenate((np.arange(57), np.ones(100, np.int64)))
        record = evaluator.metrics(labels, rooms, prediction)
        self.assertEqual(record['class_room_accuracy'][0], .5)
        self.assertEqual(record['class_room_count'][0], 2)
        base = 100 * 11.5 / 12
        self.assertAlmostEqual(record['B_A'], base)
        self.assertEqual(record['N_A'], 100.)
        self.assertAlmostEqual(record['H_A'], 2 * base * 100 / (base + 100))

    def test_main_index_all_gates_and_differences(self):
        labels = np.repeat(np.arange(57, dtype=np.int64), 6)
        rooms = np.tile(np.asarray(['a', 'a', 'a', 'b', 'b', 'b']), 57)
        source, main = labels.copy(), labels.copy()
        source[np.arange(len(labels)) % 6 >= 4] = (source[np.arange(len(labels)) % 6 >= 4] + 1) % 57
        main[np.arange(len(labels)) % 6 == 5] = (main[np.arange(len(labels)) % 6 == 5] + 1) % 57
        pred = np.broadcast_to(source, (12, len(labels))).copy()
        pred[9] = main
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertEqual(result['main_index'], 9)
        self.assertEqual(result['main_branch'], 'room_worst')
        self.assertEqual(result['control_indices'], list(range(1, 9)) + [10, 11])
        self.assertTrue(all(result['gates'].values()))
        self.assertEqual(result['decision'], 'support_probe_pass')
        self.assertFalse(result['formal_eligible'])
        self.assertFalse(result['formal_source_seeds_verified'])
        self.assertFalse(result['method_success'])
        self.assertGreater(result['versus_source']['net_corrected'], 0)
        pred[9] = source
        stopped = evaluator.evaluate(labels, rooms, pred)
        self.assertEqual(stopped['decision'], 'stop')
        self.assertFalse(stopped['gates']['net_source'])
        self.assertFalse(stopped['gates']['differs_from_source'])

    def test_every_primitive_and_CE_strongest_control_cannot_be_dropped(self):
        labels = np.repeat(np.arange(57, dtype=np.int64), 2)
        rooms = np.tile(np.asarray(['a', 'b']), 57)
        source = (labels + 1) % 57
        for index in evaluator.CONTROLS:
            with self.subTest(index=index):
                pred = np.broadcast_to(source, (12, len(labels))).copy()
                pred[9] = labels
                pred[index] = labels
                result = evaluator.evaluate(labels, rooms, pred)
                self.assertEqual(result['best_control_index'], index)
                self.assertFalse(result['gates']['versus_best_control'])
                self.assertFalse(result['gates']['net_control'])
                self.assertFalse(result['gates']['differs_from_best'])
                self.assertEqual(result['decision'], 'stop')
        with self.assertRaisesRegex(ValueError, 'all 12'):
            evaluator.evaluate(labels, rooms, pred[:10])


if __name__ == '__main__':
    unittest.main(verbosity=2)
