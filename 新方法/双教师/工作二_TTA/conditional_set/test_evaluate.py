"""N18 sealed metrics: three NumPy-only tests, no model fitting or labels from assets."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('_n18_metric_tests', Path(__file__).with_name('evaluate.py'))
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class EvaluationTests(unittest.TestCase):
    def test_class_within_room_balance_and_harmonic_formula(self):
        labels = np.concatenate((np.arange(57), np.zeros(100, np.int64)))
        rooms = np.concatenate((np.full(57, 'one'), np.full(100, 'two')))
        prediction = np.concatenate((np.arange(57), np.ones(100, np.int64)))
        record = evaluator.metrics(labels, rooms, prediction)
        base = 100 * 11.5 / 12
        self.assertEqual(record['class_room_accuracy'][0], .5)
        self.assertEqual(record['class_room_count'][0], 2)
        self.assertAlmostEqual(record['B_A'], base)
        self.assertEqual(record['N_A'], 100.)
        self.assertAlmostEqual(record['H_A'], 2 * base * 100 / (base + 100))

    def test_each_training_seed_must_pass_with_no_seed_averaging(self):
        labels = np.repeat(np.arange(57, dtype=np.int64), 6)
        rooms = np.tile(np.asarray(['a', 'a', 'a', 'b', 'b', 'b']), 57)
        source, main = labels.copy(), labels.copy()
        source[np.arange(len(labels)) % 6 >= 4] = (source[np.arange(len(labels)) % 6 >= 4] + 1) % 57
        main[np.arange(len(labels)) % 6 == 5] = (main[np.arange(len(labels)) % 6 == 5] + 1) % 57
        pred = np.broadcast_to(source, (2, 7, len(labels))).copy()
        pred[:, 1] = main
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertEqual(result['main_index'], 1)
        self.assertEqual(result['main_branch'], 'relation_main')
        self.assertEqual(result['control_indices'], [2, 3, 4, 5, 6])
        self.assertEqual(result['decision'], 'support_probe_pass')
        self.assertFalse(result['formal_eligible'])
        self.assertFalse(result['method_success'])
        self.assertFalse(result['formal_source_seeds_verified'])
        pred[1, 1] = source
        stopped = evaluator.evaluate(labels, rooms, pred)
        self.assertTrue(stopped['seeds']['42']['passed'])
        self.assertFalse(stopped['seeds']['43']['passed'])
        self.assertFalse(stopped['seeds']['43']['gates']['net_source'])
        self.assertFalse(stopped['seeds']['43']['gates']['differs_from_source'])
        self.assertEqual(stopped['decision'], 'stop')

    def test_all_five_strong_controls_and_seed_specific_best_cannot_be_dropped(self):
        labels = np.repeat(np.arange(57, dtype=np.int64), 2)
        rooms = np.tile(np.asarray(['a', 'b']), 57)
        source = (labels + 1) % 57
        for index in evaluator.CONTROLS:
            with self.subTest(index=index):
                pred = np.broadcast_to(source, (2, 7, len(labels))).copy()
                pred[:, 1] = labels
                pred[:, index] = labels
                result = evaluator.evaluate(labels, rooms, pred)
                for seed in ('42', '43'):
                    record = result['seeds'][seed]
                    self.assertEqual(record['best_control_index'], index)
                    self.assertFalse(record['gates']['versus_best_control'])
                    self.assertFalse(record['gates']['net_control'])
                    self.assertFalse(record['gates']['differs_from_best'])
                self.assertEqual(result['decision'], 'stop')
        pred = np.broadcast_to(source, (2, 7, len(labels))).copy()
        pred[:, 1] = labels
        pred[0, 2], pred[1, 4] = labels, labels
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertEqual(result['seeds']['42']['best_control_index'], 2)
        self.assertEqual(result['seeds']['43']['best_control_index'], 4)
        with self.assertRaisesRegex(ValueError, 'two-seed seven-branch'):
            evaluator.evaluate(labels, rooms, pred[:, :5])
        pred[1, 5, 0] = labels[0]
        with self.assertRaisesRegex(ValueError, 'frozen source/control'):
            evaluator.evaluate(labels, rooms, pred)


if __name__ == '__main__':
    unittest.main(verbosity=2)
