"""Four NumPy-only N21 evaluation tests; no assets, model fits, or GPU access."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('_n21_metric_tests', Path(__file__).with_name('evaluate.py'))
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def fixture():
    labels = np.repeat(np.arange(57, dtype=np.int64), 6)
    rooms = np.tile(np.asarray(['a', 'a', 'a', 'b', 'b', 'b']), 57)
    source, main = labels.copy(), labels.copy()
    source[np.arange(len(labels)) % 6 >= 4] = (source[np.arange(len(labels)) % 6 >= 4] + 1) % 57
    main[np.arange(len(labels)) % 6 == 5] = (main[np.arange(len(labels)) % 6 == 5] + 1) % 57
    pred = np.broadcast_to(source, (2, 7, len(labels))).copy()
    pred[:, evaluator.MAIN] = main
    return labels, rooms, pred


class EvaluationTests(unittest.TestCase):
    def test_class_within_room_balance_and_harmonic(self):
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
        with self.assertRaisesRegex(ValueError, 'missing class'):
            evaluator.metrics(np.asarray([0]), np.asarray(['r']), np.asarray([0]))

    def test_each_residual_seed_must_pass_without_averaging(self):
        labels, rooms, pred = fixture()
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertEqual(result['main_index'], 4)
        self.assertEqual(result['main_branch'], 'triplet_crossroom')
        self.assertEqual(result['control_indices'], [1, 2, 3, 5, 6])
        self.assertEqual(result['decision'], 'support_probe_pass')
        self.assertFalse(result['formal_eligible'])
        self.assertFalse(result['method_success'])
        self.assertFalse(result['formal_source_seeds_verified'])
        pred[1, 4] = pred[1, 0]
        stopped = evaluator.evaluate(labels, rooms, pred)
        self.assertTrue(stopped['seeds']['42']['passed'])
        self.assertFalse(stopped['seeds']['43']['passed'])
        self.assertFalse(stopped['seeds']['43']['gates']['net_source'])
        self.assertFalse(stopped['all_residual_seeds_passed'])
        self.assertEqual(stopped['decision'], 'stop')

    def test_all_five_controls_compete_per_seed_source_is_separate(self):
        labels, rooms, pred = fixture()
        for index in evaluator.CONTROLS:
            with self.subTest(control=index):
                pack = pred.copy()
                pack[:, index] = pack[:, 4]
                result = evaluator.evaluate(labels, rooms, pack)
                for seed in ('42', '43'):
                    record = result['seeds'][seed]
                    self.assertEqual(record['best_control_index'], index)
                    self.assertFalse(record['gates']['versus_best_control'])
                    self.assertFalse(record['gates']['net_control'])
                self.assertEqual(result['decision'], 'stop')
        pred[0, 1], pred[1, 3] = pred[0, 4], pred[1, 4]
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertEqual(result['seeds']['42']['best_control_index'], 1)
        self.assertEqual(result['seeds']['43']['best_control_index'], 3)
        pred[:, 0] = labels
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertNotEqual(result['seeds']['42']['best_control_index'], 0)
        self.assertFalse(result['seeds']['42']['gates']['net_source'])
        self.assertEqual(result['decision'], 'stop')

    def test_required_schema_frozen_seed_controls_and_separate_gain_gates(self):
        labels, rooms, pred = fixture()
        with self.assertRaisesRegex(ValueError, 'two-seed seven-branch'):
            evaluator.evaluate(labels, rooms, pred[:, :6])
        with self.assertRaisesRegex(ValueError, 'seven-branch'):
            evaluator.evaluate(labels, rooms, pred.astype(np.float64))
        for index in (0, 5, 6):
            bad = pred.copy(); bad[1, index, 0] = 1
            with self.assertRaisesRegex(ValueError, 'frozen source/control'):
                evaluator.evaluate(labels, rooms, bad)
        pred[:, 4] = labels
        base = labels < 12
        pred[:, 4, base] = pred[:, 0, base]
        pred[:, 4, 0] = 1
        result = evaluator.evaluate(labels, rooms, pred)
        self.assertFalse(result['seeds']['42']['gates']['base_safe'])
        self.assertTrue(result['seeds']['42']['gates']['novel_gain'])
        self.assertEqual(result['decision'], 'stop')


if __name__ == '__main__':
    unittest.main(verbosity=2)
