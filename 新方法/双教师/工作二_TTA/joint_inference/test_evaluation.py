#!/usr/bin/env python
"""Checks of evaluation units, prediction/label ordering, and gate arithmetic."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from run_eval import (aggregate, confusion, record_result, summarize_confusion, transition)


class EvaluatorTests(unittest.TestCase):
    def test_confusion_ignore_and_false_positive(self):
        cm = confusion(np.array([0, 1, 2, 2]), np.array([0, 0, 2, -1]), 3)
        self.assertEqual(cm.tolist(), [[1, 1, 0], [0, 0, 0], [0, 0, 1]])
        metric = summarize_confusion(cm, 1)
        self.assertAlmostEqual(metric['base'], 50.0)
        self.assertAlmostEqual(metric['novel'], 50.0)
        self.assertAlmostEqual(metric['hm'], 50.0)

    def test_aggregate_is_not_scene_mean_iou(self):
        cms = [np.array([[1, 0], [0, 1]]), np.array([[0, 99], [0, 1]])]
        value = summarize_confusion(sum(cms), 1)
        self.assertAlmostEqual(value['base'], 1.0)
        self.assertNotAlmostEqual(value['base'], 50.0)

    def test_pred_saved_before_gt_read(self):
        with tempfile.TemporaryDirectory() as directory:
            def labels():
                files = list((Path(directory) / 'predictions').glob('*.npz'))
                self.assertEqual(len(files), 1)
                with np.load(files[0]) as data:
                    np.testing.assert_array_equal(data['baseline'], [0, 1, 2])
                return np.array([0, 1, 2])
            result = {'predictions': {'baseline': np.array([0, 1, 2])}}
            row = record_result(directory, 'train/scene', 1, 'a', result, labels, 3, 1,
                                base_only=True)
            cm = np.asarray(row['confusion']['baseline'])
            self.assertEqual(int(cm.sum()), 1)
            self.assertEqual(int(cm[1:].sum()), 0)
            self.assertTrue(row['gt_loaded_after_prediction'])

    def test_label_changes_do_not_change_saved_predictions(self):
        result = {'predictions': {'baseline': np.array([0, 1, 2])}}
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a = record_result(d1, 's', 1, 'a', result, lambda: np.array([0, 1, 2]), 3, 1)
            b = record_result(d2, 's', 1, 'a', result, lambda: np.array([2, 0, 1]), 3, 1)
            with np.load(a['prediction_path']) as x, np.load(b['prediction_path']) as y:
                np.testing.assert_array_equal(x['baseline'], y['baseline'])
            self.assertNotEqual(a['confusion'], b['confusion'])

    def test_transition_categories(self):
        got = transition(np.array([1, 0, 2]), np.array([0, 1, 1]),
                         np.array([1, 1, 2]), 1, 3)
        self.assertEqual(got['corrected'], 2)
        self.assertEqual(got['damaged'], 1)
        self.assertEqual(got['base_to_novel'], 1)
        self.assertEqual(got['novel_to_base'], 1)
        self.assertEqual(got['novel_to_novel'], 1)

    def test_acceptance_only_scored_after_predictions(self):
        result = {'predictions': {'baseline': np.array([0, 0, 1]),
                                 'joint': np.array([1, 0, 0])},
                  'accept_masks': {'baseline': np.zeros(3, dtype=bool),
                                   'joint': np.array([True, False, True])}}
        with tempfile.TemporaryDirectory() as directory:
            row = record_result(directory, 's', 1, 'a', result,
                                lambda: np.array([1, 0, 1]), 2, 1)
            self.assertEqual(row['acceptance_metrics']['joint']['valid_accepted_points'], 2)
            self.assertEqual(row['acceptance_metrics']['joint']['corrected'], 1)
            self.assertEqual(row['acceptance_metrics']['joint']['damaged'], 1)
            with np.load(row['prediction_path']) as data:
                np.testing.assert_array_equal(data['accepted__joint'], [True, False, True])

    def test_freeze_rejects_novel_labels_and_selects_base_only(self):
        from calibrate_and_gate import freeze
        from run_eval import ARMS, atomic_json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scenes').mkdir()
            candidates = [{'name': 'a', 'settings': {}}, {'name': 'b', 'settings': {}}]
            run = dict(stage='dev', status='completed', model_unchanged=True,
                       scenes=['s'], seeds=[1], num_base=1, specification={'candidates': candidates},
                       bank_sha256='bank', manifest_sha256='manifest', checkpoint_sha256='ckpt',
                       config_sha256='config')
            atomic_json(root / 'run.json', run)
            for name, cm in [('a', [[2, 0], [0, 0]]), ('b', [[1, 1], [0, 0]])]:
                atomic_json(root / 'scenes' / (name + '.json'),
                            dict(scene='s', seed=1, tag=name, base_only=True,
                                 confusion={arm: cm for arm in ARMS}))
            result = freeze(root, root / 'frozen.json')
            self.assertTrue(all(name == 'a' for name in result['chosen'].values()))
            self.assertEqual(set(result['configs'][0]['arms']), set(ARMS))
            with self.assertRaises(FileExistsError):
                freeze(root, root / 'frozen.json')
            bad = json.loads((root / 'scenes' / 'a.json').read_text())
            bad['confusion']['joint'][1][1] = 1
            atomic_json(root / 'scenes' / 'a.json', bad)
            with self.assertRaises(ValueError):
                freeze(root, root / 'other.json')

    def test_invalid_prediction_rejected(self):
        with self.assertRaises(AssertionError):
            confusion(np.array([3]), np.array([0]), 3)


if __name__ == '__main__':
    unittest.main()
