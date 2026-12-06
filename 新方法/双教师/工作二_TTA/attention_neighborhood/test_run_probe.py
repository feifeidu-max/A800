#!/usr/bin/env python3
"""N8 worker CPU contracts. No Torch/model/checkpoint/GPU/real GT imports."""
import ast
import contextlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_n8_worker_cpu_tests', str(HERE / 'run_probe.py'))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class WorkerContracts(unittest.TestCase):
    def test_official_sum_normalize_inverse_and_coverage(self):
        acc = r.ProbabilityAccumulator(3, classes=2)
        a = np.asarray([[0.9, 0.1], [0.6, 0.4]], dtype=np.float32)
        b = np.asarray([[0.1, 0.9], [0.2, 0.8]], dtype=np.float32)
        acc.add(np.asarray([0, 1]), a)
        acc.add(np.asarray([1, 2]), b)
        expected = np.zeros((3, 2), np.float32)
        expected[[0, 1]] += a
        expected[[1, 2]] += b
        expected /= expected.sum(1, keepdims=True)
        inverse = np.asarray([2, 0, 1, 1])
        p, counts = acc.finish(inverse, 4)
        self.assertTrue(np.array_equal(p, expected[inverse]))
        self.assertEqual(counts.tolist(), [1, 1, 2, 2])
        bad = r.ProbabilityAccumulator(3, classes=2)
        bad.add(np.asarray([0, 1]), a)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            bad.finish(None, 3)
        with self.assertRaisesRegex(ValueError, 'repeated'):
            r.ProbabilityAccumulator(2, classes=2).add(np.asarray([0, 0]), a)

    def test_geometry_recipe_keeps_all_fragments_and_no_label_forward(self):
        fragments = [{'coord': np.zeros((2, 3)), 'grid_coord': np.zeros((2, 3)),
                      'feat': np.zeros((2, 6)), 'offset': np.asarray([2]), 'index': np.asarray([0, 1])},
                     {'coord': np.ones((1, 3)), 'grid_coord': np.ones((1, 3)),
                      'feat': np.zeros((1, 6)), 'offset': np.asarray([1]), 'index': np.asarray([2])}]
        dataset = SimpleNamespace(raw_coord=np.arange(9, dtype=np.float32).reshape(3, 3),
                                  scene_to_idx={r.SCENES[0]: 0})
        dataset.prepare_test_data = lambda i: dict(segment=np.full(3, -1), fragment_list=fragments,
                                                   origin_segment=np.full(3, -1))
        called = []
        def query(batch):
            self.assertNotIn('segment', batch)
            called.append(batch)
            return batch
        extractor = SimpleNamespace(_dataset=lambda split: dataset)
        coord, points, inverse, number, batches = r.fragment_recipe(extractor, SimpleNamespace(query_model_input=query),
                                                                   r.SCENES[0], lambda x: x[0])
        self.assertEqual((points, inverse, number), (3, None, 2))
        self.assertEqual([b['index'].tolist() for b in batches], [[0, 1], [2]])
        self.assertEqual(len(called), 2)
        self.assertEqual(coord.dtype, np.float32)
        dataset.prepare_test_data = lambda i: dict(segment=np.asarray([-1, 0, -1]), fragment_list=fragments)
        with self.assertRaisesRegex(ValueError, 'placeholder'):
            r.fragment_recipe(extractor, SimpleNamespace(query_model_input=query), r.SCENES[0], lambda x: x[0])

    def test_tail_borrow_membership_differs_from_query_window_label(self):
        # Original tail 1024:1026 borrows keys 2:1024, whose own query windows are 0.
        order = np.concatenate([np.arange(1026), np.arange(2, 1024)]).astype(np.int64)
        inverse = np.arange(1026, dtype=np.int64)
        windows, assignment = r.actual_windows(order, inverse, np.asarray([0, 1024, 2048], np.int32))
        self.assertEqual(len(windows[1]), 1024)
        self.assertIn(2, windows[1])
        self.assertEqual(assignment[2], 0)
        self.assertEqual(assignment[1024], 1)
        xyz = np.zeros((1026, 3))
        ids = np.empty((1026, 2), np.int32)
        ids[:, 0] = np.arange(1026)
        ids[:, 1] = 0
        ids[0, 1] = 1
        ids[1024:, 1] = 2  # Borrowed key is legal for the actual tail window.
        result = r.check_neighbors(ids, xyz, windows, assignment, 2, 'window')
        self.assertEqual(result['actual_cross_window_keys'], 0)
        ids[1024, 1] = 0
        with self.assertRaisesRegex(ValueError, 'outside'):
            r.check_neighbors(ids, xyz, windows, assignment, 2, 'window')
        global_result = r.check_neighbors(ids, xyz, windows, assignment, 2, 'global')
        self.assertEqual(global_result['actual_cross_window_keys'], 1)

    def test_source_seed_and_shuffle_local_state(self):
        expected = int(r.canonical_sha([20261106, 'train', r.SCENES[0]])[:8], 16)
        self.assertEqual(r.scene_seed(r.SCENES[0]), expected)
        self.assertNotEqual(r.scene_seed(r.SCENES[0]), int(r.canonical_sha([20261106, 'val', r.SCENES[0]])[:8], 16))
        before = np.random.get_state()
        py_before = random.getstate()
        coords = np.arange(30, dtype=np.float32).reshape(10, 3)
        first = r.shuffled_coords(coords, r.shuffle_seed(r.SCENES[0], 0))
        second = r.shuffled_coords(coords, r.shuffle_seed(r.SCENES[0], 0))
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.all(np.any(first != coords, axis=1)))
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(before[2:], after[2:])
        self.assertEqual(py_before, random.getstate())

    def test_conservative_cost_excludes_source_tail_in_denominator(self):
        cost = dict(preprocess_s=1., input_transfer_s=1., source_full_s=10., source_prefix_s=5., source_output_s=1.,
                    aggregation_s=dict(source=1., global_geometry=1.), shared_neighborhood_setup_s=1.,
                    branches={'global_geometry': dict(build_s=1., external_wall_s=1., output_s=1.)})
        result = r.add_cost_total(cost)
        self.assertEqual(result['source_full_with_capture_recipe_s'], 14.)
        self.assertEqual(result['reference_lower_s'], 9.)
        self.assertEqual(result['main_conservative_upper_bound_s'], 19.)
        self.assertLess(result['diagnostic_source_with_capture_ratio'], 2)
        self.assertGreater(result['conservative_lower_reference_ratio'], 2)
        del cost['source_prefix_s']
        with self.assertRaises(KeyError):
            r.add_cost_total(cost)  # No silent fallback to full captured-source timing.

    def test_masked_labels_keep_novel_predictions_and_fixed_control_ties(self):
        target = np.arange(12, dtype=np.int32)
        predictions = np.tile(target, (4, 1))
        predictions[0, 0] = 30
        predictions[2, 0] = 30
        predictions[3, 0] = 30
        cm, pair = r.confusion_and_changes(target, predictions)
        self.assertEqual(cm[0, 0, 30], 1)
        self.assertEqual(pair[0, 1, 0, 0], 1)
        cms = np.repeat(cm[None], 7, axis=0)
        pairs = np.repeat(pair[None], 7, axis=0)
        records = {s: dict(actual_cross_window_keys=1, main_vs_window_changed_points=1,
                          all_fragment_exact=True, original_argmax_exact=True, min_visits=1) for s in r.SCENES}
        costs = {s: dict(main_cost_ratio=1.5) for s in r.SCENES}
        summary = r.summarize(cms, pairs, records, costs, r.SCENES)
        self.assertEqual(summary['best_control'], 'source')
        self.assertEqual(summary['decision'], 'continue_conditional')
        self.assertEqual(summary['main_vs_best_control']['positive_net_scenes'], 7)
        costs[r.SCENES[0]]['main_cost_ratio'] = 2.01
        stopped = r.summarize(cms, pairs, records, costs, r.SCENES)
        self.assertEqual(stopped['decision'], 'stop')
        self.assertFalse(stopped['performance_gates_passed'])
        self.assertFalse(stopped['method_success'])
        with self.assertRaisesRegex(ValueError, 'legal'):
            r.confusion_and_changes(np.asarray([12]), np.zeros((4, 1), np.int64))
        ignored_cm, _ = r.confusion_and_changes(np.asarray([-1]), np.zeros((4, 1), np.int64))
        self.assertEqual(ignored_cm.sum(), 0)

    def test_exact_seal_and_tamper_rejected_before_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            scenes = r.SCENES[:1]
            files = {}
            for name in r.expected_artifacts(scenes):
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'synthetic')
                files[name] = r.sha(path)
            r.write_json(out / 'prediction_seal.json', dict(status='sealed', predictions_before_GT=True,
                         labels_read=False, scenes=list(scenes), branches=list(r.BRANCHES), files=files))
            r.verify_prediction_seal(out, scenes)
            (out / next(iter(files))).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                r.verify_prediction_seal(out, scenes)
        class ForbiddenGT:
            def load_base_labels(self, *args, **kwargs):
                raise AssertionError('GT reader must not be reached')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                r.evaluate_sealed(Path(directory), ForbiddenGT(), {}, {}, {},
                                  SimpleNamespace(budget=SimpleNamespace(check=lambda: None)))

    def test_terminal_slow_each_write_reverts_three_receipts(self):
        real_write = r.write_json
        for slow_name in ('summary.json', 'run.json', 'progress.json'):
            with self.subTest(slow_name=slow_name), tempfile.TemporaryDirectory() as directory:
                clock = [0.]
                terminal = r.TerminalState(Path(directory), r.Deadline(10., clock=lambda: clock[0]), 'smoke')
                terminal.start()
                fired = [False]
                def delayed(path, value, replace=False):
                    result = real_write(path, value, replace=replace)
                    if Path(path).name == slow_name and value.get('completed') is True and not fired[0]:
                        clock[0] = 11.
                        fired[0] = True
                    return result
                with mock.patch.object(r, 'write_json', side_effect=delayed):
                    with self.assertRaises(TimeoutError):
                        terminal.complete(dict(decision='smoke_passed', smoke_passed=True, performance_gates={},
                                               performance_gates_passed=False, engineering_passed=True))
                self.assertFalse(terminal.success_verified.is_set())
                for name in ('summary.json', 'run.json', 'progress.json'):
                    value = r.read_json(Path(directory) / name)
                    self.assertFalse(value['completed'])
                    self.assertFalse(value['smoke_passed'])
                    self.assertEqual(value['status'], 'timeout')

    def test_late_watchdog_cannot_flip_success_and_stop_rc0(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = [0.]
            terminal = r.TerminalState(Path(directory), r.Deadline(10., clock=lambda: clock[0]), 'dev')
            terminal.start()
            terminal.complete(dict(decision='stop', performance_gates_passed=False))
            clock[0] = 100.
            exit_fn = mock.Mock()
            terminal.watchdog(exit_fn)
            exit_fn.assert_not_called()
            self.assertTrue(terminal.success_verified.is_set())
            self.assertFalse(terminal.fail('failed', RuntimeError('late')))
            self.assertEqual(r.read_json(Path(directory) / 'summary.json')['decision'], 'stop')
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'fresh'
            with mock.patch.object(r, 'execute', return_value=dict(decision='stop', performance_gates_passed=False)):
                self.assertEqual(r.main(['--stage', 'dev', '--out-dir', str(out), '--adapter-path', str(HERE / 'adapter.py'),
                                         '--neighbors-path', str(HERE / 'neighbors.py')]), 0)
            with self.assertRaisesRegex(ValueError, 'fresh'):
                r.main(['--stage', 'dev', '--out-dir', str(out), '--adapter-path', str(HERE / 'adapter.py'),
                        '--neighbors-path', str(HERE / 'neighbors.py')])

    def test_source_has_single_model_call_no_extract_scene_no_native_import(self):
        tree = ast.parse((HERE / 'run_probe.py').read_text(encoding='utf-8'))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr == 'extract_scene' for n in calls))
        source_calls = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'model']
        self.assertEqual(len(source_calls), 1)
        label_calls = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr.startswith('load_') and 'labels' in n.func.attr]
        self.assertEqual([n.func.attr for n in label_calls], ['load_base_labels'])
        with self.assertRaisesRegex(ValueError, 'fixed'):
            r.main(['--stage', 'smoke', '--wall-seconds', '301', '--out-dir', 'unused',
                    '--adapter-path', 'unused', '--neighbors-path', 'unused'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
