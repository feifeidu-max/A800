#!/usr/bin/env python3
"""Synthetic-only CPU tests for the registered evaluator."""
import hashlib
import importlib.util
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E = load('_registered_eval_test', HERE / 'evaluate.py')
REF_PATH = HERE.parent / 'norm_entropy' / 'evaluate.py'
if not REF_PATH.is_file():
    REF_PATH = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py')
REF = load('_registered_ref_test', REF_PATH)


def evidence(winner):
    n = 4
    pred = np.zeros((6, n), dtype=np.uint8)
    for idx in (2, 3, 4):
        pred[idx, 0] = idx - 1
    selected = 'source' if winner is None else E.VARIANT_BRANCH[winner]
    pred[5] = pred[E.BRANCHES.index(selected)]
    prob = np.eye(57, dtype=np.float32)[pred]
    hashes = {name: hashlib.sha256(prob[i].tobytes()).hexdigest() for i, name in enumerate(E.BRANCHES)}
    checks = dict(adapter_checks=dict(source_zero_exact=True, source_zero_argmax_equal=True,
        invalid_feature_rows=[1], invalid_feature_count=1,
        invalid_rows_by_variant=dict(raw=[1], l2=[1, 2], cl2=[1]),
        cpu_gpu_score_max_abs=dict(raw=0., l2=0., cl2=0.), selected_branch=selected, selected_exact=True),
        probability_sha256=hashes, probability_hash_format=dict(algorithm='sha256', dtype='float32',
        byte_order='little', order='C', shape=[n, 57]))
    selection = dict(winner=dict(variant=winner, alpha=0. if winner is None else .4),
                     variants={v: dict(alpha=.4) for v in E.VARIANTS})
    return pred, prob, dict(points=n, invalid_feature_count=1), checks, selection


class SyntheticTests(unittest.TestCase):
    def test_dynamic_winners_and_selection_exact(self):
        for winner in (None, 'raw', 'l2', 'cl2'):
            with self.subTest(winner=winner):
                pred, prob, row, checks, selection = evidence(winner)
                E.validate_branch_evidence(pred, prob, row, checks, selection)
                checks['adapter_checks']['selected_exact'] = False
                with self.assertRaises(ValueError):
                    E.validate_branch_evidence(pred, prob, row, checks, selection)

    def test_invalid_rows_and_fallback(self):
        pred, prob, row, checks, selection = evidence('l2')
        checks['adapter_checks']['invalid_rows_by_variant']['l2'].append(0)
        with self.assertRaises(ValueError):
            E.validate_branch_evidence(pred, prob, row, checks, selection)
        pred, prob, row, checks, selection = evidence('raw')
        checks['adapter_checks']['invalid_feature_rows'] = [1, 1]
        with self.assertRaises(ValueError):
            E.validate_branch_evidence(pred, prob, row, checks, selection)

    def test_none_score_semantics(self):
        pred, prob, row, checks, selection = evidence('raw')
        checks['adapter_checks']['cpu_gpu_score_max_abs']['raw'] = None
        with self.assertRaises(ValueError):
            E.validate_branch_evidence(pred, prob, row, checks, selection)
        checks['adapter_checks']['invalid_rows_by_variant']['l2'] = list(range(4))
        pred[3] = pred[0]
        prob[3] = prob[0]
        checks['adapter_checks']['cpu_gpu_score_max_abs']['l2'] = None
        checks['adapter_checks']['cpu_gpu_score_max_abs']['raw'] = 0.
        E.validate_branch_evidence(pred, prob, row, checks, selection)

    def test_zero_alpha_requires_exact_source(self):
        pred, prob, row, checks, selection = evidence('raw')
        selection['variants']['cl2']['alpha'] = 0.
        checks['adapter_checks']['cpu_gpu_score_max_abs']['cl2'] = None
        with self.assertRaises(ValueError):
            E.validate_branch_evidence(pred, prob, row, checks, selection)
        pred[4] = pred[0]
        prob[4] = prob[0]
        checks['probability_sha256']['cl2_linear'] = checks['probability_sha256']['source']
        E.validate_branch_evidence(pred, prob, row, checks, selection)

    def test_dual_seed_cumulative_and_transitions(self):
        rows = [dict(scene='a', points=3), dict(scene='b', points=3)]
        plan = dict(scenes=rows, data_root='synthetic')
        arrays = []
        for seed in range(2):
            run = []
            for scene in range(2):
                pred = np.zeros((6, 3), dtype=np.uint8)
                pred[2:, 0] = 12
                if seed == 1 and scene == 1:
                    pred[2:, 1] = 12
                run.append((np.arange(3, dtype=np.int64), pred))
            arrays.append(run)
        targets = {'a': np.array([12, 0, -1]), 'b': np.array([12, 0, -1])}
        calls = []
        def read_target(root, scene, ids):
            calls.append(scene)
            return targets[scene], {}
        with mock.patch.object(REF, 'read_target', side_effect=read_target):
            result, scene_cm, total = E.evaluate(REF, plan, arrays, lambda: None, 'regis3', scene_count=2)
        self.assertEqual(calls, ['a', 'b'])
        self.assertEqual(scene_cm.shape, (2, 2, 6, 57, 57))
        self.assertEqual(result['source_train'], 'regis3')
        for i, seed in enumerate(E.SEEDS):
            arm = result['by_seed'][str(seed)]['aggregate']['original_linear']
            self.assertEqual(arm['metrics']['hm'], REF.summarize(total[i, 2])['hm'])
            transition = arm['comparisons']['vs_source']['transition']
            self.assertEqual(transition['net_corrected'], int(np.trace(total[i, 2]) - np.trace(total[i, 0])))
            self.assertEqual(transition['corrected'], 2)
        per_seed = [result['by_seed'][str(s)]['aggregate']['original_linear']['metrics']['hm'] for s in E.SEEDS]
        self.assertEqual(result['mean_metrics']['original_linear']['hm'], sum(per_seed) / 2)
        self.assertEqual(result['by_seed'][str(E.SEEDS[0])]['leave_one_scan']['a']['original_linear']['metrics']['hm'],
                         REF.summarize(scene_cm[0, 1, 2])['hm'])

    def test_seal_barrier_and_post_load_recheck(self):
        rows = [dict(scene='s', points=1)] * 312
        plan = dict(scenes=rows, data_root='synthetic')
        selection = {'winner': {}, 'variants': {}}
        args = SimpleNamespace(selection_dir='selection', selection_seal_sha256='s', first_dir='first',
            second_dir='second', first_seal_sha256='a', second_seal_sha256='b')
        ctx = {'regis': 2, 'paths': {'select': 'worker'}, 'manifest': {'select_worker_sha256': 'x'}}
        events = []
        common = SimpleNamespace(load_plan=lambda *a: (plan, rows),
            load_selection=lambda *a: (selection, {}, {'files': {}}), overlaps=lambda *a: False,
            module_at=lambda *a: SimpleNamespace(validate_new_selection=lambda *a: None),
            prediction_inputs=lambda *a: {}, rebind_context=lambda *a: events.append('context'),
            rebind_seal=lambda root, *a, **k: events.append('recheck-' + root))
        def seal(_common, _ctx, root, *_args):
            events.append('seal-' + root)
            if root == 'second' and fail_seal[0]:
                raise ValueError('bad second seal')
            return {}
        def load_predictions(_common, _ctx, root, *_args):
            events.append('load-' + root)
            return ([], {}, {})
        fail_seal = [True]
        with mock.patch.object(E, 'verify_prediction_seal', side_effect=seal), \
             mock.patch.object(E, 'load_predictions', side_effect=load_predictions), \
             mock.patch.object(E, 'evaluate', side_effect=AssertionError('target read')):
            with self.assertRaises(ValueError):
                E.run(args, Path('unused'), common, ctx, REF, [False])
            self.assertEqual(events, ['seal-first', 'seal-second'])
            events.clear(); fail_seal[0] = False
            def rebind(root, *a, **k):
                events.append('recheck-' + root)
                if root == 'first':
                    raise ValueError('changed after loading')
            common.rebind_seal = rebind
            with self.assertRaises(ValueError):
                E.run(args, Path('unused'), common, ctx, REF, [False])
            self.assertEqual(events, ['seal-first', 'seal-second', 'load-first', 'load-second',
                                      'context', 'recheck-selection', 'recheck-first'])

    def test_axis_rejected_before_any_target(self):
        plan = dict(scenes=[dict(scene='a', points=2)], data_root='unused')
        good = (np.arange(2, dtype=np.int64), np.zeros((6, 2), dtype=np.uint8))
        bad = (np.array([1, 0], dtype=np.int64), good[1])
        with mock.patch.object(REF, 'read_target', side_effect=AssertionError('target read')):
            with self.assertRaises(ValueError):
                E.evaluate(REF, plan, [[good], [bad]], lambda: None, 'regis2', scene_count=1)


if __name__ == '__main__':
    unittest.main()
