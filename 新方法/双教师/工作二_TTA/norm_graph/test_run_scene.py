#!/usr/bin/env python3
"""Five CPU-only synthetic wrapper tests, with the real graph operators."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


HERE = Path(__file__).resolve().parent
M = module(HERE / 'run_scene.py', '_norm_graph_test')
LOCAL_GRAPH = HERE.parent / 'sparse_probability' / 'operators.py'
GRAPH_PATH = LOCAL_GRAPH if LOCAL_GRAPH.is_file() else Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_sparse_probability_20261107/code_v1/operators.py')
M.bind(GRAPH_PATH, M.GRAPH_OP_SHA)
OP = module(GRAPH_PATH, '_norm_graph_real_ops_test')


def probabilities():
    q = np.zeros((4, 57), np.float32)
    q[:, :3] = [[.8, .2, 0], [.2, .8, 0], [.4, .6, 0], [.7, .3, 0]]
    adapted = q.copy()
    adapted[0, :2] = [.3, .7]
    return q, adapted


def tiny_graph():
    return dict(inverse=np.array([0, 0, 1, 2], np.int64), node_count=np.array([2, 1, 1], np.int64),
                csr_indptr=np.array([0, 1, 2, 2], np.int64), csr_indices=np.array([1, 0], np.int64),
                csr_weight=np.array([1., 1.], np.float64), isolated_mask=np.array([False, False, True]),
                sigma2=np.asarray(1., np.float64))


def save_side_fixture(root):
    graph_root, side = root / 'old_graph', root / 'sidecar'
    graph_root.mkdir(); side.mkdir()
    scene = 'scene0081_00'
    M.write_npz(graph_root / ('graph_' + scene + '.npz'), tiny_graph())
    source, adapted = probabilities()
    old = dict(scene=np.asarray(scene), point_id=np.arange(len(source), dtype=np.int64),
               pred=np.tile(source.argmax(1).astype(np.uint8), (len(M.OLD_GRAPH_BRANCHES), 1)),
               branches=np.asarray(M.OLD_GRAPH_BRANCHES))
    M.write_npz(graph_root / ('predictions_' + scene + '.npz'), old)
    seal = {'files': {p.name: M.sha(p) for p in graph_root.iterdir()}}
    result = dict(reference=source, adapted=adapted)
    return scene, graph_root, side, seal, result


class WrapperTests(unittest.TestCase):
    def test_01_real_graph_unary_support_and_isolated(self):
        source, adapted = probabilities()
        graph = tiny_graph()
        times = {}; progress = []
        pred, sample, checks = M.graph_predict(source, adapted, graph, OP, lambda: None,
                                               lambda *args: progress.append(args), times)
        self.assertEqual(pred.shape, (4, 4))
        self.assertEqual(pred.dtype, np.uint8)
        self.assertEqual(tuple(sample['unary'].shape), (2, 4, 57))
        self.assertEqual(tuple(sample['propagated'].shape), (2, 4, 57))
        np.testing.assert_array_equal(sample['propagated'][:, 3], sample['unary'][:, 3])
        self.assertTrue(np.all(sample['propagated'][sample['unary'] == 0] == 0))
        self.assertEqual(len(checks['norm_graph']['trace']), 10)
        self.assertIn(('graph_propagate', 'norm_graph'), progress)
        graph.update(csr_indptr=np.zeros(4, np.int64), csr_indices=np.empty(0, np.int64),
                     csr_weight=np.empty(0, np.float64), isolated_mask=np.ones(3, bool))
        pred, sample, _ = M.graph_predict(source, adapted, graph, OP, lambda: None, lambda *args: None, {})
        self.assertEqual(sample['unary'].dtype, np.float32)
        self.assertEqual(sample['propagated'].dtype, np.float64)
        np.testing.assert_array_equal(sample['propagated'], sample['unary'].astype(np.float64))
        np.testing.assert_array_equal(pred[2:], pred[:2])

    def test_02_sidecar_schema_old_prediction_is_only_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene, graph, side, seal, result = save_side_fixture(root)
            record = M.save_sidecar(side, scene, result, result['reference'], graph, seal, OP,
                                    lambda: None, lambda *args: None, {})
            self.assertEqual(record['scene'], scene)
            with np.load(str(root / record['paths']['unary']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'prob', 'views'})
                self.assertEqual(data['prob'].shape, (2, 4, 57))
                self.assertEqual(data['prob'].dtype, np.float32)
                self.assertEqual(tuple(data['views']), M.VIEWS)
            with np.load(str(root / record['paths']['prediction']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'pred', 'branches'})
                self.assertEqual(tuple(data['branches']), M.BRANCHES)
                self.assertEqual(data['pred'].shape, (4, 4))
            checks = M.read_json(root / record['paths']['checks'])
            self.assertIn('diagnostic', checks['historical_comparison_role'])
            self.assertFalse(checks['query_labels_read'])
            (graph / ('graph_' + scene + '.npz')).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA'):
                M.save_sidecar(side, scene, result, result['reference'], graph, seal, OP,
                               lambda: None, lambda *args: None, {})

    def test_03_hook_order_and_restore_after_failure(self):
        calls = []
        class FakeTerminal:
            def progress(self, *args): calls.append('progress')
        class FakeWorker:
            Terminal = FakeTerminal
            def load_source(self): return ('extractor', None, 'ops', 'torch')
            def save_scene(self, *args): calls.append('original'); raise RuntimeError('original failed')
        worker = FakeWorker()
        original = (worker.load_source, worker.save_scene, worker.Terminal.progress)
        saved = M.install_hooks(worker, {'progress': lambda *args: None})
        try:
            with self.assertRaisesRegex(RuntimeError, 'original failed'):
                worker.save_scene(None, None, None, None, None, None)
            self.assertEqual(calls, ['original'])
        finally:
            M.restore_hooks(worker, saved)
        self.assertEqual(worker.load_source, original[0])
        self.assertEqual(worker.save_scene, original[1])
        self.assertIs(worker.Terminal.progress, original[2])

    def test_04_norm_arguments_and_fixed_historical_cost_shape(self):
        names = ('mode', 'scene_plan', 'scene_plan_sha256', 'source_cache_dir', 'source_cache_seal_sha256',
                 'extractor', 'extractor_sha256', 'config', 'config_sha256', 'checkpoint', 'checkpoint_sha256',
                 'norm_operators', 'norm_operators_sha256', 'norm_protocol', 'norm_protocol_sha256', 'norm_worker_sha256')
        args = SimpleNamespace(**{name: name + '_value' for name in names})
        values = M.norm_arguments(args, Path('/output/norm_run'))
        pairs = dict(zip(values[::2], values[1::2]))
        self.assertEqual(pairs['--worker-sha256'], args.norm_worker_sha256)
        self.assertEqual(pairs['--operators'], args.norm_operators)
        self.assertEqual(pairs['--protocol'], args.norm_protocol)
        self.assertEqual(Path(pairs['--out-dir']), Path('/output/norm_run'))
        historical_cost = {'scenes': [{'scene': scene, 'query_and_baseline_read_seconds': .1,
                                       'graph_build_seconds': .25, 'unary_costs': []} for scene in M.SCENES]}
        prior = {row['scene']: row['graph_build_seconds'] for row in historical_cost['scenes']}
        self.assertEqual(sum(prior.values()), 3.)

    def test_05_fresh_output_budget_and_recursive_norm_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'out'; root.mkdir()
            terminal = M.Terminal(root, 'smoke', started=M.time.monotonic()-661)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('fixture budget')))
            self.assertEqual(M.read_json(root / 'summary.json')['status'], 'timeout')
            self.assertFalse(M.read_json(root / 'summary.json')['query_labels_read'])
            args = ['--mode', 'smoke']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('mode', 'out_dir'):
                    args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(root)])
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                M.main(args)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); norm = root / 'norm_run'; norm.mkdir(); side = root / 'sidecar'; side.mkdir()
            (norm / 'artifact.json').write_text('{}', encoding='utf-8')
            inner = dict(files={'artifact.json': M.sha(norm / 'artifact.json')})
            M.write_json(norm / 'prediction_seal.json', inner)
            M.write_json(norm / 'summary.json', {})
            source, _ = probabilities(); scene = 'scene0081_00'
            paths = {'prediction': 'sidecar/predictions_' + scene + '.npz', 'unary': 'sidecar/unary_' + scene + '.npz',
                     'sample': 'sidecar/sample_' + scene + '.npz', 'checks': 'sidecar/checks_' + scene + '.json',
                     'cost': 'sidecar/cost_' + scene + '.json'}
            M.write_npz(root / paths['prediction'], dict(scene=np.asarray(scene), point_id=np.arange(4, dtype=np.int64),
                        pred=np.zeros((4, 4), np.uint8), branches=np.asarray(M.BRANCHES)))
            for key in ('unary', 'sample'): M.write_npz(root / paths[key], {'x': source})
            for key in ('checks', 'cost'): M.write_json(root / paths[key], {})
            files = {v: M.sha(root / v) for v in paths.values()}
            files.update({'norm_run/artifact.json': M.sha(norm / 'artifact.json'),
                          'norm_run/prediction_seal.json': M.sha(norm / 'prediction_seal.json'),
                          'norm_run/summary.json': M.sha(norm / 'summary.json')})
            norm_link = dict(prediction_seal_path='norm_run/prediction_seal.json',
                             prediction_seal_sha256=files['norm_run/prediction_seal.json'],
                             summary_path='norm_run/summary.json', summary_sha256=files['norm_run/summary.json'])
            row = dict(scene=scene, points=4, paths=paths, sha256={k: files[v] for k, v in paths.items()})
            seal = dict(schema_version=1, status='sealed', mode='smoke', branches=list(M.BRANCHES), files=files,
                        norm_run=norm_link, scene_predictions=[row], query_labels_read=False,
                        evaluation_performed=False, formal_eligible=False)
            M.write_json(root / 'prediction_seal.json', seal)
            M.verify_combo(root, 'smoke')
            (norm / 'artifact.json').write_text('tamper', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SHA'): M.verify_combo(root, 'smoke')


if __name__ == '__main__':
    unittest.main()
