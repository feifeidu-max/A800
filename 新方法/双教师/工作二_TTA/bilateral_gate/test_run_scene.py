"""Synthetic worker and sealed-output checks; never reads actual scene data or GT."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / 'run_scene.py', 'rgb_worker_test')
op = load(HERE / 'operators.py', 'rgb_worker_operator')
ref = load(ROOT / 'sparse_probability' / 'operators.py', 'rgb_worker_reference')
evaluator = load(ROOT / 'practical_adaptation' / 'evaluate_val.py', 'rgb_worker_evaluator')


def fixture(scene):
    n = 4
    q = np.zeros((n, 57), np.float32)
    q[:, 0] = [.8, .6, .2, .35]
    q[:, 1] = 1 - q[:, 0]
    query = dict(point_id=np.arange(n, dtype=np.int64), prob=q)
    graph = dict(inverse=np.asarray([0, 0, 1, 2], np.int64), node_count=np.asarray([2, 1, 1], np.int64),
                 csr_indptr=np.asarray([0, 1, 2, 2], np.int64), csr_indices=np.asarray([1, 0], np.int64),
                 csr_weight=np.asarray([1., 1.], np.float64), isolated_mask=np.asarray([False, False, True]),
                 sigma2=np.asarray(1.))
    node = ref.pool_probability(q.astype(np.float64), graph['inverse'], graph['node_count'])
    result = ref.propagate(node, graph, 2., 10)
    raw = ref.lift_probability(q.astype(np.float64), graph['inverse'], result['message'], 2., graph['isolated_mask'])
    pred = np.zeros((15, n), np.uint8)
    pred[0] = q.argmax(1)
    pred[4] = raw.argmax(1)
    old = dict(scene=np.asarray(scene), point_id=query['point_id'].copy(), pred=pred,
               branches=np.asarray(worker.OLD_BRANCHES))
    color = np.asarray([[0, 0, 0], [20, 0, 0], [200, 0, 0], [255, 255, 255]], np.uint8)
    return query, graph, old, color


class WorkerTest(unittest.TestCase):
    def test_parity_metadata_and_independent_sample(self):
        scene = worker.SCENES[0]
        query, graph, old, color = fixture(scene)
        pred, sample, checks, _ = worker.predict_scene(scene, query, old, graph, color, op, ref)
        np.testing.assert_array_equal(pred[0], old['pred'][0])
        np.testing.assert_array_equal(pred[1], old['pred'][4])
        self.assertTrue(checks['source_matches_old_index_0'])
        self.assertTrue(checks['ungated_matches_old_index_4'])
        for branch in ('ungated', 'gated'):
            q = sample['source_prob'].astype(np.float64)
            msg = sample[branch + '_message']
            direct = q * np.exp(2 * msg)
            direct /= direct.sum(1, keepdims=True)
            direct[sample[branch + '_isolated']] = q[sample[branch + '_isolated']]
            np.testing.assert_allclose(direct, sample[branch + '_prob'], atol=1e-15)
        for index in (0, 4):
            bad = {k: v.copy() for k, v in old.items()}
            bad['pred'][index, 0] = (bad['pred'][index, 0] + 1) % 57
            with self.assertRaisesRegex(ValueError, 'differs'):
                worker.predict_scene(scene, query, bad, graph, color, op, ref)
        bad = {k: v.copy() for k, v in old.items()}
        bad['branches'][0] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'metadata'):
            worker.predict_scene(scene, query, bad, graph, color, op, ref)
        badq = dict(query, point_id=np.asarray([1, 0, 2, 3], np.int64))
        with self.assertRaisesRegex(ValueError, 'point order'):
            worker.predict_scene(scene, badq, old, graph, color, op, ref)

    def test_twelve_scene_output_compatible_with_existing_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, cache_root, old_root = root / 'out', root / 'cache', root / 'old'
            out.mkdir(); cache_root.mkdir(); old_root.mkdir()
            plan = {'scenes': []}
            cache = {'scenes': []}
            graph_seal = {'scene_predictions': [], 'files': {}}
            for scene in worker.SCENES:
                q, graph, old, color = fixture(scene)
                query_dir = cache_root / 'scenes' / scene
                query_dir.mkdir(parents=True)
                query_path = query_dir / 'query.npz'
                # The worker must not load coord or feat, nor any nonexistent label file.
                np.savez(query_path, **q, coord=np.zeros((4, 3), np.float32), feat=np.zeros((4, 256), np.float32))
                graph_path = old_root / ('graph_' + scene + '.npz')
                old_path = old_root / ('predictions_' + scene + '.npz')
                color_path = root / (scene + '_color.npy')
                np.savez(graph_path, **graph)
                np.savez(old_path, **old)
                np.save(color_path, color)
                plan['scenes'].append(dict(scene=scene, geometry={'color': {'path': str(color_path), 'sha256': worker.sha(color_path)}}))
                cache['scenes'].append(dict(scene=scene, points=4, query_sha256=worker.sha(query_path)))
                graph_seal['files'][graph_path.name] = worker.sha(graph_path)
                graph_seal['scene_predictions'].append(dict(scene=scene, path=old_path.name, sha256=worker.sha(old_path)))
            with mock.patch.object(worker, 'verify_commit'):
                rows, costs = worker.scene_loop(out, plan, cache, graph_seal, cache_root, old_root, op, ref, lambda: None)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(costs), 12)
            for row in rows:
                with np.load(out / row['path'], allow_pickle=False) as data:
                    self.assertEqual(set(data.files), {'scene', 'point_id', 'pred', 'branches'})
                    self.assertEqual(data['pred'].shape, (3, 4))
                    self.assertEqual(data['pred'].dtype, np.uint8)
            files = {p.name: worker.sha(p) for p in out.iterdir() if p.name not in worker.MUTABLE}
            seal = dict(schema_version=1, status='sealed', branches=list(worker.BRANCHES),
                        inputs=dict(scene_plan=worker.PLAN_SHA), files=files, scene_predictions=rows,
                        query_labels_read=False)
            worker.write_json(out / 'prediction_seal.json', seal)
            worker.verify_output(out)
            evaluator.BRANCHES = worker.BRANCHES
            checked, predictions = evaluator.verify_predictions(out, worker.sha(out / 'prediction_seal.json'),
                                                                  worker.PLAN_SHA, plan)
            self.assertEqual(len(predictions), 12)
            self.assertEqual(tuple(checked['branches']), worker.BRANCHES)
            (out / rows[0]['path']).write_bytes(b'tamper')
            with self.assertRaisesRegex(ValueError, 'changed'):
                worker.verify_output(out)

    def test_fresh_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'existing'
            out.mkdir()
            marker = out / 'keep'
            marker.write_bytes(b'untouched')
            args = SimpleNamespace(out_dir=str(out), source_cache_dir=str(root / 'cache'),
                                   graph_prediction_dir=str(root / 'graph'))
            with mock.patch.object(worker, 'parser') as parser:
                parser.return_value.parse_args.return_value = args
                with self.assertRaisesRegex(ValueError, 'fresh output'):
                    worker.main([])
            self.assertEqual(marker.read_bytes(), b'untouched')

    def test_seal_metadata_rejected_before_scene_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seal = dict(schema_version=1, status='sealed', branches=list(worker.OLD_BRANCHES),
                        query_labels_read=True, query_targets_read=False, evaluation_performed=False,
                        inputs=dict(scene_plan=worker.PLAN_SHA, cache=worker.CACHE_SHA, operators=worker.REFERENCE_SHA))
            worker.write_json(root / 'prediction_seal.json', seal)
            with mock.patch.object(worker, 'GRAPH_SHA', worker.sha(root / 'prediction_seal.json')):
                with self.assertRaisesRegex(ValueError, 'identity'):
                    worker.verify_graph_seal(root, worker.GRAPH_SHA, {'scenes': []}, {'scenes': []})
            with self.assertRaisesRegex(ValueError, 'fixed source cache'):
                worker.verify_cache(root, '0' * 64, {'scenes': []})


if __name__ == '__main__':
    unittest.main(verbosity=2)
