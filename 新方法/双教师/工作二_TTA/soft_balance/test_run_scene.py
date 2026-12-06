#!/usr/bin/env python3
"""Five CPU-only synthetic tests of the fixed soft-balance scene worker."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


HERE = Path(__file__).resolve().parent
M = module(HERE / 'run_scene.py', '_soft_balance_worker_test')
LOCAL_REF = HERE.parent / 'norm_entropy' / 'run_scene.py'
REMOTE_REF = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_entropy_20261107/code_v1/run_scene.py')
REF_PATH = LOCAL_REF if LOCAL_REF.is_file() else REMOTE_REF
need_ref = M.sha(REF_PATH) == M.REFERENCE_SHA
if not need_ref:
    raise ValueError('reference worker SHA mismatch')
REF = module(REF_PATH, '_soft_balance_original_worker_test')
LOCAL_IO = HERE.parent / 'joint_inference' / 'feature_io.py'
IO_PATH = LOCAL_IO if LOCAL_IO.is_file() else REF.EXTRACTOR
if M.sha(IO_PATH) != M.EXTRACTOR_SHA:
    raise ValueError('extractor SHA mismatch')
IO = module(IO_PATH, '_soft_balance_original_io_test')
OPS = module(HERE / 'operators.py', '_soft_balance_real_core_test')


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(torch.nn.Linear(3, 256), torch.nn.LayerNorm(256))
        self.head = torch.nn.Linear(256, 57)

    def forward(self, batch):
        feature = self.backbone(batch.pop('feat'))
        return {'seg_logits': self.head(feature)}


def collate(fragments):
    source = fragments[0]
    return dict(coord=source['coord'], grid_coord=source['grid_coord'], feat=source['feat'],
                index=source['index'], offset=torch.tensor([len(source['index'])]))


class ToyDataset:
    def __init__(self):
        self.scene_to_idx = {'scene0081_00': 0}
        self.raw_coord = np.arange(12, dtype=np.float32).reshape(4, 3)

    def prepare_test_data(self, index):
        assert index == 0
        fragments = []
        for ids in ([0, 1, 2], [1, 2, 3]):
            ids = torch.tensor(ids, dtype=torch.int64)
            values = torch.tensor(self.raw_coord[ids.numpy()] / 11., dtype=torch.float32)
            fragments.append(dict(index=ids, coord=values.clone(), grid_coord=ids[:, None].repeat(1, 3), feat=values.clone()))
        return dict(segment=np.full(4, IO.IGNORE_INDEX), fragment_list=fragments)


class ToyExtractor:
    def __init__(self):
        self.device, self.cfg = 'cpu', {}
        self.dataset = ToyDataset()
        self.model = ToyModel().eval().requires_grad_(False)
        self.calls = 0

    def _dataset(self, split):
        assert split == 'val'
        return self.dataset

    def _rng(self, seed):
        return IO.FrozenExtractor._rng(self, seed)

    def sha256_model(self):
        return M.MODEL_SHA

    def extract_scene(self, scene, split='val'):
        self.calls += 1
        with self._rng(REF.scene_seed(scene)):
            prepared = self.dataset.prepare_test_data(0)
            accumulator = IO.FragmentAccumulator(4, 57)
            captured = []
            handle = self.model.backbone.register_forward_hook(lambda mod, args, output: captured.append(output.detach()))
            try:
                with torch.no_grad():
                    for fragment in prepared['fragment_list']:
                        batch = REF.fresh_batch(fragment, fragment['index'].numpy(), collate, IO, torch, 'cpu')
                        ids = batch['index'].numpy(); captured.clear()
                        logits = self.model(batch)['seg_logits']
                        accumulator.add(ids, torch.softmax(logits, -1).numpy(), captured[0].numpy())
                prob, feat = accumulator.finish(None, 4)
            finally:
                handle.remove()
        return dict(point_id=np.arange(4, dtype=np.int64), coord=self.dataset.raw_coord.copy(), prob=prob, feat=feat,
                    timings=dict(fragments=2, prepare_s=0., forward_s=0., aggregate_s=0., total_s=0.),
                    checks=dict(same_forward=True, query_gt_loaded=False, amp=False, point_id_is_raw_row=True,
                                raw_points=4, scene_seed=REF.scene_seed(scene), min_point_visits=1, original_mapping='identity'))


class SceneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.extractor = ToyExtractor()
        self.extractor._torch = torch
        self.scene = 'scene0081_00'
        self.progress = []

    def scene_run(self, cost=None):
        return M.scene_run(REF, self.extractor, IO, OPS, torch, collate, self.scene, 4, lambda: None,
                           {} if cost is None else cost, lambda *args: self.progress.append(args))

    def test_01_real_core_full_scene_no_gt_and_restore(self):
        before = OPS.state_fingerprint(self.extractor.model); rng = REF.capture_rng(torch, False); cost = {}
        result = self.scene_run(cost)
        self.assertEqual(result['probabilities'].shape, (5, 4, 57))
        self.assertEqual(result['probabilities'].dtype, np.float32)
        self.assertEqual(result['checks']['zero_update_vs_reference']['argmax_different'], 0)
        self.assertEqual(result['checks']['grad_source_vs_reference']['argmax_different'], 0)
        self.assertEqual(cost['reference_forward_fragment_calls'], 2)
        for name, _ in M.ARMS:
            self.assertEqual(cost[name]['gradient_pass']['forward_calls'], 2)
            self.assertEqual(cost[name]['gradient_pass']['backward_calls'], 2)
            self.assertEqual(cost[name]['evaluation_pass']['forward_calls'], 2)
            self.assertEqual(cost[name]['gradient_pass']['update_steps'], 1)
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), before)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        self.assertFalse(result['checks']['query_labels_read'])
        self.assertIn(('evaluate', 'soft_balance', 2, 2), self.progress)
        self.assertAlmostEqual(result['checks']['soft_visit_weight_sum'], 1.)
        self.assertGreater(result['checks']['branch_checks']['soft_balance']['grad_norm'], 0.)
        self.assertGreater(result['checks']['branch_checks']['entropy_half']['norm_update_l2'], 0.)

    def test_02_weights_change_only_soft_branch(self):
        seen = []; original = REF.play_arm
        def observe(extractor, io, ops, torch_mod, collator, prepared, lr, grad, check, progress, cost):
            seen.append((lr, [w.copy() for w in prepared['weights']]))
            return original(extractor, io, ops, torch_mod, collator, prepared, lr, grad, check, progress, cost)
        with mock.patch.object(REF, 'play_arm', side_effect=observe):
            result = self.scene_run()
        self.assertEqual([v[0] for v in seen], [0., .001, .0005, .001])
        for current in seen[1:3]:
            for a, b in zip(seen[0][1], current[1]): np.testing.assert_array_equal(a, b)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(seen[0][1], seen[3][1])))
        weights = result['weights']
        self.assertEqual(weights['point_weight'].dtype, np.float64)
        self.assertAlmostEqual(float(weights['point_weight'].mean()), 1.)
        self.assertTrue(np.all((weights['class_weight'] >= 1) & (weights['class_weight'] <= 2)))

    def test_03_exception_restores_state_and_keeps_partial_cost(self):
        parameter = next(self.extractor.model.parameters()); parameter.grad = torch.ones_like(parameter)
        before = OPS.state_fingerprint(self.extractor.model); rng = REF.capture_rng(torch, False); cost = {}
        original = OPS.entropy_weighted; calls = [0]
        def failure(logits, weights):
            calls[0] += 1
            if calls[0] == 5: raise RuntimeError('synthetic failure')
            return original(logits, weights)
        with mock.patch.object(OPS, 'entropy_weighted', side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
                self.scene_run(cost)
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), before)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        self.assertEqual(cost['entropy_full']['gradient_pass']['backward_calls'], 2)
        self.assertEqual(cost['entropy_half']['gradient_pass']['backward_calls'], 0)
        self.assertEqual(len(self.extractor.model.backbone._forward_hooks), 0)

    def test_04_output_schema_probability_and_no_gt(self):
        result = self.scene_run(); cost = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = M.save_scene(root, self.scene, result, result['probabilities'][0], cost, lambda: None)
            self.assertEqual(record['paths']['probability'], 'probabilities_scene0081_00.npz')
            with np.load(str(root / record['paths']['prediction']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'pred', 'branches'})
                self.assertEqual(data['pred'].shape, (5, 4)); self.assertEqual(data['pred'].dtype, np.uint8)
                self.assertEqual(tuple(data['branches']), M.BRANCHES)
            with np.load(str(root / record['paths']['probability']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'prob', 'branches'})
                self.assertEqual(data['prob'].shape, (5, 4, 57)); self.assertEqual(data['prob'].dtype, np.float32)
            with np.load(str(root / record['paths']['weights']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'pi', 'class_weight', 'point_weight'})
                self.assertEqual(data['point_weight'].dtype, np.float64)
            self.assertFalse(M.read_json(root / record['paths']['checks'])['query_labels_read'])

    def test_05_budget_fresh_and_fixed_lr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'out'; root.mkdir()
            terminal = M.Terminal(root, 'smoke', started=M.time.monotonic()-901)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('synthetic budget')))
            summary = M.read_json(root / 'summary.json')
            self.assertEqual(summary['status'], 'timeout'); self.assertFalse(summary['query_labels_read'])
            argv = ['--mode', 'smoke']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('mode', 'out_dir'):
                    argv.extend([action.option_strings[0], 'unused'])
            argv.extend(['--out-dir', str(root)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(argv)
        self.assertEqual([lr for _, lr in M.ARMS], [0., .001, .0005, .001])
        self.assertEqual(M.BUDGETS, {'smoke': (900, 930), 'full': (5400, 5430)})


if __name__ == '__main__':
    unittest.main()
