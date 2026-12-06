#!/usr/bin/env python3
"""Five CPU-only synthetic tests with the actual MEMO and norm operators."""
import contextlib
import importlib.util
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


HERE = Path(__file__).resolve().parent
M = module(HERE / 'run_scene.py', '_memo_worker_test')
LOCAL_REF = HERE.parent / 'norm_entropy' / 'run_scene.py'
REF_PATH = LOCAL_REF if LOCAL_REF.is_file() else Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_entropy_20261107/code_v1/run_scene.py')
if M.sha(REF_PATH) != M.REFERENCE_SHA: raise ValueError('reference worker SHA mismatch')
REF = module(REF_PATH, '_memo_original_worker_test')
LOCAL_IO = HERE.parent / 'joint_inference' / 'feature_io.py'
IO_PATH = LOCAL_IO if LOCAL_IO.is_file() else REF.EXTRACTOR
if M.sha(IO_PATH) != M.EXTRACTOR_SHA: raise ValueError('source extractor SHA mismatch')
IO = module(IO_PATH, '_memo_original_io_test')
OPS = module(HERE / 'operators.py', '_memo_real_core_test')


class RandomRotateTargetAngle:
    pass


class FakeCompose:
    def __init__(self, cfg):
        self.cfg = cfg; self.transforms = [RandomRotateTargetAngle()]


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(torch.nn.Linear(3, 256), torch.nn.LayerNorm(256))
        self.head = torch.nn.Linear(256, 57)

    def forward(self, batch):
        feat = self.backbone(batch.pop('feat'))
        # Replay needs the exact post-preparation state in every view and branch.
        noise = torch.rand(()) + float(np.random.rand()) + random.random()
        return {'seg_logits': self.head(feat) + noise * torch.linspace(0., .03, 57)}


def collate(items):
    fragment = items[0]
    return dict(coord=fragment['coord'], grid_coord=fragment['grid_coord'], feat=fragment['feat'],
                index=fragment['index'], offset=torch.tensor([len(fragment['index'])]))


class ToyDataset:
    def __init__(self):
        self.scene_to_idx = {'scene0081_00': 0}; self.raw_coord = np.arange(12, dtype=np.float32).reshape(4, 3)
        self.aug_transform = [FakeCompose([dict(type='RandomRotateTargetAngle', angle=[0.], axis='z', center=[0, 0, 0], p=1)])]
        self.seed_tokens = []

    def prepare_test_data(self, index):
        assert index == 0
        token = (random.random(), float(np.random.rand()), float(torch.rand(())))
        self.seed_tokens.append(token)
        angle = self.aug_transform[0].cfg[0]['angle'][0]
        fragments = []
        for ids in ([0, 1, 2], [1, 2, 3]):
            ids = torch.tensor(ids, dtype=torch.int64)
            values = torch.tensor(self.raw_coord[ids.numpy()] / 11., dtype=torch.float32)
            if angle == .5: values = values[:, [1, 0, 2]]
            fragments.append(dict(index=ids, coord=values.clone(), grid_coord=ids[:, None].repeat(1, 3), feat=values.clone()))
        return dict(segment=np.full(4, IO.IGNORE_INDEX), fragment_list=fragments)


class ToyExtractor:
    def __init__(self):
        self.device, self.cfg, self._torch = 'cpu', {}, torch
        self.dataset = ToyDataset(); self.model = ToyModel().eval().requires_grad_(False)

    def _dataset(self, split):
        assert split == 'val'; return self.dataset

    def _rng(self, seed):
        return IO.FrozenExtractor._rng(self, seed)

    def sha256_model(self): return M.MODEL_SHA

    def extract_scene(self, scene, split='val'):
        with self._rng(REF.scene_seed(scene)):
            prepared = self.dataset.prepare_test_data(0); accumulator = IO.FragmentAccumulator(4, 57); captured = []
            handle = self.model.backbone.register_forward_hook(lambda mod, args, output: captured.append(output.detach()))
            try:
                with torch.no_grad():
                    for fragment in prepared['fragment_list']:
                        batch = REF.fresh_batch(fragment, fragment['index'].numpy(), collate, IO, torch, 'cpu')
                        ids = batch['index'].numpy(); captured.clear(); logits = self.model(batch)['seg_logits']
                        accumulator.add(ids, torch.softmax(logits, -1).numpy(), captured[0].numpy())
                prob, feat = accumulator.finish(None, 4)
            finally: handle.remove()
        return dict(point_id=np.arange(4, dtype=np.int64), coord=self.dataset.raw_coord.copy(), prob=prob, feat=feat,
                    timings=dict(fragments=2, prepare_s=0., forward_s=0., aggregate_s=0., total_s=0.),
                    checks=dict(same_forward=True, query_gt_loaded=False, amp=False, point_id_is_raw_row=True,
                                raw_points=4, scene_seed=REF.scene_seed(scene), min_point_visits=1, original_mapping='identity'))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); self.extractor = ToyExtractor(); self.scene = 'scene0081_00'; self.progress = []

    def run_scene(self, cost=None):
        return M.scene_run(REF, self.extractor, IO, OPS, torch, collate, FakeCompose, self.scene, 4, lambda: None,
                           {} if cost is None else cost, lambda *args: self.progress.append(args))

    def test_01_real_core_three_vjp_and_source_restore(self):
        state = OPS.state_fingerprint(self.extractor.model); rng = REF.capture_rng(torch, False)
        augmentation = self.extractor.dataset.aug_transform; cost = {}
        result = self.run_scene(cost)
        self.assertEqual(result['probabilities'].shape, (7, 4, 57)); self.assertEqual(result['probabilities'].dtype, np.float32)
        self.assertEqual(result['checks']['stat_view0_vs_reference']['argmax_different'], 0)
        self.assertEqual(result['checks']['grad_source_vs_reference']['argmax_different'], 0)
        self.assertEqual(result['checks']['zero_update_vs_reference']['argmax_different'], 0)
        for name, _, views in M.VJP_ARMS:
            self.assertEqual(set(result['arms'][name]['replay']), set(views))
            self.assertTrue(all(v['max_abs_diff'] <= 1e-5 for v in result['arms'][name]['replay'].values()))
            self.assertGreater(result['arms'][name]['grad_norm'], 0.)
            for view in views:
                self.assertEqual(cost[name]['gradient_pass']['views'][view]['forward_calls'], 2)
                self.assertEqual(cost[name]['gradient_pass']['views'][view]['backward_calls'], 2)
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), state)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        self.assertIs(self.extractor.dataset.aug_transform, augmentation)
        self.assertFalse(result['checks']['query_labels_read'])
        self.assertEqual(self.extractor.dataset.seed_tokens[0], self.extractor.dataset.seed_tokens[1])
        self.assertEqual(self.extractor.dataset.seed_tokens[2], self.extractor.dataset.seed_tokens[3])
        self.assertNotEqual(self.extractor.dataset.seed_tokens[1], self.extractor.dataset.seed_tokens[2])

    def test_02_replay_cross_view_grad_accumulates(self):
        observed = []; original = M.fragment_sum
        def inspect(ref, extractor, io, ops, torch_mod, collator, prepared, check, progress, totals, coefficients=None):
            if coefficients is not None:
                observed.append(sum(p.grad is not None for p in extractor.model.parameters()))
            return original(ref, extractor, io, ops, torch_mod, collator, prepared, check, progress, totals, coefficients)
        with mock.patch.object(M, 'fragment_sum', side_effect=inspect): self.run_scene()
        self.assertEqual(len(observed), 6)
        for first, second in zip(observed[::2], observed[1::2]):
            self.assertEqual(first, 0); self.assertGreater(second, 0)

    def test_03_exception_restores_model_rng_and_augmentation(self):
        parameter = next(self.extractor.model.parameters()); parameter.grad = torch.ones_like(parameter)
        state = OPS.state_fingerprint(self.extractor.model); rng = REF.capture_rng(torch, False)
        augmentation = self.extractor.dataset.aug_transform; cost = {}; calls = [0]; original = OPS.vjp_loss
        def failure(*args):
            calls[0] += 1
            if calls[0] == 3: raise RuntimeError('synthetic second view failure')
            return original(*args)
        with mock.patch.object(OPS, 'vjp_loss', side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, 'second view failure'): self.run_scene(cost)
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), state)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        self.assertIs(self.extractor.dataset.aug_transform, augmentation)
        self.assertEqual(cost['mean_entropy']['gradient_pass']['views']['view0']['backward_calls'], 2)
        self.assertEqual(len(self.extractor.model.backbone._forward_hooks), 0)

    def test_04_seven_outputs_vote64_and_view_stats(self):
        result = self.run_scene()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); record = M.save_scene(root, self.scene, result, result['probabilities'][0], {}, lambda: None)
            with np.load(str(root / record['paths']['prediction']), allow_pickle=False) as data:
                self.assertEqual(data['pred'].shape, (7, 4)); self.assertEqual(data['pred'].dtype, np.uint8)
                self.assertEqual(tuple(data['branches']), M.BRANCHES); pred = data['pred'].copy()
            with np.load(str(root / record['paths']['view_statistics']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'views', 'prob64', 'mass64', 'prob32'})
                self.assertEqual(data['prob64'].dtype, np.float64); self.assertEqual(data['mass64'].shape, (3, 4))
                vote = (data['prob32'][0].astype(np.float64) + data['prob32'][2].astype(np.float64))*.5
                np.testing.assert_array_equal(pred[3], vote.argmax(1))
            with np.load(str(root / record['paths']['sample']), allow_pickle=False) as data:
                self.assertEqual(data['vote64'].dtype, np.float64); np.testing.assert_array_equal(data['vote64'], vote)
            with np.load(str(root / record['paths']['probability']), allow_pickle=False) as data:
                self.assertEqual(data['prob'].shape, (7, 4, 57)); self.assertEqual(data['prob'].dtype, np.float32)

    def test_05_budget_and_fresh_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'; out.mkdir(); terminal = M.Terminal(out, 'smoke', started=M.time.monotonic()-1201)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('synthetic deadline')))
            self.assertEqual(M.read_json(out / 'summary.json')['status'], 'timeout')
            args = ['--mode', 'smoke']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('mode', 'out_dir'): args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
        self.assertEqual(M.BUDGETS, {'smoke': (1200, 1230), 'full': (7200, 7230)})


if __name__ == '__main__': unittest.main()
