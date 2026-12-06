#!/usr/bin/env python3
"""Five CPU-only scene tests with the real SAR core and source accumulator."""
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
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


HERE = Path(__file__).resolve().parent
M = module(HERE / 'run_scene.py', '_sar_worker_test')
LOCAL_REF = HERE.parent / 'norm_entropy' / 'run_scene.py'
REF_PATH = LOCAL_REF if LOCAL_REF.is_file() else Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_entropy_20261107/code_v1/run_scene.py')
if M.sha(REF_PATH) != M.REFERENCE_SHA: raise ValueError('reference worker SHA mismatch')
REF = module(REF_PATH, '_sar_original_worker_test')
LOCAL_IO = HERE.parent / 'joint_inference' / 'feature_io.py'
IO_PATH = LOCAL_IO if LOCAL_IO.is_file() else REF.EXTRACTOR
if M.sha(IO_PATH) != M.EXTRACTOR_SHA: raise ValueError('source extractor SHA mismatch')
IO = module(IO_PATH, '_sar_original_io_test')
OPS = module(HERE / 'operators.py', '_sar_real_core_test')


class ToyModel(torch.nn.Module):
    def __init__(self, confidence=8.):
        super().__init__(); self.backbone = torch.nn.Sequential(torch.nn.Linear(3, 256), torch.nn.LayerNorm(256))
        self.head = torch.nn.Linear(256, 57)
        with torch.no_grad(): self.head.bias[0] += confidence

    def forward(self, batch):
        feat = self.backbone(batch.pop('feat'))
        noise = torch.rand(()) + float(np.random.rand()) + random.random()
        return {'seg_logits': self.head(feat) + noise * torch.linspace(0., .003, 57)}


def collate(items):
    fragment = items[0]
    return dict(coord=fragment['coord'], grid_coord=fragment['grid_coord'], feat=fragment['feat'],
                index=fragment['index'], offset=torch.tensor([len(fragment['index'])]))


class ToyDataset:
    def __init__(self):
        self.scene_to_idx = {'scene0081_00': 0}; self.raw_coord = np.arange(15, dtype=np.float32).reshape(5, 3)

    def prepare_test_data(self, index):
        assert index == 0; random.random(); np.random.rand(); torch.rand(())
        fragments = []
        for ids in ([0, 1, 2, 3], [1, 2, 4]):
            ids = torch.tensor(ids, dtype=torch.int64)
            values = torch.tensor(self.raw_coord[ids.numpy()] / 14., dtype=torch.float32)
            fragments.append(dict(index=ids, coord=values.clone(), grid_coord=ids[:, None].repeat(1, 3), feat=values.clone()))
        return dict(segment=np.full(5, IO.IGNORE_INDEX), fragment_list=fragments)


class ToyExtractor:
    def __init__(self, confidence=8.):
        self.device, self.cfg, self._torch = 'cpu', {}, torch
        self.dataset = ToyDataset(); self.model = ToyModel(confidence).eval().requires_grad_(False)

    def _dataset(self, split):
        assert split == 'val'; return self.dataset

    def _rng(self, seed): return IO.FrozenExtractor._rng(self, seed)
    def sha256_model(self): return M.MODEL_SHA

    def extract_scene(self, scene, split='val'):
        with self._rng(REF.scene_seed(scene)):
            prepared = self.dataset.prepare_test_data(0); accumulator = IO.FragmentAccumulator(5, 57); captured = []
            handle = self.model.backbone.register_forward_hook(lambda mod, args, output: captured.append(output.detach()))
            try:
                with torch.no_grad():
                    for fragment in prepared['fragment_list']:
                        batch = REF.fresh_batch(fragment, fragment['index'].numpy(), collate, IO, torch, 'cpu')
                        ids = batch['index'].numpy(); captured.clear(); logits = self.model(batch)['seg_logits']
                        accumulator.add(ids, torch.softmax(logits, -1).numpy(), captured[0].numpy())
                prob, feat = accumulator.finish(None, 5)
            finally: handle.remove()
        return dict(point_id=np.arange(5, dtype=np.int64), coord=self.dataset.raw_coord.copy(), prob=prob, feat=feat,
                    timings=dict(fragments=2, prepare_s=0., forward_s=0., aggregate_s=0., total_s=0.),
                    checks=dict(same_forward=True, query_gt_loaded=False, amp=False, point_id_is_raw_row=True,
                                raw_points=5, scene_seed=REF.scene_seed(scene), min_point_visits=1, original_mapping='identity'))


class SceneTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(42); self.extractor = ToyExtractor(); self.scene = 'scene0081_00'

    def run_scene(self, directory, cost=None):
        return M.scene_run(REF, self.extractor, IO, OPS, torch, collate, self.scene, 5, directory,
                           lambda: None, {} if cost is None else cost)

    def test_01_real_core_full_scene_mass_and_sam_g2_restore(self):
        state = OPS.state_fingerprint(self.extractor.model); rng = REF.capture_rng(torch, False); cost = {}; restored = []
        original = OPS.restore_perturb
        def capture(params, saved):
            gradients = [None if p.grad is None else p.grad.detach().clone() for p in params]
            original(params, saved)
            restored.append(all((g is None and p.grad is None) or (g is not None and torch.equal(g, p.grad)) for p, g in zip(params, gradients)))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(OPS, 'restore_perturb', side_effect=capture):
            result = self.run_scene(tmp, cost)
        self.assertEqual(result['probabilities'].shape, (7, 5, 57))
        self.assertEqual(result['checks']['stat_source_vs_reference']['argmax_different'], 0)
        self.assertEqual(result['checks']['zero_update_vs_reference']['argmax_different'], 0)
        self.assertAlmostEqual(result['checks']['selected_mass']['D1'], 1.)
        self.assertAlmostEqual(result['checks']['selected_mass']['D2'], 1.)
        self.assertEqual(result['masks']['fragment_offsets'].tolist(), [0, 4, 7])
        self.assertTrue(restored and all(restored)); self.assertEqual(result['skipped'], [])
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), state)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        for label in M.NONZERO: self.assertEqual(result['arms'][label]['counts']['update_steps'], 1)
        self.assertEqual(cost['sar']['first_gradient']['backward_calls'], 2)
        self.assertEqual(cost['sar']['second_gradient']['backward_calls'], 2)

    def test_02_empty_reliable_mass_is_skip(self):
        torch.manual_seed(42); self.extractor = ToyExtractor(confidence=0.)
        with tempfile.TemporaryDirectory() as tmp: result = self.run_scene(tmp)
        self.assertEqual(result['checks']['selected_mass']['D1'], 0.)
        self.assertEqual({item['branch'] for item in result['skipped']}, {'reliable_entropy', 'sar'})
        self.assertIsNone(result['checks']['selected_mass']['D2'])
        self.assertFalse(bool(result['masks']['m2_available']))
        np.testing.assert_array_equal(result['probabilities'][4], result['probabilities'][0])
        np.testing.assert_array_equal(result['probabilities'][6], result['probabilities'][0])

    def test_03_zero_grad_is_valid_skip_and_exception_restores(self):
        state = OPS.state_fingerprint(self.extractor.model); rng = REF.capture_rng(torch, False)
        def zero_loss(logits, *args):
            return logits.sum() * 0.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(OPS, 'entropy_weighted', side_effect=zero_loss), \
                mock.patch.object(OPS, 'masked_entropy', side_effect=zero_loss):
            result = self.run_scene(tmp)
        self.assertEqual(len(result['skipped']), 5)
        self.assertTrue(all(result['arms'][name]['first_grad_norm'] == 0. for name in M.NONZERO))
        self.assertEqual(result['arms']['zero_update']['counts']['update_steps'], 1)
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), state)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        calls = [0]; original_loss = OPS.masked_entropy
        def failure(*args):
            calls[0] += 1
            if calls[0] == 3: raise RuntimeError('synthetic masked replay failure')
            return original_loss(*args)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(OPS, 'masked_entropy', side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, 'masked replay failure'): self.run_scene(tmp)
        self.assertEqual(OPS.state_fingerprint(self.extractor.model), state)
        self.assertTrue(REF.rng_equal(rng, REF.capture_rng(torch, False)))
        self.assertEqual(len(self.extractor.model.backbone._forward_hooks), 0)

    def test_04_output_schema_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); result = self.run_scene(root)
            record = M.save_scene(root, self.scene, result, result['probabilities'][0], {}, lambda: None)
            with np.load(str(root / record['paths']['prediction']), allow_pickle=False) as data:
                self.assertEqual(data['pred'].shape, (7, 5)); self.assertEqual(data['pred'].dtype, np.uint8)
                self.assertEqual(tuple(data['branches']), M.BRANCHES)
            with np.load(str(root / record['paths']['probability']), allow_pickle=False) as data:
                self.assertEqual(data['prob'].shape, (7, 5, 57)); self.assertEqual(data['prob'].dtype, np.float32)
            with np.load(str(root / record['paths']['masks']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'fragment_offsets', 'm1', 'm2', 'm2_available'})
                self.assertTrue(np.all(data['m2'] <= data['m1']))
            self.assertFalse(M.read_json(root / record['paths']['checks'])['query_labels_read'])

    def test_05_budget_and_fresh_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'; out.mkdir(); terminal = M.Terminal(out, 'smoke', started=M.time.monotonic()-1501)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('synthetic deadline')))
            summary = M.read_json(out / 'summary.json')
            self.assertEqual(summary['status'], 'timeout'); self.assertEqual(summary['requested_nonzero_steps'], 5)
            args = ['--mode', 'smoke']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('mode', 'out_dir'): args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
        self.assertEqual(M.BUDGETS, {'smoke': (1500, 1530), 'full': (9000, 9030)})


if __name__ == '__main__': unittest.main()
