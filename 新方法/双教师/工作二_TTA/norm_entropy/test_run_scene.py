#!/usr/bin/env python3
"""CPU-only synthetic tests of the scene worker; no Pointcept, data, or GPU."""
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import random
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
M = module(HERE / 'run_scene.py', '_scene_worker_test')
LOCAL_IO = HERE.parent / 'joint_inference' / 'feature_io.py'
IO_PATH = LOCAL_IO if LOCAL_IO.is_file() else M.EXTRACTOR
M.bind(IO_PATH, M.EXTRACTOR_SHA)
IO = module(IO_PATH, '_actual_frozen_io_test')


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(torch.nn.Linear(3, 256), torch.nn.LayerNorm(256))
        self.head = torch.nn.Linear(256, 57)

    def forward(self, batch):
        feature = self.backbone(batch.pop('feat'))
        noise = torch.rand((), device=feature.device) + random.random() + float(np.random.rand())
        return {'seg_logits': self.head(feature) + noise * torch.linspace(0, .01, 57)}


def collate(fragments):
    source = fragments[0]
    return dict(coord=source['coord'], grid_coord=source['grid_coord'], feat=source['feat'],
                index=source['index'], offset=torch.tensor([len(source['index'])]))


class ToyDataset:
    def __init__(self):
        self.scene_to_idx = {'scene0081_00': 0}
        self.raw_coord = np.arange(12, dtype=np.float32).reshape(4, 3)
        self.inverse = None
        self.segment_size = 4

    def prepare_test_data(self, index):
        assert index == 0
        random.random(); np.random.rand(); torch.rand(())
        fragments = []
        for ids in ([0, 1, 2], [1, 2, 3]):
            ids = torch.tensor(ids, dtype=torch.int64)
            values = torch.tensor(self.raw_coord[ids.numpy()] / 11., dtype=torch.float32)
            fragments.append(dict(index=ids, coord=values.clone(), grid_coord=ids[:, None].repeat(1, 3), feat=values.clone()))
        result = dict(segment=np.full(self.segment_size, IO.IGNORE_INDEX), fragment_list=fragments)
        if self.inverse is not None:
            result['inverse'] = self.inverse
        return result


class ToyExtractor:
    def __init__(self):
        self.device = 'cpu'
        self.cfg = {}
        self.dataset = ToyDataset()
        self.model = ToyModel().eval().requires_grad_(False)
        self.calls = 0

    def _dataset(self, split):
        assert split == 'val'
        return self.dataset

    @contextlib.contextmanager
    def _rng(self, seed):
        state = M.capture_rng(torch, False)
        try:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            yield
        finally:
            M.restore_rng(torch, state, False)

    def sha256_model(self):
        return M.MODEL_SHA

    def extract_scene(self, scene, split='val'):
        self.calls += 1
        with self._rng(M.scene_seed(scene)):
            prepared = self.dataset.prepare_test_data(0)
            accumulator = IO.FragmentAccumulator(4, 57)
            captured = []
            hook = self.model.backbone.register_forward_hook(lambda mod, args, output: captured.append(output.detach()))
            try:
                with torch.no_grad():
                    for fragment in prepared['fragment_list']:
                        batch = IO.query_model_input(collate([copy.deepcopy(fragment)]))
                        ids = batch['index'].numpy()
                        captured.clear()
                        logits = self.model(batch)['seg_logits']
                        accumulator.add(ids, torch.softmax(logits, -1).numpy(), captured[0].numpy())
                prob, feat = accumulator.finish(None, 4)
            finally:
                hook.remove()
        return dict(point_id=np.arange(4, dtype=np.int64), coord=self.dataset.raw_coord.copy(), prob=prob, feat=feat,
                    timings=dict(fragments=2, prepare_s=0., forward_s=0., aggregate_s=0., total_s=0.),
                    checks=dict(same_forward=True, query_gt_loaded=False, amp=False, point_id_is_raw_row=True,
                                raw_points=4, scene_seed=M.scene_seed(scene), min_point_visits=1, original_mapping='identity'))


class ToyOps:
    def snapshot_model(self, model):
        return dict(state={k: v.detach().clone() for k, v in model.state_dict().items()},
                    grad={k: None if p.grad is None else p.grad.detach().clone() for k, p in model.named_parameters()},
                    requires={k: p.requires_grad for k, p in model.named_parameters()},
                    modes={k: m.training for k, m in model.named_modules()})

    def restore_model(self, model, snapshot):
        model.load_state_dict(snapshot['state'])
        for name, param in model.named_parameters():
            param.requires_grad_(snapshot['requires'][name])
            grad = snapshot['grad'][name]
            param.grad = None if grad is None else grad.clone()
        for name, module in model.named_modules():
            module.training = snapshot['modes'][name]

    def configure(self, model):
        model.eval().requires_grad_(False)
        names, params = [], []
        for param in model.parameters():
            param.grad = None
        for prefix, module in model.named_modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.LayerNorm)):
                for suffix in ('weight', 'bias'):
                    param = getattr(module, suffix, None)
                    if param is not None:
                        param.requires_grad_(True)
                        names.append(prefix + '.' + suffix); params.append(param)
        return names, params

    def norm_module_counts(self, model):
        return dict(BatchNorm1d=sum(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules()),
                    LayerNorm=sum(isinstance(m, torch.nn.LayerNorm) for m in model.modules()))

    def entropy_weighted(self, logits, weights):
        p = torch.softmax(logits, -1)
        return -(weights * (p * torch.log_softmax(logits, -1)).sum(-1)).sum()

    def make_optimizer(self, params, lr):
        return torch.optim.Adam(params, lr=lr, betas=(.9, .999), eps=1e-8, weight_decay=0.)

    def state_fingerprint(self, model):
        norm = {id(p) for module in model.modules() if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.LayerNorm))
                for p in module.parameters(recurse=False)}
        digest = M.tree_fingerprint
        return dict(state_dict=digest(dict(model.state_dict())),
                    parameters=digest({n: p for n, p in model.named_parameters()}),
                    non_norm_parameters=digest({n: p for n, p in model.named_parameters() if id(p) not in norm}),
                    buffers=digest(dict(model.named_buffers())),
                    train_flags=digest({n: m.training for n, m in model.named_modules()}),
                    requires_grad=digest({n: p.requires_grad for n, p in model.named_parameters()}),
                    grads=digest({n: None if p.grad is None else p.grad for n, p in model.named_parameters()}))


class SceneWorkerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.extractor = ToyExtractor()
        self.ops = ToyOps()
        self.scene = 'scene0081_00'
        self.progress = []

    def run_scene(self, check=lambda: None):
        cost = {}
        result = M.scene_run(self.extractor, IO, self.ops, torch, collate, self.scene, 4,
                             check, cost, lambda *args: self.progress.append(args))
        return result, cost

    def test_01_complete_two_arms_reference_rng_and_progress(self):
        self.ops = module(HERE / 'operators.py', '_actual_norm_entropy_ops_test')
        before = M.capture_rng(torch, False)
        state = self.ops.state_fingerprint(self.extractor.model)
        result, cost = self.run_scene()
        self.assertEqual(self.extractor.calls, 1)
        self.assertEqual(result['checks']['grad_source_vs_reference']['argmax_different'], 0)
        self.assertEqual(result['checks']['zero_update_vs_reference']['argmax_different'], 0)
        self.assertLessEqual(result['checks']['zero_update_vs_reference']['max_abs_diff'], 1e-5)
        self.assertTrue(M.params_equal(result['zero_arm']['source'], result['zero_arm']['after']))
        self.assertFalse(M.params_equal(result['adapted_arm']['source'], result['adapted_arm']['after']))
        self.assertGreater(result['adapted_arm']['grad_norm'], 0)
        self.assertTrue(M.rng_equal(before, M.capture_rng(torch, False)))
        self.assertEqual(state, self.ops.state_fingerprint(self.extractor.model))
        self.assertEqual(cost['reference_forward_fragment_calls'], 2)
        for label in ('zero_update', 'norm_entropy'):
            self.assertEqual(cost[label]['gradient_pass']['forward_calls'], 2)
            self.assertEqual(cost[label]['gradient_pass']['backward_calls'], 2)
            self.assertEqual(cost[label]['gradient_pass']['update_steps'], 1)
            self.assertEqual(cost[label]['evaluation_pass']['forward_calls'], 2)
        self.assertIn(('evaluate', 'zero_update', 2, 2), self.progress)
        self.assertIn(('adapt', 'norm_entropy', 1, 2), self.progress)
        self.assertFalse(result['checks']['query_labels_read'])

    def test_02_visit_balancing_and_no_inverse_or_sampling(self):
        with self.extractor._rng(M.scene_seed(self.scene)):
            prepared = M.prepare_fragments(self.extractor, IO, self.scene, torch, False)
        np.testing.assert_array_equal(prepared['counts'], [1, 2, 2, 1])
        np.testing.assert_allclose(prepared['weights'][0], [.25, .125, .125])
        self.assertAlmostEqual(prepared['weight_sum'], 1.)
        self.extractor.dataset.inverse = np.arange(4)
        with self.assertRaisesRegex(ValueError, 'inverse'):
            M.prepare_fragments(self.extractor, IO, self.scene, torch, False)
        self.extractor.dataset.inverse = None
        self.extractor.dataset.segment_size = 3
        with self.assertRaisesRegex(ValueError, 'segment'):
            M.prepare_fragments(self.extractor, IO, self.scene, torch, False)

    def test_03_failure_restores_grad_flags_model_and_rng(self):
        first = next(self.extractor.model.parameters())
        first.grad = torch.ones_like(first)
        before = self.ops.state_fingerprint(self.extractor.model)
        rng = M.capture_rng(torch, False)
        calls = [0]
        original = self.ops.entropy_weighted
        def fail_on_second_arm(logits, weights):
            calls[0] += 1
            if calls[0] == 3:
                raise RuntimeError('synthetic backward failure')
            return original(logits, weights)
        cost = {}
        with mock.patch.object(self.ops, 'entropy_weighted', side_effect=fail_on_second_arm):
            with self.assertRaisesRegex(RuntimeError, 'synthetic backward failure'):
                M.scene_run(self.extractor, IO, self.ops, torch, collate, self.scene, 4, lambda: None, cost)
        self.assertEqual(cost['zero_update']['gradient_pass']['backward_calls'], 2)
        self.assertEqual(cost['norm_entropy']['gradient_pass']['backward_calls'], 0)
        self.assertEqual(cost['phase_at_cleanup'], 'norm_entropy_gradient')
        self.assertEqual(self.ops.state_fingerprint(self.extractor.model), before)
        self.assertTrue(M.rng_equal(rng, M.capture_rng(torch, False)))
        self.assertEqual(len(self.extractor.model.backbone._forward_hooks), 0)

    def test_04_reference_parity_is_gate_historical_is_not(self):
        result, cost = self.run_scene()
        altered = result['reference'].copy()
        altered[:, 0] += .1
        altered[:, 1] -= .1
        self.assertGreater(M.compare_prob(result['reference'], altered)['max_abs_diff'], 1e-5)
        with self.assertRaisesRegex(ValueError, 'parity'):
            M.source_parity(result['reference'], altered)
        with tempfile.TemporaryDirectory() as tmp:
            record = M.save_scene(Path(tmp), self.scene, result, altered, cost, lambda: None)
            checks = M.read_json(Path(tmp) / record['paths']['checks'])
            self.assertGreater(checks['historical_cache_vs_reference']['max_abs_diff'], 1e-5)
            self.assertIn('historical', checks['historical_cache_role'])

    def test_05_output_schema_no_labels_and_fresh_collate(self):
        result, cost = self.run_scene()
        with tempfile.TemporaryDirectory() as tmp:
            record = M.save_scene(Path(tmp), self.scene, result, result['reference'], cost, lambda: None)
            with np.load(str(Path(tmp) / record['paths']['prediction']), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'scene', 'point_id', 'pred', 'branches'})
                self.assertEqual(data['pred'].shape, (3, 4))
                self.assertEqual(data['pred'].dtype, np.uint8)
                self.assertEqual(tuple(data['branches']), M.BRANCHES)
            with np.load(str(Path(tmp) / record['paths']['sample']), allow_pickle=False) as data:
                self.assertEqual(data['prob'].shape, (3, 4, 57))
                self.assertEqual(data['prob'].dtype, np.float32)
                self.assertEqual(data['grad_source_prob'].shape, (4, 57))
            with np.load(str(Path(tmp) / record['paths']['adaptation_state']), allow_pickle=False) as data:
                self.assertTrue(any(key.startswith('adapted_grad_') for key in data.files))
            self.assertFalse(M.read_json(Path(tmp) / record['paths']['checks'])['query_labels_read'])

    def test_06_budget_failure_and_fresh_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'attempt'; out.mkdir()
            terminal = M.Terminal(out, 'smoke', started=M.time.monotonic() - 601)
            with self.assertRaises(TimeoutError):
                terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('fixture budget')))
            summary = M.read_json(out / 'summary.json')
            self.assertEqual(summary['status'], 'timeout')
            self.assertFalse(summary['completed'])
            self.assertFalse(summary['query_labels_read'])
            args = ['--mode', 'smoke']
            for key in ('scene-plan', 'scene-plan-sha256', 'source-cache-dir', 'source-cache-seal-sha256',
                        'extractor', 'extractor-sha256', 'config', 'config-sha256', 'checkpoint', 'checkpoint-sha256',
                        'operators', 'operators-sha256', 'protocol', 'protocol-sha256', 'worker-sha256'):
                args.extend(['--' + key, 'unused'])
            args.extend(['--out-dir', str(out)])
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                M.main(args)


if __name__ == '__main__':
    unittest.main()
