#!/usr/bin/env python3
"""CPU-only checks for the sealed GPU1 runtime; place beside cache_runtime.py."""
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np
import torch

RUNTIME_SHA256 = '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'
RUNTIME_PATH = Path(__file__).resolve().with_name('cache_runtime.py')


def load_runtime():
    digest = hashlib.sha256(RUNTIME_PATH.read_bytes()).hexdigest()
    if digest != RUNTIME_SHA256:
        raise RuntimeError('runtime SHA mismatch: ' + digest)
    spec = importlib.util.spec_from_file_location('_gpu1_runtime_check', str(RUNTIME_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot load runtime')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(RUNTIME_PATH.read_bytes()).hexdigest() != RUNTIME_SHA256:
        raise RuntimeError('runtime changed during import')
    return module


RUNTIME = load_runtime()
THREAD_ENV = dict(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')


def terminal():
    return SimpleNamespace(runtime=None, cost={}, secondary=[])


def snapshot():
    return (random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state().clone(),
            torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32, torch.get_default_dtype())


class RuntimeChecks(unittest.TestCase):
    def assert_restored(self, before):
        after = snapshot()
        self.assertEqual(after[0], before[0])
        self.assertEqual(after[1][0], before[1][0])
        np.testing.assert_array_equal(after[1][1], before[1][1])
        self.assertEqual(after[1][2:], before[1][2:])
        self.assertTrue(torch.equal(after[2], before[2]))
        self.assertEqual(after[3:], before[3:])

    def mocked_cuda(self, stack, available=True, count=1):
        state = {'rng': torch.tensor([3, 4], dtype=torch.uint8)}
        stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=available))
        stack.enter_context(patch.object(torch.cuda, 'device_count', return_value=count))
        selected = stack.enter_context(patch.object(torch.cuda, 'set_device'))
        stack.enter_context(patch.object(torch.cuda, 'init'))
        stack.enter_context(patch.object(torch.cuda, 'reset_peak_memory_stats'))
        stack.enter_context(patch.object(torch.cuda, 'get_rng_state', side_effect=lambda device: state['rng'].clone()))
        stack.enter_context(patch.object(torch.cuda, 'set_rng_state', side_effect=lambda value, device: state.update(rng=value.clone())))
        stack.enter_context(patch.object(torch.cuda, 'max_memory_allocated', return_value=11))
        stack.enter_context(patch.object(torch.cuda, 'max_memory_reserved', return_value=22))
        return state, selected

    def test_cpu_empty_cvd_and_exception_restoration(self):
        with patch.dict(os.environ, dict(THREAD_ENV, CUDA_VISIBLE_DEVICES='')):
            before = snapshot()
            term = terminal()
            with self.assertRaisesRegex(RuntimeError, 'synthetic'):
                with RUNTIME.runtime_scope(torch, term, device='cpu'):
                    self.assertIsNone(term.runtime['physical_gpu'])
                    self.assertEqual(term.runtime['cpu_threads'], 4)
                    self.assertFalse(term.runtime['amp'])
                    self.assertFalse(term.runtime['tf32'])
                    random.random(); np.random.random(); torch.rand(1)
                    raise RuntimeError('synthetic')
            self.assert_restored(before)
            self.assertEqual(term.secondary, [])

    def test_gpu1_cuda0_and_exception_restoration(self):
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, dict(THREAD_ENV, CUDA_VISIBLE_DEVICES='1')))
            state, selected = self.mocked_cuda(stack)
            before = snapshot()
            cuda_before = state['rng'].clone()
            term = terminal()
            with self.assertRaisesRegex(RuntimeError, 'synthetic'):
                with RUNTIME.runtime_scope(torch, term, device='cuda:0'):
                    selected.assert_called_once_with(0)
                    self.assertEqual(term.runtime['physical_gpu'], 1)
                    self.assertEqual(term.runtime['cpu_threads'], 4)
                    self.assertFalse(term.runtime['amp'])
                    self.assertFalse(term.runtime['tf32'])
                    self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                    self.assertFalse(torch.backends.cudnn.allow_tf32)
                    random.random(); np.random.random(); torch.rand(1)
                    state['rng'] = torch.tensor([9], dtype=torch.uint8)
                    raise RuntimeError('synthetic')
            self.assert_restored(before)
            self.assertTrue(torch.equal(state['rng'], cuda_before))
            self.assertEqual(term.secondary, [])
            self.assertEqual(term.cost['peak_allocated_bytes'], 11)
            self.assertEqual(term.cost['peak_reserved_bytes'], 22)

    def test_gpu_rejects_wrong_device_or_visibility(self):
        cases = [('7', 'cuda:0', True, 1), ('1,7', 'cuda:0', True, 1),
                 ('', 'cuda:0', True, 1), ('1', 'cuda:1', True, 1),
                 ('1', 'cuda:0', False, 1), ('1', 'cuda:0', True, 2)]
        for cvd, device, available, count in cases:
            with self.subTest(cvd=cvd, device=device, available=available, count=count), ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, dict(THREAD_ENV, CUDA_VISIBLE_DEVICES=cvd)))
                _, selected = self.mocked_cuda(stack, available, count)
                with self.assertRaises(ValueError):
                    with RUNTIME.runtime_scope(torch, terminal(), device=device):
                        self.fail('invalid GPU routing accepted')
                selected.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
