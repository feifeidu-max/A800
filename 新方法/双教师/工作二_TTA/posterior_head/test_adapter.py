#!/usr/bin/env python3
"""CPU synthetic actual-linear fixtures; no checkpoint, labels, or GPU."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
from torch import nn

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('_posterior_selected_adapter', Path(__file__).with_name('adapter.py'))
a = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = a
spec.loader.exec_module(a)


def head():
    return nn.Sequential(nn.Linear(256,256,bias=False), nn.ReLU(inplace=True),
                         nn.Linear(256,256,bias=False), nn.ReLU(inplace=True), nn.Linear(256,1,bias=False))


class Source(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier, self.classifier_n = head(), head()
        self.forward_calls = 0
        self.raise_after_base = False

    def forward(self, inputs):
        base, novel = inputs
        n = base.shape[0]
        self.forward_calls += 1
        b = self.classifier(base.reshape(n*12,256)).reshape(n,12)
        if self.raise_after_base:
            raise RuntimeError('synthetic source failure')
        other = self.classifier_n(novel.reshape(n*46,256)).reshape(n,46)
        return dict(seg_logits=torch.cat((b,other[:,1:]),dim=1))


class CaptureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        torch.manual_seed(11)
        self.model = Source().eval().requires_grad_(False)
        self.inputs = (torch.randn(7,12,256), torch.randn(7,46,256))
        self.adapter = a.LastLayerCapture(self.model)

    def no_hooks(self):
        self.assertEqual(len(self.model._forward_hooks),0)
        self.assertEqual(len(self.model.classifier[4]._forward_pre_hooks),0)
        self.assertEqual(len(self.model.classifier_n[4]._forward_pre_hooks),0)

    def test_selected_actual_hidden_bg_drop_single_source_and_replay(self):
        rows = np.asarray([6,1,4],np.int64)
        with torch.no_grad():
            expected_b = self.model.classifier[:4](self.inputs[0].reshape(-1,256)).reshape(7,12,256)[rows]
            expected_n = self.model.classifier_n[:4](self.inputs[1].reshape(-1,256)).reshape(7,46,256)[rows,1:]
        with self.adapter.capture(rows,token_count=7) as rec:
            source = self.model(self.inputs)['seg_logits']
        self.assertEqual((rec.N,rec.M),(7,3))
        self.assertEqual(rec.calls,dict(base=1,novel=1,model=1))
        self.assertTrue(torch.equal(rec.base_hidden,expected_b))
        self.assertTrue(torch.equal(rec.novel_hidden,expected_n))
        self.assertTrue(torch.equal(rec.source_logits,source[rows]))
        self.assertEqual(rec.base_hidden.numel(),3*12*256)
        self.assertEqual(rec.novel_hidden.numel(),3*45*256)
        result = self.adapter.replay(rec)
        self.assertEqual(result['logits'].shape,(3,57))
        self.assertTrue(result['parity']['passed'])
        self.assertEqual(result['parity']['argmaxdiff'],0)
        self.assertEqual(self.model.forward_calls,1)
        rows[:] = 0
        self.assertEqual(rec.local_rows.tolist(),[6,1,4])
        self.no_hooks()

    def test_empty_selected_rows_still_capture_every_hook(self):
        with self.adapter.capture(np.empty(0,np.int64),token_count=7) as rec:
            self.model(self.inputs)
        self.assertEqual(rec.base_hidden.shape,(0,12,256))
        self.assertEqual(rec.novel_hidden.shape,(0,45,256))
        self.assertEqual(rec.source_logits.shape,(0,57))
        self.assertEqual(rec.calls,dict(base=1,novel=1,model=1))
        result = self.adapter.replay(rec)
        self.assertTrue(result['parity']['passed'])
        self.assertEqual(result['parity']['maxabs'],0.)
        self.assertEqual(result['parity']['softmaxmaxabs'],0.)
        self.assertEqual(self.model.forward_calls,1)
        self.no_hooks()

    def test_exception_and_incomplete_capture_remove_hooks(self):
        self.model.raise_after_base = True
        with self.assertRaisesRegex(RuntimeError,'source failure'):
            with self.adapter.capture(np.asarray([1],np.int64),token_count=7) as rec:
                self.model(self.inputs)
        self.no_hooks()
        with self.assertRaisesRegex(ValueError,'complete'):
            self.adapter.replay(rec)
        self.model.raise_after_base = False
        with self.assertRaisesRegex(RuntimeError,'caller'):
            with self.adapter.capture(np.asarray([1],np.int64),token_count=7):
                self.model(self.inputs)
                raise RuntimeError('caller')
        self.no_hooks()
        with self.assertRaisesRegex(ValueError,'incomplete'):
            with self.adapter.capture(np.asarray([1],np.int64),token_count=7):
                pass
        self.no_hooks()

    def test_duplicate_source_calls_and_invalid_rows_rejected(self):
        with self.assertRaisesRegex(ValueError,'more than once'):
            with self.adapter.capture(np.asarray([1],np.int64),token_count=7):
                self.model(self.inputs)
                self.model(self.inputs)
        self.no_hooks()
        for rows in (np.asarray([1],np.int32),np.asarray([1,1],np.int64),np.asarray([7],np.int64)):
            with self.assertRaisesRegex(ValueError,'local_rows'):
                with self.adapter.capture(rows,token_count=7):
                    self.fail('invalid capture entered')
        self.no_hooks()

    def test_hard_argmax_gate_even_inside_numeric_tolerance(self):
        zeros = tuple(torch.zeros_like(x) for x in self.inputs)
        with self.adapter.capture(np.asarray([0],np.int64),token_count=7) as rec:
            self.model(zeros)
        rec.source_logits[0,1] = 1e-7
        with self.assertRaises(a.ParityError): self.adapter.replay(rec)
        self.assertTrue(self.adapter.last_parity['elementwise_close'])
        self.assertEqual(self.adapter.last_parity['argmaxdiff'],1)
        rec.source_logits[0,1] = 1e-2
        with self.assertRaises(a.ParityError): self.adapter.replay(rec)
        self.assertFalse(self.adapter.last_parity['elementwise_close'])

    def test_rng_parameters_and_buffers_are_unchanged(self):
        state = {k:v.clone() for k,v in self.model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        with self.adapter.capture(np.asarray([0,5],np.int64),token_count=7) as rec:
            self.model(self.inputs)
        self.adapter.replay(rec)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        for key,value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value,state[key]))
        self.assertFalse(rec.base_hidden.requires_grad)
        self.assertFalse(rec.novel_hidden.requires_grad)
        self.assertFalse(rec.source_logits.requires_grad)

    def test_code_small_python38_and_frozen_eval_contract(self):
        text = Path(a.__file__).read_text(encoding='utf-8')
        ast.parse(text,feature_version=(3,8))
        self.assertLessEqual(len(text.splitlines()),250)
        self.model.train()
        with self.assertRaisesRegex(ValueError,'eval'): a.LastLayerCapture(self.model)
        self.model.eval().requires_grad_(True)
        with self.assertRaisesRegex(ValueError,'frozen'): a.LastLayerCapture(self.model)


if __name__ == '__main__':
    unittest.main(verbosity=2)
