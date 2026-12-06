from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import sys
import unittest
import torch

ap=argparse.ArgumentParser()
ap.add_argument('--code-root',required=True)
args=ap.parse_args()
sys.path.insert(0,str(Path(args.code_root).resolve()))
from novel_head import CrossDomainHead
spec=importlib.util.spec_from_file_location('linear_authored',Path(__file__).with_name('linear_head.py'))
linear=importlib.util.module_from_spec(spec)
spec.loader.exec_module(linear)


class LinearTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        proto=torch.eye(256)[:12].clone()
        classifier=torch.nn.Sequential(torch.nn.Linear(256,256,bias=False),torch.nn.ReLU(),
            torch.nn.Linear(256,256,bias=False),torch.nn.ReLU(),torch.nn.Linear(256,1,bias=False))
        self.source=CrossDomainHead(proto,classifier,seed=17)
        self.features=torch.randn(32,256)

    def test_source_rng_and_schema(self):
        state=torch.random.get_rng_state().clone()
        h=linear.LinearNovelHead(self.source,37,'full')
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertEqual(set(h.state_dict()),{'base_proto','classifier.0.weight','classifier.2.weight',
            'classifier.4.weight','novel_classifier.weight','novel_classifier.bias'})
        self.assertTrue(torch.equal(h(self.features)[:,:12],self.source.source_logits(self.features)))
        h2=linear.LinearNovelHead(self.source,37,'full')
        self.assertTrue(torch.equal(h.novel_classifier.weight,h2.novel_classifier.weight))
        self.assertNotEqual(h.classifier[0].weight.data_ptr(),self.source.classifier[0].weight.data_ptr())

    def test_two_spaces_gradient_and_frozen(self):
        for space in ('full','residual'):
            h=linear.LinearNovelHead(self.source,29,space)
            before=h.source_logits(self.features).clone()
            old=h.novel_classifier.weight.detach().clone()
            optimizer=torch.optim.AdamW(h.novel_classifier.parameters(),lr=.001)
            optimizer.zero_grad()
            y=torch.full((32,),12,dtype=torch.long)
            loss=torch.nn.functional.cross_entropy(h(self.features),y)
            loss.backward()
            self.assertTrue(all(p.grad is None for p in h.classifier.parameters()))
            optimizer.step()
            self.assertFalse(torch.equal(old,h.novel_classifier.weight))
            self.assertTrue(torch.equal(before,h.source_logits(self.features)))
            h.train()
            self.assertFalse(h.classifier.training)


if __name__=='__main__':
    unittest.main(argv=[sys.argv[0]],verbosity=2)
