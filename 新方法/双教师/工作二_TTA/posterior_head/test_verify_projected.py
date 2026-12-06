#!/usr/bin/env python3
"""Small projected-cache fixtures: synthetic arrays only, no producer imports."""
import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
sys.dont_write_bytecode = True
spec=importlib.util.spec_from_file_location('_projected_audit_fixture',Path(__file__).with_name('verify_projected.py'))
v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)


class ProjectedFixtures(unittest.TestCase):
    def test_float64_projected_dot_matches_reconstructed_hidden(self):
        rng=np.random.Generator(np.random.PCG64(49))
        bb=np.eye(256)[:2].copy(); bn=np.eye(256)[:90].copy()
        base=rng.normal(size=(3,12,2)).astype(np.float32)
        novel=rng.normal(size=(3,45,90)).astype(np.float32)
        wb=rng.normal(size=(1,256)).astype(np.float32); wn=rng.normal(size=(1,256)).astype(np.float32)
        actual=v.logits_from_projection(base,novel,bb,bn,wb,wn)
        expected=np.concatenate(((base.astype(float)@bb)@wb[0].astype(float),
                                 (novel.astype(float)@bn)@wn[0].astype(float)),axis=1)
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
        v.parity(actual,expected)

    def test_source_anchor_eta_zero_exact_and_argmax_gate(self):
        rng=np.random.Generator(np.random.PCG64(4))
        z=rng.normal(size=(3,57)).astype(np.float32)
        base=rng.normal(size=(3,12,2)); novel=rng.normal(size=(3,45,90))
        np.testing.assert_array_equal(v.restricted_logits(z,base,novel,np.zeros(92)),z)
        expected=np.zeros((1,57)); expected[0,1]=1e-7
        with self.assertRaisesRegex(ValueError,'parity'): v.parity(np.zeros((1,57)),expected)
        report=v.parity(np.empty((0,57)),np.empty((0,57)))
        self.assertEqual(report['maxabs'],0.)

    def test_fragment_softmax_sum_not_meanlogits_and_ordinals(self):
        logits=np.zeros((3,57)); logits[0,0]=5.; logits[1,1]=3.; logits[2,2]=4.
        bank=np.asarray([5,9,5],np.int64); selected=np.asarray([5,9],np.int64)
        probability,rows=v.visit_aggregate(logits,bank,selected,np.asarray([1,1,2]),np.asarray([2,1]))
        ref=(v.softmax(logits[:1])+v.softmax(logits[2:]))/2
        np.testing.assert_allclose(probability[:1],ref,atol=1e-15)
        self.assertGreater(np.max(np.abs(probability[:1]-v.softmax((logits[:1]+logits[2:])/2))),.01)
        with self.assertRaisesRegex(ValueError,'ordinal'):
            v.visit_aggregate(logits,bank,selected,np.asarray([1,1,1]),np.asarray([2,1]))

    def test_explicit_sha_and_saved_parity_forgery_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'summary.json').write_text('{}',encoding='utf-8')
            with mock.patch.object(v.np,'load',side_effect=AssertionError('must reject before arrays')):
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                    v.audit(root,'0'*64,'1'*64,root/'basis')
        p=dict(passed=True,elementwise_close=True,argmaxdiff=0,atol=1e-5,rtol=1e-5,maxabs=0.,softmaxmaxabs=0.)
        v.saved_parity(p)
        for key,value in (('passed',1),('argmaxdiff',1),('softmaxmaxabs',1e-4),('maxabs',float('nan'))):
            altered=dict(p); altered[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError): v.saved_parity(altered)

    def test_small_python38_and_no_model_import(self):
        source=Path(v.__file__).read_text(encoding='utf-8'); tree=ast.parse(source,feature_version=(3,8))
        self.assertLessEqual(len(source.splitlines()),240)
        names=[alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names]
        self.assertNotIn('torch',names); self.assertNotIn('cache_projected',names)


if __name__=='__main__': unittest.main(verbosity=2)
