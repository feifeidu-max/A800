#!/usr/bin/env python3
"""Small saved-array span/ray fixtures, no model/GT/checkpoint."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('_saved_span_fixture',Path(__file__).with_name('inspect_predictive_span.py'))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


class SpanFixtures(unittest.TestCase):
    def test_positive_negative_rays_and_fixed_class_LS(self):
        rng = np.random.Generator(np.random.PCG64(37))
        proto = rng.normal(size=(3,256)).astype(np.float32)
        matrix = s.rays(proto,np.eye(256),np.eye(256))
        unit = proto.astype(np.float64); unit /= np.linalg.norm(unit,axis=1)[:,None]
        expected = np.maximum(np.stack((unit,-unit),axis=1),0).reshape(6,256)
        np.testing.assert_array_equal(matrix,expected)
        alpha = np.array([[2.,-3.,0.],[-.4,0.,.6]])
        actual = np.maximum(alpha[:,:,None]*unit[None],0)
        fitted,sign,scalar = s.one_ray(actual,matrix)
        np.testing.assert_allclose(fitted,actual,atol=1e-15,rtol=1e-15)
        np.testing.assert_allclose(scalar,np.abs(alpha),atol=1e-15,rtol=1e-15)
        self.assertEqual(sign[0].tolist(),[0,1,0])

    def test_fixed_svd_threshold_and_orthogonal_projection(self):
        matrix = np.zeros((4,256)); matrix[:4,:4] = np.diag([1.,2e-8,5e-9,0.])
        basis,report = s.span(matrix)
        self.assertEqual(report['rank'],2)
        self.assertEqual(report['relative_threshold'],1e-8)
        np.testing.assert_allclose(basis@basis.T,np.eye(2),atol=1e-15)
        actual = np.zeros((1,1,256)); actual[0,0,:3] = [2.,3.,4.]
        projected = (actual@basis.T)@basis
        residual = s.residual(actual,projected)
        self.assertEqual(residual['max_absolute'],4.)
        self.assertAlmostEqual(residual['max_relative'],4./np.sqrt(29))

    def test_saved_dot_metrics_and_zero_residual(self):
        base,novel = np.zeros((2,12,256)),np.zeros((2,45,256))
        base[0,2,0] = 1.; novel[1,5,0] = 2.
        w = np.zeros((1,256)); w[0,0] = 1.
        expected = np.concatenate((base@w[0],novel@w[0]),axis=1)
        report = s.dot_report(base,novel,w,w,expected)
        self.assertEqual(report['max_absolute'],0.)
        self.assertEqual(report['argmax_differences'],0)
        self.assertTrue(report['elementwise_tolerance_passed'])
        self.assertEqual(s.residual(np.zeros((1,1,256)),np.zeros((1,1,256)))['max_relative'],0.)

    def test_source_small_python38_and_no_checkpoint_or_torch(self):
        source = Path(s.__file__).read_text(encoding='utf-8')
        tree = ast.parse(source,feature_version=(3,8))
        self.assertLessEqual(len(source.splitlines()),200)
        self.assertEqual(s.BUDGET,30)
        names = [alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names]
        self.assertNotIn('torch',names)
        self.assertNotIn('checkpoint',source.split('def main',1)[1].split('checkpoint_loaded')[0])


if __name__=='__main__':
    unittest.main(verbosity=2)
