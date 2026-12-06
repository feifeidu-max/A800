#!/usr/bin/env python3
"""Small independent-audit fixtures; never import producer or read real outputs."""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('_n9_saved_audit_tests', Path(__file__).with_name('verify_support_probe.py'))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class SavedAuditTests(unittest.TestCase):
    def test_room_balanced_metrics_tie_control_and_scientific_stop(self):
        y = np.r_[np.zeros(101, np.int64), np.arange(1,57)]
        room = np.concatenate((np.full(100,'scene0000'), ['scene0001'], np.full(56,'scene0000')))
        pred = np.tile(y, (4,1)); pred[:,100] = 1
        result = v.recompute(y, room, pred, np.zeros((len(y),8),bool))
        self.assertAlmostEqual(result['results']['source']['class_accuracy'][0], .5)
        self.assertAlmostEqual(result['results']['source']['B_A'], (11.5/12)*100)
        self.assertEqual(result['best_control'], 'descriptor_all')
        self.assertEqual(result['decision'], 'stop')
        self.assertFalse(result['performance_gates_passed'])
        self.assertEqual(result['comparisons']['source']['net_corrected'], 0)
        v.compare(result, copy.deepcopy(result))  # Correctly recorded stop is audit-valid.
        for key in ('results','performance_gates','comparisons'):
            forged = copy.deepcopy(result)
            if key == 'results': forged[key]['source']['B_A'] += .01
            if key == 'performance_gates': forged[key]['net_source'] = True
            if key == 'comparisons': forged[key]['source']['net_corrected'] = 1
            with self.assertRaises(ValueError): v.compare(forged, result)

    def test_net_corrections_and_best_descriptor_are_recomputed(self):
        y = np.tile(np.arange(57,dtype=np.int64), 2)
        room = np.asarray(['scene0000']*57+['scene0001']*57)
        pred = np.tile(y, (4,1)); pred[0,0] = 1; pred[0,57] = 1
        pred[1,0] = 1
        result = v.recompute(y, room, pred, np.ones((len(y),8),bool))
        self.assertEqual(result['best_control'], 'descriptor_qualified')
        self.assertEqual(result['comparisons']['source'], dict(corrected=2,damaged=0,net_corrected=2))
        self.assertEqual(result['comparisons']['descriptor_qualified']['net_corrected'], 0)

    def test_receipts_reject_false_pass_nonfinite_and_count_forgery(self):
        ids = np.arange(16,dtype=np.int64).reshape(2,8)
        maximum = np.full((2,8), .05, np.float64); maximum[0,0] = .04; maximum[1,0] = np.nan
        eligible = np.ones((2,8),bool); eligible[1,0] = False
        passed = eligible & (maximum <= .04)
        pair = dict(candidate_row=ids, eligible=eligible, main_pass=passed, validation_max_residual=maximum)
        summary = dict(eligible_pairs=15, passed_pairs=1, residual_mean=float(np.nanmean(maximum)),
                       reason_counts={'passed':1,'heldout_residual_exceeds_0.04m':14,'invalid_context':1})
        v.receipts(pair, summary, ids)
        for kind in ('passed_without_eligible','too_large','nan_pass','inf','count','candidate'):
            p, s = {k:x.copy() for k,x in pair.items()}, copy.deepcopy(summary)
            if kind=='passed_without_eligible': p['eligible'][0,0] = False
            if kind=='too_large': p['validation_max_residual'][0,0] = .040001
            if kind=='nan_pass': p['validation_max_residual'][0,0] = np.nan
            if kind=='inf': p['validation_max_residual'][1,0] = np.inf
            if kind=='count': s['passed_pairs'] = 3
            if kind=='candidate': p['candidate_row'][0,0] = 99
            with self.subTest(kind=kind), self.assertRaises(ValueError): v.receipts(p,s,ids)

    def test_explicit_SHA_rejects_forged_summary_before_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'summary.json').write_text('{}',encoding='utf-8')
            with mock.patch.object(v.np,'load',side_effect=AssertionError('array access forbidden')):
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                    v.audit(root,'0'*64,'1'*64,root/'candidate')
        for actual in (np.asarray([1.],np.float32), np.asarray([0.],np.float64)):
            with self.assertRaisesRegex(ValueError,'byte identity'):
                v.same(actual,np.asarray([0.],np.float32),'source p0')

    def test_small_python38_no_producer_import_and_outside_fresh(self):
        text = Path(v.__file__).read_text(encoding='utf-8')
        tree = ast.parse(text,feature_version=(3,8))
        self.assertLessEqual(len(text.splitlines()),250)
        imports = [n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        imports += [a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
        self.assertFalse(any('run_support_probe' in n or 'rigid' in n or 'torch' in n for n in imports))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ['--out-dir',str(root/'probe'),'--summary-sha256','0'*64,'--seal-sha256','1'*64,
                    '--candidate-dir',str(root/'candidate'),'--output-json',str(root/'probe'/'audit.json')]
            with mock.patch.object(v,'audit',side_effect=AssertionError('should reject before audit')):
                with self.assertRaisesRegex(ValueError,'outside'): v.main(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
