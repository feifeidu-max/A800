"""Small CPU-only contract tests; no model, GPU, GT or real experiment input."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('dual_run', Path(__file__).with_name('run.py'))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class ContractTests(unittest.TestCase):
    def query(self):
        return dict(point_id=np.arange(3, dtype=np.int64), coord=np.zeros((3, 3), np.float32),
                    feat=np.ones((3, 256), np.float32), prob=np.full((3, 57), 1/57, np.float32))

    def test_query_valid(self):
        run.query_gate(self.query(), 3)

    def test_query_row_order(self):
        query = self.query(); query['point_id'][0] = 1
        with self.assertRaises(ValueError): run.query_gate(query, 3)

    def test_query_finite(self):
        query = self.query(); query['feat'][0, 0] = np.nan
        with self.assertRaises(ValueError): run.query_gate(query, 3)

    def test_external_seal_rejected(self):
        with self.assertRaises(ValueError): run.verify_old('unused', '0'*64, None, lambda: None, True)

    def test_identity_separates_producer(self):
        class Args:
            core_sha256 = '1'*64
            protocol_sha256 = '2'*64
            worker_sha256 = '3'*64
            old_selection_seal_sha256 = '4'*64
        old = {'inputs': {'worker': '5'*64}, 'files': {'models.npz': '6'*64}}
        identity = run.selection_inputs(Args(), old)
        self.assertNotEqual(identity['worker'], identity['old_selection_inputs']['worker'])
        self.assertEqual(identity['old_selection_files']['models.npz'], '6'*64)


if __name__ == '__main__': unittest.main()
