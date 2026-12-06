"""CPU regression for inert pre-sampling delivery tracing."""

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from delivery_stage_trace import DeliveryStageDataset


class OriginalDataset:
    def __len__(self):
        return 1

    def _dt_load_anchor(self, scene):
        return np.array([-1, 12, 13, -1], dtype=np.int16), None, None

    def get_data(self, index):
        return {'name': 'scene0000_00', 'segment': np.array([0, -1, -1, 1, 12, -1]),
                'mask': np.array([1, 1, 1, 1, 0, 0]),
                'marker': (random.random(), float(np.random.rand()), float(torch.rand(())))}

    def __getitem__(self, index):
        data = self.get_data(index)
        return {'segment': data['segment'].copy(), 'marker': data['marker']}


class TraceTests(unittest.TestCase):
    def test_original_inputs_and_all_cpu_rng_streams_are_unchanged(self):
        def seed():
            random.seed(11)
            np.random.seed(12)
            torch.manual_seed(13)
        ds = OriginalDataset()
        seed()
        original = ds[0]
        after_original = (random.random(), float(np.random.rand()), float(torch.rand(())))
        seed()
        traced = DeliveryStageDataset(ds, OriginalDataset.get_data)[0]
        after_traced = (random.random(), float(np.random.rand()), float(torch.rand(())))
        np.testing.assert_array_equal(original['segment'], traced['segment'])
        self.assertEqual(original['marker'], traced['marker'])
        self.assertEqual(after_original, after_traced)
        trace = traced['_delivery_pre_sampling']
        self.assertEqual(trace['candidate_anchor_points'], 2)
        self.assertEqual(trace['anchor_points_after_native_gate'], 2)
        self.assertEqual(trace['base_points_before_sampling'], 2)
        self.assertEqual(trace['registered_support_points_before_sampling'], 1)

    def test_native_prefix_violation_is_not_silently_repaired(self):
        class Invalid(OriginalDataset):
            def get_data(self, index):
                row = super().get_data(index)
                row['mask'] = np.array([1, 0, 1, 1, 0, 1])
                return row
        with self.assertRaisesRegex(ValueError, 'prefix contract'):
            DeliveryStageDataset(Invalid(), Invalid.get_data)[0]


if __name__ == '__main__':
    unittest.main()
