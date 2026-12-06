"""CPU regression tests for the independent historical anchor-rule replay."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from replay_legacy_anchor_rules import select_consensus


class SelectorTests(unittest.TestCase):
    def fixtures(self):
        region = {'point_index': np.array([0, 1, 2, 3]), 'orig_ai': np.array([12, 12, 13, 13]),
                  'vlm_top1_prob': np.array([.5, .05, .5, .5]), 'vlm_margin': np.array([.2, .2, .01, .2])}
        instance = {'top1': np.array([12, 12, 13, 13]), 'conf': np.array([.7, .9, .9, .9]),
                    'valid': np.array([True, True, True, True]), 'instance_fc': np.arange(4)}
        calibration = {'allowed_novel_ids': [12, 13], 'class_space': 'gfs57_interleaved',
                       'min_open3dis_conf_by_class': {'12': .8, '13': .8},
                       'min_regionplc_prob': .1, 'min_regionplc_margin': .1}
        return region, instance, calibration, np.arange(14), np.arange(14)

    def test_only_class_threshold_is_removed(self):
        inputs = self.fixtures()
        on, _ = select_consensus(*inputs)
        off, _ = select_consensus(*inputs, class_gate=False)
        np.testing.assert_array_equal(on, [-1, -1, -1, 13])
        np.testing.assert_array_equal(off, [12, -1, -1, 13])

    def test_stable_ties_duplicates_and_joint_class_instance_caps(self):
        region, instance, calibration, fwd, back = self.fixtures()
        region.update(point_index=np.array([2, 0, 0, 1]), orig_ai=np.array([12] * 4),
                      vlm_top1_prob=np.array([.5] * 4), vlm_margin=np.array([.2] * 4))
        instance.update(top1=np.array([12] * 3), conf=np.array([.9] * 3),
                        valid=np.array([True] * 3), instance_fc=np.array([4, 4, 5]))
        anchor, stats = select_consensus(region, instance, calibration, fwd, back, scene_class_cap=3, instance_cap=1)
        np.testing.assert_array_equal(anchor, [12, -1, 12])
        self.assertEqual(stats['duplicate_records_skipped'], 1)
        self.assertEqual(stats['budget_records_skipped'], 1)
        anchor, stats = select_consensus(region, instance, calibration, fwd, back, scene_class_cap=1, instance_cap=8)
        np.testing.assert_array_equal(anchor, [-1, -1, 12])

    def test_permutation_roundtrip_and_ground_truth_are_not_used(self):
        region, instance, calibration, fwd, back = self.fixtures()
        fwd[[12, 13]] = fwd[[13, 12]]
        back = np.argsort(fwd)
        instance['top1'] = fwd[instance['top1']]
        region['gt'] = object()
        instance['gt'] = object()
        anchor, _ = select_consensus(region, instance, calibration, fwd, back)
        np.testing.assert_array_equal(anchor, [-1, -1, -1, 13])

    def test_invalid_shapes_points_maps_and_base_allowed_fail(self):
        for case in ('shape', 'point', 'map', 'base', 'nonfinite'):
            args = list(self.fixtures())
            if case == 'shape':
                args[1]['conf'] = np.ones(2)
            elif case == 'point':
                args[0]['point_index'][0] = 8
            elif case == 'map':
                args[3][:] = 0
            elif case == 'base':
                args[2]['allowed_novel_ids'] = [0]
            else:
                args[0]['vlm_margin'][0] = float('nan')
            with self.subTest(case=case), self.assertRaises(ValueError):
                select_consensus(*args)


if __name__ == '__main__':
    unittest.main()
