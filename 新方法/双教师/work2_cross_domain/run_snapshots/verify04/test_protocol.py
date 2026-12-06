"""Protocol arithmetic tests using recorded metadata; no data/model/GPU access."""
import copy
import json
from pathlib import Path
import unittest

from protocol import (ProtocolError, authorized_support_mask, compile_protocol,
                      evaluation_confusion, metrics)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = json.loads((Path(__file__).parent / 'evidence' /
                                   'source_target_taxonomy.json').read_text(encoding='utf-8'))
        cls.protocol = compile_protocol(cls.evidence)

    def test_real_class_mismatch_and_proposed_counts(self):
        p = self.protocol
        self.assertFalse(p['original_equal_base_gate'])
        self.assertEqual(p['num_evaluation_base'], 7)
        self.assertEqual(p['num_evaluation_novel'], 18)
        self.assertEqual(p['num_internal_classes'], 30)
        self.assertEqual(len(p['phase2_exposed_target_novel_names']), 11)

    def test_source_private_prediction_is_error_not_ignore(self):
        # Refrigerator (source-private id0) on target table(raw3) must lower table IoU.
        cm = evaluation_confusion([0, 5, 12], [3, 3, 17], self.protocol)
        self.assertEqual(cm[0][-1], 1)
        m = metrics(cm, 7)
        self.assertAlmostEqual(m['iou'][0], 0.5)
        self.assertAlmostEqual(m['iou'][7], 1.0)
        self.assertEqual(m['source_private_predictions_on_valid_gt'], 1)

    def test_ignore_target_outside_evaluation_space(self):
        cm = evaluation_confusion([0, 29], [1, 99], self.protocol)
        self.assertEqual(sum(map(sum, cm)), 0)

    def test_support_positive_only_and_target_base_hidden(self):
        entries = [{'scene': 'abc_0', 'raw_class_id': 17}]
        masked = authorized_support_mask([0, 3, 17, 13, -1], scene='abc_0',
            registered_raw_class=17, entries=entries, protocol=self.protocol)
        self.assertEqual(masked, [-1, -1, 12, -1, -1])

    def test_registered_scene_class_pair_enforced(self):
        entries = [{'scene': 'abc_0', 'raw_class_id': 17}]
        with self.assertRaises(ProtocolError):
            authorized_support_mask([17], scene='def_0', registered_raw_class=17,
                                    entries=entries, protocol=self.protocol)
        with self.assertRaises(ProtocolError):
            authorized_support_mask([0], scene='abc_0', registered_raw_class=0,
                                    entries=[{'scene':'abc_0','raw_class_id':0}], protocol=self.protocol)

    def test_novel_source_supervision_collision_rejected(self):
        bad = copy.deepcopy(self.evidence)
        bad['target_novel'][0]['name'] = 'refrigerator'
        with self.assertRaises(ProtocolError):
            compile_protocol(bad)

    def test_raw_ids_and_name_domains_not_interchangeable(self):
        # Source chair raw1 and target ceiling raw1 are deliberately not merged.
        self.assertEqual(self.protocol['target_raw_to_eval']['1'], -1)
        self.assertEqual(self.protocol['target_raw_to_eval']['9'], 4)
        bad = copy.deepcopy(self.evidence)
        bad['target_novel'][0]['raw_id'] = 0
        with self.assertRaises(ProtocolError):
            compile_protocol(bad)

    def test_count_aggregation_precedes_iou(self):
        first = evaluation_confusion([5], [3], self.protocol)
        second = evaluation_confusion([0] * 9, [3] * 9, self.protocol)
        total = [[a + b for a, b in zip(x, y)] for x, y in zip(first, second)]
        self.assertAlmostEqual(metrics(total, 7)['iou'][0], 0.1)

    def test_base_only_source_cannot_predict_novel(self):
        cm = evaluation_confusion([5, 0], [17, 13], self.protocol)
        self.assertEqual(metrics(cm, 7)['novel'], 0.0)
        self.assertEqual(metrics(cm, 7)['hm'], 0.0)

    def test_protocol_hash_stable_and_has_no_gpu_ready_claim(self):
        again = compile_protocol(self.evidence)
        self.assertEqual(self.protocol['protocol_sha256'], again['protocol_sha256'])
        self.assertIn('not_gpu_ready', self.protocol['status'])


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    evidence = dict(tests_run=result.testsRun, passed=result.wasSuccessful(),
                    failures=[str(t) + '\n' + msg for t, msg in result.failures],
                    errors=[str(t) + '\n' + msg for t, msg in result.errors],
                    scope='metadata/mask/metric arithmetic only; not model, training or performance validation')
    out = Path(__file__).parent / 'evidence' / 'cpu_protocol_tests.json'
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
