import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from protocol import compile_protocol
from target_data import ProtocolError, TargetDataBoundary


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).parent
        evidence = json.loads((root / 'evidence/source_target_taxonomy.json').read_text(encoding='utf-8'))
        self.protocol = compile_protocol(evidence)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rel = 'train_grid1mm_chunk6x6_stride3x3/aaaaaaaaaa_0'
        for rel in (self.rel, 'val/bbbbbbbbbb'):
            path = self.root / rel
            path.mkdir(parents=True)
            for key in ('coord', 'color', 'normal'):
                np.save(path / (key + '.npy'), np.arange(15, dtype=np.float32).reshape(5, 3))
            np.save(path / 'segment.npy', np.array([[17, 99], [0, 99], [13, 99], [17, 99], [-1, 99]]))
        item = dict(relative_path=self.rel, raw_class_id=17, internal_class_id=12,
                    parent_scene='aaaaaaaaaa', scene='aaaaaaaaaa_0', shot=1, trial=1)
        self.registration = dict(entries=[item], protocol_sha256=self.protocol['protocol_sha256'],
                                 shot=1, trial=1)
        self.data = TargetDataBoundary(self.root, self.protocol, self.registration,
                                       ['aaaaaaaaaa'], ['bbbbbbbbbb'])

    def tearDown(self):
        self.temp.cleanup()

    def test_query_and_unlabelled_never_open_segment(self):
        original = np.load
        paths = []
        def guarded(path, *args, **kwargs):
            paths.append(str(path))
            if Path(path).name == 'segment.npy':
                raise AssertionError('query path read GT')
            return original(path, *args, **kwargs)
        with patch('numpy.load', side_effect=guarded):
            query = self.data.load_query('val/bbbbbbbbbb')
            train = self.data.load_unlabelled_train(self.rel)
        self.assertEqual(set(query), {'coord','color','normal','point_id'})
        self.assertEqual(set(train), set(query))
        self.assertEqual(len(paths), 6)

    def test_support_hides_base_and_other_novel(self):
        item = self.data.load_support(self.rel, 17)
        np.testing.assert_array_equal(item['support_target'], [12, -1, -1, 12, -1])
        np.testing.assert_array_equal(item['point_id'], np.arange(5))

    def test_unauthorized_rejected_before_any_read(self):
        with patch('numpy.load', side_effect=AssertionError('must not open')):
            with self.assertRaises(ProtocolError):
                self.data.load_support(self.rel, 0)
            with self.assertRaises(ProtocolError):
                self.data.load_support('val/bbbbbbbbbb', 17)

    def test_path_escape_and_split_rejected(self):
        with self.assertRaises(ProtocolError):
            self.data.load_query('../secret')
        with self.assertRaises(ProtocolError):
            self.data.load_unlabelled_train('val/bbbbbbbbbb')

    def test_parent_overlap_and_protocol_mismatch_rejected(self):
        with self.assertRaises(ProtocolError):
            TargetDataBoundary(self.root, self.protocol, self.registration,
                               ['aaaaaaaaaa'], ['aaaaaaaaaa'])
        wrong = dict(self.registration, protocol_sha256='wrong')
        with self.assertRaises(ProtocolError):
            TargetDataBoundary(self.root, self.protocol, wrong, ['aaaaaaaaaa'], ['bbbbbbbbbb'])

    def test_second_label_column_is_not_additional_supervision(self):
        item = self.data.load_support(self.rel, 17)
        self.assertNotIn(99, item['support_target'].tolist())


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BoundaryTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    evidence = dict(tests_run=result.testsRun, passed=result.wasSuccessful(),
                    failures=[str(t)+'\n'+msg for t,msg in result.failures],
                    errors=[str(t)+'\n'+msg for t,msg in result.errors],
                    scope='synthetic target file boundary; real dataset arrays/model not yet exercised')
    (Path(__file__).parent / 'evidence/cpu_target_boundary_tests.json').write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
