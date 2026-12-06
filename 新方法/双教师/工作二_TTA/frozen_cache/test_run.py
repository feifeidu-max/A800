#!/usr/bin/env python3
"""Five CPU synthetic integration tests of the frozen support cache worker."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


HERE = Path(__file__).resolve().parent
M = module(HERE / 'run.py', '_frozen_cache_worker_test')
OP = module(HERE / 'operators.py', '_frozen_cache_real_core_test')


def fixture():
    classes = 57; n = classes * 2
    labels = np.repeat(np.arange(classes, dtype=np.int32), 2)
    rooms = np.tile(np.array(['scene0001', 'scene0002']), classes)
    scenes = np.char.add(rooms, '_00')
    features = np.zeros((n, 256), np.float32)
    features[np.arange(n), labels] = 1.; features[:, 80] = np.tile([.1, .2], classes)
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scenes, point_id=np.arange(n, dtype=np.int64),
                  coord=np.zeros((n, 3), np.float32), feat=features,
                  prob=np.full((n, 57), 1./57, np.float32))
    bank = {key: source[key].copy() for key in ('scene', 'point_id', 'coord', 'feat')}
    bank['label'] = labels
    manifest = dict(control_memory_sha256=M.BANK_SHA, control_nodes=n, num_classes=57, num_base=12,
        allowed_labels_by_scene={str(s): list(range(57)) for s in np.unique(scenes)}, config_sha256=M.CONFIG_SHA,
        checkpoint_sha256=M.CHECKPOINT_SHA, feature_io_sha256=M.EXTRACTOR_SHA,
        model_sha256_before=M.MODEL_SHA, model_sha256_after=M.MODEL_SHA, seed=20261106)
    return source, bank, rooms, manifest


class FakeTerminal:
    def __init__(self): self.cost = {}; self.progresses = []
    def check(self): pass
    def progress(self, *args, **kwargs): self.progresses.append((args, kwargs))


class Tests(unittest.TestCase):
    def test_01_int32_support_identity_and_authorization(self):
        source, bank, rooms, manifest = fixture()
        with mock.patch.multiple(M, ROWS=len(rooms), SCANS=2, ROOMS=2):
            actual, counts = M.validate_support(source, bank, manifest)
            np.testing.assert_array_equal(actual, rooms); np.testing.assert_array_equal(counts, np.full(57, 2))
            self.assertEqual(bank['label'].dtype, np.int32)
            changed = dict(bank); changed['feat'] = bank['feat'].copy(); changed['feat'][0, 0] += .5
            with self.assertRaisesRegex(ValueError, 'byte mismatch'): M.validate_support(source, changed, manifest)
            manifest['allowed_labels_by_scene'][str(source['scene'][0])] = []
            with self.assertRaisesRegex(ValueError, 'unauthorized'): M.validate_support(source, bank, manifest)

    def test_02_real_core_selection_oof_and_fixed_grid(self):
        source, bank, rooms, manifest = fixture(); labels = bank['label'].astype(np.int64)
        terminal = FakeTerminal()
        with mock.patch.object(M, 'ROWS', len(labels)):
            selection, oof = M.run_selection(source, labels, rooms, np.full(57, 2), OP, terminal, device='cpu')
        self.assertEqual(set(selection['variants']), set(M.VARIANTS))
        self.assertEqual(len(selection['variants']['room_kernel']['grid']), 16)
        self.assertEqual(oof['room_kernel_score_b5p5'].shape, (len(labels), 57))
        self.assertEqual(oof['prototype_prob'].dtype, np.float64)
        self.assertAlmostEqual(oof['weight'].sum(), 1.)
        self.assertFalse(selection['selection_is_unbiased_evaluation'])

    def test_03_invalid_query_feature_fallback_and_alpha_zero(self):
        source, bank, rooms, _ = fixture(); support = OP.prepare_support(source['feat'], bank['label'], rooms)
        n = 4; feat = source['feat'][:n].copy(); feat[1] = 0.; feat[2, 0] = np.nan
        query = dict(point_id=np.arange(n, dtype=np.int64), coord=np.zeros((n, 3), np.float32),
                     feat=feat, prob=source['prob'][:n].copy())
        selection = {'variants': {v: {'alpha': 0., 'beta': None} for v in M.VARIANTS}}
        selection['variants']['point_kernel'] = {'alpha': .5, 'beta': 1.}
        probs, pred, checks, _ = M.predict_scene('scene0081_00', query, selection, support, OP, FakeTerminal(), device='cpu')
        self.assertEqual(probs.shape, (5, n, 57)); self.assertEqual(probs.dtype, np.float32)
        np.testing.assert_array_equal(probs[0], probs[1])
        np.testing.assert_array_equal(probs[:, [1, 2]], np.broadcast_to(probs[0, [1, 2]], (5, 2, 57)))
        self.assertEqual(checks['invalid_feature_rows'], [1, 2]); self.assertFalse(checks['query_labels_read'])
        self.assertEqual(checks['cpu_gpu_score_reason']['room_kernel'], 'alpha_zero_no_score')
        np.testing.assert_array_equal(pred[2], probs[2].argmax(1))

    def test_04_selection_tie_and_sealed_tamper(self):
        source, bank, rooms, _ = fixture(); labels = bank['label'].astype(np.int64)
        with mock.patch.object(M, 'ROWS', len(labels)):
            selection, oof = M.run_selection(source, labels, rooms, np.full(57, 2), OP, FakeTerminal(), device='cpu')
        self.assertTrue(M.validate_selection(selection['variants']))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); M.write_json(root/'selection.json', selection); M.write_npz(root/'support_oof.npz', oof)
            for name in ('input_identity.json', 'runtime.json', 'cost.json'): M.write_json(root/name, {})
            inputs = {'worker': 'f'*64, 'source_support': 'a'*64}
            files = {p.name: M.sha(p) for p in root.iterdir()}
            M.write_json(root/'selection_seal.json', dict(schema_version=1, status='sealed', stage='select',
                         query_labels_read=False, inputs=inputs, files=files))
            digest = M.sha(root/'selection_seal.json')
            self.assertTrue(M.verify_selection(root, digest, inputs, lambda: None)['any_nonzero'])
            (root/'selection.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SHA'): M.verify_selection(root, digest, inputs, lambda: None)

    def test_05_fresh_output_budget_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'out'; root.mkdir(); terminal = M.Terminal(root, 'select', started=M.time.monotonic()-301)
            with self.assertRaises(TimeoutError): terminal.check()
            self.assertFalse(terminal.finish({}, TimeoutError('synthetic deadline'), {}))
            self.assertEqual(M.read_json(root/'summary.json')['status'], 'timeout')
            args = ['--stage', 'select']
            for action in M.parser()._actions:
                if action.required and action.dest not in ('stage', 'out_dir'): args.extend([action.option_strings[0], 'unused'])
            args.extend(['--out-dir', str(root)])
            with self.assertRaisesRegex(ValueError, 'fresh output'): M.main(args)
        self.assertEqual(M.BUDGETS, {'select': (300, 330), 'smoke': (600, 630), 'full': (2400, 2430)})


if __name__ == '__main__': unittest.main()
