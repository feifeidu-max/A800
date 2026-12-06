"""Eight CPU-only synthetic/mock tests; imports no torch and loads no model weights."""
import contextlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

spec = importlib.util.spec_from_file_location('pic_smoke_under_test', Path(__file__).with_name('smoke.py'))
smoke = importlib.util.module_from_spec(spec); spec.loader.exec_module(smoke)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); rng = np.random.default_rng(7)
        self.scene = np.full(smoke.ROWS, smoke.QUERY, dtype='<U12'); self.scene[:smoke.SUPPORT_N] = smoke.SUPPORT
        self.point = np.arange(smoke.ROWS, dtype=np.int64); self.point[:smoke.SUPPORT_N] = np.arange(smoke.SUPPORT_N)[::-1]
        self.coord = rng.normal(size=(smoke.ROWS, 3)).astype(np.float32)
        self.label = np.full(smoke.ROWS, -999, np.int64)  # Deliberately invalid outside authorized support.
        self.label[:smoke.SUPPORT_N] = np.resize(smoke.CLASSES, smoke.SUPPORT_N)
        self.bank = self.root / 'bank.npz'; self.write_bank()
        self.query = self.root / 'coord.npy'; np.save(self.query, rng.normal(size=(smoke.QUERY_N, 3)).astype(np.float32))
        self.palette = self.root / 'palette.npy'; np.save(self.palette, rng.uniform(-.9, .9, (50, 3)))
        self.source = self.root / 'source.py'; self.source.write_text('raise RuntimeError("must not execute")')
        self.adapter = self.root / 'adapter.py'; self.adapter.write_text('raise RuntimeError("must not execute")')
        self.checkpoint = self.root / 'fake.pth'; self.checkpoint.write_bytes(b'synthetic metadata only')
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps(dict(control_memory_sha256=smoke.sha(self.bank), control_nodes=smoke.ROWS,
            num_classes=57, num_base=12, allowed_labels_by_scene={smoke.SUPPORT: list(smoke.CLASSES)})))
        self.args = SimpleNamespace(bank=str(self.bank), bank_manifest=str(self.manifest), query_coord=str(self.query),
            palette=str(self.palette), source_model=str(self.source), adapter=str(self.adapter),
            checkpoint=str(self.checkpoint), checkpoint_sha256=smoke.sha(self.checkpoint),
            adapter_sha256=smoke.sha(self.adapter), checkpoint_key='base_model', strip_module_prefix=True,
            map_full_raw=False)
        self.bindings = dict(BANK_SHA=smoke.sha(self.bank), MANIFEST_SHA=smoke.sha(self.manifest),
            SOURCE_SHA=smoke.sha(self.source), PALETTE_SHA=smoke.sha(self.palette),
            CHECKPOINT_SHA=smoke.sha(self.checkpoint), QUERY_SHA=smoke.sha(self.query))
        self.patch = mock.patch.multiple(smoke, **self.bindings); self.patch.start(); self.addCleanup(self.patch.stop)

    def write_bank(self):
        np.savez(self.bank, scene=self.scene, point_id=self.point, coord=self.coord, label=self.label)

    def terminal(self, name='out'):
        out = self.root / name; out.mkdir(); return smoke.Terminal(out)

    def test_01_identity_seal_precedes_selected_label_stream(self):
        term = self.terminal(); original = smoke.labels_at
        def selected_only(path, rows, count):
            seal = json.loads((term.out / 'split_identity_seal.json').read_text())
            self.assertFalse(seal['labels_interpreted']); self.assertEqual(seal['files']['identity.npz'], smoke.sha(term.out / 'identity.npz'))
            self.assertEqual(len(rows), smoke.SUPPORT_N); self.assertTrue(np.all(self.scene[rows] == smoke.SUPPORT))
            return original(path, rows, count)
        with mock.patch.object(smoke, 'labels_at', side_effect=selected_only) as reader:
            data = smoke.prepare(self.args, term)
        reader.assert_called_once(); self.assertEqual(data['query'].shape, (1024, 3))
        with np.load(term.out / 'identity.npz') as identity:
            np.testing.assert_array_equal(identity['support_point_id'], np.arange(smoke.SUPPORT_N))
            np.testing.assert_array_equal(identity['query_raw_id'], np.arange(1024) * smoke.QUERY_N // 1024)
        with np.load(term.out / 'inputs.npz') as inputs:
            self.assertEqual(set(inputs['support_label']), set(smoke.CLASSES))
            np.testing.assert_array_equal(inputs['support_target'], data['palette'][inputs['support_palette_index']])

    def test_02_stream_does_not_interpret_unknown_or_query_labels(self):
        rows = np.array([378, 0, 13, 19], np.int64)
        first = smoke.labels_at(self.bank, rows, smoke.ROWS)
        self.label[smoke.SUPPORT_N:] = 123456789; self.write_bank()
        np.testing.assert_array_equal(first, smoke.labels_at(self.bank, rows, smoke.ROWS))
        np.testing.assert_array_equal(first, self.label[rows])
        with self.assertRaisesRegex(ValueError, 'selected label rows'):
            smoke.labels_at(self.bank, np.array([0, 0], np.int64), smoke.ROWS)

    def test_03_sha_and_inspected_key_fail_before_labels(self):
        self.query.write_bytes(self.query.read_bytes() + b'tamper')
        with mock.patch.object(smoke, 'labels_at') as reader:
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                smoke.prepare(self.args, self.terminal())
            reader.assert_not_called()
        self.args.checkpoint_key = 'model'
        with self.assertRaisesRegex(ValueError, 'inspected fixed checkpoint'):
            smoke.prepare(self.args, self.terminal('wrong_key'))

    def test_04_unitball_and_placeholder_isolation_gates(self):
        x = np.array([[1., 2., 0.], [3., 2., 0.], [2., 5., 0.]])
        normalized, meta = smoke.normalize(x)
        np.testing.assert_allclose(normalized.mean(0), 0., atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.norm(normalized, axis=1).max()), 1., places=6)
        np.testing.assert_allclose(normalized * meta['max_l2_radius'] + meta['mean'], x, atol=2e-7)
        with self.assertRaises(ValueError): smoke.normalize(np.zeros((64, 3)))
        zeros = np.zeros((1, 2048, 3), np.float32)
        self.assertTrue(smoke.validate_pair(zeros, zeros.copy(), [1., 2.])['passed'])
        bad = zeros.copy(); bad[0, 0, 0] = 2e-6
        with self.assertRaisesRegex(ValueError, 'isolation'): smoke.validate_pair(zeros, bad, [1., 2.])
        with self.assertRaisesRegex(ValueError, 'finite'): smoke.validate_pair(zeros, zeros, [np.nan, 0.])
        with self.assertRaisesRegex(ValueError, 'shape'): smoke.validate_pair(zeros[:, :64], zeros, [0., 0.])

    def test_05_group_color_decoding_and_nearest_center_ties(self):
        palette = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 4], [4, 4, 4], [-4, -4, -4]], np.float32)
        colors = np.repeat(palette[1][None], 2048, axis=0).reshape(1, 2048, 3)
        colors[0, :32] = [1, 0, 0]  # Exact palette0/1 tie chooses0.
        centers = np.zeros((64, 3), np.float32); centers[1:] = [2, 0, 0]
        query = np.array([[1, 0, 0], [2, 0, 0]], np.float32)
        mapped = smoke.decode(colors, palette, centers, query)
        self.assertEqual(mapped['center_class'][0], smoke.CLASSES[0])
        np.testing.assert_array_equal(mapped['sample_center_index'], [0, 1])
        np.testing.assert_array_equal(mapped['sample_class'], [smoke.CLASSES[0], smoke.CLASSES[1]])

    def test_06_state_hash_includes_parameters_and_buffers_bytes(self):
        class Tensor:
            def __init__(self, value): self.value = np.asarray(value, np.float32); self.dtype = 'float32'
            @property
            def shape(self): return self.value.shape
            def detach(self): return self
            def cpu(self): return self
            def contiguous(self): return self
            def reshape(self, *shape): self.value = self.value.reshape(*shape); return self
            def view(self, dtype): return SimpleNamespace(numpy=lambda: self.value.view(np.uint8))
        p, b = Tensor([1., 2.]), Tensor([3.])
        model = SimpleNamespace(named_parameters=lambda: [('p', p)], named_buffers=lambda: [('running', b)])
        before = smoke.state_snapshot(model, SimpleNamespace(uint8=np.uint8))
        b.value[0] = 4.; after = smoke.state_snapshot(model, SimpleNamespace(uint8=np.uint8))
        self.assertEqual(before['parameter:p'], after['parameter:p']); self.assertNotEqual(before['buffer:running'], after['buffer:running'])

    def test_07_terminal_independent_writes_primary_and_late_guard(self):
        term = self.terminal(); original = smoke.atomic
        def fail_summary(path, value, arrays=False):
            if Path(path).name == 'summary.json': raise OSError('synthetic disk failure')
            return original(path, value, arrays)
        try: raise RuntimeError('primary retained')
        except RuntimeError as primary:
            with mock.patch.object(smoke, 'atomic', side_effect=fail_summary): term.finish({}, primary)
        record = json.loads((term.out / 'run.json').read_text())
        self.assertEqual(record['primary_error']['message'], 'primary retained')
        self.assertIn('test_07_terminal', record['primary_error']['traceback'])
        self.assertTrue((term.out / 'progress.json').exists()); self.assertTrue(record['secondary_errors'])
        self.assertFalse(term.finish({'status': 'overwrite'}))
        with self.assertRaisesRegex(ValueError, 'late work'): term.put('late.json', {})
        dead = self.terminal('expired'); exits = []; dead.expire(exits.append)
        self.assertEqual(exits, [2]); self.assertEqual(json.loads((dead.out / 'summary.json').read_text())['status'], 'timeout')

    def test_08_mock_execution_seals_only_immutable_evidence_and_main(self):
        term = self.terminal()
        def model(*_):
            term.progress('mock_complete', 4, 4); term.put('mock_prediction.npz', dict(rebuild=np.zeros((1, 2048, 3), np.float32)), True)
            return dict(isolation=dict(passed=True))
        with mock.patch.object(smoke, 'run_model', side_effect=model):
            result = smoke.execute(self.args, term)
        self.assertTrue(result['engineering_passed']); self.assertFalse(result['method_success'])
        term.finish(result)
        seal = json.loads((term.out / 'smoke_seal.json').read_text())
        self.assertFalse({'summary.json', 'run.json', 'progress.json', 'launch.json'} & set(seal['files']))
        for name, digest in seal['files'].items(): self.assertEqual(smoke.sha(term.out / name), digest)
        argv = []
        for key in ('bank', 'bank_manifest', 'query_coord', 'palette', 'source_model', 'adapter', 'checkpoint', 'checkpoint_sha256'):
            argv += ['--' + key.replace('_', '-'), getattr(self.args, key)]
        argv += ['--out-dir', str(self.root / 'main'), '--adapter-sha256', self.args.adapter_sha256,
                 '--checkpoint-key', 'base_model', '--strip-module-prefix']
        with mock.patch.object(smoke, 'execute', return_value=dict(engineering_passed=True, method_success=False)):
            self.assertEqual(smoke.main(argv), 0)
        with self.assertRaisesRegex(ValueError, 'fresh output'): smoke.main(argv)


if __name__ == '__main__':
    unittest.main(verbosity=2)
