#!/usr/bin/env python3
"""Eight bounded pure-CPU N20 worker mocks; no real torch, downloads, labels or model."""
import copy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

SPEC = importlib.util.spec_from_file_location('n20_smoke_under_test', Path(__file__).with_name('smoke.py'))
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


class MockTensor:
    def __init__(self, value): self.value = np.asarray(value)
    @property
    def dtype(self): return self.value.dtype
    @property
    def shape(self): return self.value.shape
    def clone(self): return MockTensor(self.value.copy())
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self.value
    def reshape(self, *shape): return MockTensor(self.value.reshape(*shape))
    def view(self, dtype): return MockTensor(self.value.view(dtype))
    def numel(self): return self.value.size


class MockTorch:
    __version__, float32, uint8, Tensor = 'mock-cpu', 'float32', np.uint8, MockTensor
    version = SimpleNamespace(cuda=None)
    def __init__(self):
        self.generator = random.Random(80); self.threads, self.interop, self.dtype = 6, 3, 'float64'
        self.deterministic, self.warn = False, False
        self.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True, enabled=True, benchmark=True, deterministic=False))
    def get_rng_state(self): return MockTensor(np.asarray(self.generator.getstate()[1], np.uint64))
    def set_rng_state(self, value): self.generator.setstate((3, tuple(map(int, value.numpy())), None))
    def manual_seed(self, seed): self.generator.seed(seed)
    def get_num_threads(self): return self.threads
    def set_num_threads(self, value): self.threads = value
    def get_num_interop_threads(self): return self.interop
    def set_num_interop_threads(self, value): self.interop = value
    def get_default_dtype(self): return self.dtype
    def set_default_dtype(self, value): self.dtype = value
    def are_deterministic_algorithms_enabled(self): return self.deterministic
    def is_deterministic_algorithms_warn_only_enabled(self): return self.warn
    def use_deterministic_algorithms(self, value, warn_only=False): self.deterministic, self.warn = value, warn_only
    def isfinite(self, value): return np.isfinite(value.numpy())
    def load(self, *args, **kwargs): raise AssertionError('test must inject explicit safe-load fixture')


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.out = self.root / 'out'; self.out.mkdir(); self.terminal = M.Terminal(self.out)
    def tearDown(self): self.tmp.cleanup()

    def source_fixture(self):
        root = self.root / 'source'; (root / 'dinov2/models').mkdir(parents=True)
        (root / 'dinov2/__init__.py').write_text('# synthetic inert package\n')
        (root / 'dinov2/models/vision_transformer.py').write_text('# never executed\n')
        files = {p.relative_to(root).as_posix(): M.sha(p) for p in root.rglob('*.py')}
        manifest = self.root / 'source_manifest.json'
        manifest.write_text(json.dumps(dict(commit=M.COMMIT, files=files)))
        return root, manifest, files

    def render_fixture(self):
        rgb = np.zeros((480, 640, 3), np.uint8); owner = np.full((480, 640), -1, np.int64)
        depth = np.full((480, 640), np.inf, np.float64); valid = np.zeros((480, 640), bool)
        rows, cols, ids = np.asarray([0, 0, 14, 479]), np.asarray([0, 13, 14, 639]), np.asarray([2, 2, 2, 5])
        owner[rows, cols] = ids; valid[rows, cols] = True; depth[rows, cols] = 1.
        rgb[valid] = [23, 44, 65]
        return dict(rgb=rgb, owner_id=owner, depth=depth, valid=valid)

    def test_01_exact_source_allowlist_sha_and_unreviewed_extra_rejection(self):
        root, manifest, files = self.source_fixture()
        with mock.patch.object(M, 'manifest_files', return_value=files):
            record, actual = M.verify_source(root, manifest, M.sha(manifest))
            self.assertEqual(actual, files); self.assertEqual(record['commit'], M.COMMIT)
            (root / 'extra.py').write_text('raise RuntimeError("must never import")')
            with self.assertRaisesRegex(ValueError, 'allowlist'): M.verify_source(root, manifest, M.sha(manifest))
            (root / 'extra.py').unlink(); (root / 'dinov2/__init__.py').write_text('# changed same role\n')
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'): M.verify_source(root, manifest, M.sha(manifest))
            with self.assertRaisesRegex(ValueError, 'manifest SHA'): M.verify_source(root, manifest, '0' * 64)

    def test_02_render_only_fields_owner_valid_inventory_and_png_exact(self):
        arrays = self.render_fixture()
        with mock.patch.multiple(M, POINTS=8, VISIBLE=2, VALID_PIXELS=4):
            M.validate_render(arrays, arrays['rgb'].copy())
            bad = copy.deepcopy(arrays); bad['valid'][0, 0] = False
            with self.assertRaisesRegex(ValueError, 'identity'): M.validate_render(bad, arrays['rgb'])
            changed = arrays['rgb'].copy(); changed[0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, 'PNG RGB'): M.validate_render(arrays, changed)
            with self.assertRaisesRegex(ValueError, 'NPZ keys'): M.validate_render(dict(arrays, label=np.zeros(8)), arrays['rgb'])
            bad = copy.deepcopy(arrays); bad['owner_id'][0, 0] = 8
            with self.assertRaisesRegex(ValueError, 'range'): M.validate_render(bad, arrays['rgb'])

    def test_03_black_padding_preprocessing_without_resize(self):
        rgb = self.render_fixture()['rgb']; padded = np.zeros((490, 644, 3), np.uint8); padded[:480, :640] = rgb
        mean, std = np.asarray([.485, .456, .406], np.float32), np.asarray([.229, .224, .225], np.float32)
        x = np.ascontiguousarray(((padded.astype(np.float32) / np.float32(255.) - mean) / std).transpose(2, 0, 1)[None])
        identity = M.preprocess_gate(x, rgb); self.assertFalse(identity['resize']); self.assertEqual(identity['grid_cols'], 46)
        bad = x.copy(); bad[0, 0, -1, -1] = 0
        with self.assertRaisesRegex(ValueError, 'preprocessing mismatch'): M.preprocess_gate(bad, rgb)

    def test_04_point_patch_pairs_dedup_csr_and_float64_mean(self):
        arrays = self.render_fixture(); mapping = M.reference_mapping(arrays['owner_id'], arrays['valid'])
        mapping.update(valid_pixel_count=np.asarray(4), visible_point_count=np.asarray(2), num_points=np.asarray(8),
            pair_count=np.asarray(3), valid_patch_count=np.asarray(3))
        with mock.patch.multiple(M, POINTS=8, VISIBLE=2, VALID_PIXELS=4, EMBED=3):
            M.mapping_gate(mapping, arrays['owner_id'], arrays['valid'])
            np.testing.assert_array_equal(mapping['visible_point_id'], [2, 5]); np.testing.assert_array_equal(mapping['point_patch_count'], [2, 1])
            tokens = np.arange(1610 * 3, dtype=np.float32).reshape(1610, 3)
            expected = np.asarray([tokens[[0, 47]].astype(np.float64).mean(0), tokens[34 * 46 + 45]], np.float32)
            gate = M.pool_gate(tokens, mapping, expected); self.assertTrue(gate['passed']); self.assertEqual(gate['hidden_feature_rows'], 0)
            wrong = expected.copy(); wrong[0, 0] += 1.
            with self.assertRaisesRegex(ValueError, 'mean mismatch'): M.pool_gate(tokens, mapping, wrong)
            changed = copy.deepcopy(mapping); changed['patch_index'][0] = 99
            with self.assertRaisesRegex(ValueError, 'mapping mismatch'): M.mapping_gate(changed, arrays['owner_id'], arrays['valid'])

    def test_05_safe_flat_checkpoint_inspection_and_exact_all_buffer_snapshot(self):
        torch = MockTorch(); path = self.root / 'inert_weights.pth'; path.write_bytes(b'not deserialized; mock supplied')
        state = {'patch_embed.proj.weight': MockTensor(np.ones((2, 3), np.float32)), 'mask_token': MockTensor(np.zeros((1, 2), np.float32))}
        with mock.patch.object(torch, 'load', return_value=state) as loader:
            actual = M.inspect_checkpoint(torch, path, self.terminal)
        self.assertIs(actual, state); loader.assert_called_once_with(str(path), map_location='cpu', weights_only=True)
        inspection = json.loads((self.out / 'checkpoint_inspection.json').read_text())
        self.assertEqual(inspection['key_count'], 2); self.assertEqual(inspection['element_count'], 8)
        module = SimpleNamespace(_parameters={'weight': state['patch_embed.proj.weight'], 'unused': None},
            _buffers={'persistent': MockTensor(np.arange(3)), 'inference_cache': None}, _non_persistent_buffers_set={'inference_cache'})
        model = SimpleNamespace(named_modules=lambda: [('', module)])
        before = M.model_snapshot(model, torch); self.assertTrue(before['nonpersistent_buffers']['inference_cache']['is_none'])
        M.state_gate(before, M.model_snapshot(model, torch)); module._buffers['inference_cache'] = MockTensor(np.zeros(2))
        with self.assertRaisesRegex(ValueError, 'inference_cache'): M.state_gate(before, M.model_snapshot(model, torch))
        other = self.root / 'nested'; other.mkdir(); terminal = M.Terminal(other)
        with mock.patch.object(torch, 'load', return_value={'state_dict': state}):
            with self.assertRaisesRegex(ValueError, 'wrapper-key guessing'): M.inspect_checkpoint(torch, path, terminal)
        self.assertTrue((other / 'checkpoint_inspection.json').exists())

    def test_06_repeat_tokens_finite_dtype_and_fresh_no_pickle_outputs(self):
        with mock.patch.multiple(M, TOKENS=5, EMBED=3):
            token = np.ones((1, 5, 3), np.float32); M.token_gate(token, token.copy())
            bad = token.copy(); bad[0, 0, 0] += 2e-6
            with self.assertRaisesRegex(ValueError, 'repeat'): M.token_gate(token, bad)
            with self.assertRaisesRegex(ValueError, 'FP32'): M.token_gate(token, token.astype(np.float64))
            token[0, 0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, 'finite'): M.token_gate(token, token)
        self.terminal.put('tokens.npz', {'tokens': np.zeros((2, 3), np.float32)}, True)
        with self.assertRaises(FileExistsError): self.terminal.put('tokens.npz', {'tokens': np.zeros((2, 3), np.float32)}, True)
        with self.assertRaisesRegex(ValueError, 'object'): M.pack_tree(dict(bad=np.asarray([{}], dtype=object)))

    def test_07_snapshot_before_engineering_terminal_and_tamper_fails(self):
        self.assertFalse(self.terminal.finish(dict(decision='engineering_only')))
        self.assertEqual(json.loads((self.out / 'summary.json').read_text())['status'], 'failed')
        out = self.root / 'sealed'; out.mkdir(); terminal = M.Terminal(out); terminal.put('tokens.json', dict(finite=True))
        M.write_file(out / 'snapshot_seal.json', dict(status='sealed', labels_read=False, p0_read=False,
            files={'tokens.json': M.sha(out / 'tokens.json')}))
        self.assertTrue(terminal.finish(dict(decision='engineering_only')))
        record = json.loads((out / 'run.json').read_text()); self.assertFalse(record['labels_read']); self.assertFalse(record['p0_read'])
        self.assertFalse(record['semantic_evaluation']); self.assertFalse(record['automatic_next_stage']); self.assertFalse(record['method_success'])
        M.verify_seal(out); (out / 'tokens.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'changed'): M.verify_seal(out)

    def test_08_rng_backend_finally_primary_secondary_and_timer(self):
        torch = MockTorch(); rng = M.fingerprint(M.rng_capture(torch, False)); backend = M.backend_capture(torch)
        original, primary = self.terminal.put, None
        def broken(name, *args, **kwargs):
            if name == 'restoration.json': raise OSError('secondary cleanup fixture')
            return original(name, *args, **kwargs)
        try:
            with mock.patch.object(self.terminal, 'put', side_effect=broken), \
                 mock.patch.object(torch, 'set_num_interop_threads', side_effect=AssertionError('interop changed')):
                with M.runtime_scope(torch, self.terminal, device='cpu'):
                    random.random(); np.random.random(); torch.generator.random(); raise RuntimeError('primary forward fixture')
        except RuntimeError as problem: primary = problem
        self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), rng); self.assertEqual(M.backend_capture(torch), backend)
        self.assertFalse(self.terminal.finish({}, primary)); record = json.loads((self.out / 'summary.json').read_text())
        self.assertIn('primary forward fixture', record['primary_error']['traceback'])
        self.assertTrue(any('secondary cleanup fixture' in v for v in record['secondary_errors']))
        terminal = M.Terminal(self.root); calls = []; terminal.expire(lambda: calls.append(True)); self.assertEqual(calls, [True])
        with self.assertRaises(TimeoutError): terminal.check()


if __name__ == '__main__':
    unittest.main()
