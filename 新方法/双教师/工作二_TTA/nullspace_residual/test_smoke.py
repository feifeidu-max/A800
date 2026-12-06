#!/usr/bin/env python3
"""Eight small CPU-only mock tests; never open the real bank or launch a model."""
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

SPEC = importlib.util.spec_from_file_location('n16_smoke_under_test', Path(__file__).with_name('smoke.py'))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def fixture(root):
    # Two tied smallest rooms; the second scan of room 2 must stay in train.
    scene = np.asarray(['scene0002_00'] * 57 + ['scene0002_01'] * 2 + ['scene0001_00', 'scene0003_00'])
    n = len(scene); generator = np.random.Generator(np.random.PCG64(9))
    labels = np.r_[np.arange(57), [0, 1], [-999, -998]].astype(np.int64)
    p0 = np.full((n, 57), 1. / 57, np.float32)
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scene,
                  point_id=np.arange(n, dtype=np.int64), coord=generator.normal(size=(n, 3)).astype(np.float32),
                  feat=generator.normal(size=(n, 256)).astype(np.float32), prob=p0)
    # Heads are tiny in magnitude, but use the exact production tensor shapes.
    head = dict(base_proto=generator.normal(size=(12, 256)).astype(np.float32),
                novel_proto=generator.normal(size=(45, 256)).astype(np.float32))
    for prefix in ('classifier', 'classifier_n'):
        for index, shape in ((0, (256, 256)), (2, (256, 256)), (4, (1, 256))):
            head[prefix + '.' + str(index) + '.weight'] = np.zeros(shape, np.float32)
    paths = {key: root / name for key, name in dict(source_cache='source.npz', bank='bank.npz',
             bank_manifest='manifest.json', head_state='head.npz', operators='operator.txt', protocol='protocol.txt').items()}
    np.savez(paths['source_cache'], **source)
    # label and patch are read through neither np.load member access nor object unpickling.
    np.savez_compressed(paths['bank'], **{k: source[k] for k in ('scene', 'point_id', 'coord', 'feat')},
                        label=labels, patch=np.asarray([{'forbidden': True}], dtype=object))
    np.savez(paths['head_state'], **head)
    meta = dict(control_memory_sha256=M.sha(paths['bank']), control_nodes=n, num_classes=57, num_base=12,
                allowed_labels_by_scene={str(s): list(range(57)) for s in np.unique(scene)}, seed=20261106)
    paths['bank_manifest'].write_text(json.dumps(meta), encoding='utf-8')
    paths['operators'].write_text('synthetic mock only', encoding='utf-8')
    paths['protocol'].write_text('fixed synthetic protocol', encoding='utf-8')
    args = SimpleNamespace(**{k: str(v) for k, v in paths.items()}, operators_sha256=M.sha(paths['operators']),
                           protocol_sha256=M.sha(paths['protocol']), worker_sha256=M.sha(M.__file__))
    return args, source, head, labels, meta


class MockTensor:
    def __init__(self, value): self.value = np.asarray(value)
    def clone(self): return MockTensor(self.value.copy())
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self.value


class MockTorch:
    """Only the RNG/backend API used by the worker; no model or real torch import."""
    __version__, float64 = 'mock-cpu', 'float64'
    version = SimpleNamespace(cuda=None)
    def __init__(self):
        self.generator = random.Random(123)
        self.threads, self.interop, self.dtype = 6, 3, 'float32'
        self.deterministic, self.warn_only = False, False
        self.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True, enabled=True, benchmark=True, deterministic=False))
    def get_rng_state(self): return MockTensor(np.asarray(self.generator.getstate()[1], np.uint64))
    def set_rng_state(self, value): self.generator.setstate((3, tuple(map(int, value.numpy())), None))
    def manual_seed(self, seed): self.generator.seed(seed)
    def rand(self, shape): return self.generator.random()
    def get_num_threads(self): return self.threads
    def set_num_threads(self, value): self.threads = value
    def get_num_interop_threads(self): return self.interop
    def set_num_interop_threads(self, value): self.interop = value
    def get_default_dtype(self): return self.dtype
    def set_default_dtype(self, value): self.dtype = value
    def are_deterministic_algorithms_enabled(self): return self.deterministic
    def is_deterministic_algorithms_warn_only_enabled(self): return self.warn_only
    def use_deterministic_algorithms(self, value, warn_only=False):
        self.deterministic, self.warn_only = value, warn_only


class MockOps:
    def __init__(self, torch):
        self.torch, self.calls = torch, []

    def prepare_head(self, raw, device='cpu'):
        return {k: v.copy() for k, v in raw.items()}

    def head_logits(self, feat, head, direct=False):
        return np.zeros((len(feat), 57), np.float64)

    def fit_one(self, feat, p0, labels, rooms, head, branch, seed, device='cpu'):
        signature = (random.random(), float(np.random.random()), float(self.torch.rand(())))
        self.calls.append((seed, branch, signature, len(labels), set(rooms)))
        generator = np.random.Generator(np.random.PCG64(seed))
        u, r = np.linalg.qr(generator.standard_normal((256, 16)), mode='reduced')
        u *= np.where(np.diag(r) < 0, -1., 1.)
        b = M.normalized_prototypes(head)[0]
        _, singular, vh = np.linalg.svd(b, full_matrices=False)
        rank = int((singular > singular[0] * 1e-10).sum())
        p = np.eye(256)
        if branch == 'base_null':
            p -= vh[:rank].T @ vh[:rank]
        elif branch == 'random_null':
            q, _ = np.linalg.qr(np.random.Generator(np.random.PCG64(seed + 20261107)).normal(size=(256, rank)))
            p -= q @ q.T
        mu = feat.astype(np.float64).mean(0)
        scale = np.asarray(np.sqrt(np.mean((feat.astype(np.float64) - mu) ** 2)))
        state = dict(A=np.zeros((16, 256), np.float64), mu=mu, s=scale, U=u, P=p, branch=branch,
                     seed=seed, head_order=np.arange(57, dtype=np.int64))
        trace = [dict(step=i, loss=1., ce=1., reg=0., kl=0., grad_norm=0.) for i in range(201)]
        return dict(state=state, scaler=dict(mu=mu, s=scale), featuremap=dict(U=u), projection=dict(rank_B=rank),
                    trace=trace, diagnostics=dict(updates=200, initial=trace[0], final=trace[-1]))

    def predict(self, feat, p0, state, head):
        return dict(prob=p0.copy(), delta=np.zeros_like(feat, dtype=np.float64), base_logit_drift_max=0., zero_anchor_exact=True)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.args, self.source, self.head, self.labels, self.meta = fixture(self.root)
        self.out = self.root / 'out'; self.out.mkdir(); self.terminal = M.Terminal(self.out)
        self.patch = mock.patch.multiple(M, ROWS=len(self.labels), SCANS=4, ROOMS=3,
            SOURCE_SHA=M.sha(self.args.source_cache), BANK_SHA=M.sha(self.args.bank),
            MANIFEST_SHA=M.sha(self.args.bank_manifest), HEAD_SHA=M.sha(self.args.head_state),
            HEAD_BYTES=Path(self.args.head_state).stat().st_size)
        self.patch.start()

    def tearDown(self):
        self.patch.stop(); self.temp.cleanup()

    def test_01_fold_train_mask_byte_identity_and_p0_untouched(self):
        before = self.source['prob'].tobytes()
        split = M.select_fold(self.source)
        self.assertEqual(str(split['held_room']), 'scene0001')
        np.testing.assert_array_equal(split['held_row'], [59])
        self.assertTrue(np.all(split['train_mask'] ^ split['held_mask']))
        self.assertTrue(np.all(split['train_mask'][self.source['scene'] == 'scene0002_01']))
        bank = {k: self.source[k].copy() for k in ('scene', 'point_id', 'coord', 'feat')}
        M.validate_source(self.source, bank, self.meta)
        bank['coord'][0, 0] = np.nextafter(bank['coord'][0, 0], np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, 'byte identity'):
            M.validate_source(self.source, bank, self.meta)
        self.assertEqual(before, self.source['prob'].tobytes())

    def test_02_stream_interprets_only_masked_train_rows(self):
        # Both last entries are invalid sentinels: if either were interpreted, range check would fail.
        mask = np.arange(len(self.labels)) < 59
        np.testing.assert_array_equal(M.labels_at(self.args.bank, mask), self.labels[mask])
        with self.assertRaisesRegex(ValueError, 'range'):
            M.labels_at(self.args.bank, np.ones(len(mask), bool))
        with self.assertRaisesRegex(ValueError, 'mask'):
            M.labels_at(self.args.bank, mask.astype(np.int64))

    def test_03_seal_precedes_single_train_label_call_and_held_is_not_read(self):
        # Replace only the other non-held sentinel so train remains legal.
        labels = self.labels.copy(); labels[-1] = 0
        np.savez_compressed(self.args.bank, **{k: self.source[k] for k in ('scene', 'point_id', 'coord', 'feat')},
                            label=labels, patch=np.asarray([{'forbidden': True}], dtype=object))
        digest = M.sha(self.args.bank); self.meta['control_memory_sha256'] = digest
        Path(self.args.bank_manifest).write_text(json.dumps(self.meta), encoding='utf-8')
        accesses, masks = [], []
        original_get = np.lib.npyio.NpzFile.__getitem__
        def checked_get(archive, key):
            if Path(archive.zip.filename).resolve() == Path(self.args.bank).resolve():
                accesses.append(key)
                self.assertNotIn(key, ('label', 'patch'))
            return original_get(archive, key)
        reader = M.labels_at
        def checked_read(path, mask):
            self.assertTrue((self.out / 'split_seal.json').is_file())
            seal = json.loads((self.out / 'split_seal.json').read_text())
            self.assertFalse(seal['labels_interpreted'])
            masks.append(mask.copy())
            return reader(path, mask)
        with mock.patch.multiple(M, BANK_SHA=digest, MANIFEST_SHA=M.sha(self.args.bank_manifest)), \
             mock.patch.object(np.lib.npyio.NpzFile, '__getitem__', checked_get), \
             mock.patch.object(M, 'labels_at', side_effect=checked_read):
            data = M.prepare(self.args, self.terminal)
        self.assertEqual(len(masks), 1)
        self.assertFalse(masks[0][59]); self.assertEqual(set(accesses), {'scene', 'point_id', 'coord', 'feat'})
        self.assertEqual(len(data['training']['train_label']), 60)
        self.assertNotIn('held_label', M.load_npz(self.out / 'training_inputs.npz'))
        self.assertEqual(M.load_npz(self.out / 'inputs.npz')['prob'].tobytes(), self.source['prob'].tobytes())

    def test_04_authorization_missing_class_and_zero_target_fail(self):
        split = M.select_fold(self.source); labels = np.r_[np.arange(57), [0, 1, 0]].astype(np.int64)
        training = M.train_metadata(self.source, split, labels, self.meta)
        np.testing.assert_allclose(np.bincount(labels, weights=training['weight']), 1. / 57, atol=1e-14)
        bad_meta = copy.deepcopy(self.meta); bad_meta['allowed_labels_by_scene']['scene0002_00'] = []
        with self.assertRaisesRegex(ValueError, 'unauthorized'):
            M.train_metadata(self.source, split, labels, bad_meta)
        with self.assertRaisesRegex(ValueError, 'missing'):
            M.train_metadata(self.source, split, np.zeros_like(labels), self.meta)
        changed = copy.deepcopy(self.source); changed['prob'][0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'zero p0'):
            M.train_metadata(changed, split, labels, self.meta)

    def test_05_no_pickle_complete_state_roundtrip_and_immutable_output(self):
        value = dict(state=dict(A=np.zeros((16, 256)), seed=42, branch='base_null'),
                     trace=[dict(step=0, ce=1.2), dict(step=200, ce=.8)], tuple=(None, True))
        M.write_file(self.out / 'state.npz', M.pack_tree(value), arrays=True)
        restored = M.unpack_tree(M.load_npz(self.out / 'state.npz'))
        self.assertEqual(M.fingerprint(restored), M.fingerprint(value))
        with self.assertRaises(FileExistsError):
            M.write_file(self.out / 'state.npz', M.pack_tree(value), arrays=True)
        with self.assertRaisesRegex(ValueError, 'object'):
            M.pack_tree(dict(bad=np.asarray([{}], dtype=object)))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            M.pack_tree(dict(bad=np.asarray([np.nan])))

    def test_06_terminal_requires_seal_then_allows_engineering_only(self):
        result = dict(decision='engineering_only', fit_count=8)
        self.assertFalse(self.terminal.finish(result))
        self.assertEqual(json.loads((self.out / 'summary.json').read_text())['status'], 'failed')
        other = self.root / 'sealed'; other.mkdir(); terminal = M.Terminal(other)
        terminal.put('immutable.json', dict(predictions=True))
        M.write_file(other / 'prediction_seal.json', dict(status='sealed', fit_count=8, held_labels_interpreted=False,
            files={'immutable.json': M.sha(other / 'immutable.json')}))
        self.assertTrue(terminal.finish(result))
        record = json.loads((other / 'run.json').read_text())
        self.assertEqual((record['status'], record['decision']), ('completed', 'engineering_only'))
        self.assertFalse(record['held_evaluation']); self.assertFalse(record['automatic_next_stage'])
        M.verify_seal(other)
        (other / 'immutable.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'changed'):
            M.verify_seal(other)
        expiring = M.Terminal(self.root)
        called = []; expiring.expire(lambda: called.append(True))
        self.assertEqual(called, [True])
        with self.assertRaises(TimeoutError):
            expiring.check()

    def test_07_eight_mock_fits_same_seed_start_zeroanchor_and_rng_restore(self):
        torch = MockTorch()
        split = M.select_fold(self.source); labels = np.r_[np.arange(57), [0, 1, 0]].astype(np.int64)
        data = dict(source=self.source, split=split, training=M.train_metadata(self.source, split, labels, self.meta), head_arrays=self.head)
        original = M.fingerprint(M.rng_capture(torch, False)); backend = M.backend_capture(torch)
        op = MockOps(torch)
        with mock.patch.object(M, 'labels_at', side_effect=AssertionError('fit loop read labels')), \
             mock.patch.object(torch, 'set_num_interop_threads', side_effect=AssertionError('interop mutated')):
            with M.runtime_scope(torch, self.terminal, device='cpu'):
                records = M.run_fits(data, self.terminal, op, torch, device='cpu')
        self.assertEqual(len(records), 8); self.assertEqual(len(op.calls), 8)
        for group in (op.calls[:4], op.calls[4:]):
            self.assertEqual(len({call[2] for call in group}), 1)
            self.assertEqual([call[1] for call in group], list(M.BRANCHES))
            self.assertTrue(all('scene0001' not in call[4] for call in group))
        self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), original)
        self.assertEqual(M.backend_capture(torch), backend)
        for seed in M.SEEDS:
            for branch in M.BRANCHES:
                state = M.unpack_tree(M.load_npz(self.out / ('state_%d_%s.npz' % (seed, branch))))
                self.assertEqual(state['diagnostics']['updates'], 200)
                p = M.load_npz(self.out / ('predictions_%d_%s.npz' % (seed, branch)))
                self.assertEqual(p['p0'].dtype, p['prob'].dtype)
                self.assertEqual(p['p0'].tobytes(), p['prob'].tobytes())
                self.assertNotIn('label', p)

    def test_08_primary_trace_survives_secondary_cleanup_and_restores_rng(self):
        torch = MockTorch()
        original = M.fingerprint(M.rng_capture(torch, False)); backend = M.backend_capture(torch)
        original_put = self.terminal.put
        def failing_put(name, *args, **kwargs):
            if name == 'restoration.json':
                raise OSError('synthetic cleanup write failure')
            return original_put(name, *args, **kwargs)
        primary = None
        try:
            with mock.patch.object(self.terminal, 'put', side_effect=failing_put):
                with M.runtime_scope(torch, self.terminal, device='cpu'):
                    M.seed_rng(torch, 43, False)
                    raise RuntimeError('synthetic primary fit failure')
        except RuntimeError as error:
            primary = error
        self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), original)
        self.assertEqual(M.backend_capture(torch), backend)
        self.assertFalse(self.terminal.finish({}, primary))
        record = json.loads((self.out / 'summary.json').read_text())
        self.assertIn('synthetic primary fit failure', record['primary_error']['traceback'])
        self.assertTrue(any('synthetic cleanup write failure' in item for item in record['secondary_errors']))
        self.assertEqual(record['decision'], 'stop')


if __name__ == '__main__':
    unittest.main()
