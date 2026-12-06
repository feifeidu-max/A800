#!/usr/bin/env python3
"""Eight bounded N17 CPU mock tests; no real assets, torch, labels or deployment."""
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

SPEC = importlib.util.spec_from_file_location('n17_smoke_under_test', Path(__file__).with_name('smoke.py'))
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


def fixture(root):
    # Two tied minimum rooms; lexical room0000 must be held before any labels.
    scene = np.asarray(['scene0002_00'] * 57 + ['scene0002_01'] * 57 + ['scene0000_00', 'scene0003_00'])
    n = len(scene); rng = np.random.Generator(np.random.PCG64(12))
    labels = np.r_[np.tile(np.arange(57), 2), [-999, 0]].astype(np.int64)
    prob = np.full((n, 57), 1. / 56, np.float32); prob[:, -1] = 0
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scene,
        point_id=np.arange(n, dtype=np.int64), coord=rng.normal(size=(n, 3)).astype(np.float32),
        feat=rng.normal(size=(n, 256)).astype(np.float32), prob=prob)
    paths = {key: root / value for key, value in dict(source_cache='source.npz', bank='bank.npz',
        bank_manifest='manifest.json', operators='operator.txt', protocol='protocol.txt').items()}
    np.savez(paths['source_cache'], **source)
    np.savez_compressed(paths['bank'], **{k: source[k] for k in ('scene', 'point_id', 'coord', 'feat')},
                        label=labels, patch=np.asarray([{'forbidden': True}], dtype=object))
    meta = dict(control_memory_sha256=M.sha(paths['bank']), control_nodes=n, num_classes=57, num_base=12,
        allowed_labels_by_scene={str(s): list(range(57)) for s in np.unique(scene)})
    paths['bank_manifest'].write_text(json.dumps(meta), encoding='utf-8')
    paths['operators'].write_text('CPU mock only', encoding='utf-8')
    paths['protocol'].write_text('fixed synthetic protocol', encoding='utf-8')
    args = SimpleNamespace(**{k: str(v) for k, v in paths.items()}, operators_sha256=M.sha(paths['operators']),
        protocol_sha256=M.sha(paths['protocol']), worker_sha256=M.sha(M.__file__))
    return args, source, labels, meta


class MockTensor:
    def __init__(self, value): self.value = np.asarray(value)
    def clone(self): return MockTensor(self.value.copy())
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self.value


class MockTorch:
    __version__, float64 = 'mock-cpu', 'float64'
    version = SimpleNamespace(cuda=None)
    def __init__(self):
        self.generator = random.Random(33); self.threads, self.interop, self.dtype = 7, 3, 'float32'
        self.deterministic, self.warn = False, False
        self.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True, enabled=True, benchmark=True, deterministic=False))
    def get_rng_state(self): return MockTensor(np.asarray(self.generator.getstate()[1], np.uint64))
    def set_rng_state(self, v): self.generator.setstate((3, tuple(map(int, v.numpy())), None))
    def get_num_threads(self): return self.threads
    def set_num_threads(self, value): self.threads = value
    def get_num_interop_threads(self): return self.interop
    def set_num_interop_threads(self, value): self.interop = value
    def get_default_dtype(self): return self.dtype
    def set_default_dtype(self, value): self.dtype = value
    def are_deterministic_algorithms_enabled(self): return self.deterministic
    def is_deterministic_algorithms_warn_only_enabled(self): return self.warn
    def use_deterministic_algorithms(self, value, warn_only=False): self.deterministic, self.warn = value, warn_only


class MockOps:
    def __init__(self, training): self.training, self.calls = training, []
    def prepare_stats(self, feat, labels, rooms, rows):
        self.calls.append(('stats', rows.copy())); t = self.training; d = feat.shape[1]; g = len(t['group_count'])
        need = np.testing.assert_array_equal
        need(rows, t['train_row']); need(labels, t['train_label']); need(rooms, t['train_room'])
        result = dict(tau=np.asarray(1.), shared_cov=np.eye(d), class_cov=np.tile(np.eye(d), (57, 1, 1)),
            rawmoment=np.tile(np.eye(d), (57, 1, 1)), class_mean=np.zeros((57, d)),
            train_rows=rows.copy(), class_count=t['class_point_count'].copy(), class_room_count=t['class_room_count'].copy(),
            point_weight=t['point_weight'].copy())
        for prefix, rowkey in (('real', 'true_group_rows'), ('shuffle', 'shuffled_group_rows')):
            for key, value in (('class', t['group_class']), ('room', t['group_room']), ('count', t['group_count']),
                               ('rows', t[rowkey]), ('row_offsets', t['group_offsets'])):
                result[prefix + '_' + key] = value.copy()
            result[prefix + '_mean'] = np.zeros((g, d)); result[prefix + '_cov'] = np.tile(np.eye(d), (g, 1, 1))
        return result
    def fit_models(self, stats, device='cpu'):
        self.calls.append(('models', device)); result = copy.deepcopy(stats); d = stats['shared_cov'].shape[0]
        result.update(device=device, branches=np.asarray(M.BRANCHES[1:]), real_index=np.asarray([0]),
            eigval=np.ones((1, d)), eigvec=np.eye(d)[None], maximum_psd_negative_relative=np.asarray(0.), maximum_symmetry_relative=np.asarray(0.))
        return result
    def score(self, feat, models):
        self.calls.append(('score', len(feat)))
        errors = np.broadcast_to(np.sum(feat.astype(np.float64) ** 2, axis=1)[None, :, None], (9, len(feat), 57)).copy()
        return -errors / (feat.shape[1] * float(models['tau']))
    def predict(self, feat, p0, models):
        self.calls.append(('predict', len(feat))); scores = self.score(feat, models)
        with np.errstate(divide='ignore'):
            logp = np.log(p0.astype(np.float64))[None] + scores
        weight = np.exp(logp - logp.max(2, keepdims=True)); probability = weight / weight.sum(2, keepdims=True)
        pure = np.exp(scores - scores.max(2, keepdims=True)); pure /= pure.sum(2, keepdims=True)
        return dict(prob=np.concatenate((p0.astype(np.float64)[None], probability)), source_prob=p0.copy(), score=scores,
            error=-scores * (feat.shape[1] * float(models['tau'])), pure_prob=pure, branches=np.asarray(M.BRANCHES))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.args, self.source, self.labels, self.meta = fixture(self.root)
        self.out = self.root / 'out'; self.out.mkdir(); self.terminal = M.Terminal(self.out)
        self.patch = mock.patch.multiple(M, ROWS=len(self.labels), SCANS=4, ROOMS=3,
            SOURCE_SHA=M.sha(self.args.source_cache), BANK_SHA=M.sha(self.args.bank), MANIFEST_SHA=M.sha(self.args.bank_manifest))
        self.patch.start()
    def tearDown(self): self.patch.stop(); self.tmp.cleanup()

    def test_01_fold_lex_tie_masks_source_identity_and_p0_copy(self):
        split = M.select_fold(self.source)
        self.assertEqual(str(split['held_room']), 'scene0000'); np.testing.assert_array_equal(split['held_row'], [114])
        self.assertTrue(np.all(split['train_mask'] ^ split['held_mask']))
        bank = {k: self.source[k].copy() for k in ('scene', 'point_id', 'coord', 'feat')}
        before = self.source['prob'].tobytes(); M.validate_source(self.source, bank, self.meta)
        self.assertEqual(self.source['prob'].tobytes(), before)
        bank['feat'][0, 0] = np.nextafter(bank['feat'][0, 0], np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, 'byte identity'): M.validate_source(self.source, bank, self.meta)

    def test_02_zip_mask_only_and_split_seal_before_labels(self):
        calls, members = [], []; reader = M.labels_at; getitem = np.lib.npyio.NpzFile.__getitem__
        def selected(path, mask):
            self.assertTrue((self.out / 'split_seal.json').exists()); self.assertFalse(mask[114])
            calls.append(mask.copy()); return reader(path, mask)
        def checked_get(archive, key):
            if Path(archive.zip.filename).resolve() == Path(self.args.bank).resolve():
                self.assertNotIn(key, ('label', 'patch')); members.append(key)
            return getitem(archive, key)
        with mock.patch.object(M, 'labels_at', side_effect=selected), mock.patch.object(np.lib.npyio.NpzFile, '__getitem__', checked_get):
            data = M.prepare(self.args, self.terminal)
        self.assertEqual(len(calls), 1); self.assertEqual(set(members), {'scene', 'point_id', 'coord', 'feat'})
        self.assertEqual(len(data['training']['train_label']), 115)
        self.assertNotIn('held_label', M.load_npz(self.out / 'training_inputs.npz'))
        with self.assertRaisesRegex(ValueError, 'range'): reader(self.args.bank, np.ones(len(self.labels), bool))

    def test_03_group_count_weight_shuffle_and_authorization(self):
        split = M.select_fold(self.source); labels = self.labels[split['train_mask']]
        training = M.training_identity(self.source, split, labels, self.meta)
        np.testing.assert_allclose(np.bincount(labels, weights=training['point_weight']), 1. / 57, atol=1e-14)
        np.testing.assert_array_equal(np.sort(training['true_group_rows']), split['train_row'])
        np.testing.assert_array_equal(np.sort(training['shuffled_group_rows']), split['train_row'])
        again = M.training_identity(self.source, split, labels, self.meta)
        self.assertEqual(M.fingerprint(training), M.fingerprint(again))
        bad = copy.deepcopy(self.meta); bad['allowed_labels_by_scene']['scene0002_00'] = []
        with self.assertRaisesRegex(ValueError, 'unauthorized'): M.training_identity(self.source, split, labels, bad)
        with self.assertRaisesRegex(ValueError, 'missing'): M.training_identity(self.source, split, np.zeros_like(labels), self.meta)
        fake = MockOps(training).prepare_stats(self.source['feat'][split['train_row']], labels, training['train_room'], split['train_row'])
        M.statistics_gate(fake, training); fake['shuffle_rows'][0] = 99999
        with self.assertRaisesRegex(ValueError, 'identity'): M.statistics_gate(fake, training)

    def test_04_no_pickle_state_roundtrip_and_fresh_artifacts(self):
        state = dict(tau=np.asarray(.5), covariance=np.eye(3), group=['a', 'b'], meta=(True, None))
        self.terminal.put('state.npz', M.pack_tree(state), True)
        self.assertEqual(M.fingerprint(M.unpack_tree(M.load_npz(self.out / 'state.npz'))), M.fingerprint(state))
        with self.assertRaises(FileExistsError): self.terminal.put('state.npz', M.pack_tree(state), True)
        with self.assertRaisesRegex(ValueError, 'object'): M.pack_tree(dict(bad=np.asarray([{}], dtype=object)))
        with self.assertRaisesRegex(ValueError, 'nonfinite'): M.pack_tree(dict(bad=np.asarray([np.inf])))

    def test_05_direct_positive_ridge_spectral_tau_and_psd(self):
        with mock.patch.object(M, 'DIM', 4):
            query = np.arange(8, dtype=np.float64).reshape(2, 4); covariance = np.diag([0., .1, 1., 4.])
            arrays, gate = M.direct_ridge_gate(query, np.zeros(4), covariance, .3)
            self.assertTrue(gate['passed']); self.assertEqual(gate['jitter'], 0.)
            M.direct_ridge_gate(query, np.zeros(4), covariance, .3, arrays['eig_error'])
            with self.assertRaisesRegex(ValueError, 'tau'): M.direct_ridge_gate(query, np.zeros(4), covariance, 0.)
            bad = covariance.copy(); bad[0, 0] = -1.
            with self.assertRaisesRegex(ValueError, 'PSD'): M.direct_ridge_gate(query, np.zeros(4), bad, .3)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                M.direct_ridge_gate(query, np.zeros(4), covariance, .3, arrays['eig_error'] + 1.)

    def test_06_ten_branch_mock_compute_no_held_label_read(self):
        # Use the same 57 classes and identities with four feature dimensions to bound test cost.
        data = M.prepare(self.args, self.terminal); data['source']['feat'] = data['source']['feat'][:, :4].copy()
        op, torch = MockOps(data['training']), MockTorch()
        before_rng = M.fingerprint(M.rng_capture(torch, False)); before_backend = M.backend_capture(torch)
        with mock.patch.object(M, 'DIM', 4), mock.patch.object(M, 'labels_at', side_effect=AssertionError('compute read labels')), \
             mock.patch.object(torch, 'set_num_interop_threads', side_effect=AssertionError('interop changed')):
            with M.runtime_scope(torch, self.terminal, device='cpu'):
                result = M.compute(data, self.terminal, op, torch, device='cpu')
        self.assertEqual(result['branch_count'], 10); self.assertEqual(result['held_room'], 'scene0000')
        self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), before_rng); self.assertEqual(M.backend_capture(torch), before_backend)
        predictions = M.load_npz(self.out / 'predictions.npz'); self.assertEqual(predictions['prob'].shape, (10, 1, 57))
        self.assertEqual(predictions['source_prob'].dtype, np.float32)
        self.assertEqual(predictions['source_prob'].tobytes(), self.source['prob'][[114]].tobytes())
        self.assertTrue(np.all(predictions['prob'][:, :, -1] == 0)); self.assertNotIn('label', predictions)
        for name in ('stats.npz', 'models.npz'):
            M.unpack_tree(M.load_npz(self.out / name))
        self.assertIn('stats_seconds', self.terminal.cost); self.assertIn('prediction_seconds', self.terminal.cost)
        bad = op.predict(data['source']['feat'][[114]], self.source['prob'][[114]], op.fit_models(op.prepare_stats(
            data['source']['feat'][data['split']['train_row']], data['training']['train_label'], data['training']['train_room'], data['split']['train_row'])))
        bad['source_prob'] = bad['source_prob'].astype(np.float64)
        with self.assertRaisesRegex(ValueError, 'dtype/bytes'): M.prediction_gate(bad, bad['score'], self.source['prob'][[114]], 1.)

    def test_07_seal_required_before_completed_and_tamper_fails(self):
        self.assertFalse(self.terminal.finish(dict(branch_count=10, decision='engineering_only')))
        self.assertEqual(json.loads((self.out / 'summary.json').read_text())['status'], 'failed')
        out = self.root / 'sealed'; out.mkdir(); terminal = M.Terminal(out)
        terminal.put('prediction.json', dict(ten=True))
        M.write_file(out / 'snapshot_seal.json', dict(status='sealed', branch_count=10, held_labels_interpreted=False,
            files={'prediction.json': M.sha(out / 'prediction.json')}))
        self.assertTrue(terminal.finish(dict(branch_count=10, decision='engineering_only')))
        final = json.loads((out / 'summary.json').read_text())
        self.assertEqual(final['decision'], 'engineering_only'); self.assertFalse(final['method_success']); self.assertFalse(final['held_evaluation'])
        self.assertFalse(final['automatic_next_stage']); M.verify_seal(out)
        (out / 'prediction.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'changed'): M.verify_seal(out)

    def test_08_primary_failure_secondary_cleanup_and_timeout_restore(self):
        torch = MockTorch(); rng = M.fingerprint(M.rng_capture(torch, False)); backend = M.backend_capture(torch)
        original_put, primary = self.terminal.put, None
        def failing_put(name, *args, **kwargs):
            if name == 'restoration.json': raise OSError('secondary cleanup fixture')
            return original_put(name, *args, **kwargs)
        try:
            with mock.patch.object(self.terminal, 'put', side_effect=failing_put):
                with M.runtime_scope(torch, self.terminal, device='cpu'):
                    random.random(); np.random.random(); torch.generator.random()
                    raise RuntimeError('primary eigensolver fixture')
        except RuntimeError as problem: primary = problem
        self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), rng); self.assertEqual(M.backend_capture(torch), backend)
        self.assertFalse(self.terminal.finish({}, primary))
        record = json.loads((self.out / 'summary.json').read_text())
        self.assertIn('primary eigensolver fixture', record['primary_error']['traceback'])
        self.assertTrue(any('secondary cleanup fixture' in v for v in record['secondary_errors']))
        terminal = M.Terminal(self.root); calls = []; terminal.expire(lambda: calls.append(True))
        self.assertEqual(calls, [True])
        with self.assertRaises(TimeoutError): terminal.check()


if __name__ == '__main__':
    unittest.main()
