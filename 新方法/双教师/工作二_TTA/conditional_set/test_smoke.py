#!/usr/bin/env python3
"""Eight bounded N18 pure-CPU mock tests; no real torch, model, bank or labels."""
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

SPEC = importlib.util.spec_from_file_location('n18_smoke_under_test', Path(__file__).with_name('smoke.py'))
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


def fixture(root):
    scene = np.asarray(['scene0001_00'] * 57 + ['scene0001_01'] * 3 + ['scene0002_00'] * 56 +
                       ['scene0003_00'] * 56 + ['scene0000_00'] * 16)
    labels = np.r_[np.arange(57), np.arange(3), np.arange(56), np.arange(56), np.full(16, -999)].astype(np.int64)
    n = len(scene); generator = np.random.Generator(np.random.PCG64(18))
    prob = np.full((n, 57), 1. / 56, np.float32); prob[:, -1] = 0.
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scene, point_id=np.arange(n, dtype=np.int64),
        coord=generator.normal(size=(n, 3)).astype(np.float32), feat=generator.normal(size=(n, 256)).astype(np.float32), prob=prob)
    paths = {key: root / value for key, value in dict(source_cache='source.npz', bank='bank.npz',
        bank_manifest='manifest.json', operators='operator.txt', protocol='protocol.txt').items()}
    np.savez(paths['source_cache'], **source)
    np.savez_compressed(paths['bank'], **{k: source[k] for k in ('scene', 'point_id', 'coord', 'feat')},
        label=labels, patch=np.asarray([{'never_load': True}], dtype=object))
    meta = dict(control_memory_sha256=M.sha(paths['bank']), control_nodes=n, num_classes=57, num_base=12,
        allowed_labels_by_scene={str(s): list(range(57)) for s in np.unique(scene)})
    paths['bank_manifest'].write_text(json.dumps(meta), encoding='utf-8')
    paths['operators'].write_text('mock operators only', encoding='utf-8'); paths['protocol'].write_text('fixed mock protocol', encoding='utf-8')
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
        self.generator = random.Random(51); self.threads, self.interop, self.dtype = 5, 3, 'float32'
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


class MockOps:
    def __init__(self, torch): self.torch, self.calls = torch, []
    def prepare_fold(self, feat, p0, labels, rooms, rows):
        names = np.unique(rooms); groups = []
        for room in names:
            for c in np.unique(labels[rooms == room]):
                local = np.flatnonzero((rooms == room) & (labels == c)); local = local[np.argsort(rows[local])]
                groups.append((str(room), int(rows[local[0]]), int(c), local))
        groups.sort(key=lambda value: value[:2])
        token_room = np.asarray([v[0] for v in groups]); token_label = np.asarray([v[2] for v in groups], np.int64)
        eligible = np.asarray([i for i, room in enumerate(names) if len(np.unique(token_label[token_room != room])) == 57], np.int64)
        query, context, qo, co = [], [], [0], [0]
        for i in eligible:
            qi = np.flatnonzero(rooms == names[i]); ci = np.flatnonzero(token_room != names[i])
            query.extend(qi.tolist()); context.extend(ci.tolist()); qo.append(len(query)); co.append(len(context))
        mask = np.isin(np.arange(len(labels)), query); classes = np.unique(labels[mask]); weight = np.zeros(len(labels))
        for c in classes:
            part = np.flatnonzero(mask & (labels == c)); unique, counts = np.unique(rooms[part], return_counts=True)
            for room, count in zip(unique, counts): weight[part[rooms[part] == room]] = 1. / (len(classes) * len(unique) * count)
        x = feat.astype(np.float64); mu = x.mean(0); scale = np.asarray(np.sqrt(np.mean((x - mu) ** 2)))
        count = np.asarray([len(v[3]) for v in groups], np.int64)
        return dict(feat=x, p0=p0.copy(), label=labels.copy(), room=rooms.copy(), row=rows.copy(), mu=mu, s=scale,
            token_mean=np.asarray([x[v[3]].mean(0) for v in groups]), token_label=token_label, token_room=token_room,
            token_min_row=np.asarray([v[1] for v in groups], np.int64), token_member_rows=np.concatenate([rows[v[3]] for v in groups]),
            token_member_offsets=np.r_[0, np.cumsum(count)], room_names=names, eligible_room_index=eligible,
            excluded_room_index=np.setdiff1d(np.arange(len(names)), eligible), eligible_classes=classes,
            query_weight=weight, query_index=np.asarray(query, np.int64), query_offsets=np.asarray(qo, np.int64),
            context_token_index=np.asarray(context, np.int64), context_token_offsets=np.asarray(co, np.int64))
    def fit_one(self, data, branch, seed, device='cpu'):
        self.calls.append((branch, seed, (random.random(), float(np.random.random()), self.torch.generator.random())))
        generator = np.random.Generator(np.random.PCG64(seed))
        state = dict(E=generator.standard_normal((256, 16)) / 16., WQ=np.eye(16), WK=np.eye(16), WV=np.eye(16),
            alpha=np.asarray(.1), beta=np.asarray(np.log(2.)), mu=data['mu'].copy(), s=data['s'].copy(), branch=branch, seed=seed, device=device)
        for key in ('token_mean', 'token_label', 'token_room', 'token_member_rows', 'token_member_offsets', 'token_min_row', 'room_names'):
            state[key] = data[key].copy()
        schedule = M.schedule_for(data['eligible_room_index'], seed)
        trace = [dict(step=i, room_ordinal=int(schedule[min(i, 255)]), loss=1., ce=1., reg=0., grad_norm=0.,
                      alpha=0. if i == 0 else .1, beta=float(np.log(2.))) for i in range(257)]
        return dict(state=state, trace=trace, diagnostics=dict(updates=256, nominal_parameters=4866,
            eligible_classes=data['eligible_classes'].copy()), episode_schedule=schedule)
    def predict(self, feat, p0, state):
        # A query-independent class score suffices to test class relabeling and query batching wiring.
        token = state['token_mean'][:, 0]
        score = np.asarray([token[state['token_label'] == c].mean() for c in range(57)])
        scores = np.broadcast_to(score, (len(feat), 57)).copy()
        if float(state['alpha']) == 0.:
            probability = p0.copy()
        else:
            with np.errstate(divide='ignore'): logp = np.log(p0.astype(np.float64)) + float(state['alpha']) * scores
            weight = np.exp(logp - logp.max(1, keepdims=True)); probability = weight / weight.sum(1, keepdims=True)
        return dict(prob=probability, source_prob=p0.copy(), source64=p0.astype(np.float64), score=scores,
                    alpha_zero_copy_exact=float(state['alpha']) == 0.)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.args, self.source, self.labels, self.meta = fixture(self.root)
        self.out = self.root / 'out'; self.out.mkdir(); self.terminal = M.Terminal(self.out)
        self.patch = mock.patch.multiple(M, ROWS=len(self.labels), SCANS=5, ROOMS=4,
            SOURCE_SHA=M.sha(self.args.source_cache), BANK_SHA=M.sha(self.args.bank), MANIFEST_SHA=M.sha(self.args.bank_manifest))
        self.patch.start()
    def tearDown(self): self.patch.stop(); self.tmp.cleanup()

    def test_01_outer_split_identity_and_p0_unchanged(self):
        split = M.select_fold(self.source); self.assertEqual(str(split['held_room']), 'scene0000')
        self.assertEqual(len(split['held_row']), 16); self.assertTrue(np.all(split['train_mask'] ^ split['held_mask']))
        bank = {k: self.source[k].copy() for k in ('scene', 'point_id', 'coord', 'feat')}
        before = self.source['prob'].tobytes(); M.validate_source(self.source, bank, self.meta)
        self.assertEqual(self.source['prob'].tobytes(), before)
        bank['coord'][0, 0] = np.nextafter(bank['coord'][0, 0], np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, 'byte identity'): M.validate_source(self.source, bank, self.meta)

    def test_02_split_seal_precedes_only_train_labels_and_four_npz_members(self):
        calls, members = [], []; reader = M.labels_at; getitem = np.lib.npyio.NpzFile.__getitem__
        def selected(path, mask):
            self.assertTrue((self.out / 'split_seal.json').exists()); self.assertFalse(np.any(mask[-16:])); calls.append(mask.copy())
            return reader(path, mask)
        def checked_get(archive, key):
            if Path(archive.zip.filename).resolve() == Path(self.args.bank).resolve():
                self.assertNotIn(key, ('label', 'patch')); members.append(key)
            return getitem(archive, key)
        with mock.patch.object(M, 'labels_at', side_effect=selected), mock.patch.object(np.lib.npyio.NpzFile, '__getitem__', checked_get):
            data = M.prepare(self.args, self.terminal)
        self.assertEqual(len(calls), 1); self.assertEqual(set(members), {'scene', 'point_id', 'coord', 'feat'})
        self.assertNotIn('held_label', data['training'])
        with self.assertRaisesRegex(ValueError, 'range'): reader(self.args.bank, np.ones(len(self.labels), bool))

    def test_03_whole_room_context_57class_weights_and_no_eligible_failure(self):
        split = M.select_fold(self.source); y = self.labels[split['train_mask']]
        training = M.episode_identity(self.source, split, y, self.meta)
        np.testing.assert_array_equal(training['excluded_rooms'], ['scene0001'])
        np.testing.assert_array_equal(training['supervised_classes'], np.arange(56))
        self.assertAlmostEqual(training['query_point_weight'].sum(), 1.)
        self.assertTrue(np.all(training['query_point_weight'][training['train_room'] == 'scene0001'] == 0.))
        for i, room in enumerate(training['eligible_rooms']):
            a, b = training['episode_context_offsets'][i:i + 2]; context = training['episode_context_token'][a:b]
            self.assertTrue(np.all(training['token_room'][context] != room))
            np.testing.assert_array_equal(np.unique(training['token_label'][context]), np.arange(57))
        bad = copy.deepcopy(split); bad['room'][bad['train_row']] = 'scene0001'
        with self.assertRaisesRegex(ValueError, 'no legal'): M.episode_identity(self.source, bad, y, self.meta)
        unauthorized = copy.deepcopy(self.meta); unauthorized['allowed_labels_by_scene']['scene0001_00'] = []
        with self.assertRaisesRegex(ValueError, 'unauthorized'): M.episode_identity(self.source, split, y, unauthorized)
        changed = copy.deepcopy(self.source); changed['prob'][60, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'zero p0'): M.episode_identity(changed, split, y, self.meta)

    def test_04_no_pickle_roundtrip_and_fresh_artifact(self):
        state = dict(E=np.zeros((256, 16)), alpha=np.asarray(0.), trace=[dict(step=0), dict(step=256)], meta=(True, None))
        self.terminal.put('state.npz', M.pack_tree(state), True)
        self.assertEqual(M.fingerprint(M.unpack_tree(M.load_npz(self.out / 'state.npz'))), M.fingerprint(state))
        with self.assertRaises(FileExistsError): self.terminal.put('state.npz', M.pack_tree(state), True)
        with self.assertRaisesRegex(ValueError, 'object'): M.pack_tree(dict(bad=np.asarray([{}], dtype=object)))
        with self.assertRaisesRegex(ValueError, 'nonfinite'): M.pack_tree(dict(bad=np.asarray([np.nan])))

    def test_05_fixed_schedule_state_and_alpha0_source_bytes(self):
        data = M.prepare(self.args, self.terminal); train = data['split']['train_row']; torch = MockTorch(); op = MockOps(torch)
        fold = op.prepare_fold(self.source['feat'][train], self.source['prob'][train], data['training']['train_label'], data['training']['train_room'], train)
        M.fold_gate(fold, data['training']); result = op.fit_one(fold, 'relation_main', 42)
        state = M.state_gate(result, 'relation_main', 42, data['training']); zero = copy.deepcopy(state); zero['alpha'] = np.asarray(0.)
        held = data['split']['held_row']; probability, _ = M.prediction_gate(op, self.source['feat'][held], self.source['prob'][held], zero)
        self.assertEqual(probability.dtype, np.float32); self.assertEqual(probability.tobytes(), self.source['prob'][held].tobytes())
        result['episode_schedule'][0] = 0
        with self.assertRaisesRegex(ValueError, 'schedule'): M.state_gate(result, 'relation_main', 42, data['training'])

    def test_06_eight_mock_fits_schedule_rng_and_main_permutation_chunks(self):
        data = M.prepare(self.args, self.terminal); torch = MockTorch(); op = MockOps(torch)
        initial = M.fingerprint(M.rng_capture(torch, False)); backend = M.backend_capture(torch)
        with mock.patch.object(M, 'labels_at', side_effect=AssertionError('fit read labels')), \
             mock.patch.object(torch, 'set_num_interop_threads', side_effect=AssertionError('interop mutated')):
            with M.runtime_scope(torch, self.terminal, device='cpu'):
                records = M.run_fits(data, self.terminal, op, torch, device='cpu')
        self.assertEqual(len(records), 8); self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), initial)
        self.assertEqual(M.backend_capture(torch), backend)
        for group in (op.calls[:4], op.calls[4:]):
            self.assertEqual(len({item[2] for item in group}), 1); self.assertEqual([item[0] for item in group], list(M.BRANCHES))
        for seed in M.SEEDS:
            gate = json.loads((self.out / ('gates_%d_relation_main.json' % seed)).read_text())
            self.assertTrue(gate['structural']['passed']); self.assertIn('chunk7', gate['structural']['max_absolute'])
            predictions = M.load_npz(self.out / ('predictions_%d_relation_main.npz' % seed))
            self.assertEqual(predictions['source_prob'].dtype, np.float32); self.assertTrue(np.all(predictions['prob'][:, -1] == 0))
            M.unpack_tree(M.load_npz(self.out / ('state_%d_relation_main.npz' % seed)))
        self.assertEqual(len(self.terminal.cost['arms']), 8)

    def test_07_snapshot_required_before_engineering_only_and_tamper_fails(self):
        self.assertFalse(self.terminal.finish(dict(fit_count=8, decision='engineering_only')))
        self.assertEqual(json.loads((self.out / 'summary.json').read_text())['status'], 'failed')
        out = self.root / 'sealed'; out.mkdir(); terminal = M.Terminal(out); terminal.put('prediction.json', dict(eight=True))
        M.write_file(out / 'snapshot_seal.json', dict(status='sealed', fit_count=8, held_labels_interpreted=False,
            files={'prediction.json': M.sha(out / 'prediction.json')}))
        self.assertTrue(terminal.finish(dict(fit_count=8, decision='engineering_only')))
        record = json.loads((out / 'run.json').read_text()); self.assertFalse(record['automatic_next_stage']); self.assertFalse(record['held_evaluation'])
        self.assertEqual(record['decision'], 'engineering_only'); M.verify_seal(out)
        (out / 'prediction.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'changed'): M.verify_seal(out)

    def test_08_primary_secondary_cleanup_and_timeout_restore(self):
        torch = MockTorch(); initial = M.fingerprint(M.rng_capture(torch, False)); backend = M.backend_capture(torch)
        original, primary = self.terminal.put, None
        def broken(name, *args, **kwargs):
            if name == 'restoration.json': raise OSError('secondary restoration fixture')
            return original(name, *args, **kwargs)
        try:
            with mock.patch.object(self.terminal, 'put', side_effect=broken):
                with M.runtime_scope(torch, self.terminal, device='cpu'):
                    M.seed_rng(torch, 43, False); raise RuntimeError('primary fit fixture')
        except RuntimeError as problem: primary = problem
        self.assertEqual(M.fingerprint(M.rng_capture(torch, False)), initial); self.assertEqual(M.backend_capture(torch), backend)
        self.assertFalse(self.terminal.finish({}, primary)); record = json.loads((self.out / 'summary.json').read_text())
        self.assertIn('primary fit fixture', record['primary_error']['traceback'])
        self.assertTrue(any('secondary restoration fixture' in v for v in record['secondary_errors']))
        terminal = M.Terminal(self.root); calls = []; terminal.expire(lambda: calls.append(True)); self.assertEqual(calls, [True])
        with self.assertRaises(TimeoutError): terminal.check()


if __name__ == '__main__':
    unittest.main()
