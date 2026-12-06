#!/usr/bin/env python3
"""CPU contracts for the label-free query workers; no dataset or GPU required."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np


HERE = Path(__file__).resolve().parent


def load_local(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M = load_local('query_multihead_sc200_matrix')
C = M.C


def synthetic(k):
    w = np.zeros((C.D, k), dtype=np.float64)
    w[0, 2] = 10.
    b = np.zeros(k, dtype=np.float64)
    b[1] = 1.
    valid = np.ones(k, dtype=bool)
    valid[2] = False
    e2 = {'synthetic': (w, b, valid, 1., 1.)}
    raw = np.zeros((4, C.D), dtype=np.float32)
    raw[[0, 2], 0] = 1.
    p0 = np.eye(k, dtype=np.float32)[[5, 5, 6, 6]]
    return raw, p0, C.Readouts(e2, {'pure': w}, {})


class ReadoutTests(unittest.TestCase):
    def test_frozen_sha256_literals(self):
        fingerprints = (C.MANIFEST_SHA, C.CONFIG_SHA, C.CHECKPOINT_SHA, C.STATE_SHA, C.EXTRACTOR_SHA,
                        M.HOP_LEDGER_SHA, M.PP_REPORT_SHA, M.PP_EXTRACTOR_SHA, M.HOP_E4_SHA, M.DUAL_E4_SHA,
                        *C.R1_INPUTS.values(), *M.BACKBONE.values(), *M.E2_SHA.values(),
                        *(d[-1] for d in M.DATASETS.values()), *(h for row in M.DUAL.values() for h in row[1:]))
        for digest in fingerprints:
            with self.subTest(digest=digest):
                self.assertIsNotNone(C.DIGEST.fullmatch(digest))

    def test_r1_branch_order_and_d12_probability_parity(self):
        replay = load_local('replay_dev_readouts')
        old_loader, old_e2, old_e4 = replay.read_inputs(HERE)
        readouts = C.r1_readouts(HERE)
        self.assertEqual(readouts.branches, tuple(replay.BRANCHES))
        self.assertEqual(len(readouts.branches), 36)
        rng = np.random.default_rng(20261130)
        raw = rng.standard_normal((131, C.D)).astype(np.float32)
        raw[::19] = 0
        p0 = rng.dirichlet(np.ones(C.K), size=len(raw)).astype(np.float32)
        p0[1] = np.float32(1. / C.K)
        expected = replay.predictions(raw, p0, old_loader, old_e2, old_e4)
        for block in (7, 64, C.BLOCK):
            result = C.predict(raw, p0, readouts, block=block)
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(result.dtype, np.uint8)
            self.assertTrue(result.flags.c_contiguous)

    def test_mask_fallback_pure_e4_and_nonfinite(self):
        for k, scorer in ((57, C.predict), (30, M.representative_predictions)):
            with self.subTest(classes=k):
                raw, p0, readouts = synthetic(k)
                got = scorer(raw, p0, readouts, block=3)
                np.testing.assert_array_equal(got, [[5, 5, 6, 6], [1, 5, 1, 6], [2, 0, 2, 0]])
                raw[0, 0] = np.inf
                with self.assertRaisesRegex(RuntimeError, 'cannot score a nonfinite point'):
                    scorer(raw, p0, readouts)
                e2_only = scorer(raw, p0, C.Readouts(readouts.e2, {}, {}))
                np.testing.assert_array_equal(e2_only[:, 0], [5, 5])

    def test_scpp_score_then_expand_equals_expanding_features(self):
        raw, p0, readouts = synthetic(30)
        inverse = M.validate_inverse([2, 0, 3, 2, 1, 3, 0], 7, 4)
        represent = M.representative_predictions(raw, p0, readouts, block=3)
        mapped = M.expand_labels(represent, inverse)
        expected = M.representative_predictions(raw[inverse], p0[inverse], readouts, block=3)
        np.testing.assert_array_equal(mapped, expected)
        self.assertTrue(mapped.flags.c_contiguous)
        self.assertIs(M.expand_labels(represent, None), represent)
        for bad in ([0, 0, 1, 1], [0, 1, 2, 4], [-1, 1, 2, 3], [0., 1., 2., 3.]):
            with self.subTest(inverse=bad), self.assertRaises(RuntimeError):
                M.validate_inverse(bad, 4, 4)
        with self.assertRaisesRegex(RuntimeError, 'not original row order'):
            C.check_identity_axis(np.array([1, 0]), 2)

    def test_extra_heads_bind_scope_hash_and_append_without_changing_base(self):
        for ds, k in (('sc200', 57), ('scpp', 30)):
            raw, p0, pack = synthetic(k)
            scope = SimpleNamespace(readouts=pack, assets={}, ds=ds, classes=k, registration=2,
                                    name=f'hop3d_{ds}_k5_r2', checkpoint_sha='a' * 64,
                                    state_sha='b' * 64, support_seal_sha='c' * 64)
            meta = dict(dataset=M.DATASETS[ds][0], shot=5, registration=2, scope=scope.name,
                        encoder_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha,
                        support_seal_sha256=scope.support_seal_sha, branches=['e3__fixed', 'e5__fixed'],
                        class_order='frozen checkpoint native local indices [0,K)', support_only=True,
                        query_accessed=False)
            w, bias, valid, _, _ = pack.e2['synthetic']
            baseline = M.representative_predictions(raw, p0, pack)
            with tempfile.TemporaryDirectory() as tmp:
                def build(path, **changes):
                    actual = dict(meta, **changes)
                    np.savez(path, schema='hcis_fedfold_extra_readouts_v1', metadata=json.dumps(actual),
                             name=np.array(meta['branches']), W=np.stack((w, w)), bias=np.stack((bias, bias)),
                             class_valid=np.stack((valid, valid)), temperature=np.array([1., 1.]), alpha=np.array([1., 0.]))
                    return C.file_sha(path)

                folder = Path(tmp).resolve()
                good = folder / 'good.npz'
                digest = build(good)
                with self.assertRaisesRegex(RuntimeError, 'digest mismatch'):
                    M.add_extra_heads(scope, good, 'f' * 64)
                for i, changes in enumerate(({'registration': 3}, {'query_accessed': True},
                                             {'support_seal_sha256': 'd' * 64}, {'branches': meta['branches'][::-1]})):
                    bad = folder / f'bad{i}.npz'
                    checksum = build(bad, **changes)
                    with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                        M.add_extra_heads(scope, bad, checksum)
                M.add_extra_heads(scope, good, digest)
                self.assertEqual(scope.readouts.branches, pack.branches + ('e3__fixed', 'e5__fixed'))
                self.assertEqual(scope.assets[good], digest)
                result = M.representative_predictions(raw, p0, scope.readouts, block=3)
                np.testing.assert_array_equal(result[:-2], baseline)
                np.testing.assert_array_equal(result[-2], baseline[1])
                np.testing.assert_array_equal(result[-1], baseline[0])

    def test_other_dual_support_bundles(self):
        self.assertEqual(len(M.SCOPES), len(set(M.SCOPES)))
        self.assertEqual(len(M.SCOPES), 15)
        for r, (_, _, checkpoint, state, _, seal) in M.DUAL.items():
            name = f'dualteacher_sc200_k5_r{r}'
            with self.subTest(scope=name):
                pack, assets, identity = M.load_candidates(HERE, M.HOP_E4, name, 'sc200', 'dualteacher', r, checkpoint, state)
                self.assertEqual(len(assets), 4)
                self.assertEqual(identity['seal_sha256'], seal)
                self.assertEqual(tuple(pack.e2), M.E2_OTHER)
                self.assertEqual(tuple(pack.e4), C.E4_NAMES)
                self.assertEqual(len(pack.branches), 35)
                with self.assertRaisesRegex(RuntimeError, 'support identity changed'):
                    M.load_candidates(HERE, M.HOP_E4, name, 'sc200', 'dualteacher', r, C.CHECKPOINT_SHA, state)


class AlignedReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = load_local('query_multihead_dual_scpp_aligned')
        a = cls.a
        cls.spectral = tuple(f'{a.SPECTRAL}W_eps{e}_spectral_damping' for e in ('inf', '0p5', '1', '2', '5', '10'))
        cls.names = a.E3 + a.SITE_E5 + cls.spectral

    def scope(self, dataset='scpp'):
        a = self.a
        k = 30 if dataset == 'scpp' else 57
        _, _, shared = synthetic(k)
        head = shared.e2['synthetic']
        readouts = C.Readouts({name: head for name in M.E2_OTHER},
                              {name: shared.e4['pure'] for name in C.E4_NAMES}, {'base': 'a' * 64})
        model = 'dualteacher' if dataset == 'scpp' else 'hop3d'
        return SimpleNamespace(readouts=readouts, assets={}, ds=dataset, classes=k, registration=2,
                               name=f'{model}_{dataset}_k5_r2', checkpoint_sha='a' * 64,
                               state_sha='b' * 64, support_seal_sha='c' * 64)

    def publish(self, folder, scope, names=None, bias_index=None, mutate=None):
        a = self.a
        names = self.names if names is None else names
        meta = dict(dataset=a.M.DATASETS[scope.ds][0], shot=5, registration=scope.registration,
                    scope=scope.name, encoder_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha,
                    support_seal_sha256=scope.support_seal_sha,
                    class_order='frozen checkpoint native local indices [0,K)', support_only=True,
                    query_accessed=False, branches=list(names), branch_order_sha256=a.ordered_branch_sha256(names))
        if mutate is not None:
            mutate(meta)
        n, k = len(names), scope.classes
        w, bias = np.zeros((n, C.D, k), dtype='<f8'), np.zeros((n, k), dtype='<f8')
        for i, name in enumerate(names):
            cls = 10 + self.spectral.index(name) if name in self.spectral else 1
            w[i, 0, cls] = 4.0
        if bias_index is not None:
            bias[bias_index, 0] = 0.5
        path = folder / 'extra.npz'
        np.savez_compressed(path, schema=a.SCHEMA, metadata=json.dumps(meta), name=np.array(names), W=w,
                            bias=bias, class_valid=np.ones((n, k), dtype=bool),
                            temperature=np.ones(n, dtype='<f8'), alpha=np.ones(n, dtype='<f8'))
        return path, C.file_sha(path)

    def test_order_and_pure_spectral_zero_rows_on_both_dataset_axes(self):
        a = self.a
        names = self.spectral[:2] + a.E3 + a.SITE_E5 + self.spectral[2:] + (a.LOSO + 'synthetic',)
        for dataset in ('scpp', 'sc200'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                scope = self.scope(dataset)
                raw, p0, _ = synthetic(scope.classes)
                old, base = scope.readouts, a.M.representative_predictions
                base_labels = base(raw, p0, old, block=3)
                path, digest = self.publish(Path(tmp).resolve(), scope, names)
                a.add_aligned_extra_heads(scope, path, digest)
                self.assertIs(scope.readouts.e2, old.e2)
                self.assertIs(scope.readouts.e4, old.e4)
                self.assertEqual(scope.readouts.branches, old.branches + names)
                self.assertEqual(scope.assets[path], digest)
                actual = a.score_aligned(base, raw, p0, scope.readouts, block=3)
                self.assertEqual(actual.dtype, np.uint8)
                self.assertTrue(actual.flags.c_contiguous)
                np.testing.assert_array_equal(actual[:len(old.branches)], base_labels)
                for branch, row in zip(names, actual[len(old.branches):]):
                    if branch in self.spectral:
                        c = 10 + self.spectral.index(branch)
                        np.testing.assert_array_equal(row, [c, 0, c, 0])
                    else:
                        np.testing.assert_array_equal(row, [1, 5, 1, 6])

    def test_fails_closed_even_when_bad_pack_has_a_new_correct_file_hash(self):
        a, scope = self.a, self.scope()
        cases = (
            ('parent fit seal', None, None, lambda m: m.update(parent_fit_seal_sha256='malformed')),
            ('parent seal', None, None, lambda m: m.update(support_seal_sha256='e' * 64)),
            ('scope differs', None, None, lambda m: m.update(query_accessed=True)),
            ('order SHA-256', None, None, lambda m: m.update(branch_order_sha256='e' * 64)),
            ('order SHA-256', None, None, lambda m: m.pop('branch_order_sha256')),
            ('reordered', None, None, lambda m: m['branches'].reverse()),
            ('whitelist', self.names + ('e2__unapproved',), None, None),
            ('whitelist', self.names + ('e5__row__bad',), None, None),
            ('duplicate', self.names + (self.spectral[0],), None, None),
            ('fixed 16 E3', self.names[1:2] + self.names[:1] + self.names[2:], None, None),
            ('six spectral', self.names[:-1], None, None),
            ('must be pure', None, len(a.E3) + len(a.SITE_E5), None),
        )
        for reason, names, bias, change in cases:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                path, digest = self.publish(Path(tmp).resolve(), scope, names, bias, change)
                with self.assertRaisesRegex(RuntimeError, reason):
                    a.add_aligned_extra_heads(scope, path, digest)
                self.assertFalse(scope.assets)
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.publish(Path(tmp).resolve(), scope)
            with self.assertRaisesRegex(RuntimeError, 'digest mismatch'):
                a.add_aligned_extra_heads(scope, path, '0' * 64)

    def test_preflight_runs_first_and_only_extra_loading_is_replaced(self):
        a, scope = self.a, self.scope()
        with tempfile.TemporaryDirectory() as tmp:
            path, digest = self.publish(Path(tmp).resolve(), scope)
            args = SimpleNamespace(extra_heads=path, extra_heads_sha256=digest, e2_report='original E2',
                                   e4_summary='original E4', dual_support_sha256=scope.support_seal_sha)
            seen = []

            def base_preflight(original):
                self.assertIsNone(original.extra_heads)
                self.assertIsNone(original.extra_heads_sha256)
                self.assertEqual(original.e2_report, args.e2_report)
                self.assertEqual(original.e4_summary, args.e4_summary)
                self.assertEqual(original.dual_support_sha256, args.dual_support_sha256)
                self.assertFalse(scope.assets)
                return scope

            with mock.patch.object(a.DUAL, 'main', lambda: seen.append(a.DUAL.preflight(args))), \
                 mock.patch.object(a.DUAL, 'preflight', base_preflight):
                a.main()
                self.assertIs(a.DUAL.preflight, base_preflight)
            self.assertEqual(seen, [scope])
            self.assertEqual(tuple(scope.readouts.extra), self.names)
            self.assertEqual(scope.assets[path], digest)

    def test_128_branch_boundary_and_seal_order_hash(self):
        a, scope = self.a, self.scope()
        base = scope.readouts.branches
        loso = tuple(f'{a.LOSO}arm{i}' for i in range(128 - len(base) - len(self.names)))
        names = self.names + loso
        meta = lambda seq: {'branches': list(seq), 'branch_order_sha256': a.ordered_branch_sha256(seq)}
        self.assertEqual(a.validate_order(names, base, meta(names)), a.ordered_branch_sha256(names))
        overflow = names + (a.LOSO + 'overflow',)
        with self.assertRaisesRegex(RuntimeError, 'limit exceeds 128'):
            a.validate_order(overflow, base, meta(overflow))
        fit_seal = 'f' * 64
        with tempfile.TemporaryDirectory() as tmp:
            p, d = self.publish(Path(tmp).resolve(), scope, names, mutate=lambda m: m.update(parent_fit_seal_sha256=fit_seal))
            self.assertNotEqual(fit_seal, scope.support_seal_sha)
            a.add_aligned_extra_heads(scope, p, d)
        fake = SimpleNamespace(representative_predictions=a.M.representative_predictions,
                               write_set=lambda out, scope, rows, infer, final_meta: final_meta())
        base_write = fake.write_set
        with a.aligned_matrix_hooks(fake):
            seal = fake.write_set(None, scope, [], None, lambda: {'query_labels_read': False})
        self.assertIs(fake.write_set, base_write)
        self.assertEqual(seal['branch_order_sha256'], a.ordered_branch_sha256(base + names))
        self.assertEqual(seal['extra_branch_order_sha256'], a.ordered_branch_sha256(names))
        self.assertEqual(seal['parent_fit_seal_sha256'], fit_seal)
        self.assertFalse(seal['query_labels_read'])


class FutureDualScanNetPPTests(unittest.TestCase):
    def test_frozen_adapter_matches_support_producer_and_restores_globals(self):
        adapter = load_local('query_multihead_dual_scpp')
        support = load_local('support_dual_scpp')
        self.assertEqual(adapter.LEDGER_SHA, support.LEDGER_SHA)
        self.assertEqual(adapter.SUPPORT_PROTOCOL_SHA, support.MANIFEST_SHA)
        self.assertEqual(adapter.ADAPTER_SHA, support.CODE['scannetpp_raw/feature_io.py'])
        self.assertEqual(adapter.PINS, {r: pins[3:6] for r, pins in support.PINS.items()})
        old = adapter.M.PP_EXTRACTOR
        with adapter.source_environment():
            self.assertEqual(adapter.M.PP_EXTRACTOR, adapter.ADAPTER)
            self.assertEqual(adapter.M.HOP_LEDGER_SHA, adapter.LEDGER_SHA)
        self.assertEqual(adapter.M.PP_EXTRACTOR, old)

    def test_support_and_candidate_evidence_reject_other_banks(self):
        q = load_local('query_multihead_dual_scpp')
        key, r = 'scpp_k5_r1', 1
        state, plan, n = q.PINS[r]
        entry = dict(dataset='scpp', shot=5, regis=r, config_sha256='a' * 64,
                     checkpoint_sha256='b' * 64, support_sha256='c' * 64,
                     query_inventory_sha256=q.M.DATASETS['scpp'][-1], source_sha256={})
        inputs = dict(entry, key=key, manifest_sha256=q.SUPPORT_PROTOCOL_SHA,
                      ledger_sha256=q.LEDGER_SHA, plan_reference_sha256=plan)
        extra = dict(source_model=q.SOURCE, model_state_sha256=state, class_order='base_first',
                     class_names=[str(i) for i in range(30)], raw_class_ids=list(range(30)),
                     same_backbone=True, query_gt_loaded=False, query_data_read=False,
                     anchor_bank_read=False, source_model_update_count=0, geometry_count_report_sha256=q.REPORT_SHA)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()

            def publish(name, value):
                path = folder / name
                path.write_bytes(C.json_bytes(value))
                return path, C.file_sha(path)

            _, identity_sha = publish('identity.json', dict(inputs=inputs, model_state_sha256=state, seed=C.SEED))
            files = {p: 'd' * 64 for p in q.MEMBERS}
            files['identity.json'] = identity_sha
            seal, seal_sha = publish('seal.json', dict(schema_version=1, status='complete', stage='support',
                                                      key=key, seed=C.SEED, inputs=inputs, extra=extra, files=files))
            bank, bank_sha, _ = q.support_for(entry, key, r, seal, seal_sha)
            self.assertFalse((folder / 'bank.npz').exists(), 'query metadata check must not load training bank rows')
            with self.assertRaisesRegex(RuntimeError, 'wrong support bank'):
                q.support_for(dict(entry, checkpoint_sha256='e' * 64), key, r, seal, seal_sha)
            info = dict(bank, support_npz={'sha256': bank_sha}, support_rows=n, feature_dim=C.D, local_classes=30)
            meta = {k: bank[k] for k in ('dataset', 'shot', 'registration', 'encoder_sha256',
                                        'native_base_classes', 'source_model')}
            meta['class_order'] = 'frozen checkpoint native local indices [0,K)'
            e2_path, e4_path = folder / 'e2_heads.npz', folder / 'readouts.npz'
            count = len(q.M.E2_OTHER)
            np.savez(e2_path, schema='e2_readouts_v1', metadata=json.dumps(meta), name=np.array(q.M.E2_OTHER),
                     W=np.zeros((count, C.D, 30)), bias=np.zeros((count, 30)),
                     class_valid=np.ones((count, 30), dtype=bool), temperature=np.ones(count), alpha=np.ones(count))
            np.savez(e4_path, **{k: np.zeros((C.D, 30)) for k in C.E4_NAMES})
            p2, d2 = publish('e2.json', dict(schema='e2_room_topology_v1', input=info,
                           shape={'rows': n, 'features': C.D, 'classes': 30},
                           boundaries=dict(query_or_query_labels_read=False, cpu_only=True),
                           readouts=dict(file=e2_path.name, sha256=C.file_sha(e2_path),
                                         contract=meta, heads=list(q.M.E2_OTHER))))
            e4 = dict(schema='hcis_fedfold_e4_multi_support_v1', input=info, key=key, status='completed',
                      no_gpu=True, no_query_data=True, readout_npz_sha256=C.file_sha(e4_path),
                      privacy_scope=dict(query_accessed=False, noise_plan=dict(full_candidate_draw_index_predeclared=0)))
            p4, d4 = publish('e4.json', e4)
            h2, h4, assets = q.load_candidates(key, r, bank, bank_sha, p2, d2, p4, d4)
            self.assertEqual((len(h2), len(h4), len(assets)), (22, 12, 4))
            altered = dict(info, support_npz={'sha256': 'e' * 64})
            p4, d4 = publish('other_e4.json', dict(e4, input=altered))
            with self.assertRaisesRegex(RuntimeError, 'selected sealed support bank'):
                q.load_candidates(key, r, bank, bank_sha, p2, d2, p4, d4)


class BoundaryTests(unittest.TestCase):
    def test_only_geometry_and_selected_support_text_may_open(self):
        # Use absolute paths on both Windows and Linux without reading from either dataset.
        data = HERE / 'ScanNet200'
        root = data.with_name('ScanNetpp')
        support = root / 'scpp_regis_5_10.txt'
        with mock.patch.object(C, 'DATA', data):
            guard = M.ReadAudit(SimpleNamespace(data_root=root, support=support))
        coord = root / 'val/09c1414f1b/coord.npy'
        guard.current = {coord}
        guard('open', (str(support), 'r', 0))
        guard('open', (str(coord), 'r', 0))
        self.assertEqual(guard.opens, {coord: 1})
        for denied in (coord.with_name('segment.npy'), coord.with_name('feature.npy'),
                       support.with_name('scpp_regis_5_20.txt'), data / 'val/scene0011_00/coord.npy',
                       HERE / '.ssh/config'):
            with self.subTest(path=denied), self.assertRaises(RuntimeError):
                guard('open', (str(denied), 'r', 0))
        with self.assertRaisesRegex(RuntimeError, 'read-only'):
            guard('open', (str(coord), 'w', os.O_WRONLY | os.O_TRUNC))

    def test_matrix_seal_is_last_and_each_scene_releases_prior_array(self):
        self.exercise_matrix_output(None)

    def test_matrix_rejects_partial_or_changed_output(self):
        for failure in ('inference', 'truncation', 'axis'):
            with self.subTest(failure=failure):
                self.exercise_matrix_output(failure)

    def exercise_matrix_output(self, failure):
        rows = [{'scene': '09c1414f1b', 'points': 3}, {'scene': 'acd95847c5', 'points': 5}]
        _, _, readouts = synthetic(30)
        scope = SimpleNamespace(ds='scpp', name='hop3d_scpp_k5_r1', family='hop3d', registration=1, readouts=readouts)
        count = 3 if failure == 'axis' else 2
        dataset = ('ScanNet++', 30, M.DATASETS['scpp'][2], count, 8, 'test-only')
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(M.DATASETS, {'scpp': dataset}):
            out = Path(t).resolve() / 'out'
            prior = []

            def infer(row):
                self.assertFalse((out / 'prediction_seal.json').exists())
                if prior:
                    self.assertIsNone(prior[-1](), 'a previous scene array was retained')
                    if failure == 'inference':
                        raise RuntimeError('synthetic inference failure')
                    if failure == 'truncation':
                        with (out / 'predictions/09c1414f1b.bin').open('wb') as damaged:
                            damaged.write(b'broken')
                pred = np.repeat(np.array([[1], [2], [3]], dtype=np.uint8), row['points'], axis=1)
                prior.append(weakref.ref(pred))
                return pred, {'backbone_forwards': 2}

            def final_meta():
                self.assertFalse((out / 'prediction_seal.json').exists())
                return {'checkpoint_sha256': 'a' * 64, 'manifest_sha256': 'b' * 64}

            with contextlib.redirect_stdout(io.StringIO()):
                if failure:
                    with self.assertRaises(RuntimeError):
                        M.write_set(out, scope, rows, infer, final_meta)
                else:
                    M.write_set(out, scope, rows, infer, final_meta)
            if failure:
                self.assertFalse((out / 'prediction_seal.json').exists())
                return
            doc = json.loads((out / 'prediction_seal.json').read_bytes())
            self.assertEqual(doc['schema'], M.SCHEMA)
            self.assertEqual(doc['layout'], 'uint8 C-order B x N')
            self.assertFalse(doc['query_labels_read'])
            self.assertEqual(doc['total_points'], 8)
            self.assertEqual(doc['prediction_bytes'], 24)
            self.assertEqual(doc['axes_sha256'], C.sha(b'[["09c1414f1b",3],["acd95847c5",5]]'))
            for row in doc['rows']:
                buf = (out / 'predictions' / (row['scene'] + '.bin')).read_bytes()
                self.assertEqual(C.sha(buf), row['sha256'])
                self.assertEqual(buf, bytes([1]) * row['points'] + bytes([2]) * row['points'] + bytes([3]) * row['points'])

    def test_original_r1_does_not_seal_failed_run(self):
        rows = [{'scene': 'scene0001_01', 'points': 2}, {'scene': 'scene0002_01', 'points': 4}]
        branches = ('source_p0', 'e2__test')
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            out = Path(t).resolve() / 'out'

            def infer(row):
                if row['scene'] == rows[1]['scene']:
                    raise RuntimeError('synthetic r1 failure')
                return np.zeros((2, 2), dtype=np.uint8), {}

            with self.assertRaisesRegex(RuntimeError, 'synthetic r1 failure'):
                C.write_predictions(out, rows, branches, infer, dict)
            self.assertFalse((out / 'prediction_seal.json').exists())


if __name__ == '__main__':
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise SystemExit('invoke with Python -I -B')
    unittest.main(verbosity=2)
