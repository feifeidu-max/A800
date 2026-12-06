#!/usr/bin/env python3
"""Synthetic CPU-only tests; no real source model, queries, or targets."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location('confirmation_test_worker', HERE / 'run_scene.py')
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
OPS = ROOT / 'sparse_probability' / 'operators.py'
REFERENCE = ROOT / 'practical_adaptation' / 'evaluate_val.py'


def query(n=20, isolated=False):
    rng = np.random.default_rng(31)
    coord = np.zeros((n, 3), np.float32)
    coord[:, 0] = np.arange(n) * (2. if isolated else .07)
    feat = np.ones((n, 256), np.float32)
    feat[:, 1] = np.arange(n) * .02
    prob = rng.random((n, 57), dtype=np.float32)
    prob[:, 7] = 0
    prob /= prob.sum(axis=1, keepdims=True)
    return dict(point_id=np.arange(n, dtype=np.int64), coord=coord, feat=feat, prob=prob)


def fixture(root):
    root = Path(root)
    index = root / 'index.txt'
    names = ['scene%04d_00' % (1000 + i) for i in range(312)]
    index.write_text('\n'.join(names) + '\n', encoding='utf-8')
    index_sha = M.sha(index)
    support = ['scene%04d' % (3000 + i) for i in range(191)]
    scenes = []
    for name in names[:24]:
        geom = {key: dict(path='/synthetic/val/' + name + '/' + key + '.npy', sha256=M.json_sha([name, key]))
                for key in M.GEOMETRY}
        scenes.append(dict(scene=name, physical_room=name[:9], geometry=geom))
    plan = dict(schema_version=1, partition='validation_development', confirmation_role='disjoint_from_selection',
                split='val', source_seed=M.SEED, num_classes=57, num_base=12, data_root='/synthetic',
                official_index_path=str(index), official_index_sha256=index_sha, official_scene_count=312,
                selection_plan_sha256=M.SELECTION_PLAN_SHA, bank_manifest_sha256=M.BANK_MANIFEST_SHA,
                excluded_support_room_count=191, excluded_support_rooms=support,
                excluded_selection_rooms=list(M.SELECTION_ROOMS), excluded_locked_rooms=list(M.LOCKED_ROOMS),
                scenes=scenes, labels_read=False, selection_used_labels=False, selection_used_predictions=False)
    plan_path = root / 'plan.json'
    M.write_json(plan_path, plan)
    protocol = root / 'protocol.txt'
    protocol.write_text('synthetic protocol', encoding='utf-8')
    cache = root / 'cache'
    cache.mkdir()
    state = dict(fixture='unchanged')
    M.write_json(cache / 'runtime.json', dict(model_state_sha256=M.MODEL_SHA, source_seed=M.SEED,
                                             labels_read=False, initial=state))
    files = {'runtime.json': M.sha(cache / 'runtime.json')}
    records = []
    for item in scenes:
        scene = item['scene']
        folder = cache / 'scenes' / scene
        folder.mkdir(parents=True)
        q = query(4)
        M.write_npz(folder / 'query.npz', q)
        qsha = M.sha(folder / 'query.npz')
        qbytes = (folder / 'query.npz').stat().st_size
        seed = int(M.json_sha([M.SEED, 'val', scene])[:8], 16)
        geom = {key: item['geometry'][key]['sha256'] for key in M.GEOMETRY}
        commit = dict(status='committed', scene=scene, physical_room=scene[:9], split='val', query_sha256=qsha,
                      query_bytes=qbytes, points=4, seed=seed, source_seed=M.SEED, model_state_sha256=M.MODEL_SHA,
                      labels_read=False, query_gt_loaded=False, coord_bitwise_equal=True, rng_backend_before=state,
                      rng_backend_after=state, geometry_sha256_before=geom, geometry_sha256_after=geom,
                      extractor_checks=dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True,
                                            amp=False, scene_seed=seed, raw_points=4, min_point_visits=1,
                                            max_point_visits=1))
        M.write_json(folder / 'commit.json', commit)
        csha = M.sha(folder / 'commit.json')
        prefix = 'scenes/' + scene + '/'
        files[prefix + 'query.npz'] = qsha
        files[prefix + 'commit.json'] = csha
        records.append(dict(scene=scene, points=4, query_bytes=qbytes, query_sha256=qsha, commit_sha256=csha))
    identity = dict(plan_sha256=M.sha(plan_path), protocol_sha256=M.sha(protocol), worker_sha256='a' * 64,
                    extractor_sha256=M.EXTRACTOR_SHA, config_sha256=M.CONFIG_SHA, checkpoint_sha256=M.CHECKPOINT_SHA,
                    n7_helper_sha256=M.HELPER_SHA, registration_sha256=M.REGISTRATION_SHA,
                    source_sha256=M.SOURCE_SHA, model_state_sha256=M.MODEL_SHA, source_seed=M.SEED, split='val')
    seal = dict(schema_version=1, status='sealed', cache_kind='source_val_development', scene_count=24,
                scene_list=names[:24], scenes=records, files=files, input_identity=identity,
                input_identity_sha256=M.json_sha(identity), model_state_before=M.MODEL_SHA, model_state_after=M.MODEL_SHA,
                rng_backend_before=state, rng_backend_after=state, labels_read=False, query_gt_loaded=False,
                formal_eligible=False)
    M.write_json(cache / 'cache_seal.json', seal)
    args = M.parser().parse_args(['--cache-dir', str(cache), '--cache-seal-sha256', M.sha(cache / 'cache_seal.json'),
        '--scene-plan', str(plan_path), '--scene-plan-sha256', M.sha(plan_path), '--operators', str(OPS),
        '--operators-sha256', M.OPERATORS_SHA, '--protocol', str(protocol), '--protocol-sha256', M.sha(protocol),
        '--worker-sha256', M.sha(M.__file__), '--out-dir', str(root / 'out')])
    patches = dict(DATA_ROOT='/synthetic', INDEX_PATH=str(index), INDEX_SHA=index_sha,
                   SUPPORT_ROOMS_SHA=M.json_sha(sorted(support)))
    return args, plan, patches


class ConfirmationTests(unittest.TestCase):
    def test_plan_inventory_exclusions_and_selection_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan, patches = fixture(tmp)
            with mock.patch.multiple(M, **patches):
                self.assertEqual(len(M.validate_plan(plan)), 24)
                for field in ('excluded_support_rooms', 'excluded_selection_rooms', 'excluded_locked_rooms'):
                    bad = copy.deepcopy(plan)
                    bad[field][0] = bad['scenes'][0]['physical_room']
                    with self.assertRaises(ValueError):
                        M.validate_plan(bad)
                bad = copy.deepcopy(plan)
                bad['scenes'][0]['scene'] = 'scene1000_01'
                with self.assertRaises(ValueError): M.validate_plan(bad)
                bad = copy.deepcopy(plan)
                bad['scenes'].pop()
                with self.assertRaises(ValueError): M.validate_plan(bad)
                bad = copy.deepcopy(plan)
                bad['scenes'][0]['geometry']['normal']['path'] = '/tmp/other'
                with self.assertRaises(ValueError): M.validate_plan(bad)
                bad = copy.deepcopy(plan)
                bad['selection_used_predictions'] = True
                with self.assertRaises(ValueError): M.validate_plan(bad)

    def test_real_operator_three_branches_formula_and_zero_bytes(self):
        op = M.load_operators(OPS, M.OPERATORS_SHA)
        q = query()
        graph = op.build_graph(op.pool_geometry(q['coord'], q['feat']))
        before = M.fingerprint((q, graph))
        pred, sample, checks, costs = M.predict_graph(q, graph, op, lambda: None)
        np.testing.assert_array_equal(pred[0], q['prob'].argmax(1))
        self.assertEqual(pred.shape, (3, len(q['point_id'])))
        self.assertEqual(tuple(sample['branches']), M.BRANCHES)
        dense = op._matrix(graph)[0].toarray()
        node = op.pool_probability(q['prob'], graph['inverse'], graph['node_count'])
        current = node.copy()
        for step in range(1, 11):
            msg = dense @ current
            updated = node * np.exp(2 * msg)
            updated /= updated.sum(1, keepdims=True)
            updated[graph['isolated_mask']] = node[graph['isolated_mask']]
            current = updated
            if step in (1, 10):
                direct = q['prob'].astype(np.float64) * np.exp(2 * msg[graph['inverse']])
                direct /= direct.sum(1, keepdims=True)
                direct[graph['isolated_mask'][graph['inverse']]] = q['prob'][graph['isolated_mask'][graph['inverse']]]
                branch = 1 if step == 1 else 2
                np.testing.assert_allclose(sample['prob'][branch], direct[:16], rtol=0, atol=1e-10)
                np.testing.assert_array_equal(pred[branch], direct.argmax(1))
                self.assertEqual(float(sample['prob'][branch, :, 7].sum()), 0.)
                self.assertLessEqual(max(checks[M.BRANCHES[branch]]['errors'].values()), 1e-10)
                self.assertIn('propagate_seconds', costs[M.BRANCHES[branch]])
        self.assertEqual(before, M.fingerprint((q, graph)))
        isolated = query(6, isolated=True)
        empty_graph = op.build_graph(op.pool_geometry(isolated['coord'], isolated['feat']))
        empty_pred, _, empty_checks, _ = M.predict_graph(isolated, empty_graph, op, lambda: None)
        np.testing.assert_array_equal(empty_pred, np.tile(empty_pred[0], (3, 1)))
        self.assertTrue(empty_checks['zero_lambda_original_dtype_and_bytes'])
        self.assertTrue(empty_checks['zero_message_original_dtype_and_bytes'])
        self.assertTrue(empty_checks[M.BRANCHES[2]]['all_zero_message'])
        with self.assertRaises(ValueError): M.load_operators(OPS, '0' * 64)

    def test_complete_seal_is_evaluator_compatible_no_gt_and_lazy_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan, patches = fixture(tmp)
            out = Path(args.out_dir)
            out.mkdir()
            original_sha = M.sha
            hashed = []
            def tracked_sha(path):
                hashed.append(str(path))
                self.assertNotIn('segment200', str(path))
                return original_sha(path)
            with mock.patch.multiple(M, **patches), mock.patch.object(M, 'sha', side_effect=tracked_sha):
                M.verify_cache(args.cache_dir, args.cache_seal_sha256, plan['scenes'], args.scene_plan_sha256,
                               args.protocol_sha256, lambda: None)
                self.assertFalse(any(x.endswith('query.npz') for x in hashed))
                M.execute(args, out, time.monotonic())
            seal = M.verify_output(out, [row['scene'] for row in plan['scenes']])
            self.assertEqual(len(seal['scene_predictions']), 24)
            self.assertFalse(seal['query_labels_read'] or seal['query_gt_loaded'] or seal['formal_eligible'])
            self.assertFalse(any('graph_' in p.name for p in out.iterdir()))
            self.assertFalse(any('segment' in x for x in hashed))
            cost = M.read_json(out / 'cost.json')
            self.assertEqual(len(cost['scenes']), 24)
            self.assertFalse(cost['source_extraction_cost_included'])
            spec = importlib.util.spec_from_file_location('confirmation_reference', REFERENCE)
            ref = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ref)
            ref.SCENES = tuple(row['scene'] for row in plan['scenes'])
            ref.BRANCHES = M.BRANCHES
            with mock.patch.object(ref, 'read_target', side_effect=AssertionError('GT read')) as target:
                _, values = ref.verify_predictions(out, M.sha(out / 'prediction_seal.json'), args.scene_plan_sha256, plan)
            target.assert_not_called()
            self.assertEqual(len(values), 24)
            row = seal['scene_predictions'][0]
            with np.load(out / row['path'], allow_pickle=False) as z:
                self.assertEqual(set(z.files), {'scene', 'point_id', 'pred', 'branches'})
                np.testing.assert_array_equal(z['pred'][0], query(4)['prob'].argmax(1))
            (out / row['path']).write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'sealed output changed'):
                M.verify_output(out, [row['scene'] for row in plan['scenes']])

    def test_wrong_cache_protocol_or_commit_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan, patches = fixture(tmp)
            with mock.patch.multiple(M, **patches):
                with self.assertRaisesRegex(ValueError, 'source recipe'):
                    M.verify_cache(args.cache_dir, args.cache_seal_sha256, plan['scenes'], args.scene_plan_sha256,
                                   'f' * 64, lambda: None)
                path = Path(args.cache_dir) / 'scenes' / plan['scenes'][0]['scene'] / 'commit.json'
                path.write_text('{}', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'commit SHA'):
                    M.verify_cache(args.cache_dir, args.cache_seal_sha256, plan['scenes'], args.scene_plan_sha256,
                                   args.protocol_sha256, lambda: None)

    def test_fresh_output_and_hard_timeout_terminates_only_child(self):
        class FakeProcess:
            exitcode = None
            def __init__(self): self.alive = True; self.terminated = False
            def start(self): pass
            def join(self, timeout=None): pass
            def is_alive(self): return self.alive
            def terminate(self): self.terminated = True; self.alive = False
            def kill(self): raise AssertionError('unexpected kill')
        with tempfile.TemporaryDirectory() as tmp:
            args, _, _ = fixture(tmp)
            argv = []
            for name in ('cache_dir', 'cache_seal_sha256', 'scene_plan', 'scene_plan_sha256', 'operators',
                         'operators_sha256', 'protocol', 'protocol_sha256', 'worker_sha256', 'out_dir'):
                argv.extend(['--' + name.replace('_', '-'), str(getattr(args, name))])
            process = FakeProcess()
            context = mock.Mock()
            context.Process.return_value = process
            with mock.patch.object(M.multiprocessing, 'get_context', return_value=context), mock.patch.object(M, 'INNER', .01):
                self.assertEqual(M.main(argv), 2)
            self.assertTrue(process.terminated)
            summary = M.read_json(Path(args.out_dir) / 'summary.json')
            self.assertEqual(summary['status'], 'timeout')
            self.assertFalse(summary['completed'])
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                M.main(argv)


if __name__ == '__main__':
    unittest.main(verbosity=2)
