"""Synthetic-only 24-room expansion checks; no real queries, targets, or GPU."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


expand = load(HERE / 'run_expand.py', 'rgb_expand_test')
rgb = load(HERE / 'run_scene.py', 'rgb_expand_v1_test')
confirm = load(ROOT / 'sparse_confirmation' / 'run_scene.py', 'rgb_expand_confirmation_test')
ops = load(HERE / 'operators.py', 'rgb_expand_ops_test')
reference = load(ROOT / 'sparse_probability' / 'operators.py', 'rgb_expand_reference_test')
evaluator = load(ROOT / 'practical_adaptation' / 'evaluate_val.py', 'rgb_expand_eval_test')


def synthetic_query():
    coord = np.asarray([[0, 0, 0], [.01, 0, 0], [.12, 0, 0], [.23, 0, 0]], np.float32)
    feat = np.ones((4, 256), np.float32)
    feat[:, 1] = np.asarray([.1, .2, .4, .6], np.float32)
    prob = np.zeros((4, 57), np.float32)
    prob[:, 0] = [.8, .6, .2, .35]
    prob[:, 1] = 1 - prob[:, 0]
    return dict(point_id=np.arange(4, dtype=np.int64), coord=coord, feat=feat, prob=prob)


def fixture(root):
    root = Path(root)
    data_root = (root / 'data').as_posix()
    index = root / 'index.txt'
    names = ['scene%04d_00' % (1000 + i) for i in range(312)]
    index.write_text('\n'.join(names) + '\n', encoding='utf-8')
    support = ['scene%04d' % (3000 + i) for i in range(191)]
    q = synthetic_query()
    graph = reference.build_graph(reference.pool_geometry(q['coord'], q['feat']))
    old_pred, _, _, _ = confirm.predict_graph(q, graph, reference, lambda: None)
    cache_root, old_root = root / 'cache', root / 'old'
    cache_root.mkdir(); old_root.mkdir()
    state = dict(fixture='unchanged')
    rgb.write_json(cache_root / 'runtime.json', dict(model_state_sha256=confirm.MODEL_SHA, source_seed=confirm.SEED,
                                                      labels_read=False, initial=state))
    files = {'runtime.json': expand.sha(cache_root / 'runtime.json')}
    records, items, oldrows, oldfiles = [], [], [], {}
    for scene in names[:24]:
        geometry = {}
        folder = Path(data_root) / 'val' / scene
        folder.mkdir(parents=True)
        color_path = folder / 'color.npy'
        np.save(color_path, np.asarray([[0, 0, 0], [20, 0, 0], [200, 0, 0], [255, 255, 255]], np.uint8))
        for key in confirm.GEOMETRY:
            path = (folder / (key + '.npy')).as_posix()
            geometry[key] = dict(path=path, sha256=expand.sha(color_path) if key == 'color' else rgb.json_sha([scene, key]))
        item = dict(scene=scene, physical_room=scene[:9], geometry=geometry)
        items.append(item)
        qdir = cache_root / 'scenes' / scene
        qdir.mkdir(parents=True)
        rgb.write_npz(qdir / 'query.npz', **q)
        query_sha = expand.sha(qdir / 'query.npz')
        query_bytes = (qdir / 'query.npz').stat().st_size
        scene_seed = int(rgb.json_sha([confirm.SEED, 'val', scene])[:8], 16)
        geom_sha = {key: geometry[key]['sha256'] for key in confirm.GEOMETRY}
        commit = dict(status='committed', scene=scene, physical_room=scene[:9], split='val', query_sha256=query_sha,
                      query_bytes=query_bytes, points=4, seed=scene_seed, source_seed=confirm.SEED,
                      model_state_sha256=confirm.MODEL_SHA, labels_read=False, query_gt_loaded=False,
                      coord_bitwise_equal=True, rng_backend_before=state, rng_backend_after=state,
                      geometry_sha256_before=geom_sha, geometry_sha256_after=geom_sha,
                      extractor_checks=dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True,
                                            amp=False, scene_seed=scene_seed, raw_points=4,
                                            min_point_visits=1, max_point_visits=1))
        rgb.write_json(qdir / 'commit.json', commit)
        commit_sha = expand.sha(qdir / 'commit.json')
        prefix = 'scenes/' + scene + '/'
        files[prefix + 'query.npz'] = query_sha
        files[prefix + 'commit.json'] = commit_sha
        records.append(dict(scene=scene, points=4, query_bytes=query_bytes,
                            query_sha256=query_sha, commit_sha256=commit_sha))
        name = 'predictions_' + scene + '.npz'
        rgb.write_npz(old_root / name, scene=np.asarray(scene), point_id=q['point_id'], pred=old_pred,
                      branches=np.asarray(expand.OLD_BRANCHES))
        digest = expand.sha(old_root / name)
        oldfiles[name] = digest
        oldrows.append(dict(scene=scene, path=name, n_points=4, sha256=digest))
    plan = dict(schema_version=1, partition='validation_development', confirmation_role='disjoint_from_selection',
                split='val', source_seed=confirm.SEED, num_classes=57, num_base=12, data_root=data_root,
                official_index_path=index.as_posix(), official_index_sha256=expand.sha(index), official_scene_count=312,
                selection_plan_sha256=confirm.SELECTION_PLAN_SHA, bank_manifest_sha256=confirm.BANK_MANIFEST_SHA,
                excluded_support_room_count=191, excluded_support_rooms=support,
                excluded_selection_rooms=list(confirm.SELECTION_ROOMS), excluded_locked_rooms=list(confirm.LOCKED_ROOMS),
                scenes=items, labels_read=False, selection_used_labels=False, selection_used_predictions=False)
    plan_path = root / 'plan.json'
    rgb.write_json(plan_path, plan)
    plan_sha = expand.sha(plan_path)
    identity = dict(plan_sha256=plan_sha, protocol_sha256=expand.OLD_PROTOCOL_SHA, worker_sha256='a' * 64,
                    extractor_sha256=confirm.EXTRACTOR_SHA, config_sha256=confirm.CONFIG_SHA,
                    checkpoint_sha256=confirm.CHECKPOINT_SHA, n7_helper_sha256=confirm.HELPER_SHA,
                    registration_sha256=confirm.REGISTRATION_SHA, source_sha256=confirm.SOURCE_SHA,
                    model_state_sha256=confirm.MODEL_SHA, source_seed=confirm.SEED, split='val')
    cache = dict(schema_version=1, status='sealed', cache_kind='source_val_development', scene_count=24,
                 scene_list=names[:24], scenes=records, files=files, input_identity=identity,
                 input_identity_sha256=rgb.json_sha(identity), model_state_before=confirm.MODEL_SHA,
                 model_state_after=confirm.MODEL_SHA, rng_backend_before=state, rng_backend_after=state,
                 labels_read=False, query_gt_loaded=False, formal_eligible=False)
    rgb.write_json(cache_root / 'cache_seal.json', cache)
    cache_sha = expand.sha(cache_root / 'cache_seal.json')
    seal = dict(schema_version=1, status='sealed', branches=list(expand.OLD_BRANCHES),
                inputs=dict(scene_plan=plan_sha, cache=cache_sha, operators=expand.REFERENCE_SHA,
                            protocol=expand.OLD_PROTOCOL_SHA, worker=expand.CONFIRM_RUN_SHA),
                files=oldfiles, scene_predictions=oldrows, query_labels_read=False, query_targets_read=False,
                query_gt_loaded=False, evaluation_performed=False, formal_eligible=False, fit_count=0,
                source_seed=20261106)
    rgb.write_json(old_root / 'prediction_seal.json', seal)
    protocol = root / 'protocol.txt'
    protocol.write_text('synthetic frozen protocol', encoding='utf-8')
    options = dict(source_cache_dir=cache_root, source_cache_seal_sha256=cache_sha,
                   graph_prediction_dir=old_root, graph_prediction_seal_sha256=expand.sha(old_root / 'prediction_seal.json'),
                   scene_plan=plan_path, scene_plan_sha256=plan_sha, operators=HERE / 'operators.py',
                   operators_sha256=expand.RGB_OP_SHA, reference_operators=ROOT / 'sparse_probability' / 'operators.py',
                   reference_operators_sha256=expand.REFERENCE_SHA, protocol=protocol, protocol_sha256=expand.sha(protocol),
                   worker_sha256=expand.sha(HERE / 'run_expand.py'), out_dir=root / 'out')
    argv = [element for key, value in options.items() for element in ('--' + key.replace('_', '-'), str(value))]
    patches = dict(SCENES=tuple(names[:24]), PLAN_SHA=plan_sha, CACHE_SHA=cache_sha,
                   OLD_PRED_SHA=options['graph_prediction_seal_sha256'], RGB_RUN_PATH=HERE / 'run_scene.py',
                   CONFIRM_RUN_PATH=ROOT / 'sparse_confirmation' / 'run_scene.py')
    confirmation_patches = dict(DATA_ROOT=data_root, INDEX_PATH=index.as_posix(), INDEX_SHA=expand.sha(index),
                                SUPPORT_ROOMS_SHA=rgb.json_sha(sorted(support)))
    return plan, cache, seal, options, argv, patches, confirmation_patches, q, graph


def configure(stack, patches, confirmation_patches):
    stack.enter_context(mock.patch.multiple(expand, **patches))
    stack.enter_context(mock.patch.multiple(confirm, **confirmation_patches))
    def fake_load(path, expected, name):
        if expected == expand.RGB_RUN_SHA:
            return rgb
        if expected == expand.CONFIRM_RUN_SHA:
            return confirm
        raise AssertionError('unexpected reference')
    stack.enter_context(mock.patch.object(expand, 'load_module', side_effect=fake_load))


class ExpansionTest(unittest.TestCase):
    def test_plan_exclusions_and_reference_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, _, _, options, _, patches, conf_patches, _, _ = fixture(tmp)
            self.assertEqual(expand.sha(HERE / 'run_scene.py'), expand.RGB_RUN_SHA)
            self.assertEqual(expand.sha(ROOT / 'sparse_confirmation' / 'run_scene.py'), expand.CONFIRM_RUN_SHA)
            with ExitStack() as stack:
                configure(stack, patches, conf_patches)
                self.assertEqual(len(expand.validate_plan(options['scene_plan'], patches['PLAN_SHA'], rgb, confirm)['scenes']), 24)
                for key in ('excluded_support_rooms', 'excluded_selection_rooms', 'excluded_locked_rooms'):
                    bad = copy.deepcopy(plan)
                    bad[key][0] = plan['scenes'][0]['physical_room']
                    with self.assertRaises(ValueError):
                        confirm.validate_plan(bad)
                bad = copy.deepcopy(plan)
                bad['scenes'][0], bad['scenes'][1] = bad['scenes'][1], bad['scenes'][0]
                with self.assertRaises(ValueError):
                    confirm.validate_plan(bad)

    def test_old_real_three_branch_schema_and_exact_parity(self):
        q = synthetic_query()
        graph = reference.build_graph(reference.pool_geometry(q['coord'], q['feat']))
        old_pred, _, _, _ = confirm.predict_graph(q, graph, reference, lambda: None)
        old = dict(scene=np.asarray('scene1000_00'), point_id=q['point_id'].copy(), pred=old_pred.copy(),
                   branches=np.asarray(expand.OLD_BRANCHES))
        color = np.zeros((len(q['point_id']), 3), np.uint8)
        pred, sample, checks, _ = expand.predict_scene('scene1000_00', q, old, graph, color, ops, reference, rgb)
        np.testing.assert_array_equal(pred[0], old_pred[0])
        np.testing.assert_array_equal(pred[1], old_pred[2])
        self.assertTrue(checks['ungated_matches_old_index_2'])
        self.assertEqual(len(sample['source_prob']), len(q['point_id']))
        for idx in (0, 2):
            bad = {key: value.copy() for key, value in old.items()}
            bad['pred'][idx, 0] = (bad['pred'][idx, 0] + 1) % 57
            with self.assertRaisesRegex(ValueError, 'differs'):
                expand.predict_scene('scene1000_00', q, bad, graph, color, ops, reference, rgb)
        bad = {key: value.copy() for key, value in old.items()}
        bad['branches'][2] = 'incorrect'
        with self.assertRaisesRegex(ValueError, 'schema'):
            expand.predict_scene('scene1000_00', q, bad, graph, color, ops, reference, rgb)

    def test_full_synthetic_main_seal_and_no_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, _, _, options, argv, patches, conf_patches, _, _ = fixture(tmp)
            original_load = np.load
            paths = []
            def no_gt(path, *args, **kwargs):
                paths.append(str(path))
                self.assertNotIn('segment', str(path).lower())
                return original_load(path, *args, **kwargs)
            with ExitStack() as stack:
                configure(stack, patches, conf_patches)
                stack.enter_context(mock.patch.object(np, 'load', side_effect=no_gt))
                self.assertEqual(expand.main(argv), 0)
                output = Path(options['out_dir'])
                seal = expand.verify_output(output, rgb)
                self.assertEqual(len(seal['scene_predictions']), 24)
                self.assertEqual(seal['inputs']['worker'], expand.sha(HERE / 'run_expand.py'))
                self.assertEqual(seal['inputs']['rgb_reference_worker'], expand.RGB_RUN_SHA)
                self.assertEqual(seal['inputs']['confirmation_reference_worker'], expand.CONFIRM_RUN_SHA)
                self.assertFalse(seal['blind_test'])
                self.assertTrue(seal['historical_validation_exposure'])
                self.assertFalse(seal['query_labels_read'])
                summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
                self.assertEqual((summary['completed'], summary['scene_count'], summary['fit_count']), (True, 24, 0))
                self.assertEqual(summary['prediction_seal_sha256'], expand.sha(output / 'prediction_seal.json'))
                progress = json.loads((output / 'progress.json').read_text(encoding='utf-8'))
                self.assertEqual((progress['index'], progress['total']), (24, 24))
                cost = json.loads((output / 'cost.json').read_text(encoding='utf-8'))
                self.assertEqual(len(cost['scenes']), 24)
                self.assertTrue(cost['graph_rebuilt'])
                self.assertIn('graph_build_seconds', cost['scenes'][0])
                self.assertFalse(any(p.name.startswith('graph_') for p in output.iterdir()))
                evaluator.SCENES = patches['SCENES']
                evaluator.BRANCHES = expand.BRANCHES
                with mock.patch.object(evaluator, 'read_target', side_effect=AssertionError('GT read')):
                    _, values = evaluator.verify_predictions(output, summary['prediction_seal_sha256'], patches['PLAN_SHA'], plan)
                self.assertEqual(len(values), 24)
                self.assertFalse(any('segment' in path.lower() for path in paths))
                with self.assertRaisesRegex(ValueError, 'fresh output'):
                    expand.main(argv)
                row = seal['scene_predictions'][0]
                (output / row['path']).write_bytes(b'tamper')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    expand.verify_output(output, rgb)

    def test_cache_and_prediction_metadata_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, cache, seal, options, _, patches, conf_patches, _, _ = fixture(tmp)
            with ExitStack() as stack:
                configure(stack, patches, conf_patches)
                expand.verify_cache(options['source_cache_dir'], patches['CACHE_SHA'], plan, confirm, lambda: None)
                expand.verify_old_predictions(options['graph_prediction_dir'], patches['OLD_PRED_SHA'], plan, cache, rgb)
                with self.assertRaisesRegex(ValueError, 'fixed 24-scene source cache'):
                    expand.verify_cache(options['source_cache_dir'], '0' * 64, plan, confirm, lambda: None)
                seal['inputs']['protocol'] = '0' * 64
                path = options['graph_prediction_dir'] / 'prediction_seal.json'
                path.unlink()
                rgb.write_json(path, seal)
                with mock.patch.object(expand, 'OLD_PRED_SHA', expand.sha(path)):
                    with self.assertRaisesRegex(ValueError, 'identity'):
                        expand.verify_old_predictions(options['graph_prediction_dir'], expand.sha(path), plan, cache, rgb)

    def test_perturbed_old_predictions_fail_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, cache, seal, options, _, patches, conf_patches, _, _ = fixture(tmp)
            path = options['graph_prediction_dir'] / seal['scene_predictions'][0]['path']
            with np.load(path, allow_pickle=False) as data:
                old = {key: data[key] for key in data.files}
            old['pred'][2, 0] = (old['pred'][2, 0] + 1) % 57
            path.unlink()
            rgb.write_npz(path, **old)
            digest = expand.sha(path)
            seal['scene_predictions'][0]['sha256'] = digest
            seal['files'][path.name] = digest
            out = Path(options['out_dir'])
            out.mkdir()
            args = rgb.parser().parse_args([element for key, value in options.items()
                                            for element in ('--' + key.replace('_', '-'), str(value))])
            with ExitStack() as stack:
                configure(stack, patches, conf_patches)
                with self.assertRaisesRegex(ValueError, 'old index 2'):
                    expand.scene_loop(out, plan, cache, seal, args, rgb, confirm, ops, reference, lambda: None)
            self.assertFalse((out / 'prediction_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
