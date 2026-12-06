"""Synthetic-only tests for the 24-room RGB-gate evaluator."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'practical_adaptation' / 'evaluate_val.py'
FEATURE_IO = HERE.parent / 'joint_inference' / 'feature_io.py'
PLAN = HERE.parent / '实验记录' / '20261107_sparse_confirmation' / 'scene_plan.json'
spec = importlib.util.spec_from_file_location('_bilateral_expand_evaluation_test', HERE / 'evaluate_expand.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def build(root, ref):
    data_root, pred_dir = root / 'data', root / 'predictions'
    pred_dir.mkdir()
    extractor = ref.load_extractor(FEATURE_IO, ref.EXTRACTOR_SHA)
    ids = np.arange(6, dtype=np.int64)
    raw = np.asarray([extractor.RAW_CLASS_IDS[i] for i in (0, 0, 1, 12, 12, 13)], np.int32)
    pred = np.asarray([[0, 0, 1, 13, 12, 0],
                       [0, 12, 1, 12, 12, 13],
                       [0, 0, 1, 12, 12, 13]], dtype=np.uint8)
    files, rows, plan_rows = {}, [], []
    for scene in evaluator.SCENES:
        directory = data_root / 'val' / scene
        directory.mkdir(parents=True)
        np.save(directory / 'segment200.npy', raw)
        plan_rows.append(dict(scene=scene, physical_room=scene[:9]))
        name = 'predictions_' + scene + '.npz'
        np.savez(pred_dir / name, scene=np.asarray(scene), point_id=ids, pred=pred,
                 branches=np.asarray(evaluator.BRANCHES))
        files[name] = evaluator.sha(pred_dir / name)
        rows.append(dict(scene=scene, n_points=len(ids), path=name, sha256=files[name]))
    (pred_dir / 'checks.json').write_text('synthetic checks', encoding='utf-8')
    files['checks.json'] = evaluator.sha(pred_dir / 'checks.json')
    plan = root / 'plan.json'
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=20261106,
                     num_classes=57, num_base=12, data_root=str(data_root.resolve()), scenes=plan_rows,
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False))
    protocol = root / 'protocol.txt'
    protocol.write_text('synthetic fixed expansion protocol', encoding='utf-8')
    seal = pred_dir / 'prediction_seal.json'
    write(seal, dict(schema_version=1, status='sealed', branches=list(evaluator.BRANCHES),
                     inputs=dict(scene_plan=evaluator.sha(plan), source_cache=evaluator.SOURCE_CACHE_SHA,
                                 graph_predictions=evaluator.GRAPH_PREDICTIONS_SHA, operators=evaluator.OPERATORS_SHA,
                                 reference_operators=evaluator.REFERENCE_OPERATORS_SHA,
                                 protocol=evaluator.sha(protocol), worker='b' * 64),
                     files=files, scene_predictions=rows, query_labels_read=False,
                     query_targets_read=False, evaluation_performed=False))
    summary = pred_dir / 'summary.json'
    write(summary, dict(status='completed', completed=True, scene_count=24, fit_count=0,
                        query_labels_read=False, prediction_seal_sha256=evaluator.sha(seal)))
    return dict(data_root=data_root, pred_dir=pred_dir, plan=plan, seal=seal, summary=summary,
                protocol=protocol, rows=rows, ids=ids, pred=pred)


def argv(data, out):
    values = dict(prediction_dir=data['pred_dir'], prediction_seal_sha256=evaluator.sha(data['seal']),
                  scene_plan=data['plan'], scene_plan_sha256=evaluator.sha(data['plan']), data_root=data['data_root'],
                  extractor=FEATURE_IO, extractor_sha256=evaluator.sha(FEATURE_IO), protocol=data['protocol'],
                  protocol_sha256=evaluator.sha(data['protocol']), worker_sha256=evaluator.sha(evaluator.__file__),
                  out_dir=out, reference_evaluator=REFERENCE, reference_evaluator_sha256=evaluator.sha(REFERENCE))
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


def update_seal(data, seal):
    write(data['seal'], seal)
    summary = json.loads(data['summary'].read_text(encoding='utf-8'))
    summary['prediction_seal_sha256'] = evaluator.sha(data['seal'])
    write(data['summary'], summary)


def patches(data, ref, base):
    return mock.patch.multiple(evaluator, PLAN_SHA=evaluator.sha(data['plan']),
                               load_base=mock.DEFAULT, load_reference=mock.DEFAULT), mock.patch.multiple(
                                   ref, PLAN_SHA=evaluator.sha(data['plan']), DATA_ROOT=str(data['data_root']))


class BilateralExpandEvaluatorTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(evaluator, 'BASE_EVALUATOR_PATH', HERE / 'evaluate.py')
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_fixed_24_scene_inventory_and_reference(self):
        base = evaluator.load_base()
        ref = evaluator.load_reference(base, REFERENCE, evaluator.REFERENCE_SHA)
        self.assertEqual(evaluator.sha(PLAN), evaluator.PLAN_SHA)
        plan = json.loads(PLAN.read_text(encoding='utf-8'))
        self.assertEqual(tuple(row['scene'] for row in plan['scenes']), evaluator.SCENES)
        self.assertEqual((len(ref.SCENES), ref.PLAN_SHA, ref.BRANCHES, ref.CLASSES, ref.BASE),
                         (24, evaluator.PLAN_SHA, evaluator.BRANCHES, 57, 12))
        self.assertEqual(len(base.parser()._actions) - 1, 13)
        self.assertEqual(base.comparison_indices(2), {'vs_source': 0, 'vs_ungated': 1})
        with self.assertRaisesRegex(ValueError, 'reference evaluator SHA'):
            evaluator.load_reference(base, REFERENCE, 'f' * 64)
        with mock.patch.object(evaluator, 'BASE_EVALUATOR_SHA', 'f' * 64):
            with self.assertRaisesRegex(ValueError, 'base evaluator SHA'):
                evaluator.load_base()

    def test_full_24_scene_run_checks_seal_before_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = evaluator.load_base()
            ref = evaluator.load_reference(base, REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref)
            out = root / 'evaluation'
            loaded, rechecked = [], []
            real_load, real_target, real_verify = ref.np.load, ref.read_target, base.verify_sealed_files
            def track(path, *args, **kwargs):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def verify(*args):
                self.assertEqual(len(loaded), 24)
                real_verify(*args)
                rechecked.append(True)
            def target(*args):
                self.assertEqual(len(loaded), 24)
                self.assertTrue(rechecked)
                return real_target(*args)
            ep, rp = patches(data, ref, base)
            with ep as current, rp, mock.patch.object(ref, 'read_target', side_effect=target) as access, \
                 mock.patch.object(ref.np, 'load', side_effect=track), \
                 mock.patch.object(base, 'verify_sealed_files', side_effect=verify):
                current['load_base'].return_value = base
                current['load_reference'].return_value = ref
                self.assertEqual(evaluator.main(argv(data, out)), 0)
            self.assertEqual(access.call_count, 24)
            self.assertEqual(len(rechecked), 2)
            result = ref.read_json(out / 'evaluation.json')
            summary = ref.read_json(out / 'summary.json')
            self.assertTrue(summary['completed'])
            self.assertEqual(summary['scene_count'], 24)
            self.assertEqual(result['stage'], 'bilateral_rgb_gate_dev24')
            self.assertTrue(result['historical_validation_exposure'])
            self.assertFalse(result['formal_eligible'])
            self.assertFalse(result['auto_select_branch'])
            self.assertEqual((result['fit_count'], result['source_seed'], result['residual_feature_seeds']),
                             (0, 20261106, []))
            self.assertEqual(result['protocol_sha256'], evaluator.sha(data['protocol']))
            self.assertEqual(result['base_evaluator_sha256'], evaluator.BASE_EVALUATOR_SHA)
            self.assertEqual(len(result['per_scene']), 24)
            for scene in evaluator.SCENES:
                arms = result['per_scene'][scene]['branches']
                self.assertEqual(list(arms), list(evaluator.BRANCHES))
                for branch in evaluator.BRANCHES:
                    self.assertEqual(arms[branch]['comparisons']['vs_source']['reference_branch'], 'source')
                self.assertEqual(arms['rgb_gate_l2_t10']['comparisons']['vs_ungated']['reference_branch'],
                                 'ungated_l2_t10')
            for branch in evaluator.BRANCHES:
                self.assertEqual(result['aggregate'][branch]['comparisons']['vs_source']['reference_branch'], 'source')
            self.assertEqual(result['aggregate']['rgb_gate_l2_t10']['comparisons']['vs_ungated']
                             ['transition']['corrected'], 24)
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (24, 3, 57, 57))
                self.assertEqual(z['confusion'].shape, (3, 57, 57))
                np.testing.assert_array_equal(z['confusion'], z['scene_confusion'].sum(axis=0))
            for name, digest in ref.read_json(out / 'evaluation_seal.json')['files'].items():
                self.assertEqual(evaluator.sha(out / name), digest)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                evaluator.main(argv(data, out))

    def test_expansion_provenance_mismatch_rejected_before_target(self):
        for field in ('scene_plan', 'source_cache', 'graph_predictions', 'operators', 'reference_operators', 'protocol'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                base = evaluator.load_base()
                ref = evaluator.load_reference(base, REFERENCE, evaluator.REFERENCE_SHA)
                data = build(root, ref)
                seal = ref.read_json(data['seal'])
                seal['inputs'][field] = 'f' * 64
                update_seal(data, seal)
                ep, rp = patches(data, ref, base)
                with ep as current, rp, mock.patch.object(ref, 'read_target') as access:
                    current['load_base'].return_value = base
                    current['load_reference'].return_value = ref
                    self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
                access.assert_not_called()
                self.assertFalse((root / 'failed' / 'evaluation_seal.json').exists())
                self.assertFalse(ref.read_json(root / 'failed' / 'summary.json')['completed'])

    def test_missing_last_prediction_and_summary_count_rejected(self):
        for problem in ('missing_scene', 'summary_count', 'point_order'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                base = evaluator.load_base()
                ref = evaluator.load_reference(base, REFERENCE, evaluator.REFERENCE_SHA)
                data = build(root, ref)
                if problem == 'summary_count':
                    summary = ref.read_json(data['summary'])
                    summary['scene_count'] = 12
                    write(data['summary'], summary)
                else:
                    seal = ref.read_json(data['seal'])
                    if problem == 'missing_scene':
                        seal['scene_predictions'].pop()
                    else:
                        name = data['rows'][-1]['path']
                        np.savez(data['pred_dir'] / name, scene=np.asarray(evaluator.SCENES[-1]),
                                 point_id=data['ids'][::-1], pred=data['pred'],
                                 branches=np.asarray(evaluator.BRANCHES))
                        digest = evaluator.sha(data['pred_dir'] / name)
                        seal['files'][name] = digest
                        seal['scene_predictions'][-1]['sha256'] = digest
                    update_seal(data, seal)
                ep, rp = patches(data, ref, base)
                with ep as current, rp, mock.patch.object(ref, 'read_target') as access:
                    current['load_base'].return_value = base
                    current['load_reference'].return_value = ref
                    self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
                access.assert_not_called()
                self.assertFalse((root / 'failed' / 'evaluation_seal.json').exists())

    def test_recheck_all_members_after_24_predictions_before_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = evaluator.load_base()
            ref = evaluator.load_reference(base, REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref)
            loaded = []
            real_load, real_verify = ref.np.load, base.verify_sealed_files
            def track(path, *args, **kwargs):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def tamper(*args):
                self.assertEqual(len(loaded), 24)
                (data['pred_dir'] / 'checks.json').write_text('changed', encoding='utf-8')
                return real_verify(*args)
            ep, rp = patches(data, ref, base)
            with ep as current, rp, mock.patch.object(ref, 'read_target') as access, \
                 mock.patch.object(ref.np, 'load', side_effect=track), \
                 mock.patch.object(base, 'verify_sealed_files', side_effect=tamper):
                current['load_base'].return_value = base
                current['load_reference'].return_value = ref
                self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
            access.assert_not_called()
            summary = ref.read_json(root / 'failed' / 'summary.json')
            self.assertIn('sealed prediction changed', summary['error']['message'])
            self.assertFalse((root / 'failed' / 'evaluation_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
