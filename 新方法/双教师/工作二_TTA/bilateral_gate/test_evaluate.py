"""Synthetic-only tests for sealed three-branch RGB-gate evaluation."""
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
spec = importlib.util.spec_from_file_location('_bilateral_gate_evaluation_test', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def build(root, ref):
    data_root, pred_dir = root / 'data', root / 'predictions'
    pred_dir.mkdir()
    extractor = ref.load_extractor(FEATURE_IO, ref.EXTRACTOR_SHA)
    ids = np.arange(8, dtype=np.int64)
    unused = next(i for i in range(200) if i not in extractor.RAW_CLASS_IDS)
    raw = np.asarray([extractor.RAW_CLASS_IDS[i] for i in (0, 0, 1, 12, 12, 13)] + [unused, -1], np.int32)
    pred = np.asarray([[0, 0, 1, 13, 12, 0, 7, 8],
                       [0, 12, 1, 12, 12, 13, 7, 8],
                       [0, 0, 1, 12, 12, 13, 7, 8]], dtype=np.uint8)
    files, rows, plan_rows = {}, [], []
    for scene in ref.SCENES:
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
    protocol.write_text('synthetic fixed protocol', encoding='utf-8')
    seal = pred_dir / 'prediction_seal.json'
    write(seal, dict(schema_version=1, status='sealed', branches=list(evaluator.BRANCHES),
                     inputs=dict(scene_plan=evaluator.sha(plan), source_cache=evaluator.SOURCE_CACHE_SHA,
                                 graph_predictions=evaluator.GRAPH_PREDICTIONS_SHA, operators='a' * 64,
                                 reference_operators=evaluator.REFERENCE_OPERATORS_SHA,
                                 protocol=evaluator.sha(protocol), worker='b' * 64),
                     files=files, scene_predictions=rows, query_labels_read=False,
                     query_targets_read=False, evaluation_performed=False))
    summary = pred_dir / 'summary.json'
    write(summary, dict(status='completed', completed=True, scene_count=12, fit_count=0,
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


def patches(data, ref):
    return mock.patch.multiple(evaluator, PLAN_SHA=evaluator.sha(data['plan']),
                               PROTOCOL_SHA=evaluator.sha(data['protocol']),
                               load_reference=mock.DEFAULT), mock.patch.multiple(
                                   ref, PLAN_SHA=evaluator.sha(data['plan']), DATA_ROOT=str(data['data_root']))


class BilateralEvaluatorTests(unittest.TestCase):
    def test_branches_comparisons_and_reference(self):
        self.assertEqual(evaluator.BRANCHES, ('source', 'ungated_l2_t10', 'rgb_gate_l2_t10'))
        self.assertEqual(evaluator.comparison_indices(0), {'vs_source': 0})
        self.assertEqual(evaluator.comparison_indices(1), {'vs_source': 0})
        self.assertEqual(evaluator.comparison_indices(2), {'vs_source': 0, 'vs_ungated': 1})
        for index in (-1, 3, True):
            with self.assertRaisesRegex(ValueError, 'index'):
                evaluator.comparison_indices(index)
        ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
        self.assertEqual(ref.BRANCHES, evaluator.BRANCHES)
        self.assertEqual((ref.PLAN_SHA, ref.CLASSES, ref.BASE), (evaluator.PLAN_SHA, 57, 12))
        with self.assertRaisesRegex(ValueError, 'reference evaluator SHA'):
            evaluator.load_reference(REFERENCE, 'f' * 64)
        self.assertEqual(len(evaluator.parser()._actions) - 1, 13)

    def test_complete_run_verifies_all_files_and_predictions_before_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref)
            out = root / 'evaluation'
            loaded, rechecked = [], []
            real_load, real_target, real_verify = ref.np.load, ref.read_target, evaluator.verify_sealed_files
            def track(path, *args, **kwargs):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def verify(*args):
                self.assertEqual(len(loaded), 12)
                real_verify(*args)
                rechecked.append(True)
            def target(*args):
                self.assertEqual(len(loaded), 12)
                self.assertTrue(rechecked)
                return real_target(*args)
            ep, rp = patches(data, ref)
            with ep as current, rp, mock.patch.object(ref, 'read_target', side_effect=target) as access, \
                 mock.patch.object(ref.np, 'load', side_effect=track), \
                 mock.patch.object(evaluator, 'verify_sealed_files', side_effect=verify):
                current['load_reference'].return_value = ref
                self.assertEqual(evaluator.main(argv(data, out)), 0)
            self.assertEqual(access.call_count, 12)
            self.assertEqual(len(rechecked), 2)
            summary = ref.read_json(out / 'summary.json')
            self.assertTrue(summary['completed'])
            result = ref.read_json(out / 'evaluation.json')
            self.assertEqual(result['stage'], evaluator.STAGE)
            self.assertEqual(result['branches'], list(evaluator.BRANCHES))
            self.assertEqual(len(result['per_scene']), 12)
            self.assertTrue(result['historical_validation_exposure'])
            self.assertFalse(result['formal_eligible'])
            self.assertFalse(result['auto_select_branch'])
            self.assertEqual(result['decision'], 'descriptive_only')
            self.assertEqual((result['fit_count'], result['source_seed'], result['residual_feature_seeds']),
                             (0, 20261106, []))
            self.assertEqual(result['zero_union_policy'], 'zero_iou_in_all_class_macro')
            for branch in evaluator.BRANCHES:
                self.assertEqual(result['aggregate'][branch]['comparisons']['vs_source']['reference_branch'], 'source')
                for scene in ref.SCENES:
                    self.assertEqual(result['per_scene'][scene]['branches'][branch]['comparisons']
                                     ['vs_source']['reference_branch'], 'source')
            comparison = result['aggregate']['rgb_gate_l2_t10']['comparisons']['vs_ungated']
            self.assertEqual(comparison['reference_branch'], 'ungated_l2_t10')
            self.assertEqual((comparison['transition']['corrected'], comparison['transition']['damaged']), (12, 0))
            for scene in ref.SCENES:
                paired = result['per_scene'][scene]['branches']['rgb_gate_l2_t10']['comparisons']['vs_ungated']
                self.assertEqual(paired['transition']['corrected'], 1)
                self.assertEqual(paired['reference_branch'], 'ungated_l2_t10')
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (12, 3, 57, 57))
                self.assertEqual(z['confusion'].shape, (3, 57, 57))
                self.assertEqual(z['confusion'][1, 0, 12], 12)
                self.assertEqual(z['confusion'][2].sum(), 72)
                np.testing.assert_array_equal(z['confusion'], z['scene_confusion'].sum(axis=0))
            for name, digest in ref.read_json(out / 'evaluation_seal.json')['files'].items():
                self.assertEqual(evaluator.sha(out / name), digest)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                evaluator.main(argv(data, out))
            with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                evaluator.main(argv(data, data['pred_dir'] / 'evaluation'))
            with self.assertRaisesRegex(ValueError, 'outside prediction and data'):
                evaluator.main(argv(data, data['data_root'] / 'evaluation'))

    def test_bad_provenance_or_summary_rejected_without_target(self):
        for field, bad in (('source_cache', 'f' * 64), ('graph_predictions', 'f' * 64),
                           ('reference_operators', 'f' * 64), ('operators', None), ('worker', 'invalid')):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
                data = build(root, ref)
                seal = ref.read_json(data['seal'])
                seal['inputs'][field] = bad
                update_seal(data, seal)
                ep, rp = patches(data, ref)
                with ep as current, rp, mock.patch.object(ref, 'read_target') as access:
                    current['load_reference'].return_value = ref
                    self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
                access.assert_not_called()
                summary = ref.read_json(root / 'failed' / 'summary.json')
                self.assertFalse(summary['completed'])
                self.assertIn('provenance', summary['error']['message'])
                self.assertFalse((root / 'failed' / 'evaluation_seal.json').exists())
        for field, bad in (('completed', False), ('scene_count', 11), ('fit_count', 1),
                           ('query_labels_read', True), ('prediction_seal_sha256', 'f' * 64)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
                data = build(root, ref)
                summary = ref.read_json(data['summary'])
                summary[field] = bad
                write(data['summary'], summary)
                ep, rp = patches(data, ref)
                with ep as current, rp, mock.patch.object(ref, 'read_target') as access:
                    current['load_reference'].return_value = ref
                    self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
                access.assert_not_called()
                self.assertIn('prediction summary', ref.read_json(root / 'failed' / 'summary.json')['error']['message'])

    def test_post_load_recheck_catches_modified_sealed_member_before_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref)
            loaded = []
            real_load, real_verify = ref.np.load, evaluator.verify_sealed_files
            def track(path, *args, **kwargs):
                if Path(path).parent == data['pred_dir']:
                    loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def tamper(*args):
                self.assertEqual(len(loaded), 12)
                (data['pred_dir'] / 'checks.json').write_text('changed', encoding='utf-8')
                return real_verify(*args)
            ep, rp = patches(data, ref)
            with ep as current, rp, mock.patch.object(ref, 'read_target') as access, \
                 mock.patch.object(ref.np, 'load', side_effect=track), \
                 mock.patch.object(evaluator, 'verify_sealed_files', side_effect=tamper):
                current['load_reference'].return_value = ref
                self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
            access.assert_not_called()
            summary = ref.read_json(root / 'failed' / 'summary.json')
            self.assertIn('sealed prediction changed', summary['error']['message'])
            self.assertFalse((root / 'failed' / 'evaluation_seal.json').exists())

    def test_wrong_prediction_indices_or_schema_rejected_before_target(self):
        for problem in ('point_order', 'branch_order', 'shape'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
                data = build(root, ref)
                scene, name = ref.SCENES[-1], data['rows'][-1]['path']
                ids = data['ids'][::-1] if problem == 'point_order' else data['ids']
                branches = np.asarray(evaluator.BRANCHES)[::-1] if problem == 'branch_order' else np.asarray(evaluator.BRANCHES)
                pred = data['pred'][:2] if problem == 'shape' else data['pred']
                np.savez(data['pred_dir'] / name, scene=np.asarray(scene), point_id=ids, pred=pred, branches=branches)
                seal = ref.read_json(data['seal'])
                digest = evaluator.sha(data['pred_dir'] / name)
                seal['files'][name] = digest
                seal['scene_predictions'][-1]['sha256'] = digest
                update_seal(data, seal)
                ep, rp = patches(data, ref)
                with ep as current, rp, mock.patch.object(ref, 'read_target') as access:
                    current['load_reference'].return_value = ref
                    self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
                access.assert_not_called()
                message = ref.read_json(root / 'failed' / 'summary.json')['error']['message']
                self.assertIn({'point_order': 'original point rows', 'branch_order': 'branch order',
                               'shape': 'shape/dtype/range'}[problem], message)

    def test_changed_input_during_evaluation_is_not_sealed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = evaluator.load_reference(REFERENCE, evaluator.REFERENCE_SHA)
            data = build(root, ref)
            real_target = ref.read_target
            def target(*args):
                result = real_target(*args)
                (data['pred_dir'] / 'checks.json').write_text('changed during evaluation', encoding='utf-8')
                return result
            ep, rp = patches(data, ref)
            with ep as current, rp, mock.patch.object(ref, 'read_target', side_effect=target):
                current['load_reference'].return_value = ref
                self.assertEqual(evaluator.main(argv(data, root / 'failed')), 1)
            summary = ref.read_json(root / 'failed' / 'summary.json')
            self.assertIn('sealed prediction changed', summary['error']['message'])
            self.assertFalse((root / 'failed' / 'evaluation_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
