"""Synthetic-only tests for the sealed normalization-entropy evaluator."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_norm_entropy_evaluator_test', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root):
    data, predictions = root / 'synthetic_data', root / 'predictions'
    predictions.mkdir()
    plan_path, protocol = root / 'plan.json', root / 'protocol.txt'
    worker, operators = root / 'worker.txt', root / 'operators.txt'
    protocol.write_text('synthetic protocol', encoding='utf-8')
    worker.write_text('synthetic worker', encoding='utf-8')
    operators.write_text('synthetic operators', encoding='utf-8')
    plan = dict(schema_version=1, partition='validation_development', split='val', source_seed=evaluator.SEED,
                num_classes=57, num_base=12, bank_manifest_sha256=evaluator.BANK_SHA,
                excluded_support_room_count=191, excluded_locked_rooms=['scene9999'], data_root=str(data),
                labels_read=False, selection_used_labels=False, selection_used_predictions=False,
                scenes=[dict(scene=scene, physical_room=scene[:9]) for scene in evaluator.SCENES])
    write_json(plan_path, plan)
    fixed = dict(PLAN_SHA=evaluator.sha(plan_path), PROTOCOL_SHA=evaluator.sha(protocol),
                 PREDICTION_WORKER_SHA=evaluator.sha(worker), OPERATORS_SHA=evaluator.sha(operators),
                 DATA_ROOT=str(data))
    inputs = dict(scene_plan=fixed['PLAN_SHA'], extractor=evaluator.EXTRACTOR_SHA, config=evaluator.CONFIG_SHA,
                  checkpoint=evaluator.CHECKPOINT_SHA, operators=fixed['OPERATORS_SHA'],
                  protocol=fixed['PROTOCOL_SHA'], worker=fixed['PREDICTION_WORKER_SHA'])
    identity = dict(inputs=inputs, cache_seal_sha256=evaluator.CACHE_SHA, source_sha256=evaluator.SOURCE_SHA,
                    registration_sha256=evaluator.REGISTRATION_SHA, model_state_sha256=evaluator.MODEL_SHA,
                    source_seed=evaluator.SEED, query_labels_read=False,
                    historical_cache_protocol_sha256=evaluator.OLD_PROTOCOL_SHA)
    write_json(predictions / 'input_identity.json', identity)
    write_json(predictions / 'runtime.json', dict(source_seed=evaluator.SEED, model_state_sha256=evaluator.MODEL_SHA,
                                                  query_labels_read=False, amp=False))
    write_json(predictions / 'cost.json', dict(synthetic=True))
    # Independent expected IDs: 23 -> base 0, 8 -> base 1, 48 -> novel 12, 35 -> novel 13.
    raw = np.asarray([23, 23, 8, 48, 48, 35, 199, -1], dtype=np.int32)
    ids = np.arange(raw.size, dtype=np.int64)
    pred = np.asarray([[0, 1, 1, 13, 12, 0, 7, 8],
                       [0, 1, 1, 13, 12, 0, 7, 8],
                       [0, 0, 0, 12, 12, 13, 9, 8]], dtype=np.uint8)
    checks = dict(source_definition='independent frozen extractor',
                  historical_cache_role='historical comparison only, not a same-run exact-parity gate',
                  query_labels_read=False, raw_axis_identity=True, inverse_none=True, constant_ignore_only=True,
                  zero_lr_parameters_unchanged=True, model_restored=True, rng_restored=True,
                  backend_unchanged=True, fragment_input_unchanged=True,
                  model_sha256_before=evaluator.MODEL_SHA, model_sha256_after=evaluator.MODEL_SHA,
                  grad_source_vs_reference=dict(max_abs_diff=0.0, argmax_different=0),
                  zero_update_vs_reference=dict(max_abs_diff=0.0, argmax_different=0))
    records = []
    for scene in evaluator.SCENES:
        target_dir = data / 'val' / scene
        target_dir.mkdir(parents=True)
        np.save(target_dir / 'segment200.npy', raw)
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     adaptation_state='adaptation_state_' + scene + '.npz', checks='checks_' + scene + '.json')
        np.savez(predictions / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=pred,
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(predictions / paths['sample'], synthetic=np.asarray([1]))
        np.savez(predictions / paths['adaptation_state'], synthetic=np.asarray([1]))
        write_json(predictions / paths['checks'], checks)
        records.append(dict(scene=scene, points=len(ids), paths=paths,
                            sha256={key: evaluator.sha(predictions / name) for key, name in paths.items()}))
    files = {path.name: evaluator.sha(path) for path in predictions.iterdir()}
    seal = dict(schema_version=1, status='sealed', mode='full', branches=list(evaluator.BRANCHES),
                inputs=inputs, cache_seal_sha256=evaluator.CACHE_SHA, scene_predictions=records,
                files=files, query_labels_read=False, evaluation_performed=False, formal_eligible=False)
    write_json(predictions / 'prediction_seal.json', seal)
    summary = dict(status='completed', completed=True, engineering_passed=True, mode='full', scene_count=12,
                   fit_count=12, zero_lr_step_count=12, query_labels_read=False, evaluation_performed=False,
                   elapsed_seconds=1.0, prediction_seal_sha256=evaluator.sha(predictions / 'prediction_seal.json'))
    write_json(predictions / 'summary.json', summary)
    return dict(root=root, data=data, predictions=predictions, plan=plan_path, protocol=protocol,
                worker=worker, operators=operators, fixed=fixed, ids=ids, pred=pred)


def reseal(case, seal):
    write_json(case['predictions'] / 'prediction_seal.json', seal)
    summary_path = case['predictions'] / 'summary.json'
    summary = load_json(summary_path)
    summary['prediction_seal_sha256'] = evaluator.sha(case['predictions'] / 'prediction_seal.json')
    write_json(summary_path, summary)


def update_member(case, scene_index, kind):
    seal = load_json(case['predictions'] / 'prediction_seal.json')
    row = seal['scene_predictions'][scene_index]
    name = row['paths'][kind]
    row['sha256'][kind] = seal['files'][name] = evaluator.sha(case['predictions'] / name)
    reseal(case, seal)


def argv(case, output):
    values = dict(mode='full', prediction_dir=case['predictions'],
                  prediction_seal_sha256=evaluator.sha(case['predictions'] / 'prediction_seal.json'),
                  scene_plan=case['plan'], protocol=case['protocol'], prediction_worker=case['worker'],
                  operators=case['operators'], out_dir=output)
    return [part for name, value in values.items() for part in ('--' + name.replace('_', '-'), str(value))]


def run(case, output):
    with mock.patch.multiple(evaluator, **case['fixed']):
        return evaluator.main(argv(case, output))


class EvaluateTests(unittest.TestCase):
    def test_full_synthetic_run_metrics_and_pre_label_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = fixture(root)
            output = root / 'evaluation'
            loaded, verifies, target_access = [], [], []
            original_load, original_verify, original_target = np.load, evaluator.verify_sealed_files, evaluator.read_target
            def load(path, *args, **kwargs):
                if Path(path).parent == case['predictions'] and Path(path).name.startswith('predictions_'):
                    loaded.append(Path(path).name)
                return original_load(path, *args, **kwargs)
            def verify(*args):
                original_verify(*args)
                verifies.append(len(loaded))
            def target(*args):
                self.assertEqual(len(loaded), 12)
                self.assertGreaterEqual(len(verifies), 2)
                self.assertEqual(verifies[1], 12)
                target_access.append(args[1])
                return original_target(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_sealed_files', side_effect=verify), \
                 mock.patch.object(evaluator, 'read_target', side_effect=target):
                self.assertEqual(run(case, output), 0)
            self.assertEqual(target_access, list(evaluator.SCENES))
            self.assertEqual(verifies, [0, 12, 12])
            result = load_json(output / 'evaluation.json')
            self.assertEqual(result['raw_class_ids'][:2], [23, 8])
            self.assertEqual(result['raw_class_ids'][12:14], [48, 35])
            self.assertEqual(result['target_present']['evaluated_points'], 72)
            self.assertEqual(result['target_present']['ignored_points'], 24)
            self.assertEqual((result['target_present']['base_present_count'], result['target_present']['novel_present_count']), (2, 2))
            main = result['aggregate']['norm_entropy']
            self.assertAlmostEqual(main['metrics']['base_iou'], 100 * (2 / 3) / 12)
            self.assertAlmostEqual(main['metrics']['novel_iou'], 100 * 2 / 45)
            self.assertAlmostEqual(main['metrics']['present_target_base_iou'], 100 / 3)
            self.assertAlmostEqual(main['metrics']['present_target_novel_iou'], 100)
            self.assertEqual(main['metrics']['zero_union_classes'][2:4], [4, 5])
            for ref in ('vs_source', 'vs_zero_update'):
                transition = main['comparisons'][ref]['transition']
                self.assertEqual((transition['changed_all_points'], transition['changed'], transition['corrected'],
                                  transition['damaged'], transition['net_corrected']), (60, 48, 36, 12, 24))
                self.assertEqual(result['per_scene'][evaluator.SCENES[0]]['branches']['norm_entropy']
                                 ['comparisons'][ref]['transition']['corrected'], 3)
            with np.load(output / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (12, 3, 57, 57))
                self.assertEqual(z['confusion'].shape, (3, 57, 57))
                self.assertEqual(int(z['confusion'][2, 0, 0]), 24)
                self.assertEqual(int(z['confusion'][2, 1, 0]), 12)
                self.assertEqual(int(z['confusion'][2, 12, 12]), 24)
                np.testing.assert_array_equal(z['confusion'], z['scene_confusion'].sum(axis=0))
            for name, digest in load_json(output / 'evaluation_seal.json')['files'].items():
                self.assertEqual(evaluator.sha(output / name), digest)
            self.assertTrue(load_json(output / 'summary.json')['query_labels_read'])
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                run(case, output)
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                run(case, case['predictions'] / 'evaluation')

    def test_summary_smoke_and_provenance_fail_before_any_target(self):
        cases = [('summary', 'mode', 'smoke'), ('summary', 'engineering_passed', False),
                 ('summary', 'completed', False), ('summary', 'scene_count', 11),
                 ('summary', 'fit_count', 0), ('summary', 'query_labels_read', True),
                 ('summary', 'evaluation_performed', True), ('seal', 'mode', 'smoke'),
                 ('identity', 'model_state_sha256', 'f' * 64), ('seal_input', 'worker', 'f' * 64)]
        for source, key, value in cases:
            with self.subTest(source=source, key=key), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                case = fixture(root)
                if source == 'summary':
                    path = case['predictions'] / 'summary.json'
                    data = load_json(path)
                    data[key] = value
                    write_json(path, data)
                elif source == 'identity':
                    path = case['predictions'] / 'input_identity.json'
                    data = load_json(path)
                    data[key] = value
                    write_json(path, data)
                    seal = load_json(case['predictions'] / 'prediction_seal.json')
                    seal['files']['input_identity.json'] = evaluator.sha(path)
                    reseal(case, seal)
                else:
                    seal = load_json(case['predictions'] / 'prediction_seal.json')
                    (seal['inputs'] if source == 'seal_input' else seal)[key] = value
                    reseal(case, seal)
                with mock.patch.object(evaluator, 'read_target') as target:
                    self.assertEqual(run(case, root / 'out'), 1)
                    target.assert_not_called()
                summary = load_json(root / 'out' / 'summary.json')
                self.assertFalse(summary['query_labels_read'])
                self.assertFalse((root / 'out' / 'evaluation_seal.json').exists())

    def test_duplicate_inventory_bad_prediction_and_source_parity(self):
        cases = ('duplicate_scene', 'duplicate_json_key', 'bad_point_id', 'bad_branch', 'bad_range',
                 'duplicate_npz_member', 'source_zero_mismatch', 'historical_source')
        for problem in cases:
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                case = fixture(root)
                seal_path = case['predictions'] / 'prediction_seal.json'
                seal = load_json(seal_path)
                scene = evaluator.SCENES[-1]
                if problem == 'duplicate_scene':
                    seal['scene_predictions'][-1] = seal['scene_predictions'][0]
                    reseal(case, seal)
                elif problem == 'duplicate_json_key':
                    text = seal_path.read_text(encoding='utf-8')
                    seal_path.write_text(text.replace('{', '{"mode":"full",', 1), encoding='utf-8')
                    summary_path = case['predictions'] / 'summary.json'
                    summary = load_json(summary_path)
                    summary['prediction_seal_sha256'] = evaluator.sha(seal_path)
                    write_json(summary_path, summary)
                elif problem == 'historical_source':
                    path = case['predictions'] / seal['scene_predictions'][-1]['paths']['checks']
                    checks = load_json(path)
                    checks['source_definition'] = 'historical cache'
                    write_json(path, checks)
                    update_member(case, -1, 'checks')
                else:
                    path = case['predictions'] / seal['scene_predictions'][-1]['paths']['prediction']
                    ids, pred = case['ids'].copy(), case['pred'].copy()
                    branches = np.asarray(evaluator.BRANCHES)
                    if problem == 'bad_point_id':
                        ids[-1] = ids[-2]
                    elif problem == 'bad_branch':
                        branches = branches[::-1]
                    elif problem == 'bad_range':
                        pred[-1, 0] = 57
                    elif problem == 'source_zero_mismatch':
                        pred[1, 0] = 1
                    np.savez(path, scene=np.asarray(scene), point_id=ids, pred=pred, branches=branches)
                    if problem == 'duplicate_npz_member':
                        with zipfile.ZipFile(path, 'a') as archive:
                            archive.writestr('scene.npy', archive.read('scene.npy'))
                    update_member(case, -1, 'prediction')
                with mock.patch.object(evaluator, 'read_target') as target:
                    self.assertEqual(run(case, root / 'out'), 1)
                    target.assert_not_called()
                self.assertFalse((root / 'out' / 'evaluation_seal.json').exists())

    def test_seal_rechecked_after_every_prediction_before_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = fixture(root)
            loaded, calls = [], []
            original_load, original_verify = np.load, evaluator.verify_sealed_files
            def load(path, *args, **kwargs):
                if Path(path).parent == case['predictions'] and Path(path).name.startswith('predictions_'):
                    loaded.append(Path(path).name)
                return original_load(path, *args, **kwargs)
            def verify(*args):
                calls.append(len(loaded))
                if len(calls) == 2:
                    self.assertEqual(len(loaded), 12)
                    (case['predictions'] / 'cost.json').write_text('tampered', encoding='utf-8')
                return original_verify(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_sealed_files', side_effect=verify), \
                 mock.patch.object(evaluator, 'read_target') as target:
                self.assertEqual(run(case, root / 'out'), 1)
                target.assert_not_called()
            self.assertEqual(calls, [0, 12])
            self.assertFalse(load_json(root / 'out' / 'summary.json')['query_labels_read'])
            self.assertFalse((root / 'out' / 'evaluation_seal.json').exists())

    def test_target_or_prediction_changes_during_evaluation_prevent_sealing(self):
        for problem in ('target', 'prediction'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                case = fixture(root)
                original_target = evaluator.read_target
                def target(*args):
                    value = original_target(*args)
                    if problem == 'target':
                        np.save(Path(args[0]) / 'val' / args[1] / 'segment200.npy', np.zeros(8, dtype=np.int32))
                    else:
                        (case['predictions'] / 'cost.json').write_text('tampered', encoding='utf-8')
                    return value
                with mock.patch.object(evaluator, 'read_target', side_effect=target):
                    self.assertEqual(run(case, root / 'out'), 1)
                summary = load_json(root / 'out' / 'summary.json')
                self.assertTrue(summary['query_labels_read'])
                self.assertFalse(summary['completed'])
                self.assertFalse((root / 'out' / 'evaluation_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
