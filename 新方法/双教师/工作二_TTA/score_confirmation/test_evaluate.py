"""Synthetic-only tests for fixed-parameter 24-scene confirmation evaluation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'norm_entropy' / 'evaluate.py'
spec = importlib.util.spec_from_file_location('_score_confirmation_evaluate', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
spec = importlib.util.spec_from_file_location('_score_confirmation_reference', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root):
    data, cache, score, selection, pred = (root / name for name in ('data', 'cache', 'score', 'selection', 'pred'))
    for path in (cache, score, selection, pred):
        path.mkdir()
    sources = {key: root / (key + '.txt') for key in ('worker', 'calibration_worker', 'cache_worker', 'operators', 'protocol')}
    for key, path in sources.items():
        path.write_text('synthetic ' + key, encoding='utf-8')
    code_hashes = {key: evaluator.sha(path) for key, path in sources.items()}
    scenes = tuple('scene%04d_00' % (1000 + i) for i in range(24))
    geometry = {key: {'sha256': key * 8} for key in ('coord', 'color', 'normal')}
    rows = [dict(scene=scene, physical_room=scene[:9], geometry=geometry) for scene in scenes]
    plan = dict(schema_version=1, partition='validation_development', confirmation_role='disjoint_from_selection',
                split='val', source_seed=reference.SEED, num_classes=57, num_base=12, data_root=str(data),
                bank_manifest_sha256=evaluator.BANK_MANIFEST_SHA, selection_plan_sha256=evaluator.SELECTION_PLAN_SHA,
                excluded_support_room_count=191, excluded_support_rooms=['scene%04d' % (2000+i) for i in range(191)],
                excluded_locked_rooms=['scene%04d' % (3000+i) for i in range(7)],
                excluded_selection_rooms=['scene%04d' % (4000+i) for i in range(12)], scenes=rows,
                labels_read=False, selection_used_labels=False, selection_used_predictions=False,
                historical_validation_exposure=True)
    plan_path = root / 'plan.json'; write(plan_path, plan); plan_sha = evaluator.sha(plan_path)
    ids = np.arange(4, dtype=np.int64)
    p0 = np.zeros((4, 57), dtype=np.float32)
    p0[:, 0] = .6; p0[:, 1] = .4
    feat = np.ones((4, 256), dtype=np.float32); feat[1] = 0.; feat[2, 0] = np.nan
    probs = np.stack([p0.copy() for _ in range(5)])
    probs[4, 0, 0] = .4; probs[4, 0, 1] = .3; probs[4, 0, 2] = .3
    labels = probs.argmax(axis=2).astype(np.uint8)
    files, cache_rows = {}, []
    for scene in scenes:
        directory = cache / 'scenes' / scene; directory.mkdir(parents=True)
        np.savez(directory / 'query.npz', point_id=ids, coord=np.zeros((4, 3), np.float32), feat=feat, prob=p0)
        query_sha = evaluator.sha(directory / 'query.npz')
        geo = {key: geometry[key]['sha256'] for key in geometry}
        write(directory / 'commit.json', dict(scene=scene, status='committed', points=4, query_sha256=query_sha,
              source_seed=reference.SEED, labels_read=False, query_gt_loaded=False, model_state_sha256=evaluator.MODEL_SHA,
              coord_bitwise_equal=True, geometry_sha256_before=geo, geometry_sha256_after=geo))
        commit_sha = evaluator.sha(directory / 'commit.json')
        files['scenes/' + scene + '/query.npz'] = query_sha
        files['scenes/' + scene + '/commit.json'] = commit_sha
        cache_rows.append(dict(scene=scene, points=4, query_sha256=query_sha, commit_sha256=commit_sha))
        target = data / 'val' / scene; target.mkdir(parents=True)
        np.save(target / 'segment200.npy', np.array([23, 8, 48, -1], np.int32))
    identity = dict(plan_sha256=plan_sha, extractor_sha256=reference.EXTRACTOR_SHA,
                    protocol_sha256='7098460e25032e0d18956e24083d0a0d51cf09e8d5c7c3d9c80acbb45a16b92e',
                    registration_sha256=reference.REGISTRATION_SHA,
                    config_sha256=reference.CONFIG_SHA, checkpoint_sha256=reference.CHECKPOINT_SHA,
                    model_state_sha256=evaluator.MODEL_SHA, source_seed=reference.SEED)
    identity_sha = evaluator.json_sha(identity)
    write(cache / 'cache_seal.json', dict(schema_version=1, status='sealed', cache_kind='source_val_development',
          scene_count=24, scene_list=list(scenes), labels_read=False, query_gt_loaded=False, input_identity=identity,
          input_identity_sha256=identity_sha, scenes=cache_rows, files=files))
    cache_sha = evaluator.sha(cache / 'cache_seal.json')
    W = np.zeros((256, 512), np.float64); projection_sha = evaluator.hashlib.sha256(W.tobytes()).hexdigest()
    models = dict(W=W, zero_B=np.ones((512, 57), np.float64),
                  zero_lambda_abs=np.asarray(.1, np.float64), zero_residual=np.asarray(0., np.float64))
    np.savez(score / 'models.npz', **models)
    for name in ('selection.json', 'input_identity.json', 'runtime.json', 'cost.json'):
        write(score / name, dict(synthetic=True))
    np.savez(score / 'support_oof.npz', synthetic=np.array([1]))
    old_inputs = dict(reference_worker=code_hashes['cache_worker'], source_support=evaluator.SOURCE_SUPPORT_SHA,
                      bank=evaluator.BANK_SHA, bank_manifest=evaluator.BANK_MANIFEST_SHA,
                      scene_plan=evaluator.SELECTION_PLAN_SHA, source_cache=evaluator.OLD_CACHE_SHA,
                      operators=evaluator.RANDOM_CORE_SHA, protocol=evaluator.RANDOM_PROTOCOL_SHA,
                      worker=evaluator.RANDOM_WORKER_SHA)
    write(score / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select',
          query_labels_read=False, inputs=old_inputs, files={p.name: evaluator.sha(p) for p in score.iterdir()}))
    score_sha = evaluator.sha(score / 'selection_seal.json')
    for variant, dim in (('linear', 256), ('random_linear', 512), ('random_relu', 512)):
        models[variant + '_B'] = np.ones((dim, 57), np.float64)
        models[variant + '_fitted'] = np.asarray(True)
        models[variant + '_lambda_abs'] = np.asarray(.1, np.float64)
        models[variant + '_residual'] = np.asarray(0., np.float64)
    np.savez(selection / 'models.npz', **models); model_sha = evaluator.sha(selection / 'models.npz')
    selection_inputs = dict(reference_worker=evaluator.RANDOM_WORKER_SHA, source_support=evaluator.SOURCE_SUPPORT_SHA,
                            bank=evaluator.BANK_SHA, bank_manifest=evaluator.BANK_MANIFEST_SHA,
                            scene_plan=evaluator.SELECTION_PLAN_SHA, source_cache=evaluator.OLD_CACHE_SHA,
                            operators=code_hashes['operators'], protocol=evaluator.CALIBRATION_PROTOCOL_SHA,
                            worker=code_hashes['calibration_worker'], score_selection=score_sha)
    write(selection / 'selection.json', dict(variants=evaluator.CHOSEN, projection_sha256=projection_sha,
          any_nonzero=True, query_labels_read=False))
    write(selection / 'input_identity.json', dict(inputs=selection_inputs, source_model_state_sha256=evaluator.MODEL_SHA,
          source_seed=reference.SEED, projection_seed=42, source_model_update_count=0,
          source_model_forward_executed=False, query_labels_read=False))
    for name in ('runtime.json', 'cost.json'):
        write(selection / name, dict(synthetic=True))
    np.savez(selection / 'support_oof.npz', synthetic=np.array([1]))
    write(selection / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select',
          query_labels_read=False, inputs=selection_inputs, files={p.name: evaluator.sha(p) for p in selection.iterdir()}))
    selection_sha = evaluator.sha(selection / 'selection_seal.json')
    write(selection / 'summary.json', dict(stage='select', status='completed', completed=True, engineering_passed=True,
          selection_seal_sha256=selection_sha, old_score_selection_seal_sha256=score_sha, chosen=evaluator.CHOSEN,
          fit_count=3, closed_form_solve_count=3, temperature_fit_count=9, final_model_count=3,
          query_labels_read=False, source_model_update_count=0, source_model_forward_executed=False))
    fixed = dict(SCENES=scenes, DATA_ROOT=str(data), PLAN_SHA=plan_sha, CACHE_SHA=cache_sha,
                 CACHE_IDENTITY_SHA=identity_sha, SCORE_SELECTION_SHA=score_sha,
                 CALIBRATION_SELECTION_SHA=selection_sha, CALIBRATION_MODELS_SHA=model_sha, PROJECTION_SHA=projection_sha,
                 PROTOCOL_SHA=code_hashes['protocol'], CACHE_WORKER_SHA=code_hashes['cache_worker'],
                 CALIBRATION_WORKER_SHA=code_hashes['calibration_worker'], CALIBRATION_CORE_SHA=code_hashes['operators'])
    return dict(root=root, data=data, plan=plan, plan_path=plan_path, cache=cache, cache_rows=cache_rows,
                score=score, selection=selection, pred=pred, scenes=scenes, ids=ids, p0=p0, feat=feat,
                probs=probs, labels=labels, fixed=fixed, projection_sha=projection_sha,
                sources=sources, code_hashes=code_hashes, old_inputs=old_inputs, selection_inputs=selection_inputs)


def scene_output(case, index=0):
    scene = case['scenes'][index]; root = case['pred']
    paths = dict(prediction='prediction.npz', probability='probability.npz', checks='checks.json')
    np.savez(root / paths['prediction'], scene=np.asarray(scene), point_id=case['ids'], pred=case['labels'],
             branches=np.asarray(evaluator.BRANCHES))
    np.savez(root / paths['probability'], scene=np.asarray(scene), point_id=case['ids'], prob=case['probs'],
             branches=np.asarray(evaluator.BRANCHES))
    write(root / paths['checks'], dict(query_labels_read=False, source_model_forward_executed=False,
          source_model_update_count=0, projection_sha256=case['projection_sha'], model_parameters_unchanged=True,
          source_zero_exact=True, source_zero_argmax_equal=True, point_id_is_raw_row=True,
          probability_finite_normalized=True, invalid_feature_count=2, invalid_feature_rows=[1, 2],
          selection=evaluator.CHOSEN, cpu_gpu_score_max_abs={v: 0. for v in evaluator.VARIANTS},
          cpu_gpu_score_reason={v: None for v in evaluator.VARIANTS},
          fp64_to_fp32_max_abs={v: 0. for v in evaluator.VARIANTS}))
    return dict(scene=scene, points=4, paths=paths, invalid_feature_count=2)


def make_prediction(case):
    root = case['pred']; inputs = evaluator.prediction_inputs(case['code_hashes']['worker'])
    write(root / 'input_identity.json', dict(inputs=inputs, source_seed=reference.SEED,
          source_model_state_sha256=evaluator.MODEL_SHA, source_model_update_count=0,
          source_model_forward_executed=False, source_model_saw_support=True, support_labels_read=False,
          query_labels_read=False, calibration_selection_inputs=case['selection_inputs'],
          old_score_selection_inputs=case['old_inputs'], historical_validation_exposure=True, blind_test=False))
    write(root / 'runtime.json', dict(synthetic=True)); write(root / 'cost.json', dict(synthetic=True))
    rows = []
    for scene in case['scenes']:
        paths = dict(prediction='predictions_' + scene + '.npz', probability='probabilities_' + scene + '.npz',
                     sample='sample_' + scene + '.npz', checks='checks_' + scene + '.json')
        np.savez(root / paths['prediction'], scene=np.asarray(scene), point_id=case['ids'], pred=case['labels'],
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(root / paths['probability'], scene=np.asarray(scene), point_id=case['ids'], prob=case['probs'],
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(root / paths['sample'], scene=np.asarray(scene), point_id=case['ids'], prob=case['probs'],
                 branches=np.asarray(evaluator.BRANCHES))
        write(root / paths['checks'], dict(query_labels_read=False, source_model_forward_executed=False,
              source_model_update_count=0, projection_sha256=case['projection_sha'], model_parameters_unchanged=True,
              source_zero_exact=True, source_zero_argmax_equal=True, point_id_is_raw_row=True,
              probability_finite_normalized=True, invalid_feature_count=2, invalid_feature_rows=[1, 2],
              selection=evaluator.CHOSEN, cpu_gpu_score_max_abs={v: 0. for v in evaluator.VARIANTS},
              cpu_gpu_score_reason={v: None for v in evaluator.VARIANTS},
              fp64_to_fp32_max_abs={v: 0. for v in evaluator.VARIANTS}))
        rows.append(dict(scene=scene, points=len(case['ids']), paths=paths, invalid_feature_count=2,
                         sha256={key: evaluator.sha(root / name) for key, name in paths.items()}))
    write(root / 'prediction_seal.json', dict(schema_version=1, status='sealed', stage='full', inputs=inputs,
          files={p.name: evaluator.sha(p) for p in root.iterdir()}, branches=list(evaluator.BRANCHES),
          scene_predictions=rows, query_labels_read=False, evaluation_performed=False,
          historical_validation_exposure=True, blind_test=False, formal_eligible=False))
    write(root / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, stage='full',
          scene_count=24, fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
          source_model_forward_executed=False, query_labels_read=False, evaluation_performed=False,
          secondary_errors=[], prediction_seal_sha256=evaluator.sha(root / 'prediction_seal.json'),
          selection_seal_sha256=case['fixed']['CALIBRATION_SELECTION_SHA'],
          old_score_selection_seal_sha256=case['fixed']['SCORE_SELECTION_SHA'],
          historical_validation_exposure=True, blind_test=False, elapsed_seconds=1.))


def argv(case, out):
    sources = case['sources']
    values = dict(mode='full', prediction_dir=case['pred'],
                  prediction_seal_sha256=evaluator.sha(case['pred'] / 'prediction_seal.json'),
                  calibration_selection_dir=case['selection'], score_selection_dir=case['score'],
                  source_cache_dir=case['cache'], query_plan=case['plan_path'], protocol=sources['protocol'],
                  worker=sources['worker'], worker_sha256=case['code_hashes']['worker'],
                  calibration_worker=sources['calibration_worker'], cache_worker=sources['cache_worker'],
                  operators=sources['operators'], reference_evaluator=REFERENCE, out_dir=out)
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


def run(case, out):
    with mock.patch.multiple(evaluator, **case['fixed']), mock.patch.object(evaluator, 'load_reference', return_value=reference):
        return evaluator.main(argv(case, out))


class ConfirmationTests(unittest.TestCase):
    def test_plan_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            with mock.patch.multiple(evaluator, **case['fixed']):
                plan = evaluator.validate_plan(reference, case['plan_path'])
                evaluator.verify_cache(reference, case['cache'], plan)
                (case['cache'] / 'scenes' / case['scenes'][-1] / 'query.npz').write_bytes(b'tampered')
                with self.assertRaises(ValueError):
                    evaluator.verify_cache(reference, case['cache'], plan)

    def test_frozen_selection_identity_and_old_score(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            with mock.patch.multiple(evaluator, **case['fixed']):
                evaluator.verify_old_score(reference, case['score'])
                evaluator.verify_calibration(reference, case['selection'], case['score'])
                (case['score'] / 'support_oof.npz').write_bytes(b'tampered')
                with self.assertRaises(ValueError):
                    evaluator.verify_old_score(reference, case['score'])
        for problem in ('prediction', 'selection', 'score', 'cache'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder)); out = Path(folder) / 'out'
                with mock.patch.multiple(evaluator, **case['fixed']):
                    make_prediction(case)
                original = evaluator.verify_files; count = []
                def verify(*args):
                    if Path(args[1]) == case['pred']:
                        count.append(True)
                        if len(count) == 2:
                            path = {'prediction': case['pred'] / 'cost.json',
                                    'selection': case['selection'] / 'models.npz',
                                    'score': case['score'] / 'support_oof.npz',
                                    'cache': case['cache'] / 'scenes' / case['scenes'][-1] / 'query.npz'}[problem]
                            path.write_bytes(b'tampered')
                    return original(*args)
                with mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                     mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, out), 1)
                    target.assert_not_called()
                self.assertFalse(read(out / 'summary.json')['query_labels_read'])

    def test_probability_fallback_and_source_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); row = scene_output(case)
            self.assertEqual(case['p0'][0, 2], 0.)
            self.assertGreater(case['probs'][4, 0, 2], 0.)
            evaluator.scene_probabilities(reference, case['pred'], case['cache'], row, case['cache_rows'][0],
                                          evaluator.CHOSEN, case['projection_sha'])
            chosen = {key: value.copy() for key, value in evaluator.CHOSEN.items()}
            chosen['linear'] = dict(alpha=0., lambda_rel=None, temperature=None)
            path = case['pred'] / row['paths']['checks']; checks = read(path)
            checks['selection'] = chosen
            checks['cpu_gpu_score_max_abs']['linear'] = None
            checks['cpu_gpu_score_reason']['linear'] = 'alpha_zero_no_score'
            write(path, checks)
            evaluator.scene_probabilities(reference, case['pred'], case['cache'], row, case['cache_rows'][0],
                                          chosen, case['projection_sha'])
            scene_output(case)
            case['probs'][4, 1, :2] = [.4, .6]
            scene_output(case)
            with self.assertRaises(ValueError):
                evaluator.scene_probabilities(reference, case['pred'], case['cache'], row, case['cache_rows'][0],
                                              evaluator.CHOSEN, case['projection_sha'])

    def test_score_diagnostic_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); row = scene_output(case)
            path = case['pred'] / row['paths']['checks']; checks = read(path)
            checks['cpu_gpu_score_max_abs']['random_relu'] = 1e-7; write(path, checks)
            with self.assertRaises(ValueError):
                evaluator.scene_probabilities(reference, case['pred'], case['cache'], row, case['cache_rows'][0],
                                              evaluator.CHOSEN, case['projection_sha'])
            query = case['cache'] / 'scenes' / case['scenes'][0] / 'query.npz'
            np.savez(query, point_id=case['ids'], coord=np.zeros((4, 3), np.float32),
                     feat=np.zeros((4, 256), np.float32), prob=case['p0'])
            probs = np.stack([case['p0']] * 5)
            np.savez(case['pred'] / row['paths']['probability'], scene=np.asarray(case['scenes'][0]),
                     point_id=case['ids'], prob=probs, branches=np.asarray(evaluator.BRANCHES))
            np.savez(case['pred'] / row['paths']['prediction'], scene=np.asarray(case['scenes'][0]),
                     point_id=case['ids'], pred=probs.argmax(axis=2).astype(np.uint8), branches=np.asarray(evaluator.BRANCHES))
            checks['cpu_gpu_score_max_abs'] = {v: None for v in evaluator.VARIANTS}
            checks['cpu_gpu_score_reason'] = {v: 'no_valid_first16' for v in evaluator.VARIANTS}
            checks['invalid_feature_count'] = row['invalid_feature_count'] = 4
            checks['invalid_feature_rows'] = case['ids'].tolist(); write(path, checks)
            evaluator.scene_probabilities(reference, case['pred'], case['cache'], row, case['cache_rows'][0],
                                          evaluator.CHOSEN, case['projection_sha'])

    def test_24_scene_metrics_and_class_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); out = Path(folder) / 'out'
            with mock.patch.multiple(evaluator, **case['fixed']):
                make_prediction(case)
            loaded = {'prediction': set(), 'probability': set()}
            verified = []
            original_load, original_verify, original_target = np.load, evaluator.verify_files, reference.read_target
            def load(path, *args, **kwargs):
                name = Path(path).name
                if Path(path).parent == case['pred']:
                    if name.startswith('predictions_'): loaded['prediction'].add(name)
                    if name.startswith('probabilities_'): loaded['probability'].add(name)
                return original_load(path, *args, **kwargs)
            def verify(*args):
                original_verify(*args)
                verified.append((Path(args[1]), len(loaded['prediction']), len(loaded['probability'])))
            def target(root, scene, ids):
                for directory in (case['pred'], case['score'], case['selection']):
                    self.assertIn((directory, 24, 24), verified)
                self.assertIn(scene, case['scenes'])
                return original_target(root, scene, ids)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                 mock.patch.object(reference, 'read_target', side_effect=target) as access:
                self.assertEqual(run(case, out), 0, read(out / 'summary.json').get('error'))
            self.assertEqual(access.call_count, 24)
            result = read(out / 'evaluation.json')
            with np.load(out / 'confusion.npz', allow_pickle=False) as data:
                by_scene, total = data['scene_confusion'], data['confusion']
                self.assertEqual(by_scene.shape, (24, 5, 57, 57))
                np.testing.assert_array_equal(total, by_scene.sum(axis=0))
                self.assertEqual(total[0, 0, 0], 24)
                self.assertEqual(total[0, 1, 0], 24)
                self.assertEqual(total[0, 12, 0], 24)
            self.assertEqual(result['target_present']['evaluated_points'], 72)
            self.assertEqual(result['target_present']['ignored_points'], 24)
            self.assertEqual(set(result['aggregate']['random_relu']['comparisons']),
                             {'vs_source', 'vs_zero_update', 'vs_linear', 'vs_random_linear'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
