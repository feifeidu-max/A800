"""Five synthetic-only tests for the dual inference-seed full evaluator."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'norm_entropy' / 'evaluate.py'
spec = importlib.util.spec_from_file_location('_full_eval', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluator)
spec = importlib.util.spec_from_file_location('_full_ref', REFERENCE)
reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root):
    data, score, selection, a, b = (root / name for name in ('data', 'score', 'selection', 'a', 'b'))
    for path in (score, selection, a, b):
        path.mkdir()
    sources = {key: root / (key + '.txt') for key in
               ('worker', 'confirmation_worker', 'calibration_worker', 'cache_worker', 'operators', 'protocol')}
    for key, path in sources.items():
        path.write_text('synthetic ' + key, encoding='utf-8')
    hashes = {key: evaluator.sha(path) for key, path in sources.items()}
    scenes = tuple('scene%04d_00' % (1000+i) for i in range(3))
    plan = dict(schema_version=1, partition='full_validation_fixed', split='val', data_root=str(data),
                source_seeds=list(evaluator.SEEDS), num_classes=57, num_base=12, official_scene_count=3,
                official_index_sha256=evaluator.OFFICIAL_INDEX_SHA, checkpoint_sha256=reference.CHECKPOINT_SHA,
                config_sha256=reference.CONFIG_SHA, model_state_sha256=evaluator.MODEL_SHA,
                registration_sha256=reference.REGISTRATION_SHA, extractor_sha256=reference.EXTRACTOR_SHA,
                calibration_selection_seal_sha256='', score_selection_seal_sha256='',
                model_training_seed_count=1, inference_rng_seed_count=2, support_registration_count=1,
                support_physical_room_overlap=[], historically_locked_physical_rooms=list(evaluator.LOCKED_ROOMS),
                historically_locked_rooms_in_full=[], historical_validation_exposure=True, blind_test=False,
                labels_read=False, selection_used_labels=False, selection_used_predictions=False,
                scenes=[dict(scene=s, physical_room=s[:9], points=4,
                             geometry={key: {'sha256': 'a'*64} for key in ('coord', 'color', 'normal')}) for s in scenes])
    ids = np.arange(4, dtype=np.int64)
    for scene in scenes:
        target = data / 'val' / scene; target.mkdir(parents=True)
        np.save(target / 'segment200.npy', np.array([23, 8, 48, -1], np.int32))
    W = np.zeros((256, 512), np.float64); projection_sha = evaluator.hashlib.sha256(W.tobytes()).hexdigest()
    models = dict(W=W, zero_B=np.ones((512, 57), np.float64), zero_lambda_abs=np.asarray(.1, np.float64),
                  zero_residual=np.asarray(0., np.float64))
    np.savez(score / 'models.npz', **models)
    for name in ('selection.json', 'input_identity.json', 'runtime.json', 'cost.json'):
        write(score / name, dict(synthetic=True))
    np.savez(score / 'support_oof.npz', synthetic=np.array([1]))
    old_inputs = dict(reference_worker=hashes['cache_worker'], source_support=evaluator.SOURCE_SUPPORT_SHA,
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
    sel_inputs = dict(reference_worker=evaluator.RANDOM_WORKER_SHA, source_support=evaluator.SOURCE_SUPPORT_SHA,
                      bank=evaluator.BANK_SHA, bank_manifest=evaluator.BANK_MANIFEST_SHA,
                      scene_plan=evaluator.SELECTION_PLAN_SHA, source_cache=evaluator.OLD_CACHE_SHA,
                      operators=hashes['operators'], protocol=evaluator.CALIBRATION_PROTOCOL_SHA,
                      worker=hashes['calibration_worker'], score_selection=score_sha)
    write(selection / 'selection.json', dict(variants=evaluator.CHOSEN, projection_sha256=projection_sha,
          any_nonzero=True, query_labels_read=False))
    write(selection / 'input_identity.json', dict(inputs=sel_inputs, source_model_state_sha256=evaluator.MODEL_SHA,
          source_seed=reference.SEED, projection_seed=42, source_model_update_count=0,
          source_model_forward_executed=False, query_labels_read=False))
    for name in ('runtime.json', 'cost.json'):
        write(selection / name, dict(synthetic=True))
    np.savez(selection / 'support_oof.npz', synthetic=np.array([1]))
    write(selection / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select',
          query_labels_read=False, inputs=sel_inputs, files={p.name: evaluator.sha(p) for p in selection.iterdir()}))
    selection_sha = evaluator.sha(selection / 'selection_seal.json')
    write(selection / 'summary.json', dict(stage='select', status='completed', completed=True, engineering_passed=True,
          selection_seal_sha256=selection_sha, old_score_selection_seal_sha256=score_sha, chosen=evaluator.CHOSEN,
          fit_count=3, closed_form_solve_count=3, temperature_fit_count=9, final_model_count=3,
          query_labels_read=False, source_model_update_count=0, source_model_forward_executed=False))
    plan.update(calibration_selection_seal_sha256=selection_sha, score_selection_seal_sha256=score_sha)
    plan_path = root / 'plan.json'; write(plan_path, plan); plan_sha = evaluator.sha(plan_path)
    fixed = dict(SCENE_COUNT=3, DATA_ROOT=str(data), PLAN_SHA=plan_sha, SCORE_SELECTION_SHA=score_sha,
                 EXPECTED_WORKER_SHA=hashes['worker'],
                 CALIBRATION_SELECTION_SHA=selection_sha, CALIBRATION_MODELS_SHA=model_sha, PROJECTION_SHA=projection_sha,
                 PROTOCOL_SHA=hashes['protocol'], CACHE_WORKER_SHA=hashes['cache_worker'],
                 CONFIRMATION_WORKER_SHA=hashes['confirmation_worker'],
                 CALIBRATION_WORKER_SHA=hashes['calibration_worker'], CALIBRATION_CORE_SHA=hashes['operators'])
    return dict(root=root, data=data, plan=plan, plan_path=plan_path, score=score, selection=selection, dirs=(a, b),
                scenes=scenes, ids=ids, fixed=fixed, sources=sources, hashes=hashes, projection_sha=projection_sha)


def make_prediction(case, index):
    root, seed = case['dirs'][index], evaluator.SEEDS[index]
    inputs = evaluator.prediction_inputs(case['hashes']['worker'], reference)
    write(root / 'input_identity.json', dict(inputs=inputs, inference_seed=seed, source_model_state_sha256=evaluator.MODEL_SHA,
          source_model_saw_support=True, support_point_labels_read=False, support_registration_metadata_read=True,
          query_labels_read=False, shared_source_extraction_for_all_branches=True, training_test_rng_bitwise_reproduced=False,
          historical_validation_exposure=True, blind_test=False))
    write(root / 'runtime.json', dict(synthetic=True)); write(root / 'cost.json', dict(synthetic=True))
    source = np.zeros((4, 57), dtype=np.float32); source[:, 0] = .6; source[:, 1] = .4
    probs = np.stack([source.copy() for _ in range(5)])
    if index == 1:
        probs[4, 0, 0], probs[4, 0, 1] = .2, .8
    probs[3, 3, 0], probs[3, 3, 1] = .4, .6
    pred = probs.argmax(axis=2).astype(np.uint8)
    rows = []
    for scene in case['scenes']:
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        np.savez(root / paths['prediction'], scene=np.asarray(scene), point_id=case['ids'], pred=pred,
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(root / paths['sample'], scene=np.asarray(scene), point_id=case['ids'], prob=probs,
                 branches=np.asarray(evaluator.BRANCHES))
        adapter = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
            projection_sha256=case['projection_sha'], model_parameters_unchanged=True, source_zero_exact=True,
            source_zero_argmax_equal=True, point_id_is_raw_row=True, probability_finite_normalized=True,
            invalid_feature_count=1, invalid_feature_rows=[1], selection=evaluator.CHOSEN,
            cpu_gpu_score_max_abs={v: 0. for v in evaluator.VARIANTS},
            cpu_gpu_score_reason={v: None for v in evaluator.VARIANTS},
            fp64_to_fp32_max_abs={v: 0. for v in evaluator.VARIANTS})
        checks = dict(adapter_checks=adapter, source_extraction=dict(query_gt_loaded=False, same_forward=True,
              point_id_is_raw_row=True, raw_points=4), probability_sha256={v: 'a'*64 for v in evaluator.BRANCHES},
              probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C',
              shape=[4, 57], branches=list(evaluator.BRANCHES)), full_probability_saved=False,
              geometry_sha256={key: 'a'*64 for key in ('coord', 'color', 'normal')},
              source_model_forward_executed=True, query_labels_read=False)
        write(root / paths['checks'], checks)
        rows.append(dict(scene=scene, points=4, paths=paths, invalid_feature_count=1,
                         sha256={key: evaluator.sha(root / name) for key, name in paths.items()}))
    write(root / 'prediction_seal.json', dict(schema_version=1, status='sealed', stage='full', seed=seed, inputs=inputs,
          files={p.name: evaluator.sha(p) for p in root.iterdir()}, branches=list(evaluator.BRANCHES),
          scene_predictions=rows, query_labels_read=False, evaluation_performed=False,
          no_full_probability_saved=True, formal_eligible=False))
    write(root / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, stage='full', seed=seed,
          scene_count=3, fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
          source_model_forward_executed=True, source_forward_attempted=3, source_forward_fragment_calls=3,
          query_labels_read=False, evaluation_performed=False, formal_eligible=False, automatic_next_stage=False,
          secondary_errors=[], prediction_seal_sha256=evaluator.sha(root / 'prediction_seal.json'),
          selection_seal_sha256=case['fixed']['CALIBRATION_SELECTION_SHA'], elapsed_seconds=1.))


def argv(case, out):
    a, b = case['dirs']; sources = case['sources']
    values = dict(mode='full', prediction_dir_a=a, prediction_seal_sha256_a=evaluator.sha(a / 'prediction_seal.json'),
                  prediction_dir_b=b, prediction_seal_sha256_b=evaluator.sha(b / 'prediction_seal.json'),
                  calibration_selection_dir=case['selection'], score_selection_dir=case['score'], plan=case['plan_path'],
                  protocol=sources['protocol'], worker=sources['worker'], worker_sha256=case['hashes']['worker'],
                  confirmation_worker=sources['confirmation_worker'], calibration_worker=sources['calibration_worker'],
                  cache_worker=sources['cache_worker'], operators=sources['operators'], reference_evaluator=REFERENCE, out_dir=out)
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


def run(case, out):
    with mock.patch.multiple(evaluator, **case['fixed']), mock.patch.object(evaluator, 'load_reference', return_value=reference):
        return evaluator.main(argv(case, out))


def prepare(case):
    with mock.patch.multiple(evaluator, **case['fixed']):
        for index in range(2):
            make_prediction(case, index)


class FullEvaluationTests(unittest.TestCase):
    def test_dual_seed_barrier_and_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); prepare(case); out = Path(folder) / 'out'
            loaded = {p: set() for p in case['dirs']}; verified = []
            original_load, original_verify, original_target = np.load, evaluator.verify_files, reference.read_target
            def load(path, *args, **kwargs):
                path = Path(path)
                if path.parent in loaded and path.name.startswith(('predictions_', 'sample_')):
                    loaded[path.parent].add(path.name)
                return original_load(path, *args, **kwargs)
            def verify(*args):
                original_verify(*args)
                verified.append((Path(args[1]), tuple(len(loaded[d]) for d in case['dirs'])))
            def target(*args):
                for directory in (*case['dirs'], case['selection'], case['score']):
                    self.assertIn((directory, (6, 6)), verified)
                return original_target(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                 mock.patch.object(reference, 'read_target', side_effect=target) as access:
                self.assertEqual(run(case, out), 0, read(out / 'summary.json').get('error'))
            self.assertEqual(access.call_count, 3)
            result = read(out / 'evaluation.json')
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (2, 3, 5, 57, 57))
                np.testing.assert_array_equal(z['scene_confusion'].sum(axis=1), z['confusion'])
                self.assertEqual(int(z['confusion'][0, 0, 0, 0]), 3)
                self.assertEqual(int(z['confusion'][0, 0, 12, 0]), 3)
            self.assertEqual(result['runs']['20261106']['target_present']['ignored_points'], 3)
            metric = 'base_iou'
            actual = result['mean_across_inference_rng_seeds']['random_relu'][metric]
            expected = sum(result['runs'][str(seed)]['aggregate']['random_relu']['metrics'][metric] for seed in evaluator.SEEDS)/2
            self.assertEqual(actual, expected)
            self.assertFalse(result['full_probability_independently_verifiable'])
            self.assertFalse(result['blind_test'])

    def test_dual_seal_tamper_before_target(self):
        for problem in ('a', 'b', 'selection', 'score'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder)); prepare(case); out = Path(folder) / 'out'
                original = evaluator.verify_files; counts = []
                def verify(*args):
                    if Path(args[1]) == case['dirs'][0]:
                        counts.append(True)
                        if len(counts) == 2:
                            path = {'a': case['dirs'][0] / 'cost.json', 'b': case['dirs'][1] / 'cost.json',
                                    'selection': case['selection'] / 'models.npz', 'score': case['score'] / 'support_oof.npz'}[problem]
                            path.write_bytes(b'tampered')
                    return original(*args)
                with mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                     mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, out), 1)
                    target.assert_not_called()
                self.assertFalse(read(out / 'summary.json')['query_labels_read'])

    def test_seed_and_full_seal_required(self):
        for problem in ('seed', 'stage', 'incomplete'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder)); prepare(case); out = Path(folder) / 'out'
                path = case['dirs'][1] / 'prediction_seal.json'; seal = read(path)
                if problem == 'seed': seal['seed'] = evaluator.SEEDS[0]
                elif problem == 'stage': seal['stage'] = 'smoke'
                else: seal['scene_predictions'].pop()
                write(path, seal)
                summary_path = case['dirs'][1] / 'summary.json'; summary = read(summary_path)
                summary['prediction_seal_sha256'] = evaluator.sha(path); write(summary_path, summary)
                with mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, out), 1)
                    target.assert_not_called()

    def test_sample_and_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); prepare(case); root = case['dirs'][0]
            row = read(root / 'prediction_seal.json')['scene_predictions'][0]
            with mock.patch.multiple(evaluator, **case['fixed']):
                evaluator.scene_predictions(reference, root, row, case['plan']['scenes'][0])
                path = root / row['paths']['sample']
                with np.load(path, allow_pickle=False) as z:
                    arrays = {key: z[key] for key in z.files}
                arrays['prob'][4, 1, :2] = [.4, .6]
                np.savez(path, **arrays)
                with self.assertRaises(ValueError):
                    evaluator.scene_predictions(reference, root, row, case['plan']['scenes'][0])

    def test_union_zero_and_score_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); prepare(case); root = case['dirs'][0]
            row = read(root / 'prediction_seal.json')['scene_predictions'][0]
            path = root / row['paths']['checks']; checks = read(path)
            checks['adapter_checks']['cpu_gpu_score_max_abs']['random_relu'] = 1e-7; write(path, checks)
            with mock.patch.multiple(evaluator, **case['fixed']), self.assertRaises(ValueError):
                evaluator.scene_predictions(reference, root, row, case['plan']['scenes'][0])
            cm = np.zeros((57, 57), np.int64); cm[0, 0] = 1
            summary = reference.summarize(cm)
            self.assertEqual(summary['iou'][1], 0.)
            self.assertAlmostEqual(summary['base_iou'], 100./12)
            self.assertEqual(summary['novel_iou'], 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
