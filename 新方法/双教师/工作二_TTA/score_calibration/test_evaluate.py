"""Synthetic-only score-calibration evaluation tests; no model, GPU or real data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'norm_entropy' / 'evaluate.py'
spec = importlib.util.spec_from_file_location('_random_discriminant_evaluation', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
spec = importlib.util.spec_from_file_location('_random_discriminant_reference', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root):
    # Synthetic root never points at, or mutates, the project's real sealed files.
    data, predictions, selection, cache, score = (root / name for name in
        ('data', 'predictions', 'selection', 'cache', 'score_selection'))
    predictions.mkdir(); selection.mkdir(); cache.mkdir(); score.mkdir()
    plan, protocol, worker, operators = (root / name for name in ('plan.json', 'protocol.txt', 'worker.txt', 'operators.txt'))
    protocol.write_text('synthetic protocol', encoding='utf-8')
    worker.write_text('synthetic worker', encoding='utf-8')
    operators.write_text('synthetic operators', encoding='utf-8')
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=reference.SEED,
                     num_classes=57, num_base=12, bank_manifest_sha256=reference.BANK_SHA,
                     excluded_support_room_count=191, excluded_locked_rooms=[], data_root=str(data),
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False,
                     scenes=[dict(scene=scene, physical_room=scene[:9]) for scene in evaluator.SCENES]))
    plan_sha, protocol_sha = evaluator.sha(plan), evaluator.sha(protocol)
    worker_sha, operators_sha = evaluator.sha(worker), evaluator.sha(operators)
    raw = np.array([23, 23, 8, 48, 48, 35, 199, -1], dtype=np.int32)
    ids = np.arange(len(raw), dtype=np.int64)
    labels = np.array([0, 1, 1, 13, 12, 0, 7, 8], dtype=np.uint8)
    p0 = np.eye(57, dtype=np.float32)[labels]
    p0[0] = 0; p0[0, 0] = .6; p0[0, 1] = .4
    p0[2] = 0; p0[2, 0] = .4; p0[2, 1] = .6
    p0[3] = 0; p0[3, 12] = .4; p0[3, 13] = .6
    p0[5] = 0; p0[5, 0] = .6; p0[5, 13] = .4
    feat = np.ones((len(raw), 256), np.float32)
    feat[1] = 0
    feat[2, 0] = np.nan
    src_files, src_rows = {}, []
    for scene in evaluator.SCENES:
        directory = cache / 'scenes' / scene
        directory.mkdir(parents=True)
        np.savez(directory / 'query.npz', point_id=ids, coord=np.zeros((len(ids), 3), np.float32), feat=feat, prob=p0)
        query_hash = evaluator.sha(directory / 'query.npz')
        write(directory / 'commit.json', dict(scene=scene, status='committed', points=len(ids), query_sha256=query_hash,
              source_seed=reference.SEED, labels_read=False, query_gt_loaded=False, model_state_sha256=evaluator.MODEL_SHA))
        commit_hash = evaluator.sha(directory / 'commit.json')
        src_files['scenes/' + scene + '/query.npz'] = query_hash
        src_files['scenes/' + scene + '/commit.json'] = commit_hash
        src_rows.append(dict(scene=scene, points=len(ids), query_sha256=query_hash, commit_sha256=commit_hash))
        target = data / 'val' / scene
        target.mkdir(parents=True)
        np.save(target / 'segment200.npy', raw)
    identity = dict(plan_sha256=plan_sha, protocol_sha256=evaluator.OLD_PROTOCOL_SHA,
                    extractor_sha256=reference.EXTRACTOR_SHA, config_sha256=reference.CONFIG_SHA,
                    checkpoint_sha256=reference.CHECKPOINT_SHA, model_state_sha256=evaluator.MODEL_SHA,
                    source_seed=reference.SEED)
    write(cache / 'cache_seal.json', dict(schema_version=1, status='sealed', cache_kind='source_val_development',
          scene_count=12, scene_list=list(evaluator.SCENES), labels_read=False, query_gt_loaded=False,
          input_identity=identity, input_identity_sha256=evaluator.json_sha(identity), scenes=src_rows, files=src_files))
    cache_sha = evaluator.sha(cache / 'cache_seal.json')
    ref_worker = root / 'reference_worker.txt'
    ref_worker.write_text('synthetic reference worker', encoding='utf-8')
    fixed = dict(PLAN_SHA=plan_sha, PROTOCOL_SHA=protocol_sha, SOURCE_CACHE_SHA=cache_sha, DATA_ROOT=str(data),
                 REFERENCE_WORKER_SHA=evaluator.sha(ref_worker))
    old_inputs = dict(source_support=evaluator.SOURCE_SUPPORT_SHA, bank=evaluator.BANK_SHA,
                      bank_manifest=evaluator.BANK_MANIFEST_SHA, scene_plan=plan_sha, source_cache=cache_sha,
                      reference_worker=evaluator.OLD_WORKER_SHA, operators=evaluator.OLD_CORE_SHA,
                      protocol=evaluator.SCORE_PROTOCOL_SHA, worker=fixed['REFERENCE_WORKER_SHA'])
    for name in ('selection.json', 'input_identity.json', 'runtime.json', 'cost.json'):
        write(score / name, dict(synthetic=True))
    np.savez(score / 'support_oof.npz', synthetic=np.array([1]))
    projection = np.zeros((256, 512), dtype=np.float64)
    projection_sha = evaluator.hashlib.sha256(projection.tobytes()).hexdigest()
    fixed['PROJECTION_SHA'] = projection_sha
    models = dict(W=projection, zero_B=np.zeros((512, 57), np.float64),
                  zero_lambda_abs=np.asarray(.1, dtype=np.float64), zero_residual=np.asarray(0., dtype=np.float64))
    np.savez(score / 'models.npz', **models)
    write(score / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select', inputs=old_inputs,
          query_labels_read=False, files={path.name: evaluator.sha(path) for path in score.iterdir()}))
    fixed['SCORE_SELECTION_SHA'] = evaluator.sha(score / 'selection_seal.json')
    inputs = dict(source_support=evaluator.SOURCE_SUPPORT_SHA, bank=evaluator.BANK_SHA,
                  bank_manifest=evaluator.BANK_MANIFEST_SHA, scene_plan=plan_sha, source_cache=cache_sha,
                  reference_worker=fixed['REFERENCE_WORKER_SHA'], operators=operators_sha,
                  protocol=protocol_sha, worker=worker_sha, score_selection=fixed['SCORE_SELECTION_SHA'])
    chosen = {'linear': dict(alpha=0., lambda_rel=None, temperature=None),
              'random_linear': dict(alpha=.05, lambda_rel=.1, temperature=.02),
              'random_relu': dict(alpha=.1, lambda_rel=.01, temperature=.02)}
    variants = {}
    for variant, selected in chosen.items():
        temp_by_lambda = {str(ridge): dict(temperature=.02, inverse_temperature=50., nll_before_T1=1., nll_after=.9,
                          derivative_lower=-1., derivative_upper=1., derivative_final=0.,
                          bracket=dict(initial=[.0001, 10000.], final=[50., 50.]), boundary='interior', iterations=80)
                          for ridge in evaluator.LAMBDA_RELS}
        grid = [dict(alpha=0., lambda_rel=None, temperature=None, nll=1.)]
        grid.extend(dict(alpha=alpha, lambda_rel=ridge, temperature=.02,
                         nll=.9 if (alpha, ridge) == (selected['alpha'], selected['lambda_rel']) else 1.1)
                    for ridge in evaluator.LAMBDA_RELS for alpha in evaluator.ALPHAS if alpha != 0)
        nll = 1. if selected['alpha'] == 0 else .9
        variants[variant] = dict(selected, baseline_nll=1., selected_nll=nll, improvement=1.-nll,
                                 grid=grid, grid_declared=True, temp_by_lambda=temp_by_lambda,
                                 temperature_fit_count=3, timings=[])
    selection_data = dict(variants=variants, any_nonzero=True, projection_sha256=projection_sha, source_model_saw_support=True,
                          selection_is_unbiased_evaluation=False, query_labels_read=False)
    write(selection / 'selection.json', selection_data)
    np.savez(selection / 'support_oof.npz', synthetic=np.array([1]))
    models = dict(W=projection, zero_B=np.zeros((512, 57), np.float64),
                  zero_lambda_abs=np.asarray(.1, dtype=np.float64), zero_residual=np.asarray(0., dtype=np.float64))
    for variant, dim in (('linear', 256), ('random_linear', 512), ('random_relu', 512)):
        fitted = chosen[variant]['alpha'] != 0
        models[variant + '_B'] = np.zeros((dim if fitted else 0, 57), np.float64)
        models[variant + '_fitted'] = np.asarray(fitted)
        models[variant + '_lambda_abs'] = np.asarray(.1 if fitted else 0., np.float64)
        models[variant + '_residual'] = np.asarray(0., np.float64)
    np.savez(selection / 'models.npz', **models)
    def ident(input_values):
        return dict(inputs=input_values, source_seed=reference.SEED, projection_seed=42, source_model_update_count=0,
                    source_model_state_sha256=evaluator.MODEL_SHA, source_model_forward_executed=False,
                    support_labels_authorized=True, query_labels_read=False,
                    source_model_saw_support=True, source_support_cache_seal_sha256=evaluator.SOURCE_SEAL_SHA)
    write(selection / 'input_identity.json', ident(inputs))
    write(selection / 'runtime.json', dict(synthetic=True))
    write(selection / 'cost.json', dict(synthetic=True))
    write(selection / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select', inputs=inputs,
          query_labels_read=False, files={path.name: evaluator.sha(path) for path in selection.iterdir()}))
    selection_sha = evaluator.sha(selection / 'selection_seal.json')
    write(selection / 'summary.json', dict(status='completed', completed=True, stage='select', engineering_passed=True,
          fit_count=2, closed_form_solve_count=2, temperature_fit_count=9, source_model_update_count=0, final_model_count=2,
          old_score_selection_seal_sha256=fixed['SCORE_SELECTION_SHA'],
          query_labels_read=False, selection_seal_sha256=selection_sha, source_model_forward_executed=False,
          evaluation_performed=False, secondary_errors=[], any_nonzero=True, chosen=chosen))
    pred_inputs = dict(inputs, selection_seal=selection_sha)
    write(predictions / 'input_identity.json', ident(pred_inputs))
    write(predictions / 'runtime.json', dict(synthetic=True))
    write(predictions / 'cost.json', dict(synthetic=True))
    prob = np.stack([p0.copy() for _ in range(5)])
    prob[3, 4, :] = 0; prob[3, 4, 12] = 1
    prob[4, 0, :] = 0; prob[4, 0, 1] = 1
    prob[4, 3, :] = 0; prob[4, 3, 12] = 1
    prob[4, 5, :] = 0; prob[4, 5, 13] = 1
    prob[4, 0, 1], prob[4, 0, 2] = .75, .25
    pred = prob.argmax(axis=2).astype(np.uint8)
    checks = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
                  projection_sha256=projection_sha, model_parameters_unchanged=True,
                  source_zero_exact=True, source_zero_argmax_equal=True, point_id_is_raw_row=True,
                  invalid_feature_count=2, invalid_feature_rows=[1, 2], probability_finite_normalized=True,
                  selection=chosen, cpu_gpu_score_max_abs=dict(linear=None, random_linear=0., random_relu=0.),
                  cpu_gpu_score_reason=dict(linear='alpha_zero_no_score', random_linear=None, random_relu=None),
                  fp64_to_fp32_max_abs=dict(linear=0., random_linear=0., random_relu=0.))
    rows = []
    for scene in evaluator.SCENES:
        paths = dict(prediction='predictions_' + scene + '.npz', probability='probabilities_' + scene + '.npz',
                     sample='sample_' + scene + '.npz', checks='checks_' + scene + '.json')
        np.savez(predictions / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=pred,
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(predictions / paths['probability'], scene=np.asarray(scene), point_id=ids, prob=prob,
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(predictions / paths['sample'], synthetic=np.array([1]))
        write(predictions / paths['checks'], checks)
        rows.append(dict(scene=scene, points=len(ids), paths=paths, invalid_feature_count=2,
                         sha256={key: evaluator.sha(predictions / name) for key, name in paths.items()}))
    write(predictions / 'prediction_seal.json', dict(schema_version=1, status='sealed', stage='full',
          branches=list(evaluator.BRANCHES), inputs=pred_inputs, query_labels_read=False, evaluation_performed=False,
          formal_eligible=False, scene_predictions=rows, files={p.name: evaluator.sha(p) for p in predictions.iterdir()}))
    write(predictions / 'summary.json', dict(status='completed', completed=True, stage='full', engineering_passed=True,
          scene_count=12, fit_count=0, closed_form_solve_count=0, temperature_fit_count=0,
          source_model_update_count=0, query_labels_read=False, source_model_forward_executed=False,
          evaluation_performed=False, secondary_errors=[], selection_seal_sha256=selection_sha,
          prediction_seal_sha256=evaluator.sha(predictions / 'prediction_seal.json'), elapsed_seconds=1.))
    return dict(root=root, data=data, predictions=predictions, selection=selection, score=score, cache=cache, plan=plan,
                protocol=protocol, worker=worker, operators=operators, ref_worker=ref_worker, worker_sha=worker_sha,
                operators_sha=operators_sha, fixed=fixed, chosen=chosen, ids=ids, prob=prob, pred=pred)


def reseal(case, seal):
    write(case['predictions'] / 'prediction_seal.json', seal)
    path = case['predictions'] / 'summary.json'
    summary = read(path)
    summary['prediction_seal_sha256'] = evaluator.sha(case['predictions'] / 'prediction_seal.json')
    write(path, summary)


def update_member(case, index, kind):
    seal = read(case['predictions'] / 'prediction_seal.json')
    row = seal['scene_predictions'][index]
    name = row['paths'][kind]
    row['sha256'][kind] = seal['files'][name] = evaluator.sha(case['predictions'] / name)
    reseal(case, seal)


def argv(case, out):
    values = dict(mode='full', prediction_dir=case['predictions'],
                  prediction_seal_sha256=evaluator.sha(case['predictions'] / 'prediction_seal.json'),
                  selection_dir=case['selection'], selection_seal_sha256=evaluator.sha(case['selection'] / 'selection_seal.json'),
                  score_selection_dir=case['score'], score_selection_seal_sha256=case['fixed']['SCORE_SELECTION_SHA'],
                  source_cache_dir=case['cache'], scene_plan=case['plan'], protocol=case['protocol'],
                  worker=case['worker'], worker_sha256=case['worker_sha'], operators=case['operators'],
                  operators_sha256=case['operators_sha'], reference_worker=case['ref_worker'],
                  reference_worker_sha256=case['fixed']['REFERENCE_WORKER_SHA'],
                  reference_evaluator=REFERENCE, out_dir=out)
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


def run(case, out):
    with mock.patch.multiple(evaluator, **case['fixed']), \
         mock.patch.multiple(reference, PLAN_SHA=case['fixed']['PLAN_SHA'], DATA_ROOT=str(case['data'])), \
         mock.patch.object(evaluator, 'load_reference', return_value=reference):
        return evaluator.main(argv(case, out))


class ScoreCalibrationTests(unittest.TestCase):
    def test_full_run_metrics_and_gt_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder)); out = Path(folder) / 'out'
            predictions, probabilities, checks = [], [], []
            real_load, real_verify, real_target = np.load, evaluator.verify_files, reference.read_target
            def load(path, *args, **kwargs):
                if Path(path).parent == case['predictions']:
                    if Path(path).name.startswith('predictions_'): predictions.append(Path(path).name)
                    if Path(path).name.startswith('probabilities_'): probabilities.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def verify(*args):
                real_verify(*args)
                checks.append((args[2], len(predictions), len(probabilities)))
            def target(*args):
                self.assertIn(('prediction_seal.json', 12, 12), checks)
                self.assertGreaterEqual(checks.count(('selection_seal.json', 12, 12)), 2)
                return real_target(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                 mock.patch.object(reference, 'read_target', side_effect=target) as access:
                self.assertEqual(run(case, out), 0)
            self.assertEqual(access.call_count, 12)
            result = read(out / 'evaluation.json')
            self.assertEqual(result['target_present']['evaluated_points'], 72)
            self.assertEqual(result['target_present']['ignored_points'], 24)
            self.assertEqual(result['selection']['variants']['linear']['alpha'], 0.)
            self.assertEqual(result['selection_fit_count'], 2)
            self.assertEqual(result['selection_temperature_fit_count'], 9)
            self.assertEqual(result['score_selection_seal_sha256'], case['fixed']['SCORE_SELECTION_SHA'])
            self.assertEqual(case['prob'][0, 0, 2], 0.)
            self.assertGreater(case['prob'][4, 0, 2], 0.)
            self.assertEqual(set(result['aggregate']['random_relu']['comparisons']),
                             {'vs_source', 'vs_zero_update', 'vs_linear', 'vs_random_linear'})
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (12, 5, 57, 57))
                self.assertEqual(z['confusion'].shape, (5, 57, 57))
                self.assertEqual(int(z['confusion'][4, 0, 1]), 24)
                self.assertEqual(int(z['confusion'][4, 12, 12]), 24)
                np.testing.assert_array_equal(z['confusion'], z['scene_confusion'].sum(axis=0))
            for name, digest in read(out / 'evaluation_seal.json')['files'].items():
                self.assertEqual(evaluator.sha(out / name), digest)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                run(case, out)

    def test_selection_binding_and_no_query_fit(self):
        for problem in ('selection_summary', 'selection_file', 'query_selection', 'query_fit', 'worker', 'identity',
                        'old_score', 'temperature_count'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                if problem == 'selection_summary':
                    path = case['selection'] / 'summary.json'; summary = read(path)
                    summary['chosen']['linear']['alpha'] = .5; write(path, summary)
                elif problem == 'selection_file':
                    (case['selection'] / 'cost.json').write_text('tampered', encoding='utf-8')
                elif problem == 'old_score':
                    (case['score'] / 'support_oof.npz').write_bytes(b'tampered')
                elif problem == 'temperature_count':
                    path = case['selection'] / 'summary.json'; summary = read(path)
                    summary['temperature_fit_count'] = 8; write(path, summary)
                elif problem == 'query_fit':
                    path = case['predictions'] / 'summary.json'; summary = read(path)
                    summary['fit_count'] = 1; write(path, summary)
                elif problem == 'identity':
                    path = case['predictions'] / 'input_identity.json'; identity = read(path)
                    identity['source_model_forward_executed'] = True; write(path, identity)
                    seal = read(case['predictions'] / 'prediction_seal.json')
                    seal['files']['input_identity.json'] = evaluator.sha(path); reseal(case, seal)
                else:
                    seal = read(case['predictions'] / 'prediction_seal.json')
                    seal['inputs']['selection_seal' if problem == 'query_selection' else 'worker'] = 'f' * 64
                    reseal(case, seal)
                with mock.patch.object(reference, 'read_target') as access:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    access.assert_not_called()

    def test_alpha_zero_and_fallback_and_zero_support(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            scene = evaluator.SCENES[-1]
            source_path = case['cache'] / 'scenes' / scene / 'query.npz'
            with np.load(source_path, allow_pickle=False) as data:
                query = {key: data[key] for key in data.files}
            query['feat'][:] = 0
            np.savez(source_path, **query)
            cache_seal_path = case['cache'] / 'cache_seal.json'
            cache_seal = read(cache_seal_path)
            row = cache_seal['scenes'][-1]
            row['query_sha256'] = evaluator.sha(source_path)
            cache_seal['files']['scenes/' + scene + '/query.npz'] = row['query_sha256']
            commit_path = case['cache'] / 'scenes' / scene / 'commit.json'
            commit = read(commit_path); commit['query_sha256'] = row['query_sha256']; write(commit_path, commit)
            row['commit_sha256'] = evaluator.sha(commit_path)
            cache_seal['files']['scenes/' + scene + '/commit.json'] = row['commit_sha256']
            write(cache_seal_path, cache_seal)
            case['fixed']['SOURCE_CACHE_SHA'] = evaluator.sha(cache_seal_path)
            old_path = case['score'] / 'selection_seal.json'
            old_seal = read(old_path); old_seal['inputs']['source_cache'] = case['fixed']['SOURCE_CACHE_SHA']
            write(old_path, old_seal); case['fixed']['SCORE_SELECTION_SHA'] = evaluator.sha(old_path)
            selection_seal_path = case['selection'] / 'selection_seal.json'
            select_seal = read(selection_seal_path)
            select_seal['inputs'].update(source_cache=case['fixed']['SOURCE_CACHE_SHA'],
                                         score_selection=case['fixed']['SCORE_SELECTION_SHA'])
            select_identity_path = case['selection'] / 'input_identity.json'
            select_identity = read(select_identity_path)
            select_identity['inputs'] = select_seal['inputs']; write(select_identity_path, select_identity)
            select_seal['files']['input_identity.json'] = evaluator.sha(select_identity_path)
            write(selection_seal_path, select_seal)
            selection_sha = evaluator.sha(selection_seal_path)
            select_summary_path = case['selection'] / 'summary.json'
            select_summary = read(select_summary_path); select_summary['selection_seal_sha256'] = selection_sha
            select_summary['old_score_selection_seal_sha256'] = case['fixed']['SCORE_SELECTION_SHA']
            write(select_summary_path, select_summary)
            pred_seal_path = case['predictions'] / 'prediction_seal.json'
            pred_seal = read(pred_seal_path)
            pred_seal['inputs'].update(source_cache=case['fixed']['SOURCE_CACHE_SHA'], selection_seal=selection_sha,
                                       score_selection=case['fixed']['SCORE_SELECTION_SHA'])
            pred_identity_path = case['predictions'] / 'input_identity.json'
            pred_identity = read(pred_identity_path); pred_identity['inputs'] = pred_seal['inputs']; write(pred_identity_path, pred_identity)
            pred_seal['files']['input_identity.json'] = evaluator.sha(pred_identity_path)
            row = pred_seal['scene_predictions'][-1]
            row['invalid_feature_count'] = len(case['ids'])
            checks_path = case['predictions'] / row['paths']['checks']
            checks = read(checks_path); checks['invalid_feature_count'] = len(case['ids'])
            checks['invalid_feature_rows'] = case['ids'].tolist()
            for variant in ('random_relu', 'random_linear'):
                checks['cpu_gpu_score_max_abs'][variant] = None
                checks['cpu_gpu_score_reason'][variant] = 'no_valid_first16'
            write(checks_path, checks)
            row['sha256']['checks'] = pred_seal['files'][row['paths']['checks']] = evaluator.sha(checks_path)
            prob = np.stack([query['prob']] * 5)
            pred = prob.argmax(axis=2).astype(np.uint8)
            for key, array_name, value in (('prediction', 'pred', pred), ('probability', 'prob', prob)):
                path = case['predictions'] / row['paths'][key]
                np.savez(path, scene=np.asarray(scene), point_id=case['ids'], branches=np.asarray(evaluator.BRANCHES),
                         **{array_name: value})
                row['sha256'][key] = pred_seal['files'][row['paths'][key]] = evaluator.sha(path)
            summary_path = case['predictions'] / 'summary.json'
            summary = read(summary_path); summary['selection_seal_sha256'] = selection_sha; write(summary_path, summary)
            reseal(case, pred_seal)
            self.assertEqual(run(case, Path(folder) / 'out'), 0)
        for problem in ('alpha0', 'fallback', 'fallback_rows', 'source_cache'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder)); seal = read(case['predictions'] / 'prediction_seal.json')
                row = seal['scene_predictions'][-1]
                if problem == 'fallback_rows':
                    path = case['predictions'] / row['paths']['checks']; checks = read(path)
                    checks['invalid_feature_rows'] = [1, 3]; write(path, checks); update_member(case, -1, 'checks')
                elif problem == 'source_cache':
                    path = case['cache'] / 'scenes' / evaluator.SCENES[-1] / 'query.npz'
                    path.write_bytes(b'altered')
                else:
                    path = case['predictions'] / row['paths']['probability']; prob = case['prob'].copy()
                    if problem == 'alpha0': prob[2, 0] = prob[4, 0]
                    elif problem == 'fallback': prob[4, 1, :2] = [.25, .75]
                    else: prob[4, 0, 1], prob[4, 0, 2] = .75, .25
                    pred = prob.argmax(axis=2).astype(np.uint8)
                    np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=case['ids'], prob=prob,
                             branches=np.asarray(evaluator.BRANCHES)); update_member(case, -1, 'probability')
                    ppath = case['predictions'] / row['paths']['prediction']
                    np.savez(ppath, scene=np.asarray(evaluator.SCENES[-1]), point_id=case['ids'], pred=pred,
                             branches=np.asarray(evaluator.BRANCHES)); update_member(case, -1, 'prediction')
                with mock.patch.object(reference, 'read_target') as access:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    access.assert_not_called()

    def test_score_diagnostics_and_prediction_schema(self):
        for problem in ('bad_reason', 'score_diff', 'bad_point_id', 'bad_probability', 'smoke'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder)); seal = read(case['predictions'] / 'prediction_seal.json')
                row = seal['scene_predictions'][-1]
                if problem in ('bad_reason', 'score_diff'):
                    path = case['predictions'] / row['paths']['checks']; checks = read(path)
                    if problem == 'bad_reason': checks['cpu_gpu_score_reason']['linear'] = None
                    else: checks['cpu_gpu_score_max_abs']['random_relu'] = 1e-7
                    write(path, checks); update_member(case, -1, 'checks')
                elif problem == 'smoke':
                    seal['stage'] = 'smoke'; reseal(case, seal)
                else:
                    kind = 'prediction' if problem == 'bad_point_id' else 'probability'
                    path = case['predictions'] / row['paths'][kind]
                    if problem == 'bad_point_id':
                        ids = case['ids'].copy(); ids[-1] = ids[-2]
                        np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=ids, pred=case['pred'],
                                 branches=np.asarray(evaluator.BRANCHES))
                    else:
                        prob = case['prob'].copy(); prob[4, 0, 0] = np.nan
                        np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=case['ids'], prob=prob,
                                 branches=np.asarray(evaluator.BRANCHES))
                    update_member(case, -1, kind)
                with mock.patch.object(reference, 'read_target') as access:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    access.assert_not_called()

    def test_post_load_recheck_rejects_tamper_before_target(self):
        for problem in ('prediction', 'selection', 'source', 'models', 'old_score'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder)); count = []
                original = evaluator.verify_files
                def verify(*args):
                    name = args[2]
                    if name == 'prediction_seal.json':
                        count.append(True)
                        if len(count) == 2:
                            target = {'prediction': case['predictions'] / 'cost.json',
                                      'selection': case['selection'] / 'cost.json',
                                      'models': case['selection'] / 'models.npz',
                                      'old_score': case['score'] / 'support_oof.npz',
                                      'source': case['cache'] / 'scenes' / evaluator.SCENES[-1] / 'query.npz'}[problem]
                            target.write_bytes(b'tamper')
                    return original(*args)
                with mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                     mock.patch.object(reference, 'read_target') as access:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    access.assert_not_called()
                self.assertFalse(read(Path(folder) / 'out/summary.json')['query_labels_read'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
