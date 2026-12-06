"""Synthetic-only tests of sealed two-view marginal entropy evaluation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'norm_entropy' / 'evaluate.py'
spec = importlib.util.spec_from_file_location('_memo_adaptation_evaluation', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
spec = importlib.util.spec_from_file_location('_memo_adaptation_reference', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root):
    data, predictions = root / 'data', root / 'predictions'
    predictions.mkdir()
    plan, protocol, worker, operators, ref_worker = (root / name for name in
        ('plan.json', 'protocol.txt', 'worker.txt', 'operators.txt', 'ref_worker.txt'))
    protocol.write_text('synthetic protocol', encoding='utf-8')
    worker.write_text('synthetic worker', encoding='utf-8')
    operators.write_text('synthetic operators', encoding='utf-8')
    ref_worker.write_text('synthetic reference worker', encoding='utf-8')
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=reference.SEED,
                     num_classes=57, num_base=12, bank_manifest_sha256=reference.BANK_SHA,
                     excluded_support_room_count=191, excluded_locked_rooms=[], data_root=str(data),
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False,
                     scenes=[dict(scene=scene, physical_room=scene[:9]) for scene in evaluator.SCENES]))
    fixed = dict(PLAN_SHA=evaluator.sha(plan), PROTOCOL_SHA=evaluator.sha(protocol),
                 REFERENCE_WORKER_SHA=evaluator.sha(ref_worker), DATA_ROOT=str(data))
    worker_sha, operators_sha = evaluator.sha(worker), evaluator.sha(operators)
    inputs = dict(scene_plan=fixed['PLAN_SHA'], source_cache=reference.CACHE_SHA, extractor=reference.EXTRACTOR_SHA,
                  config=reference.CONFIG_SHA, checkpoint=reference.CHECKPOINT_SHA, reference_worker=fixed['REFERENCE_WORKER_SHA'],
                  operators=operators_sha, protocol=fixed['PROTOCOL_SHA'], worker=worker_sha)
    write(predictions / 'input_identity.json', dict(inputs=inputs, source_seed=reference.SEED,
          query_labels_read=False, source_sha256=reference.SOURCE_SHA, registration_sha256=reference.REGISTRATION_SHA,
          model_state_sha256=reference.MODEL_SHA))
    write(predictions / 'runtime.json', dict(synthetic=True))
    write(predictions / 'cost.json', dict(elapsed_seconds=10, scenes=[]))
    # segment200 indices 23 and 8 are base 0/1; 48 and 35 are novel 12/13.
    raw = np.array([23, 23, 8, 48, 48, 35, 199, -1], dtype=np.int32)
    ids = np.arange(raw.size, dtype=np.int64)
    pred = np.array([[0, 1, 1, 13, 12, 0, 7, 8], [0, 1, 1, 13, 12, 0, 7, 8],
                     [0, 0, 1, 13, 12, 0, 7, 8], [0, 1, 1, 13, 12, 0, 7, 8],
                     [0, 1, 1, 12, 12, 0, 7, 8], [0, 0, 0, 12, 12, 13, 9, 8],
                     [0, 1, 1, 13, 12, 13, 7, 8]], dtype=np.uint8)
    prob = np.eye(57, dtype=np.float32)[pred]
    near = np.float32(.5)
    below = np.nextafter(near, np.float32(0))
    above = np.nextafter(near, np.float32(1))
    prob[0, 0, :2] = (near, near)
    prob[1, 0, :2] = (near, near)
    prob[3, 0, :2] = (below, above)
    pred[3, 0] = 1
    prob[3, 0] = ((prob[0, 0].astype(np.float64) + prob[3, 0].astype(np.float64)) / 2).astype(np.float32)
    arms = {name: dict(lr=lr, optimizer_steps=1, gradient_tensors=1, grad_norm=1.,
                       norm_update_l2=0. if lr == 0 else 0.1)
            for name, lr in (('zero_update', 0.), ('entropy_half', .0005), ('mean_entropy', .001),
                             ('marginal_entropy', .001), ('repeat_marginal', .001))}
    for name, views in (('mean_entropy', ('view0', 'rotate90')), ('marginal_entropy', ('view0', 'rotate90')),
                        ('repeat_marginal', ('view0', 'repeat0'))):
        arms[name]['replay'] = {view: dict(max_abs_diff=0., argmax_different=1) for view in views}
    checks = dict(query_labels_read=False, source_definition='independent frozen extractor',
                  historical_comparison_role='historical diagnostic only, not a parity gate',
                  raw_axis_identity=True, inverse_none=True, constant_ignore_only=True,
                  fragment_input_unchanged=True, augmentation_restored=True, model_restored=True,
                  rng_restored=True, backend_unchanged=True,
                  model_sha256_before=reference.MODEL_SHA, model_sha256_after=reference.MODEL_SHA,
                  stat_view0_vs_reference=dict(max_abs_diff=0., argmax_different=0),
                  grad_source_vs_reference=dict(max_abs_diff=0., argmax_different=0),
                  zero_update_vs_reference=dict(max_abs_diff=0., argmax_different=0),
                  branch_checks=arms, historical_cache_vs_reference=dict(max_abs_diff=.1, argmax_different=123))
    rows = []
    for scene in evaluator.SCENES:
        target = data / 'val' / scene
        target.mkdir(parents=True)
        np.save(target / 'segment200.npy', raw)
        paths = {kind: stem + '_' + scene + suffix for kind, stem, suffix in
                 (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
                  ('sample', 'sample', '.npz'), ('adaptation_state', 'adaptation_state', '.npz'),
                  ('view_statistics', 'view_statistics', '.npz'), ('checks', 'checks', '.json'))}
        np.savez(predictions / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=pred,
                 branches=np.asarray(evaluator.BRANCHES))
        np.savez(predictions / paths['probability'], scene=np.asarray(scene), point_id=ids, prob=prob,
                 branches=np.asarray(evaluator.BRANCHES))
        for name in ('sample', 'adaptation_state'):
            np.savez(predictions / paths[name], synthetic=np.array([1]))
        stat_prob32 = np.stack([prob[0], prob[0], prob[0]])
        stat_prob32[2, 0, :2] = (below, above)
        stat_prob64 = stat_prob32.astype(np.float64)
        stat_prob64 /= stat_prob64.sum(axis=2, keepdims=True)
        np.savez(predictions / paths['view_statistics'], scene=np.asarray(scene), point_id=ids,
                 views=np.asarray(('view0', 'repeat0', 'rotate90')), prob32=stat_prob32,
                 prob64=stat_prob64, mass64=np.ones((3, len(ids)), dtype=np.float64))
        write(predictions / paths['checks'], checks)
        rows.append(dict(scene=scene, points=len(ids), paths=paths,
                         sha256={kind: evaluator.sha(predictions / path) for kind, path in paths.items()}))
    files = {path.name: evaluator.sha(path) for path in predictions.iterdir()}
    seal = dict(schema_version=1, status='sealed', mode='full', branches=list(evaluator.BRANCHES), inputs=inputs,
                files=files, scene_predictions=rows, query_labels_read=False, evaluation_performed=False,
                formal_eligible=False)
    write(predictions / 'prediction_seal.json', seal)
    write(predictions / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, mode='full',
          scene_count=12, fit_count=48, zero_lr_step_count=12, query_labels_read=False, evaluation_performed=False,
          elapsed_seconds=10, prediction_seal_sha256=evaluator.sha(predictions / 'prediction_seal.json')))
    return dict(root=root, data=data, predictions=predictions, plan=plan, protocol=protocol, worker=worker,
                operators=operators, ref_worker=ref_worker, worker_sha=worker_sha, operators_sha=operators_sha,
                fixed=fixed, ids=ids, pred=pred, prob=prob)


def reseal(case, seal):
    write(case['predictions'] / 'prediction_seal.json', seal)
    summary_path = case['predictions'] / 'summary.json'
    summary = read(summary_path)
    summary['prediction_seal_sha256'] = evaluator.sha(case['predictions'] / 'prediction_seal.json')
    write(summary_path, summary)


def update_member(case, index, kind):
    seal = read(case['predictions'] / 'prediction_seal.json')
    row = seal['scene_predictions'][index]
    name = row['paths'][kind]
    row['sha256'][kind] = seal['files'][name] = evaluator.sha(case['predictions'] / name)
    reseal(case, seal)


def argv(case, out):
    values = dict(mode='full', prediction_dir=case['predictions'],
                  prediction_seal_sha256=evaluator.sha(case['predictions'] / 'prediction_seal.json'),
                  scene_plan=case['plan'], protocol=case['protocol'], worker=case['worker'],
                  worker_sha256=case['worker_sha'], operators=case['operators'], operators_sha256=case['operators_sha'],
                  reference_worker=case['ref_worker'], reference_evaluator=REFERENCE, out_dir=out)
    return [part for key, value in values.items() for part in ('--' + key.replace('_', '-'), str(value))]


def run(case, out):
    with mock.patch.multiple(evaluator, **case['fixed']), \
         mock.patch.multiple(reference, PLAN_SHA=case['fixed']['PLAN_SHA'], DATA_ROOT=str(case['data'])), \
         mock.patch.object(evaluator, 'load_reference', return_value=reference):
        return evaluator.main(argv(case, out))


class MemoAdaptationTests(unittest.TestCase):
    def test_full_run_metrics_and_pre_label_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            out = Path(folder) / 'out'
            loaded_predictions, loaded_probabilities, checks = [], [], []
            real_load, real_verify, real_target = np.load, evaluator.verify_files, reference.read_target
            def load(path, *args, **kwargs):
                if Path(path).parent == case['predictions']:
                    if Path(path).name.startswith('predictions_'):
                        loaded_predictions.append(Path(path).name)
                    elif Path(path).name.startswith('probabilities_'):
                        loaded_probabilities.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def verify(*args):
                real_verify(*args)
                checks.append((len(loaded_predictions), len(loaded_probabilities)))
            def target(*args):
                self.assertEqual(checks[1], (12, 12))
                return real_target(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                 mock.patch.object(reference, 'read_target', side_effect=target) as target_calls:
                self.assertEqual(run(case, out), 0)
            self.assertEqual(target_calls.call_count, 12)
            self.assertEqual(checks, [(0, 0), (12, 12), (12, 12)])
            result = read(out / 'evaluation.json')
            self.assertEqual(result['target_present']['evaluated_points'], 72)
            self.assertEqual(result['target_present']['ignored_points'], 24)
            main = result['aggregate']['marginal_entropy']
            self.assertAlmostEqual(main['metrics']['base_iou'], 100 * (2 / 3) / 12)
            self.assertAlmostEqual(main['metrics']['novel_iou'], 100 * 2 / 45)
            self.assertEqual(set(main['comparisons']), {'vs_source', 'vs_zero_update', 'vs_entropy_half', 'vs_rotate_vote',
                                                        'vs_mean_entropy', 'vs_repeat_marginal'})
            changes = main['comparisons']['vs_source']['transition']
            self.assertEqual((changes['changed_all_points'], changes['changed'], changes['corrected'], changes['damaged']),
                             (60, 48, 36, 12))
            self.assertEqual(result['per_scene'][evaluator.SCENES[0]]['prediction_diagnostics']
                             ['checks']['historical_cache_vs_reference']['argmax_different'], 123)
            self.assertEqual(result['per_scene'][evaluator.SCENES[0]]['prediction_diagnostics']
                             ['vote_cache_argmax_different'], 1)
            self.assertEqual(result['prediction_fit_count'], 48)
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (12, 7, 57, 57))
                self.assertEqual(z['confusion'].shape, (7, 57, 57))
                self.assertEqual(z['confusion'][5, 0, 0], 24)
                np.testing.assert_array_equal(z['confusion'], z['scene_confusion'].sum(axis=0))
            for name, digest in read(out / 'evaluation_seal.json')['files'].items():
                self.assertEqual(evaluator.sha(out / name), digest)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                run(case, out)

    def test_bad_summary_and_seal_fail_before_target(self):
        for problem in ('smoke_summary', 'wrong_fit', 'wrong_zero_steps', 'labels_read', 'smoke_seal',
                        'wrong_worker', 'missing_member', 'wrong_identity'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                if problem in ('smoke_summary', 'wrong_fit', 'wrong_zero_steps', 'labels_read'):
                    path = case['predictions'] / 'summary.json'
                    data = read(path)
                    key, value = {'smoke_summary': ('mode', 'smoke'), 'wrong_fit': ('fit_count', 12),
                                  'wrong_zero_steps': ('zero_lr_step_count', 0), 'labels_read': ('query_labels_read', True)}[problem]
                    data[key] = value
                    write(path, data)
                elif problem == 'missing_member':
                    (case['predictions'] / 'cost.json').unlink()
                elif problem == 'wrong_identity':
                    path = case['predictions'] / 'input_identity.json'
                    identity = read(path)
                    identity['model_state_sha256'] = 'f' * 64
                    write(path, identity)
                    seal = read(case['predictions'] / 'prediction_seal.json')
                    seal['files']['input_identity.json'] = evaluator.sha(path)
                    reseal(case, seal)
                else:
                    seal = read(case['predictions'] / 'prediction_seal.json')
                    if problem == 'smoke_seal':
                        seal['mode'] = 'smoke'
                    else:
                        seal['inputs']['worker'] = 'f' * 64
                    reseal(case, seal)
                with mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    target.assert_not_called()

    def test_probability_prediction_schema_and_parity_fail_before_target(self):
        problems = ('point_id', 'branch_order', 'range', 'nonfinite', 'prob_pred_mismatch', 'prob_parity',
                    'grad_source_evidence', 'zero_evidence', 'stat_evidence', 'replay_evidence',
                    'changed_source_model', 'zero_update_changed', 'vote', 'view0_stat', 'stat_axis')
        for problem in problems:
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                seal = read(case['predictions'] / 'prediction_seal.json')
                row = seal['scene_predictions'][-1]
                if problem in ('grad_source_evidence', 'zero_evidence', 'stat_evidence', 'replay_evidence',
                               'changed_source_model', 'zero_update_changed'):
                    path = case['predictions'] / row['paths']['checks']
                    checks = read(path)
                    if problem == 'grad_source_evidence':
                        checks['grad_source_vs_reference']['argmax_different'] = 1
                    elif problem == 'zero_evidence':
                        checks['zero_update_vs_reference']['max_abs_diff'] = 0.001
                    elif problem == 'stat_evidence':
                        checks['stat_view0_vs_reference']['argmax_different'] = 1
                    elif problem == 'replay_evidence':
                        checks['branch_checks']['marginal_entropy']['replay']['rotate90']['max_abs_diff'] = 0.001
                    elif problem == 'changed_source_model':
                        checks['model_sha256_after'] = 'f' * 64
                    else:
                        checks['branch_checks']['zero_update']['norm_update_l2'] = .1
                    write(path, checks)
                    update_member(case, -1, 'checks')
                elif problem in ('vote', 'view0_stat', 'stat_axis'):
                    path = case['predictions'] / row['paths']['view_statistics']
                    ids = case['ids'].copy()
                    p32 = np.stack([case['prob'][0], case['prob'][0], case['prob'][0]])
                    if problem == 'stat_axis':
                        ids[-1] = ids[-2]
                    elif problem == 'view0_stat':
                        p32[0, 0] = np.eye(57, dtype=np.float32)[1]
                    else:
                        p32[2, 0] = np.eye(57, dtype=np.float32)[1]
                        p32[2, 0, 0] = .1
                        p32[2, 0, 1] = .9
                        p32[0, 0, 0] = .4
                        p32[0, 0, 1] = .6
                    np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=ids,
                             views=np.asarray(('view0', 'repeat0', 'rotate90')), prob32=p32,
                             prob64=p32.astype(np.float64), mass64=np.ones((3, len(ids)), dtype=np.float64))
                    update_member(case, -1, 'view_statistics')
                elif problem in ('point_id', 'branch_order', 'range'):
                    path = case['predictions'] / row['paths']['prediction']
                    ids, pred, branches = case['ids'].copy(), case['pred'].copy(), np.asarray(evaluator.BRANCHES)
                    if problem == 'point_id':
                        ids[-1] = ids[-2]
                    elif problem == 'branch_order':
                        branches = branches[::-1]
                    else:
                        pred[4, 0] = 57
                    np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=ids, pred=pred, branches=branches)
                    update_member(case, -1, 'prediction')
                else:
                    path = case['predictions'] / row['paths']['probability']
                    prob = case['prob'].copy()
                    if problem == 'nonfinite':
                        prob[4, 0, 0] = np.nan
                    elif problem == 'prob_pred_mismatch':
                        prob[4, 0] = np.eye(57, dtype=np.float32)[1]
                    else:
                        prob[1, 0, 0], prob[1, 0, 1] = .999, .001
                    np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=case['ids'], prob=prob,
                             branches=np.asarray(evaluator.BRANCHES))
                    update_member(case, -1, 'probability')
                with mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    target.assert_not_called()

    def test_all_predictions_resident_before_seal_recheck(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            counts, calls = [], []
            original_load, original_verify = np.load, evaluator.verify_files
            def load(path, *args, **kwargs):
                if Path(path).parent == case['predictions'] and Path(path).name.startswith('predictions_'):
                    counts.append(Path(path).name)
                return original_load(path, *args, **kwargs)
            def verify(*args):
                calls.append(len(counts))
                if len(calls) == 2:
                    self.assertEqual(len(counts), 12)
                    (case['predictions'] / 'cost.json').write_text('tampered', encoding='utf-8')
                return original_verify(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'verify_files', side_effect=verify), \
                 mock.patch.object(reference, 'read_target') as target:
                self.assertEqual(run(case, Path(folder) / 'out'), 1)
                target.assert_not_called()
            self.assertEqual(calls, [0, 12])
            self.assertFalse(read(Path(folder) / 'out/summary.json')['query_labels_read'])

    def test_changes_during_evaluation_fail_without_successful_seal(self):
        for problem in ('prediction', 'target'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                original = reference.read_target
                def target(*args):
                    value = original(*args)
                    if problem == 'prediction':
                        (case['predictions'] / 'cost.json').write_text('tampered', encoding='utf-8')
                    else:
                        np.save(Path(args[0]) / 'val' / args[1] / 'segment200.npy', np.zeros(8, dtype=np.int32))
                    return value
                with mock.patch.object(reference, 'read_target', side_effect=target):
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                summary = read(Path(folder) / 'out/summary.json')
                self.assertTrue(summary['query_labels_read'])
                self.assertFalse(summary['completed'])
                self.assertFalse((Path(folder) / 'out/evaluation_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
