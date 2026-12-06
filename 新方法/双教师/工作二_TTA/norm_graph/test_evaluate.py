"""Synthetic-only tests of same-run normalization and graph evaluation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'norm_entropy' / 'evaluate.py'
spec = importlib.util.spec_from_file_location('_norm_graph_evaluation', HERE / 'evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
spec = importlib.util.spec_from_file_location('_norm_graph_test_reference', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root):
    combo, norm, sidecar, graph, data = (root / 'combo', root / 'combo/norm_run', root / 'combo/sidecar',
                                         root / 'graph', root / 'data')
    norm.mkdir(parents=True)
    sidecar.mkdir()
    graph.mkdir()
    plan, protocol, wrapper = root / 'plan.json', root / 'protocol.txt', root / 'wrapper.txt'
    protocol.write_text('synthetic protocol', encoding='utf-8')
    wrapper.write_text('synthetic wrapper', encoding='utf-8')
    write(plan, dict(schema_version=1, partition='validation_development', split='val', source_seed=reference.SEED,
                     num_classes=57, num_base=12, bank_manifest_sha256=reference.BANK_SHA,
                     excluded_support_room_count=191, excluded_locked_rooms=[], data_root=str(data),
                     labels_read=False, selection_used_labels=False, selection_used_predictions=False,
                     scenes=[dict(scene=scene, physical_room=scene[:9]) for scene in evaluator.SCENES]))
    local_plan_sha, local_protocol_sha, wrapper_sha = evaluator.sha(plan), evaluator.sha(protocol), evaluator.sha(wrapper)
    norm_inputs = dict(scene_plan=local_plan_sha, extractor=reference.EXTRACTOR_SHA, config=reference.CONFIG_SHA,
                       checkpoint=reference.CHECKPOINT_SHA, operators=reference.OPERATORS_SHA,
                       protocol=reference.PROTOCOL_SHA, worker=reference.PREDICTION_WORKER_SHA)
    write(norm / 'input_identity.json', dict(inputs=norm_inputs, cache_seal_sha256=reference.CACHE_SHA,
          source_sha256=reference.SOURCE_SHA, registration_sha256=reference.REGISTRATION_SHA,
          model_state_sha256=reference.MODEL_SHA, source_seed=reference.SEED, query_labels_read=False,
          historical_cache_protocol_sha256=reference.OLD_PROTOCOL_SHA))
    write(norm / 'runtime.json', dict(source_seed=reference.SEED, model_state_sha256=reference.MODEL_SHA,
                                      query_labels_read=False, amp=False))
    write(norm / 'cost.json', dict(norm_seconds=8))
    raw = np.array([23, 23, 8, 48, 48, 35, 199, -1], dtype=np.int32)
    ids = np.arange(len(raw), dtype=np.int64)
    norm_pred = np.array([[0, 1, 1, 13, 12, 0, 7, 8], [0, 1, 1, 13, 12, 0, 7, 8],
                          [0, 0, 0, 12, 12, 13, 9, 8]], dtype=np.uint8)
    combo_pred = np.stack([norm_pred[0], norm_pred[2], np.array([0, 1, 1, 12, 12, 0, 7, 8], np.uint8),
                           np.array([0, 0, 0, 12, 12, 13, 9, 8], np.uint8)])
    checks = dict(source_definition='independent frozen extractor',
                  historical_cache_role='historical comparison only, not a same-run exact-parity gate',
                  query_labels_read=False, raw_axis_identity=True, inverse_none=True, constant_ignore_only=True,
                  zero_lr_parameters_unchanged=True, model_restored=True, rng_restored=True,
                  backend_unchanged=True, fragment_input_unchanged=True,
                  model_sha256_before=reference.MODEL_SHA, model_sha256_after=reference.MODEL_SHA,
                  grad_source_vs_reference=dict(max_abs_diff=0.0, argmax_different=0),
                  zero_update_vs_reference=dict(max_abs_diff=0.0, argmax_different=0))
    norm_rows, combo_rows, graph_rows, graph_files = [], [], [], {}
    for scene in evaluator.SCENES:
        target = data / 'val' / scene
        target.mkdir(parents=True)
        np.save(target / 'segment200.npy', raw)
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     adaptation_state='adaptation_state_' + scene + '.npz', checks='checks_' + scene + '.json')
        np.savez(norm / paths['prediction'], scene=np.asarray(scene), point_id=ids, pred=norm_pred,
                 branches=np.asarray(reference.BRANCHES))
        np.savez(norm / paths['sample'], synthetic=np.array([1]))
        np.savez(norm / paths['adaptation_state'], synthetic=np.array([1]))
        write(norm / paths['checks'], checks)
        norm_rows.append(dict(scene=scene, points=len(ids), paths=paths,
                              sha256={kind: evaluator.sha(norm / name) for kind, name in paths.items()}))
        graph_name = 'graph_' + scene + '.npz'
        np.savez(graph / graph_name, synthetic=np.array([1]))
        graph_files[graph_name] = evaluator.sha(graph / graph_name)
        graph_rows.append(dict(scene=scene))
        sidepaths = {kind: 'sidecar/' + prefix + scene + suffix for kind, prefix, suffix in
                     (('prediction', 'predictions_', '.npz'), ('unary', 'unary_', '.npz'),
                      ('sample', 'sample_', '.npz'), ('checks', 'checks_', '.json'), ('cost', 'cost_', '.json'))}
        np.savez(combo / sidepaths['prediction'], scene=np.asarray(scene), point_id=ids, pred=combo_pred,
                 branches=np.asarray(evaluator.BRANCHES))
        unary = np.eye(57, dtype=np.float32)[combo_pred[:2]]
        np.savez(combo / sidepaths['unary'], scene=np.asarray(scene), point_id=ids,
                 prob=unary, views=np.asarray(('source', 'norm_entropy')))
        np.savez(combo / sidepaths['sample'], synthetic=np.array([1]))
        write(combo / sidepaths['checks'], dict(query_labels_read=False, raw_axis_identity=True,
              graph_rebuilt=False, graph_origin='historical source features', graph_member=graph_name,
              graph_sha256=graph_files[graph_name], historical_comparison_role='diagnostic only, not a parity gate',
              source_vs_historical_graph_unary_argmax_different=123))
        write(combo / sidepaths['cost'], dict(scene=scene, graph_seconds=0.4))
        combo_rows.append(dict(scene=scene, points=len(ids), paths=sidepaths,
                               sha256={kind: evaluator.sha(combo / name) for kind, name in sidepaths.items()},
                               graph_sha256=graph_files[graph_name]))
    norm_files = {path.name: evaluator.sha(path) for path in norm.iterdir()}
    norm_seal = dict(schema_version=1, status='sealed', mode='full', branches=list(reference.BRANCHES),
                     inputs=norm_inputs, cache_seal_sha256=reference.CACHE_SHA, scene_predictions=norm_rows,
                     files=norm_files, query_labels_read=False, evaluation_performed=False, formal_eligible=False)
    write(norm / 'prediction_seal.json', norm_seal)
    norm_seal_sha = evaluator.sha(norm / 'prediction_seal.json')
    write(norm / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, mode='full',
                                     scene_count=12, fit_count=12, zero_lr_step_count=12, query_labels_read=False,
                                     evaluation_performed=False, elapsed_seconds=10,
                                     prediction_seal_sha256=norm_seal_sha))
    write(graph / 'cost.json', dict(graph_build_seconds=20))
    graph_files['cost.json'] = evaluator.sha(graph / 'cost.json')
    write(graph / 'prediction_seal.json', dict(schema_version=1, status='sealed', query_labels_read=False,
          query_targets_read=False, evaluation_performed=False, inputs=dict(scene_plan=local_plan_sha,
          cache=reference.CACHE_SHA, operators=evaluator.GRAPH_OPERATORS_SHA), scene_predictions=graph_rows, files=graph_files))
    graph_sha = evaluator.sha(graph / 'prediction_seal.json')
    inputs = dict(norm_worker=evaluator.NORM_WORKER_SHA, norm_operators=evaluator.NORM_OPERATORS_SHA,
                  norm_protocol=evaluator.NORM_PROTOCOL_SHA, combination_protocol=local_protocol_sha,
                  scene_plan=local_plan_sha, source_cache=reference.CACHE_SHA, extractor=reference.EXTRACTOR_SHA,
                  config=reference.CONFIG_SHA, checkpoint=reference.CHECKPOINT_SHA, graph_seal=graph_sha,
                  graph_operators=evaluator.GRAPH_OPERATORS_SHA, wrapper=wrapper_sha)
    norm_identity = dict(prediction_seal_path='norm_run/prediction_seal.json', prediction_seal_sha256=norm_seal_sha,
                         summary_path='norm_run/summary.json', summary_sha256=evaluator.sha(norm / 'summary.json'))
    write(combo / 'cost.json', dict(wrapper_seconds=12, historical_12_scene_graph_build_seconds=20))
    files = {str(path.relative_to(combo)).replace('\\', '/'): evaluator.sha(path)
             for path in combo.rglob('*') if path.is_file()}
    seal = dict(schema_version=1, status='sealed', mode='full', branches=list(evaluator.BRANCHES),
                query_labels_read=False, evaluation_performed=False, formal_eligible=False, files=files,
                inputs=inputs, scene_predictions=combo_rows, norm_run=norm_identity,
                graph_member_sha256={row['scene']: row['graph_sha256'] for row in combo_rows})
    write(combo / 'prediction_seal.json', seal)
    write(combo / 'summary.json', dict(status='completed', completed=True, engineering_passed=True, mode='full',
          scene_count=12, fit_count=12, query_labels_read=False, evaluation_performed=False, elapsed_seconds=12,
          prediction_seal_sha256=evaluator.sha(combo / 'prediction_seal.json')))
    patches = dict(PLAN_SHA=local_plan_sha, PROTOCOL_SHA=local_protocol_sha, GRAPH_SEAL_SHA=graph_sha, DATA_ROOT=str(data))
    return dict(root=root, combo=combo, norm=norm, graph=graph, data=data, plan=plan, protocol=protocol,
                wrapper=wrapper, wrapper_sha=wrapper_sha, patches=patches, ids=ids, combo_pred=combo_pred)


def reseal(case, seal):
    write(case['combo'] / 'prediction_seal.json', seal)
    summary_path = case['combo'] / 'summary.json'
    summary = read(summary_path)
    summary['prediction_seal_sha256'] = evaluator.sha(case['combo'] / 'prediction_seal.json')
    write(summary_path, summary)


def argv(case, out):
    values = dict(mode='full', prediction_dir=case['combo'],
                  prediction_seal_sha256=evaluator.sha(case['combo'] / 'prediction_seal.json'),
                  scene_plan=case['plan'], protocol=case['protocol'], wrapper=case['wrapper'],
                  wrapper_sha256=case['wrapper_sha'], reference_evaluator=REFERENCE,
                  graph_prediction_dir=case['graph'], out_dir=out)
    return [v for key, value in values.items() for v in ('--' + key.replace('_', '-'), str(value))]


def run(case, out):
    with mock.patch.multiple(evaluator, **case['patches']), \
         mock.patch.multiple(reference, PLAN_SHA=case['patches']['PLAN_SHA'], DATA_ROOT=str(case['data'])), \
         mock.patch.object(evaluator, 'load_reference', return_value=reference):
        return evaluator.main(argv(case, out))


class NormGraphTests(unittest.TestCase):
    def test_full_run_metrics_and_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            out = Path(folder) / 'out'
            loaded, checkpoints = [], []
            real_load, real_recheck, real_target = np.load, evaluator.recheck, reference.read_target
            def load(path, *args, **kwargs):
                if Path(path).parent == case['combo'] / 'sidecar' and Path(path).name.startswith('predictions_'):
                    loaded.append(Path(path).name)
                return real_load(path, *args, **kwargs)
            def check(*args):
                self.assertEqual(len(loaded), 12)
                real_recheck(*args)
                checkpoints.append(True)
            def target(*args):
                self.assertEqual(len(loaded), 12)
                self.assertTrue(checkpoints)
                return real_target(*args)
            with mock.patch.object(evaluator.np, 'load', side_effect=load), \
                 mock.patch.object(evaluator, 'recheck', side_effect=check), \
                 mock.patch.object(reference, 'read_target', side_effect=target) as target_calls:
                self.assertEqual(run(case, out), 0)
            self.assertEqual(target_calls.call_count, 12)
            self.assertEqual(len(checkpoints), 2)
            result = read(out / 'evaluation.json')
            self.assertEqual(result['target_present']['evaluated_points'], 72)
            main = result['aggregate']['norm_graph']
            self.assertAlmostEqual(main['metrics']['base_iou'], 100 * (2 / 3) / 12)
            self.assertAlmostEqual(main['metrics']['novel_iou'], 100 * 2 / 45)
            self.assertEqual(set(main['comparisons']), {'vs_source', 'vs_norm_entropy', 'vs_source_graph'})
            changes = main['comparisons']['vs_source']['transition']
            self.assertEqual((changes['changed_all_points'], changes['changed'], changes['corrected'], changes['damaged']),
                             (60, 48, 36, 12))
            self.assertEqual(result['prediction_cost']['historical_12_scene_graph_build_seconds'], 20)
            self.assertEqual(result['norm_run_cost']['norm_seconds'], 8)
            self.assertEqual(result['per_scene'][evaluator.SCENES[0]]['prediction_cost']['graph_seconds'], 0.4)
            self.assertEqual(result['per_scene'][evaluator.SCENES[0]]['prediction_diagnostics']
                             ['source_vs_historical_graph_unary_argmax_different'], 123)
            with np.load(out / 'confusion.npz', allow_pickle=False) as z:
                self.assertEqual(z['scene_confusion'].shape, (12, 4, 57, 57))
                self.assertEqual(z['confusion'].shape, (4, 57, 57))
                self.assertEqual(z['confusion'][3, 0, 0], 24)
                np.testing.assert_array_equal(z['confusion'], z['scene_confusion'].sum(axis=0))
            for name, digest in read(out / 'evaluation_seal.json')['files'].items():
                self.assertEqual(evaluator.sha(out / name), digest)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                run(case, out)

    def test_smoke_provenance_and_missing_sealed_member_fail_before_target(self):
        for problem in ('smoke_summary', 'not_engineering_passed', 'smoke_seal', 'wrong_wrapper', 'missing_member'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                if problem in ('smoke_summary', 'not_engineering_passed'):
                    path = case['combo'] / 'summary.json'
                    summary = read(path)
                    summary['mode' if problem == 'smoke_summary' else 'engineering_passed'] = 'smoke' if problem == 'smoke_summary' else False
                    write(path, summary)
                elif problem == 'missing_member':
                    (case['norm'] / 'cost.json').unlink()
                else:
                    seal = read(case['combo'] / 'prediction_seal.json')
                    if problem == 'smoke_seal':
                        seal['mode'] = 'smoke'
                    else:
                        seal['inputs']['wrapper'] = 'f' * 64
                    reseal(case, seal)
                with mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    target.assert_not_called()
                self.assertFalse((Path(folder) / 'out/evaluation_seal.json').exists())

    def test_nested_norm_parity_and_sidecar_point_axis(self):
        for problem in ('norm_zero', 'sidecar_axis', 'sidecar_branch', 'sidecar_source', 'unary_axis',
                        'unary_probability', 'unary_prediction', 'graph_inventory'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                seal = read(case['combo'] / 'prediction_seal.json')
                row = seal['scene_predictions'][-1]
                if problem == 'norm_zero':
                    path = case['norm'] / ('checks_' + evaluator.SCENES[-1] + '.json')
                    checks = read(path)
                    checks['zero_update_vs_reference']['argmax_different'] = 1
                    write(path, checks)
                    norm_seal = read(case['norm'] / 'prediction_seal.json')
                    digest = evaluator.sha(path)
                    norm_seal['files'][path.name] = digest
                    norm_seal['scene_predictions'][-1]['sha256']['checks'] = digest
                    write(case['norm'] / 'prediction_seal.json', norm_seal)
                    norm_sha = evaluator.sha(case['norm'] / 'prediction_seal.json')
                    summary = read(case['norm'] / 'summary.json')
                    summary['prediction_seal_sha256'] = norm_sha
                    write(case['norm'] / 'summary.json', summary)
                    seal['norm_run']['prediction_seal_sha256'] = norm_sha
                    seal['norm_run']['summary_sha256'] = evaluator.sha(case['norm'] / 'summary.json')
                    for name in ('prediction_seal.json', 'summary.json', path.name):
                        seal['files']['norm_run/' + name] = evaluator.sha(case['norm'] / name)
                elif problem == 'graph_inventory':
                    seal['graph_member_sha256'][evaluator.SCENES[-1]] = 'f' * 64
                elif problem.startswith('unary_'):
                    path = case['combo'] / row['paths']['unary']
                    ids = case['ids'].copy()
                    prob = np.eye(57, dtype=np.float32)[case['combo_pred'][:2]]
                    if problem == 'unary_axis':
                        ids[-1] = ids[-2]
                    elif problem == 'unary_probability':
                        prob[0, 0, 0] = np.nan
                    else:
                        prob[0, 0] = np.eye(57, dtype=np.float32)[1]
                    np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=ids,
                             prob=prob, views=np.asarray(('source', 'norm_entropy')))
                    row['sha256']['unary'] = seal['files'][row['paths']['unary']] = evaluator.sha(path)
                else:
                    path = case['combo'] / row['paths']['prediction']
                    ids, pred, branches = case['ids'].copy(), case['combo_pred'].copy(), np.asarray(evaluator.BRANCHES)
                    if problem == 'sidecar_axis':
                        ids[-1] = ids[-2]
                    elif problem == 'sidecar_branch':
                        branches = branches[::-1]
                    else:
                        pred[0, 0] = 1
                    np.savez(path, scene=np.asarray(evaluator.SCENES[-1]), point_id=ids, pred=pred, branches=branches)
                    row['sha256']['prediction'] = seal['files'][row['paths']['prediction']] = evaluator.sha(path)
                reseal(case, seal)
                with mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    target.assert_not_called()

    def test_pre_label_recheck_rejects_changed_sidecar_or_graph(self):
        for problem in ('sidecar', 'graph'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder))
                original = evaluator.recheck
                def tamper(*args):
                    if problem == 'sidecar':
                        (case['combo'] / 'cost.json').write_text('tampered', encoding='utf-8')
                    else:
                        (case['graph'] / ('graph_' + evaluator.SCENES[-1] + '.npz')).write_bytes(b'tampered')
                    return original(*args)
                with mock.patch.object(evaluator, 'recheck', side_effect=tamper), \
                     mock.patch.object(reference, 'read_target') as target:
                    self.assertEqual(run(case, Path(folder) / 'out'), 1)
                    target.assert_not_called()

    def test_during_evaluation_tamper_prevents_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture(Path(folder))
            original = reference.read_target
            def target(*args):
                value = original(*args)
                (case['norm'] / 'cost.json').write_text('tampered', encoding='utf-8')
                return value
            with mock.patch.object(reference, 'read_target', side_effect=target):
                self.assertEqual(run(case, Path(folder) / 'out'), 1)
            summary = read(Path(folder) / 'out/summary.json')
            self.assertTrue(summary['query_labels_read'])
            self.assertFalse(summary['completed'])
            self.assertFalse((Path(folder) / 'out/evaluation_seal.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
