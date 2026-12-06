"""Synthetic-only tests for the independent regis3/4/5 evaluator."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
LOCAL_REFERENCE = HERE.parent / 'norm_entropy' / 'evaluate.py'
REMOTE_REFERENCE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py')
REFERENCE = LOCAL_REFERENCE if LOCAL_REFERENCE.is_file() else REMOTE_REFERENCE
spec = importlib.util.spec_from_file_location('_regis2_evaluator_test', HERE / 'evaluate.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
spec = importlib.util.spec_from_file_location('_regis2_reference_test', REFERENCE)
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def seal(root, name, stage, inputs, files, **other):
    value = dict(schema_version=1, status='sealed', stage=stage, inputs=inputs,
                 files={key: ev.sha(root / key) for key in sorted(files)}, query_labels_read=False, **other)
    write(root / name, value)
    return ev.sha(root / name)


def summary(stage, sha_key, sha_value, **extra):
    value = dict(status='completed', completed=True, engineering_passed=True, stage=stage,
                 query_labels_read=False, source_model_update_count=0, secondary_errors=[])
    value[sha_key] = sha_value; value.update(extra)
    return value


def fixture(root, regis=3):
    data, support, selection, a, b = [root / s for s in ('data', 'support', 'selection', 'a', 'b')]
    for path in (support, selection, a, b): path.mkdir()
    protocol, worker, plan_path = root / 'protocol', root / 'worker', root / 'plan.json'
    protocol.write_text('synthetic protocol', encoding='utf-8')
    worker.write_text('synthetic worker', encoding='utf-8')
    scenes = ['scene1000_00', 'scene1001_00', 'scene1002_00']
    rows = []
    for scene in scenes:
        target = data / 'val' / scene; target.mkdir(parents=True)
        np.save(target / 'segment200.npy', np.array([23, 8, 48, -1], dtype=np.int32))
        geometry = {key: dict(path=str(target / (key + '.npy')), shape=[4, 3], dtype='float32',
                              bytes=100, sha256='a' * 64) for key in ('coord', 'color', 'normal')}
        rows.append(dict(scene=scene, physical_room=scene[:9], points=4, geometry=geometry))
    registrations = {}
    for number in (3, 4, 5):
        registrations[str(number)] = dict(regis=number, shot=5, registration_seed=number * 10,
            config_path='/synthetic/cfg%d' % number, original_config_path='/synthetic/original%d' % number,
            checkpoint_path='/synthetic/checkpoint%d' % number, registration_path='/synthetic/registration%d' % number,
            config_sha256=str(number) * 64, checkpoint_sha256=str(number + 1) * 64,
            model_state_sha256=str(number + 2) * 64, registration_sha256=str(number + 3) * 64,
            model_state_tensor_count=494)
    ledger = dict(schema_version=1, dataset='ScanNet200', data_root=str(data), source_root=ev.SOURCE_ROOT,
                  protocol_sha256=ev.sha(protocol), registrations=registrations)
    ledger_path = root / 'ledger.json'; write(ledger_path, ledger); ledger_sha = ev.sha(ledger_path)
    source = dict(registrations[str(regis)], protocol_sha256=ev.sha(protocol), source_ledger_sha256=ledger_sha)
    plan = dict(schema_version=1, partition='full_validation_fixed', split='val', data_root=str(data),
        source_seeds=list(ev.SEEDS), num_classes=57, num_base=12, official_scene_count=3,
        official_index_sha256=ev.INDEX_SHA, checkpoint_sha256=source['checkpoint_sha256'], config_sha256=source['config_sha256'],
        model_state_sha256=source['model_state_sha256'], model_state_tensor_count=494, main_candidate='linear',
        regis=regis, registration=regis, shot=5,
        registration_sha256=source['registration_sha256'], source_ledger_sha256=ledger_sha,
        protocol_sha256=ev.sha(protocol), extractor_sha256=ev.EXTRACTOR_SHA,
        geometry_reference_plan_sha256=ev.GEOMETRY_REFERENCE_SHA, model_training_seed_count=1,
        inference_rng_seed_count=2, support_registration_count=1, historical_validation_exposure=True, blind_test=False,
        labels_read=False, selection_used_labels=False, selection_used_predictions=False, allowed_support_split='train',
        train_physical_rooms=['scene2000', 'scene2001'], train_validation_physical_room_overlap=[],
        support_physical_room_overlap=[], historically_locked_physical_rooms=list(ev.LOCKED),
        historically_locked_rooms_in_full=[], scenes=rows)
    write(plan_path, plan)
    fixed = dict(SCENE_COUNT=3, ROOM_COUNT=3, TRAIN_ROOM_COUNT=2, DATA_ROOT=str(data))
    return dict(root=root, data=data, support=support, selection=selection, dirs=(a, b), plan=plan, plan_path=plan_path,
                scenes=scenes, protocol=protocol, worker=worker, fixed=fixed, ledger_path=ledger_path,
                ledger_sha=ledger_sha, source=source, support_worker_sha='9' * 64)


def prepare(case):
    root = case['support']; n = 114
    scenes = np.asarray(['scene2000_00'] * 57 + ['scene2001_00'] * 57)
    labels = np.tile(np.arange(57, dtype=np.int32), 2)
    ids = np.tile(np.arange(57, dtype=np.int64), 2)
    coord = np.zeros((n, 3), np.float32); feat = np.ones((n, 256), np.float32)
    prob = np.full((n, 57), 1. / 57, dtype=np.float32)
    bank = dict(scene=scenes, point_id=ids, coord=coord, feat=feat, label=labels, patch=np.zeros(n, np.int32))
    source = dict(row_index=np.arange(n, dtype=np.int64), scene=scenes, point_id=ids, coord=coord, feat=feat, prob=prob)
    np.savez(root / 'control_memory.npz', **bank); np.savez(root / 'source_support.npz', **source)
    identity = case['source']; regis = identity['regis']
    support_inputs = dict(config=identity['config_sha256'], checkpoint=identity['checkpoint_sha256'],
        registration=identity['registration_sha256'], extractor=ev.EXTRACTOR_SHA, builder=ev.BUILDER_SHA,
        cache_worker=ev.CACHE_SHA, protocol=identity['protocol_sha256'], reference_plan=ev.GEOMETRY_REFERENCE_SHA,
        worker=case['support_worker_sha'], source_ledger=case['ledger_sha'], regis=regis)
    manifest = dict(status='completed', stage='full', regis=regis, shot=5, seed=ev.SEEDS[0], num_classes=57, num_base=12,
        source_config_sha256=identity['config_sha256'], source_checkpoint_sha256=identity['checkpoint_sha256'],
        registration_sha256=identity['registration_sha256'], source_model_state_sha256=identity['model_state_sha256'], same_pass=True,
        query_gt_used=False, train_validation_physical_room_overlap=[], support_validation_physical_room_overlap=[],
        allowed_labels_by_scene={s: list(range(57)) for s in set(scenes)}, memory_scenes=sorted(set(scenes)),
        physical_room_counts_by_class={str(i): 2 for i in range(57)}, control_nodes=n)
    write(root / 'manifest.json', manifest)
    write(root / 'input_identity.json', dict(inputs=support_inputs, model_state_sha256=identity['model_state_sha256'], regis=regis,
          shot=5, seed=ev.SEEDS[0], support_labels_authorized=True, query_labels_read=False,
          same_pass=True, source_model_update_count=0))
    write(root / 'runtime.json', {}); write(root / 'cost.json', {})
    support_sha = seal(root, 'support_seal.json', 'full', support_inputs, ev.SUPPORT_FILES, same_pass=True)
    write(root / 'summary.json', summary('full', 'support_seal_sha256', support_sha, fit_count=0, regis=regis))
    root = case['selection']; inputs = ev.selection_inputs(ev.sha(case['worker']), support_sha, ev.sha(case['plan_path']), identity)
    w = np.zeros((256, 512), dtype=np.float64)
    case['fixed']['PROJECTION_SHA'] = ev.hashlib.sha256(w.tobytes()).hexdigest()
    ev.PROJECTION_SHA = case['fixed']['PROJECTION_SHA']
    models = dict(W=w, zero_B=np.zeros((512, 57), np.float64), zero_lambda_abs=np.asarray(1., np.float64),
                  zero_residual=np.asarray(0., np.float64))
    grid = [dict(lambda_rel=None, alpha=0., nll=2.)] + [
        dict(lambda_rel=r, alpha=a, nll=2.1) for r in (.01, .1, 1.) for a in (.05, .1, .2, .4)]
    zero = dict(alpha=0., lambda_rel=None, temperature=None, baseline_nll=2., selected_nll=2., improvement=0., grid=grid)
    positive_grid = [dict(row, nll=1.9 if (row['lambda_rel'], row['alpha']) == (.1, .2) else row['nll']) for row in grid]
    positive = dict(alpha=.2, lambda_rel=.1, temperature=1., baseline_nll=2., selected_nll=1.9, improvement=.1, grid=positive_grid)
    variants = dict(linear=zero, random_linear=positive, random_relu=positive)
    for name in ev.VARIANTS:
        active = variants[name]['alpha'] != 0.
        models[name + '_B'] = np.zeros((512 if active else 0, 57), np.float64)
        models[name + '_fitted'] = np.asarray(active)
        models[name + '_lambda_abs'] = np.asarray(1. if active else 0., np.float64)
        models[name + '_residual'] = np.asarray(0., np.float64)
    np.savez(root / 'models.npz', **models)
    selection = dict(variants=variants, projection_sha256=ev.PROJECTION_SHA,
                     any_nonzero=True, source_model_saw_support=True, selection_is_unbiased_evaluation=False,
                     query_labels_read=False)
    write(root / 'selection.json', selection)
    rooms = np.asarray([str(s)[:9] for s in scenes])
    oof = dict(row_index=source['row_index'], scene=scenes, point_id=ids, room=rooms,
               label=labels.astype(np.int64), weight=np.full(n, 1. / n, np.float64), source_prob=prob)
    for name in ev.VARIANTS:
        for suffix in ('l0p01', 'l0p1', 'l1'): oof[name + '_score_' + suffix] = np.zeros((n, 57), np.float64)
        oof[name + '_prob'] = prob.astype(np.float64)
    np.savez(root / 'support_oof.npz', **oof)
    write(root / 'input_identity.json', dict(inputs=inputs, source_model_state_sha256=identity['model_state_sha256'], regis=regis, shot=5,
        seed=ev.SEEDS[0], support_labels_authorized=True, query_labels_read=False, source_model_saw_support=True,
        source_model_update_count=0, support_nodes=n, physical_rooms=2, support_query_room_overlap=0,
        support_room_counts_by_class=[2] * 57))
    write(root / 'runtime.json', {}); write(root / 'cost.json', {})
    selection_sha = seal(root, 'selection_seal.json', 'select', inputs, ev.SELECTION_FILES, seed=ev.SEEDS[0])
    write(root / 'summary.json', summary('select', 'selection_seal_sha256', selection_sha,
        support_seal_sha256=support_sha, regis=regis, source_ledger_sha256=case['ledger_sha'], plan_sha256=ev.sha(case['plan_path']),
        fit_count=21, closed_form_solve_count=21, temperature_fit_count=9,
        source_model_forward_executed=False))
    case.update(support_sha=support_sha, selection_sha=selection_sha)
    for index in range(2): make_prediction(case, index)


def make_prediction(case, index):
    root, seed = case['dirs'][index], ev.SEEDS[index]
    identity = case['source']; regis = identity['regis']
    inputs = dict(ev.selection_inputs(ev.sha(case['worker']), case['support_sha'], ev.sha(case['plan_path']), identity),
                  selection_seal=case['selection_sha'])
    write(root / 'input_identity.json', dict(inputs=inputs, inference_seed=seed, source_model_state_sha256=identity['model_state_sha256'],
        regis=regis, shot=5, source_model_saw_support=True, support_point_labels_read=False,
        support_registration_metadata_read=True, query_labels_read=False, shared_source_extraction_for_all_branches=True,
        historical_validation_exposure=True, blind_test=False))
    write(root / 'runtime.json', dict(inference_seed=seed, source_model_forward_executed=True,
                                     cpu_threads=4, amp=False, tf32=False))
    costs = [dict(scene=s, source_model_state_before=identity['model_state_sha256'],
                  source_model_state_after=identity['model_state_sha256'],
                  source_forward_fragment_calls=1) for s in case['scenes']]
    write(root / 'cost.json', dict(query_labels_read=False, source_model_update_count=0, fit_count=0,
        closed_form_solve_count=0, temperature_fit_count=0, amp=False, tf32=False, full_probability_saved=False,
        source_forward_fragment_calls=3, scenes=costs))
    source = np.zeros((4, 57), np.float32); source[:, 0] = .6; source[:, 1] = .4
    probs = np.stack([source.copy() for _ in ev.BRANCHES])
    probs[3, 2, :2] = [.4, .6]
    probs[4, 2, :2] = [0., 0.]; probs[4, 2, 12] = 1.
    if index == 1:
        probs[4, 1, :2] = [.4, .6]
    pred = probs.argmax(2).astype(np.uint8)
    chosen = dict(linear=dict(alpha=0., lambda_rel=None, temperature=None),
                  random_linear=dict(alpha=.2, lambda_rel=.1, temperature=1.),
                  random_relu=dict(alpha=.2, lambda_rel=.1, temperature=1.))
    rows = []
    for scene in case['scenes']:
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        np.savez(root / paths['prediction'], scene=np.asarray(scene), point_id=np.arange(4, dtype=np.int64),
                 pred=pred, branches=np.asarray(ev.BRANCHES))
        np.savez(root / paths['sample'], scene=np.asarray(scene), point_id=np.arange(4, dtype=np.int64),
                 prob=probs, branches=np.asarray(ev.BRANCHES))
        hashes = {b: ev.hashlib.sha256(probs[i].tobytes()).hexdigest() for i, b in enumerate(ev.BRANCHES)}
        adapter = dict(query_labels_read=False, source_model_forward_executed=False, source_model_update_count=0,
            projection_sha256=ev.PROJECTION_SHA, model_parameters_unchanged=True, source_zero_exact=True,
            source_zero_argmax_equal=True, point_id_is_raw_row=True, probability_finite_normalized=True,
            invalid_feature_count=1, invalid_feature_rows=[3], selection=chosen,
            cpu_gpu_score_max_abs=dict(linear=None, random_linear=0., random_relu=0.),
            cpu_gpu_score_reason=dict(linear='alpha_zero_no_score', random_linear=None, random_relu=None),
            fp64_to_fp32_max_abs={v: 0. for v in ev.VARIANTS})
        extraction = dict(query_gt_loaded=False, same_forward=True, amp=False, point_id_is_raw_row=True,
                          raw_points=4, scene_seed=ev.stable_seed(seed, scene), min_point_visits=1,
                          max_point_visits=1, original_mapping='identity')
        checks = dict(adapter_checks=adapter, source_extraction=extraction, probability_sha256=hashes,
            probability_hash_format=dict(algorithm='sha256', dtype='float32', byte_order='little', order='C',
                shape=[4, 57], branches=list(ev.BRANCHES), scope='each branch raw probability bytes'),
            full_probability_saved=False, geometry_sha256={k: 'a' * 64 for k in ('coord', 'color', 'normal')},
            source_model_forward_executed=True, source_forward_scope='source extraction pipeline',
            adapter_forward_scope='fixed adapter only; no source model forward', query_labels_read=False)
        write(root / paths['checks'], checks)
        rows.append(dict(scene=scene, points=4, paths=paths, invalid_feature_count=1,
                         sha256={key: ev.sha(root / name) for key, name in paths.items()}))
    files = {'runtime.json', 'input_identity.json', 'cost.json'} | {p for row in rows for p in row['paths'].values()}
    digest = seal(root, 'prediction_seal.json', 'full', inputs, files, seed=seed, branches=list(ev.BRANCHES),
                  scene_predictions=rows, evaluation_performed=False, formal_eligible=False, no_full_probability_saved=True)
    write(root / 'summary.json', summary('full', 'prediction_seal_sha256', digest, seed=seed, scene_count=3,
        support_seal_sha256=case['support_sha'], selection_seal_sha256=case['selection_sha'], fit_count=0,
        regis=regis, source_ledger_sha256=case['ledger_sha'], plan_sha256=ev.sha(case['plan_path']),
        closed_form_solve_count=0, temperature_fit_count=0, source_model_forward_executed=True,
        source_forward_attempted=3, source_forward_fragment_calls=3, evaluation_performed=False,
        formal_eligible=False, automatic_next_stage=False))


def argv(case, out):
    a, b = case['dirs']
    values = dict(regis=case['source']['regis'], source_ledger=case['ledger_path'], source_ledger_sha256=case['ledger_sha'],
        plan_sha256=ev.sha(case['plan_path']), support_worker_sha256=case['support_worker_sha'],
        seed06_dir=a, seed07_dir=b, seed06_seal_sha256=ev.sha(a / 'prediction_seal.json'),
        seed07_seal_sha256=ev.sha(b / 'prediction_seal.json'), support_dir=case['support'],
        support_seal_sha256=case['support_sha'], selection_dir=case['selection'], selection_seal_sha256=case['selection_sha'],
        prediction_worker=case['worker'], prediction_worker_sha256=ev.sha(case['worker']),
        plan=case['plan_path'], protocol=case['protocol'], reference_evaluator=REFERENCE,
        worker_sha256=ev.sha(HERE / 'evaluate.py'), out_dir=out)
    return [v for key, value in values.items() for v in ('--' + key.replace('_', '-'), str(value))]


def reseal_prediction(case, index):
    root = case['dirs'][index]; path = root / 'prediction_seal.json'; value = read(path)
    for row in value['scene_predictions']:
        for key, name in row['paths'].items():
            digest = ev.sha(root / name); row['sha256'][key] = digest; value['files'][name] = digest
    write(path, value); s = read(root / 'summary.json'); s['prediction_seal_sha256'] = ev.sha(path)
    write(root / 'summary.json', s)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.case = fixture(Path(self.temp.name))
        self.patcher = mock.patch.multiple(ev, **self.case['fixed']); self.patcher.start(); self.addCleanup(self.patcher.stop)
        original_projection = ev.PROJECTION_SHA
        self.addCleanup(setattr, ev, 'PROJECTION_SHA', original_projection)
        prepare(self.case)
        self.out = Path(self.temp.name) / 'out'

    def test_two_full_seals_rechecked_before_synthetic_target_and_results(self):
        verified = []; original_verify = ev.verify_files; original_target = ref.read_target
        def verify(reference, root, name, record, expected, check):
            original_verify(reference, root, name, record, expected, check)
            verified.append(Path(root))
        def target(*args):
            for root in (*self.case['dirs'], self.case['support'], self.case['selection']):
                self.assertGreaterEqual(verified.count(root), 2)
            return original_target(*args)
        with mock.patch.object(ev, 'verify_files', side_effect=verify), mock.patch.object(ref, 'read_target', side_effect=target) as read_target, \
             mock.patch.object(ev, 'load_reference', return_value=ref):
            self.assertEqual(ev.main(argv(self.case, self.out)), 0)
        self.assertEqual(read_target.call_count, 3)
        result = read(self.out / 'evaluation.json'); summary_value = read(self.out / 'summary.json')
        self.assertEqual(summary_value['evaluation_seal_sha256'], ev.sha(self.out / 'evaluation_seal.json'))
        record = read(self.out / 'evaluation_seal.json')
        for name, digest in record['files'].items(): self.assertEqual(ev.sha(self.out / name), digest)
        with np.load(self.out / 'confusion.npz', allow_pickle=False) as data:
            self.assertEqual(data['scene_confusion'].shape, (2, 3, 5, 57, 57))
            np.testing.assert_array_equal(data['scene_confusion'].sum(axis=1), data['confusion'])
            self.assertEqual(int(data['confusion'][0, 0, 0, 0]), 3)
            self.assertEqual(int(data['confusion'][0, 0, 12, 0]), 3)
        self.assertEqual(result['runs']['20261106']['target_present']['ignored_points'], 3)
        self.assertEqual(result['runs']['20261106']['target_present']['evaluated_points'], 9)
        self.assertFalse(result['blind_test']); self.assertFalse(result['full_probability_independently_verifiable'])
        self.assertEqual(result['regis'], 3); self.assertEqual(result['source_ledger_sha256'], self.case['ledger_sha'])
        self.assertEqual(summary_value['stage'], 'regis3_full_inference_rng2')
        self.assertEqual(record['regis'], 3); self.assertEqual(record['source_ledger_sha256'], self.case['ledger_sha'])
        self.assertEqual(result['primary_candidate'], 'linear')
        self.assertEqual(result['runs']['20261106']['gates']['primary_candidate']['branch'], 'linear')
        self.assertFalse(result['runs']['20261106']['gates']['linear']['overall_pass'])
        self.assertTrue(result['runs']['20261106']['gates']['random_relu_extra']['extra_pass'])
        self.assertEqual(result['runs']['20261106']['aggregate']['random_relu']['comparisons']['vs_source']['transition']['corrected'], 3)
        self.assertGreater(result['runs']['20261107']['aggregate']['random_relu']['metrics']['hm'], 0.)
        self.assertEqual(result['mean_across_inference_rng_seeds']['source']['base_iou'],
            sum(result['runs'][str(s)]['aggregate']['source']['metrics']['base_iou'] for s in ev.SEEDS) / 2)

    def assert_no_target(self, args):
        with mock.patch.object(ref, 'read_target') as target, mock.patch.object(ev, 'load_reference', return_value=ref):
            self.assertEqual(ev.main(args), 1)
            target.assert_not_called()
        self.assertFalse(read(self.out / 'summary.json')['query_labels_read'])

    def test_ledger_selected_entry_has_expected_registration_seed(self):
        for regis in (3, 4, 5):
            source = ev.load_source_ledger(self.case['ledger_path'], self.case['ledger_sha'], regis)
            self.assertEqual(source['regis'], regis)
            self.assertEqual(source['registration_seed'], regis * 10)
            self.assertEqual(source['model_state_sha256'], str(regis + 2) * 64)

    def test_each_new_registration_full_synthetic_path(self):
        for regis in (4, 5):
            with self.subTest(regis=regis), tempfile.TemporaryDirectory() as folder:
                case = fixture(Path(folder), regis=regis)
                with mock.patch.multiple(ev, **case['fixed']), mock.patch.object(ev, 'load_reference', return_value=ref):
                    prepare(case)
                    output = Path(folder) / 'out'
                    self.assertEqual(ev.main(argv(case, output)), 0)
                    result = read(output / 'summary.json')
                    self.assertEqual(result['stage'], 'regis{}_full_inference_rng2'.format(regis))
                    self.assertEqual(result['regis'], regis)
                    self.assertEqual(result['source_ledger_sha256'], case['ledger_sha'])

    def test_cross_registration_plan_is_rejected_before_target(self):
        args = argv(self.case, self.out)
        args[args.index('--regis') + 1] = '4'
        self.assert_no_target(args)
        self.assertIn('plan identity', read(self.out / 'summary.json')['error']['message'])

    def test_cross_registration_sealed_prediction_is_rejected_before_target(self):
        root = self.case['dirs'][1]; path = root / 'prediction_seal.json'; value = read(path)
        value['inputs']['regis'] = 4; write(path, value)
        summary_path = root / 'summary.json'; value = read(summary_path)
        value['prediction_seal_sha256'] = ev.sha(path); write(summary_path, value)
        self.assert_no_target(argv(self.case, self.out))
        self.assertIn('prediction seal identity', read(self.out / 'summary.json')['error']['message'])

    def test_missing_second_seal(self):
        args = argv(self.case, self.out)
        (self.case['dirs'][1] / 'prediction_seal.json').unlink()
        self.assert_no_target(args)

    def test_tampered_prediction(self):
        args = argv(self.case, self.out)
        path = self.case['dirs'][1] / ('predictions_' + self.case['scenes'][0] + '.npz')
        path.write_bytes(b'tampered')
        self.assert_no_target(args)

    def test_resealed_final_argmax_mismatch(self):
        root = self.case['dirs'][1]; path = root / ('predictions_' + self.case['scenes'][0] + '.npz')
        with np.load(path, allow_pickle=False) as z: arrays = {key: z[key] for key in z.files}
        arrays['pred'][:, 0] = 1
        np.savez(path, **arrays); reseal_prediction(self.case, 1)
        self.assert_no_target(argv(self.case, self.out))
        self.assertIn('argmax', read(self.out / 'summary.json')['error']['message'])

    def test_wrong_seed_identity(self):
        root = self.case['dirs'][1]; path = root / 'prediction_seal.json'; value = read(path)
        value['seed'] = ev.SEEDS[0]; write(path, value)
        summary_path = root / 'summary.json'; value = read(summary_path)
        value['prediction_seal_sha256'] = ev.sha(path); write(summary_path, value)
        self.assert_no_target(argv(self.case, self.out))

    def test_resealed_wrong_extraction_rng(self):
        root = self.case['dirs'][1]; path = root / ('checks_' + self.case['scenes'][0] + '.json')
        checks = read(path); checks['source_extraction']['scene_seed'] = ev.stable_seed(ev.SEEDS[0], self.case['scenes'][0])
        write(path, checks); reseal_prediction(self.case, 1)
        self.assert_no_target(argv(self.case, self.out))
        self.assertIn('streaming evidence', read(self.out / 'summary.json')['error']['message'])

    def test_tampered_support_or_selection_member(self):
        args = argv(self.case, self.out)
        (self.case['selection'] / 'support_oof.npz').write_bytes(b'tampered')
        self.assert_no_target(args)

    def test_resealed_sample_mismatch(self):
        root = self.case['dirs'][1]; path = root / ('sample_' + self.case['scenes'][0] + '.npz')
        with np.load(path, allow_pickle=False) as z: arrays = {key: z[key] for key in z.files}
        arrays['prob'][4, 2, 12] = 0.; arrays['prob'][4, 2, 1] = 1.
        np.savez(path, **arrays); reseal_prediction(self.case, 1)
        self.assert_no_target(argv(self.case, self.out))
        self.assertIn('argmax', read(self.out / 'summary.json')['error']['message'])

    def test_recheck_tamper_blocks_target(self):
        original = ev.verify_files; seen = []
        def verify(reference, root, name, record, expected, check):
            if Path(root) == self.case['dirs'][0]:
                seen.append(True)
                if len(seen) == 2: (self.case['dirs'][1] / 'cost.json').write_bytes(b'tampered')
            return original(reference, root, name, record, expected, check)
        with mock.patch.object(ev, 'verify_files', side_effect=verify):
            self.assert_no_target(argv(self.case, self.out))

    def test_zero_union_and_aggregation_not_mean_scene_hm(self):
        cm = np.zeros((57, 57), np.int64); cm[0, 0] = 1
        result = ref.summarize(cm)
        self.assertEqual(result['iou'][1], 0.)
        self.assertAlmostEqual(result['base_iou'], 100. / 12)
        self.assertEqual(result['novel_iou'], 0.)
        first = cm.copy(); second = np.zeros((57, 57), np.int64); second[12, 12] = 1
        self.assertGreater(ref.summarize(first + second)['hm'],
                           (ref.summarize(first)['hm'] + ref.summarize(second)['hm']) / 2)

    def test_output_must_not_overlap_input(self):
        out = self.case['dirs'][0] / 'nested'
        with self.assertRaises(ValueError): ev.main(argv(self.case, out))
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
